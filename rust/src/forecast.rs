//! Forecast (`bib3/forecast.py`): guessing what the senses will report next. The next input
//! is its own teacher.

use crate::context::{Bound, Context, ContextConfig};
use crate::cortex::{Activity, PredictiveCortex, SharedCore, FAN_IN};
use crate::gain::{Replay, WIDE};
use crate::hippocampus::{Hippocampus, HippocampusConfig};
use crate::keep::Keeper;
use crate::linalg::{concat, dot, mean, outer_flat, policy, psum};
use crate::rng::Rng;

pub const FORGETTING: f64 = 0.01;
const WIDE_STEP: f64 = 0.3;
const WIDE_KEPT: usize = 16_384;
const SEED_OFFSET: u64 = 1303;

#[derive(Clone, Debug)]
pub struct ForecastConfig {
    pub hidden: Vec<usize>,
    pub rate: f64,
    pub settling: f64,
    pub episodes: HippocampusConfig,
    pub spans: Vec<usize>,
    pub context: ContextConfig,
}

impl Default for ForecastConfig {
    fn default() -> Self {
        ForecastConfig {
            hidden: vec![512],
            rate: 0.003,
            settling: 50_000.0,
            episodes: HippocampusConfig::default(),
            spans: vec![1, 2, 4, 8, 16],
            context: ContextConfig::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Forecast {
    pub size: usize,
    pub categorical: bool,
    pub cfg: ForecastConfig,
    pub spans: Vec<usize>,
    pub placed: bool,
    pub cortex: PredictiveCortex,
    pub together: Option<Replay>,
    pub episodes: Vec<Hippocampus>,
    pub context: Context,
    pub bound: Bound,
    pub seen: usize,
    pub past: Vec<f64>,
    pub ticks: i64,
    pub guess: Option<Activity>,
}

impl Forecast {
    pub fn new(
        size: usize,
        memory: usize,
        seed: u64,
        cfg: ForecastConfig,
        categorical: bool,
        held: usize,
        core: Option<SharedCore>,
    ) -> Self {
        let mut rng = Rng::new(seed + SEED_OFFSET);
        let memory = memory.min(FAN_IN / size).max(1);
        let reach = cfg.spans.len().min(FAN_IN / (2 * (size + 1))).max(1);
        let spans: Vec<usize> = cfg.spans[..reach.min(cfg.spans.len())].to_vec();
        let recalled = spans.len() * 2 * (size + 1);
        let placed = categorical && cfg.context.width > 0;
        let returned = if placed { size + 1 + size * size } else { 0 };
        let cortex = PredictiveCortex::new(
            size * memory + held + recalled,
            &cfg.hidden,
            size,
            &mut rng,
            0.9,
            false,
            core,
            returned,
        );
        let together = (size > WIDE && !categorical).then(|| Replay::new(&cortex, cfg.rate));
        let mut kept = cfg.episodes;
        if size > WIDE {
            kept.slots = kept.slots.min(WIDE_KEPT);
        }
        let episodes = spans
            .iter()
            .enumerate()
            .map(|(i, &span)| Hippocampus::new(size * span, size, seed + i as u64, kept, 0))
            .collect();
        let longest = spans.iter().copied().max().unwrap_or(1).max(memory);
        Forecast {
            size,
            categorical,
            spans,
            placed,
            cortex,
            together,
            episodes,
            context: Context::new(size, seed, cfg.context),
            bound: Bound::new(size, cfg.context),
            seen: size * memory,
            past: vec![0.0; size * longest],
            ticks: 0,
            guess: None,
            cfg,
        }
    }

    fn read(&self, output: &[f64]) -> Vec<f64> {
        if self.categorical {
            policy(output)
        } else {
            output.to_vec()
        }
    }

    pub fn step_size(&self) -> f64 {
        self.cfg.rate / (1.0 + self.ticks as f64 / self.cfg.settling)
    }

    fn learn(&mut self, x: &[f64]) {
        self.ticks += 1;
        let step = self.step_size();
        let guess = self.guess.clone().expect("a guess to learn from");
        let miss: Vec<f64> = x
            .iter()
            .zip(self.read(&guess.output))
            .map(|(a, b)| a - b)
            .collect();
        match self.together.as_mut() {
            Some(together) => {
                together.rate = step * WIDE_STEP;
                together.live(&mut self.cortex, &guess, &miss);
            }
            None => self.cortex.learn(&guess, &miss, step, FORGETTING * step),
        }
    }

    /// How wrong the last guess was about this input.
    pub fn miss(&self, x: &[f64]) -> f64 {
        let Some(guess) = &self.guess else { return 0.0 };
        let read = self.read(&guess.output);
        if self.categorical {
            return -dot(&read, x).max(1e-12).ln();
        }
        let sq: Vec<f64> = x.iter().zip(&read).map(|(a, b)| (a - b).powi(2)).collect();
        psum(&sq) / sq.len() as f64
    }

    /// Learn from how the last guess turned out, then guess again.
    pub fn sense(&mut self, x: &[f64], learn: bool, held: &[f64]) {
        let size = self.size;
        if self.guess.is_some() {
            for (span, memory) in self.spans.iter().zip(self.episodes.iter_mut()) {
                memory.store(&self.past[..size * span], x, learn, &[]);
            }
            if learn {
                self.learn(x);
            }
        }
        let keep = self.past.len() - size;
        self.past = concat(&[x, &self.past[..keep]]);
        let remembered: Vec<Vec<f64>> = self
            .spans
            .iter()
            .zip(&self.episodes)
            .map(|(span, memory)| memory.recall(&self.past[..size * span]))
            .collect();
        let mut input = concat(&[&self.past[..self.seen], held]);
        for r in &remembered {
            input.extend_from_slice(r);
        }
        let returned = self.returned(x, learn);
        let guess = self.cortex.sweep(&input, &returned);
        if self.placed {
            let m = mean(&guess.output);
            let centred: Vec<f64> = guess.output.iter().map(|o| o - m).collect();
            let place = self.context.place.clone();
            self.bound.bind(&place, &centred);
        }
        self.guess = Some(guess);
    }

    /// What was last expected in the context this input leads to.
    fn returned(&mut self, x: &[f64], learn: bool) -> Vec<f64> {
        if !self.placed {
            return Vec::new();
        }
        let place = self.context.sense(x, learn);
        let (returned, familiar) = self.bound.recall(&place);
        let mut out = returned.clone();
        out.push(familiar);
        out.extend(outer_flat(x, &returned));
        out
    }

    pub fn expected(&self) -> Vec<f64> {
        self.read(&self.guess.as_ref().expect("a guess").output)
    }

    pub fn wake(&mut self) {
        if let Some(t) = self.together.as_mut() {
            t.waiting.clear();
        }
    }

    pub fn rest(&mut self) {
        self.past.iter_mut().for_each(|p| *p = 0.0);
        self.guess = None;
        for m in &mut self.episodes {
            m.rest();
        }
    }

    pub fn keep(&mut self, k: &mut Keeper, path: &str, core_seen: bool) {
        let mut size = self.size as i64;
        k.whole(&format!("{path}/size"), &mut size);
        k.flag(&format!("{path}/categorical"), &mut self.categorical);
        k.flag(&format!("{path}/placed"), &mut self.placed);
        self.cortex
            .keep(k, &format!("{path}/cortex"), core_seen, true);
        if let Some(t) = self.together.as_mut() {
            t.keep(k, &format!("{path}/together"));
        }
        for (i, e) in self.episodes.iter_mut().enumerate() {
            e.keep(k, &format!("{path}/episodes/{i}"));
        }
        self.context.keep(k, &format!("{path}/context"));
        self.bound.keep(k, &format!("{path}/bound"));
        let mut seen = self.seen as i64;
        k.whole(&format!("{path}/seen"), &mut seen);
        k.vector(&format!("{path}/past"), &mut self.past);
        k.whole(&format!("{path}/ticks"), &mut self.ticks);
        keep_activity(k, &format!("{path}/guess"), &mut self.guess);
    }
}

/// A thought in flight, kept as `lasting.py` keeps any dataclass of arrays.
pub fn keep_activity(k: &mut Keeper, path: &str, a: &mut Option<Activity>) {
    if let Some(act) = a.as_mut() {
        for (i, r) in act.rates.iter_mut().enumerate() {
            k.vector(&format!("{path}/rates/{i}"), r);
        }
        for (i, d) in act.drives.iter_mut().enumerate() {
            k.vector(&format!("{path}/drives/{i}"), d);
        }
        k.vector(&format!("{path}/output"), &mut act.output);
        k.vector(&format!("{path}/reading"), &mut act.reading);
    }
}
