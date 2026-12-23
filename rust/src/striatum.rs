//! Striatum (`bib3/striatum.py`): what each open action is worth, learned in sleep from
//! remembered moments, with quick synapses and settled ones.

use crate::cortex::{PredictiveCortex, SharedCore};
use crate::gain::Replay;
use crate::hippocampus::Hippocampus;
use crate::keep::Keeper;
use crate::linalg::{argmax, mean, Mat};
use crate::rng::Rng;
use crate::socket::SensoryNorm;
use crate::standing::Standing;

const SEED_OFFSET: u64 = 7207;
const LIMIT: f64 = 1.0;

#[derive(Clone, Debug)]
pub struct StriatumConfig {
    pub hidden: Vec<usize>,
    pub rate: f64,
    pub batch: usize,
    pub replays: f64,
    pub settling: f64,
    pub say: f64,
    pub doubt: f64,
}

impl Default for StriatumConfig {
    fn default() -> Self {
        StriatumConfig {
            hidden: vec![128, 128],
            rate: 0.001,
            batch: 32,
            replays: 32.0,
            settling: 0.005,
            say: 10.0,
            doubt: 0.9995,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Striatum {
    pub senses: usize,
    pub held: usize,
    pub cfg: StriatumConfig,
    pub gamma: f64,
    pub skip: usize,
    pub rng: Rng,
    pub cortex: PredictiveCortex,
    pub settled: PredictiveCortex,
    pub replay: Replay,
    pub standing: Standing,
    /// Whether the settled copy still holds the living cortex's own top feedback, as a newly
    /// born Python brain does; a brain woken from a save holds a copy of its own.
    pub shares_feedback: bool,
    /// The living cortex's age when the settled copy last shared its fading list.
    pub shared_fading_at: i64,
}

impl Striatum {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        senses: usize,
        actions: usize,
        held: usize,
        seed: u64,
        cfg: StriatumConfig,
        gamma: f64,
        core: Option<SharedCore>,
        skip: usize,
    ) -> Self {
        let mut rng = Rng::new(seed + SEED_OFFSET);
        let cortex = PredictiveCortex::new(
            senses,
            &cfg.hidden,
            actions,
            &mut rng,
            0.9,
            true,
            core,
            held,
        );
        let settled = cortex.still();
        let replay = Replay::new(&cortex, cfg.rate);
        let standing = Standing::new(cfg.doubt);
        Striatum {
            shares_feedback: true,
            shared_fading_at: 0,
            senses,
            held,
            gamma,
            skip,
            rng,
            cortex,
            settled,
            replay,
            standing,
            cfg,
        }
    }

    pub fn worth(&self, x: &[f64], held: &[f64]) -> Vec<f64> {
        self.settled.sweep(x, held).output
    }

    pub fn advice(&mut self, x: &[f64], held: &[f64]) -> Vec<f64> {
        let worth = self.worth(x, held);
        let m = mean(&worth);
        self.standing.advice = worth.iter().map(|w| w - m).collect();
        let k = self.cfg.say * self.standing.skill();
        self.standing.advice.iter().map(|a| k * a).collect()
    }

    /// Go over what is remembered, as much as `awake` ticks of life call for.
    pub fn sleep(&mut self, memory: &Hippocampus, awake: i64, seeing: &SensoryNorm) {
        let judge = self.cortex.still();
        let rounds = (self.cfg.replays * awake as f64 / self.cfg.batch as f64) as i64;
        for _ in 0..rounds {
            let slots = memory.followed(&mut self.rng, self.cfg.batch);
            if !slots.is_empty() {
                let next: Vec<usize> = slots
                    .iter()
                    .map(|s| (s + 1) % memory.lasting.slots)
                    .collect();
                self.relive(
                    &memory.moments(&slots),
                    &memory.moments(&next),
                    &judge,
                    seeing,
                );
                self.settle();
            }
        }
    }

    fn settle(&mut self) {
        let k = self.cfg.settling;
        let n = self.cortex.layers();
        let quick: Vec<(Mat, Vec<f64>)> = (0..n)
            .map(|i| (self.cortex.weight(i), self.cortex.bias(i)))
            .collect();
        self.settled.each_layer(|i, w, b| {
            for (s, q) in w.data.iter_mut().zip(&quick[i].0.data) {
                *s += k * (q - *s);
            }
            for (s, q) in b.iter_mut().zip(&quick[i].1) {
                *s += k * (q - *s);
            }
        });
    }

    /// What was sensed, as it looks now, and what was held in mind.
    fn scene(&self, moments: &Mat, seeing: &SensoryNorm) -> (Mat, Mat) {
        let start = self.skip + self.senses + 1;
        let seen = Mat::from_rows(
            &(0..moments.rows)
                .map(|i| {
                    seeing.scale(&moments.row(i)[..self.skip + self.senses])[self.skip..].to_vec()
                })
                .collect::<Vec<_>>(),
        );
        (seen, moments.cols_range(start, start + self.held))
    }

    fn relive(
        &mut self,
        moments: &Mat,
        after: &Mat,
        judge: &PredictiveCortex,
        seeing: &SensoryNorm,
    ) {
        let w = moments.cols;
        let known: Vec<usize> = (0..moments.rows)
            .filter(|&i| moments.at(i, w - 3) > 0.0 || moments.at(i, w - 2) <= 0.0)
            .collect();
        if known.is_empty() {
            return;
        }
        let pick =
            |m: &Mat| Mat::from_rows(&known.iter().map(|&i| m.row(i).to_vec()).collect::<Vec<_>>());
        let (moments, after) = (pick(moments), pick(after));
        let (later, holding) = self.scene(&after, seeing);
        let quick = self.cortex.sweeps(&later, &holding).output;
        let judged = judge.sweeps(&later, &holding).output;
        let (now, held) = self.scene(&moments, seeing);
        let seen = self.cortex.sweeps(&now, &held);
        let mut signals = Mat::zeros(seen.output.rows, seen.output.cols);
        for r in 0..moments.rows {
            let terminal = moments.at(r, w - 3) > 0.0;
            let best = argmax(quick.row(r));
            let future = judged.at(r, best);
            let aim = moments.at(r, w - 4) + self.gamma * if terminal { 0.0 } else { 1.0 } * future;
            let did = moments.at(r, w - 5) as usize;
            signals.row_mut(r)[did] = (aim - seen.output.at(r, did)).clamp(-LIMIT, LIMIT);
        }
        self.replay.learn(&mut self.cortex, &seen, &signals);
    }

    pub fn keep(&mut self, k: &mut Keeper, path: &str, core_seen: bool) {
        let (mut senses, mut held, mut skip) =
            (self.senses as i64, self.held as i64, self.skip as i64);
        k.whole(&format!("{path}/senses"), &mut senses);
        k.whole(&format!("{path}/held"), &mut held);
        k.real(&format!("{path}/gamma"), &mut self.gamma);
        k.whole(&format!("{path}/skip"), &mut skip);
        k.chance(&format!("{path}/rng"), &mut self.rng);
        self.cortex
            .keep(k, &format!("{path}/cortex"), core_seen, true);
        // In Python the settled copy is a shallow copy of the living cortex: it shares its
        // source of noise always, its top feedback until a save is woken, and its fading list
        // until the living cortex's next noise burst gives that one a new list.
        let burst = crate::cortex::BURST;
        let own_fading = self.cortex.ticks >= (self.shared_fading_at / burst + 1) * burst;
        if k.saving() {
            self.settled.noise = self.cortex.noise.clone();
            if self.shares_feedback {
                self.settled.top_feedback = self.cortex.top_feedback.clone();
            }
            self.settled
                .keep_as(k, &format!("{path}/settled"), false, false, own_fading);
        } else {
            self.settled
                .keep_as(k, &format!("{path}/settled"), false, false, false);
            self.shares_feedback = false;
            if !own_fading {
                self.shared_fading_at = self.cortex.ticks;
            }
        }
        self.replay.keep(k, &format!("{path}/replay"));
        self.standing.keep(k, &format!("{path}/standing"));
    }
}
