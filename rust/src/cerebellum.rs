//! Cerebellum (`bib3/cerebellum.py`): a forward model of what the body's own actions lead to,
//! and a judge of the reward and ending each change brings. It rehearses as it learns.

use crate::cortex::{PredictiveCortex, FAN_IN};
use crate::forecast::FORGETTING;
use crate::gain::{Replay, GATHER, WIDE};
use crate::keep::Keeper;
use crate::linalg::{concat, dot, outer_flat, Mat};
use crate::rng::Rng;

const SEED_OFFSET: u64 = 4409;
const OUTCOMES: usize = 2;

#[derive(Clone, Debug)]
pub struct CerebellumConfig {
    pub hidden: Vec<usize>,
    pub rate: f64,
    pub settling: f64,
    pub doubt: f64,
    pub kept: usize,
    pub rehearsals: usize,
    pub batch_rate: f64,
    pub batch_settling: f64,
    pub adaptive: f64,
}

impl Default for CerebellumConfig {
    fn default() -> Self {
        CerebellumConfig {
            hidden: vec![256],
            rate: 0.3,
            settling: 250_000.0,
            doubt: 0.999,
            kept: 20_000,
            rehearsals: 4,
            batch_rate: 0.003,
            batch_settling: 2_000.0,
            adaptive: 1_000.0,
        }
    }
}

/// The size of the largest rewards met lately; rewards are judged against it.
#[derive(Clone, Debug)]
pub struct Range {
    pub life: f64,
    pub peak: f64,
}

impl Range {
    fn on(&self) -> bool {
        self.life != 0.0 && self.peak > 0.0
    }

    fn see(&mut self, reward: f64) -> f64 {
        if self.life != 0.0 {
            self.peak = reward.abs().max(self.peak * (1.0 - 1.0 / self.life));
        }
        self.read(reward)
    }

    pub fn read(&self, reward: f64) -> f64 {
        if self.on() {
            reward / self.peak
        } else {
            reward
        }
    }

    pub fn felt(&self, judged: f64) -> f64 {
        if self.on() {
            judged * self.peak
        } else {
            judged
        }
    }
}

/// A ring of recent moments, kept in single precision.
#[derive(Clone, Debug)]
pub struct Rehearsal {
    pub slots: usize,
    pub width: usize,
    pub moments: Vec<f32>,
    pub count: usize,
}

impl Rehearsal {
    fn keep_moment(&mut self, moment: &[f64]) {
        let at = (self.count % self.slots) * self.width;
        for (d, s) in self.moments[at..at + self.width].iter_mut().zip(moment) {
            *d = *s as f32;
        }
        self.count += 1;
    }

    fn get(&self, slot: usize) -> Vec<f64> {
        self.moments[slot * self.width..(slot + 1) * self.width]
            .iter()
            .map(|&v| v as f64)
            .collect()
    }

    fn recall(&self, rng: &mut Rng) -> Vec<f64> {
        let slot = rng.integer(self.count.min(self.slots) as i64) as usize;
        self.get(slot)
    }

    /// The latest moments, then others remembered at random, one per row.
    fn latest(&self, rng: &mut Rng, fresh: usize, others: usize) -> Mat {
        let mut slots: Vec<i64> = (0..fresh)
            .map(|i| self.count as i64 - 1 - i as i64)
            .collect();
        slots.extend(rng.integers(0, self.count.min(self.slots) as i64, others));
        let n = self.slots as i64;
        Mat::from_rows(
            &slots
                .iter()
                .map(|s| self.get(s.rem_euclid(n) as usize))
                .collect::<Vec<_>>(),
        )
    }
}

/// What a fan of imagined actions leads to: senses (one row per option), reward and ending.
pub struct Fan {
    pub senses: Mat,
    pub reward: Vec<f64>,
    pub ending: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct Cerebellum {
    pub size: usize,
    pub command: usize,
    pub cfg: CerebellumConfig,
    pub gated: bool,
    pub cortex: PredictiveCortex,
    pub judge: PredictiveCortex,
    pub memory: Rehearsal,
    pub rng: Rng,
    pub wide: bool,
    pub replays: Vec<Replay>,
    pub scale: Range,
    pub ticks: i64,
    pub missed: f64,
    pub moved: f64,
}

impl Cerebellum {
    pub fn new(size: usize, command: usize, seed: u64, cfg: CerebellumConfig) -> Self {
        let mut rng = Rng::new(seed + SEED_OFFSET);
        let gated = size + command + size * command <= FAN_IN;
        let view = size + command + if gated { size * command } else { 0 };
        let cortex = PredictiveCortex::new(view, &cfg.hidden, size, &mut rng, 0.9, false, None, 0);
        let judge = PredictiveCortex::new(
            2 * size,
            &cfg.hidden,
            OUTCOMES,
            &mut rng,
            0.9,
            false,
            None,
            0,
        );
        let width = 2 * size + command + OUTCOMES;
        let wide = size > WIDE;
        let replays = if wide {
            vec![
                Replay::new(&cortex, cfg.batch_rate),
                Replay::new(&judge, cfg.batch_rate),
            ]
        } else {
            Vec::new()
        };
        Cerebellum {
            size,
            command,
            gated,
            cortex,
            judge,
            rng,
            wide,
            replays,
            memory: Rehearsal {
                slots: cfg.kept,
                width,
                moments: vec![0.0; cfg.kept * width],
                count: 0,
            },
            scale: Range {
                life: cfg.adaptive,
                peak: 0.0,
            },
            ticks: 0,
            missed: 0.0,
            moved: 0.0,
            cfg,
        }
    }

    fn view(&self, x: &[f64], command: &[f64]) -> Vec<f64> {
        if !self.gated {
            return concat(&[x, command]);
        }
        concat(&[x, command, &outer_flat(command, x)])
    }

    /// Imagine many actions from many scenes. `xs` holds one scene per row; `commands` holds
    /// `tried` commands per scene, scene by scene. Rows of the result follow `commands`.
    pub fn fan(&self, xs: &Mat, commands: &Mat, tried: usize) -> Fan {
        let (n, m) = (self.size, self.command);
        let entry = &self.cortex.ends[0];
        let bias = &self.cortex.end_biases[0];
        let seen = entry.batch_at(xs, 0);
        let pushed = entry.batch_at(commands, n);
        let gated: Vec<Mat> = if self.gated {
            (0..m).map(|j| entry.batch_at(xs, n + m + j * n)).collect()
        } else {
            Vec::new()
        };
        let hidden = entry.rows;
        let mut drives = Mat::zeros(xs.rows * tried, hidden);
        for b in 0..xs.rows {
            for k in 0..tried {
                let row = b * tried + k;
                let cmd = commands.row(row);
                let out = drives.row_mut(row);
                for h in 0..hidden {
                    let mut d = seen.at(b, h) + pushed.at(row, h) + bias[h];
                    if !gated.is_empty() {
                        let mut g = 0.0;
                        for (j, gj) in gated.iter().enumerate() {
                            g += cmd[j] * gj.at(b, h);
                        }
                        d += g;
                    }
                    out[h] = d;
                }
            }
        }
        let change = self.cortex.finish(&drives, &[]);
        let mut before = Mat::zeros(xs.rows * tried, n);
        for b in 0..xs.rows {
            for k in 0..tried {
                before.row_mut(b * tried + k).copy_from_slice(xs.row(b));
            }
        }
        let outcome = self.judge.many(&Mat::hstack(&[&before, &change]), &[]);
        let mut senses = before;
        senses
            .data
            .iter_mut()
            .zip(&change.data)
            .for_each(|(s, c)| *s += c);
        Fan {
            senses,
            reward: (0..outcome.rows)
                .map(|i| self.scale.felt(outcome.at(i, 0)))
                .collect(),
            ending: (0..outcome.rows)
                .map(|i| outcome.at(i, 1).clamp(0.0, 1.0))
                .collect(),
        }
    }

    fn step(&self, reading: &[f64]) -> f64 {
        let active = dot(reading, reading) + 1.0;
        self.cfg.rate / (active * (1.0 + self.ticks as f64 / self.cfg.settling))
    }

    /// One lesson for both pathways. Returns how the guess of the senses missed.
    fn teach(&mut self, x: &[f64], command: &[f64], change: &[f64], outcome: &[f64]) -> Vec<f64> {
        self.ticks += 1;
        let guess = self.cortex.sweep(&self.view(x, command), &[]);
        let miss: Vec<f64> = change
            .iter()
            .zip(&guess.output)
            .map(|(c, g)| c - g)
            .collect();
        let step = self.step(&guess.reading);
        self.cortex.learn(&guess, &miss, step, FORGETTING * step);
        let judged = self.judge.sweep(&concat(&[x, change]), &[]);
        let step = self.step(&judged.reading);
        let aim = [self.scale.read(outcome[0]), outcome[1]];
        let signal: Vec<f64> = aim.iter().zip(&judged.output).map(|(a, o)| a - o).collect();
        self.judge.learn(&judged, &signal, step, FORGETTING * step);
        miss
    }

    fn rehearse(&mut self) {
        let (n, m) = (self.size, self.command);
        let moment = self.memory.recall(&mut self.rng);
        let w = moment.len();
        self.teach(
            &moment[..n],
            &moment[n..n + m],
            &moment[n + m..2 * n + m],
            &moment[w - OUTCOMES..],
        );
    }

    /// Compare the guess for the last action with what really followed, then rehearse.
    pub fn learn(&mut self, x: &[f64], command: &[f64], after: &[f64], reward: f64, ended: bool) {
        let change: Vec<f64> = after.iter().zip(x).map(|(a, b)| a - b).collect();
        let outcome = [reward, if ended { 1.0 } else { 0.0 }];
        self.scale.see(reward);
        let moment = concat(&[x, command, &change, &outcome]);
        if self.wide {
            self.memory.keep_moment(&moment);
            if self.memory.count % GATHER == 0 {
                self.learn_together();
            }
            return;
        }
        let miss = self.teach(x, command, &change, &outcome);
        self.weigh(&miss, &change);
        self.memory.keep_moment(&moment);
        for _ in 0..self.cfg.rehearsals {
            self.rehearse();
        }
    }

    fn weigh(&mut self, miss: &[f64], change: &[f64]) {
        let keep = self.cfg.doubt;
        self.missed = keep * self.missed + (1.0 - keep) * dot(miss, miss);
        self.moved = keep * self.moved + (1.0 - keep) * dot(change, change);
    }

    /// The moments just lived, and others rehearsed with them, learned as one batch.
    fn learn_together(&mut self) {
        let (n, m) = (self.size, self.command);
        let moments = self
            .memory
            .latest(&mut self.rng, GATHER, GATHER * self.cfg.rehearsals);
        let w = moments.cols;
        let xs = moments.cols_range(0, n);
        let commands = moments.cols_range(n, n + m);
        let changes = moments.cols_range(n + m, 2 * n + m);
        self.ticks += moments.rows as i64;
        let rate = self.cfg.batch_rate
            / (1.0 + self.memory.count as f64 / GATHER as f64 / self.cfg.batch_settling);
        for r in &mut self.replays {
            r.rate = rate;
        }
        let mut views = Mat::hstack(&[&xs, &commands]);
        if self.gated {
            let gated = Mat::from_rows(
                &(0..xs.rows)
                    .map(|b| outer_flat(commands.row(b), xs.row(b)))
                    .collect::<Vec<_>>(),
            );
            views = Mat::hstack(&[&views, &gated]);
        }
        let guess = self.cortex.sweeps(&views, &Mat::zeros(views.rows, 0));
        let mut misses = changes.clone();
        misses
            .data
            .iter_mut()
            .zip(&guess.output.data)
            .for_each(|(c, g)| *c -= g);
        for i in 0..GATHER.min(misses.rows) {
            let (miss, change) = (misses.row(i).to_vec(), changes.row(i).to_vec());
            self.weigh(&miss, &change);
        }
        let (first, second) = self.replays.split_at_mut(1);
        first[0].learn(&mut self.cortex, &guess, &misses);
        let judged = self
            .judge
            .sweeps(&Mat::hstack(&[&xs, &changes]), &Mat::zeros(xs.rows, 0));
        let mut aims = Mat::zeros(moments.rows, OUTCOMES);
        for i in 0..moments.rows {
            aims.row_mut(i)[0] = self.scale.read(moments.at(i, w - 2)) - judged.output.at(i, 0);
            aims.row_mut(i)[1] = moments.at(i, w - 1) - judged.output.at(i, 1);
        }
        second[0].learn(&mut self.judge, &judged, &aims);
    }

    /// How far imagination deserves a say: none while no better than guessing no change.
    pub fn trust(&self) -> f64 {
        if self.moved <= 0.0 {
            return 0.0;
        }
        (1.0 - self.missed / self.moved).max(0.0)
    }

    pub fn keep(&mut self, k: &mut Keeper, path: &str) {
        let (mut size, mut command) = (self.size as i64, self.command as i64);
        k.whole(&format!("{path}/size"), &mut size);
        k.whole(&format!("{path}/command"), &mut command);
        k.flag(&format!("{path}/gated"), &mut self.gated);
        self.cortex.keep(k, &format!("{path}/cortex"), false, true);
        self.judge.keep(k, &format!("{path}/judge"), false, true);
        let mut rows = self.memory.slots;
        k.table32(
            &format!("{path}/memory/moments"),
            &mut rows,
            self.memory.width,
            &mut self.memory.moments,
            false,
        );
        k.count(&format!("{path}/memory/count"), &mut self.memory.count);
        k.chance(&format!("{path}/rng"), &mut self.rng);
        k.flag(&format!("{path}/wide"), &mut self.wide);
        for (i, r) in self.replays.iter_mut().enumerate() {
            r.keep(k, &format!("{path}/replays/{i}"));
        }
        k.real(&format!("{path}/scale/life"), &mut self.scale.life);
        k.real(&format!("{path}/scale/peak"), &mut self.scale.peak);
        k.whole(&format!("{path}/ticks"), &mut self.ticks);
        k.real(&format!("{path}/missed"), &mut self.missed);
        k.real(&format!("{path}/moved"), &mut self.moved);
    }
}
