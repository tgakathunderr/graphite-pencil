//! Working memory (`bib3/memory.py`): a recurrent pool whose activity outlasts the moment.

use crate::keep::Keeper;
use crate::linalg::{add_in, Mat};
use crate::rng::Rng;

const SEED_OFFSET: u64 = 2207;

#[derive(Clone, Copy, Debug)]
pub struct MemoryConfig {
    pub width: usize,
    pub echo: f64,
    pub longest: f64,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        MemoryConfig {
            width: 256,
            echo: 0.9,
            longest: 0.98,
        }
    }
}

/// numpy's `linspace(start, stop, num)`.
pub fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return Vec::new();
    }
    if num == 1 {
        return vec![start];
    }
    let step = (stop - start) / (num - 1) as f64;
    let mut v: Vec<f64> = (0..num).map(|i| i as f64 * step + start).collect();
    v[num - 1] = stop;
    v
}

#[derive(Clone, Debug)]
pub struct WorkingMemory {
    pub entry: Mat,
    pub loop_: Mat,
    pub hold: Vec<f64>,
    pub gain: Vec<f64>,
    pub state: Vec<f64>,
    pub reading: Vec<f64>,
}

impl WorkingMemory {
    pub fn new(size: usize, seed: u64, cfg: MemoryConfig) -> Self {
        let mut rng = Rng::new(seed + SEED_OFFSET);
        let w = cfg.width;
        let root = (size as f64).sqrt();
        let entry: Vec<f64> = rng.normal(w * size).iter().map(|v| v / root).collect();
        let loop_root = (w.max(1) as f64).sqrt();
        let loop_: Vec<f64> = rng
            .normal(w * w)
            .iter()
            .map(|v| cfg.echo * v / loop_root)
            .collect();
        let hold = linspace(0.0, cfg.longest, w);
        let gain = hold
            .iter()
            .map(|h| ((1.0 + h) / (1.0 - h)).sqrt())
            .collect();
        WorkingMemory {
            entry: Mat::from_vec(w, size, entry),
            loop_: Mat::from_vec(w, w, loop_),
            hold,
            gain,
            state: vec![0.0; w],
            reading: vec![0.0; w],
        }
    }

    pub fn sense(&mut self, x: &[f64]) -> Vec<f64> {
        let mut drive = self.entry.matvec(x);
        add_in(&mut drive, &self.loop_.matvec(&self.state));
        for ((s, h), d) in self.state.iter_mut().zip(&self.hold).zip(&drive) {
            *s = h * *s + (1.0 - h) * d.tanh();
        }
        self.reading = self
            .gain
            .iter()
            .zip(&self.state)
            .map(|(g, s)| g * s)
            .collect();
        self.reading.clone()
    }

    pub fn keep(&mut self, k: &mut Keeper, path: &str) {
        k.mat(&format!("{path}/entry"), &mut self.entry);
        k.mat(&format!("{path}/loop"), &mut self.loop_);
        k.vector(&format!("{path}/hold"), &mut self.hold);
        k.vector(&format!("{path}/gain"), &mut self.gain);
        k.vector(&format!("{path}/state"), &mut self.state);
        k.vector(&format!("{path}/reading"), &mut self.reading);
    }
}
