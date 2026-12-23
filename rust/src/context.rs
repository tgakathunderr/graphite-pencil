//! Context (`bib3/context.py`): where one is in the course of things, and what was expected
//! there.

use crate::keep::Keeper;
use crate::linalg::{psum, Mat};
use crate::rng::Rng;

const SEED_OFFSET: u64 = 5303;
const TINY: f64 = 1e-9;

#[derive(Clone, Copy, Debug)]
pub struct ContextConfig {
    pub width: usize,
    pub rate: f64,
    pub settling: f64,
    pub leak: f64,
    pub fade: f64,
    pub kept: usize,
    pub sharpness: f64,
    pub staleness: f64,
}

impl Default for ContextConfig {
    fn default() -> Self {
        ContextConfig {
            width: 32,
            rate: 0.01,
            settling: 2_000.0,
            leak: 0.01,
            fade: 1e-4,
            kept: 256,
            sharpness: 8.0,
            staleness: 1e-3,
        }
    }
}

/// Each column brought to unit length (`m / (norm(m, axis=0) + TINY)`).
fn unit_columns(m: &mut Mat) {
    let mut sq = vec![0.0; m.cols];
    for i in 0..m.rows {
        for (s, v) in sq.iter_mut().zip(m.row(i)) {
            *s += v * v;
        }
    }
    let norms: Vec<f64> = sq.iter().map(|s| s.sqrt() + TINY).collect();
    for i in 0..m.rows {
        for (v, n) in m.row_mut(i).iter_mut().zip(&norms) {
            *v /= n;
        }
    }
}

#[derive(Clone, Debug)]
pub struct Context {
    pub cfg: ContextConfig,
    pub pushes: Mat,
    pub place: Vec<f64>,
    pub trace: Vec<f64>,
    pub ticks: i64,
}

impl Context {
    pub fn new(size: usize, seed: u64, cfg: ContextConfig) -> Self {
        let mut rng = Rng::new(seed + SEED_OFFSET);
        let mut pushes = Mat::from_vec(cfg.width, size, rng.normal(cfg.width * size));
        unit_columns(&mut pushes);
        Context {
            cfg,
            pushes,
            place: vec![0.0; cfg.width],
            trace: vec![0.0; cfg.width],
            ticks: 0,
        }
    }

    pub fn sense(&mut self, x: &[f64], learn: bool) -> Vec<f64> {
        let mut push = self.pushes.matvec(x);
        if learn && self.cfg.width > 0 {
            self.ticks += 1;
            for (t, p) in self.trace.iter_mut().zip(&push) {
                *t = (1.0 - self.cfg.leak) * *t + p;
            }
            let step = self.cfg.rate / (1.0 + self.ticks as f64 / self.cfg.settling);
            let active: Vec<usize> = x
                .iter()
                .enumerate()
                .filter(|(_, v)| **v != 0.0)
                .map(|(i, _)| i)
                .collect();
            let mut moved = Mat::zeros(self.cfg.width, active.len());
            for i in 0..self.cfg.width {
                for (a, &j) in active.iter().enumerate() {
                    moved.data[i * active.len() + a] =
                        self.pushes.at(i, j) - step * (self.trace[i] * x[j]);
                }
            }
            unit_columns(&mut moved);
            for i in 0..self.cfg.width {
                for (a, &j) in active.iter().enumerate() {
                    self.pushes.data[i * self.pushes.cols + j] = moved.at(i, a);
                }
            }
            push = self.pushes.matvec(x);
        }
        for (pl, p) in self.place.iter_mut().zip(&push) {
            *pl = (1.0 - self.cfg.fade) * *pl + p;
        }
        self.place.clone()
    }

    pub fn keep(&mut self, k: &mut Keeper, path: &str) {
        k.mat(&format!("{path}/pushes"), &mut self.pushes);
        k.vector(&format!("{path}/place"), &mut self.place);
        k.vector(&format!("{path}/trace"), &mut self.trace);
        k.whole(&format!("{path}/ticks"), &mut self.ticks);
    }
}

/// Expectations bound to the contexts they were held in, the newest winning.
#[derive(Clone, Debug)]
pub struct Bound {
    pub size: usize,
    pub cfg: ContextConfig,
    pub places: Mat,
    pub expected: Mat,
    pub count: usize,
}

impl Bound {
    pub fn new(size: usize, cfg: ContextConfig) -> Self {
        Bound {
            size,
            cfg,
            places: Mat::zeros(cfg.kept, cfg.width),
            expected: Mat::zeros(cfg.kept, size),
            count: 0,
        }
    }

    pub fn bind(&mut self, place: &[f64], expected: &[f64]) {
        let slot = self.count % self.cfg.kept;
        self.places.row_mut(slot).copy_from_slice(place);
        self.expected.row_mut(slot).copy_from_slice(expected);
        self.count += 1;
    }

    /// What was last expected here, and how familiar here feels (0 to 1).
    pub fn recall(&self, place: &[f64]) -> (Vec<f64>, f64) {
        let filled = self.count.min(self.cfg.kept);
        if filled == 0 || self.cfg.width == 0 {
            return (vec![0.0; self.size], 0.0);
        }
        let apart: Vec<f64> = (0..filled)
            .map(|i| {
                psum(
                    &self
                        .places
                        .row(i)
                        .iter()
                        .zip(place)
                        .map(|(a, b)| (a - b).powi(2))
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let kept = self.cfg.kept as i64;
        let score: Vec<f64> = apart
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let age = (self.count as i64 - 1 - i as i64).rem_euclid(kept) as f64;
                -self.cfg.sharpness * a - self.cfg.staleness * age
            })
            .collect();
        let best = crate::linalg::argmax(&score);
        let familiar = (-self.cfg.sharpness * apart[best]).exp();
        (
            self.expected
                .row(best)
                .iter()
                .map(|e| familiar * e)
                .collect(),
            familiar,
        )
    }

    pub fn keep(&mut self, k: &mut Keeper, path: &str) {
        let mut size = self.size as i64;
        k.whole(&format!("{path}/size"), &mut size);
        k.mat(&format!("{path}/places"), &mut self.places);
        k.mat(&format!("{path}/expected"), &mut self.expected);
        k.count(&format!("{path}/count"), &mut self.count);
    }
}
