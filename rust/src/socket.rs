//! The sensory front end (`bib3/socket.py`): whatever numbers arrive, the brain sees them
//! on one common scale, learned from the stream itself.

use crate::keep::Keeper;

const CLIP: f64 = 5.0;

#[derive(Clone, Debug)]
pub struct SensoryNorm {
    pub n: i64,
    pub mean: Vec<f64>,
    pub m2: Vec<f64>,
}

impl SensoryNorm {
    pub fn new(size: usize) -> Self {
        SensoryNorm {
            n: 0,
            mean: vec![0.0; size],
            m2: vec![0.0; size],
        }
    }

    pub fn observe(&mut self, x: &[f64]) {
        self.n += 1;
        let n = self.n as f64;
        for ((m, s), &v) in self.mean.iter_mut().zip(self.m2.iter_mut()).zip(x) {
            let delta = v - *m;
            *m += delta / n;
            *s += delta * (v - *m);
        }
    }

    fn spread(&self) -> Vec<f64> {
        let d = (self.n - 1) as f64;
        self.m2.iter().map(|s| (s / d).sqrt() + 1e-6).collect()
    }

    /// Undo the scaling, to report a prediction in the world's own units.
    pub fn restore(&self, scaled: &[f64]) -> Vec<f64> {
        if self.n < 2 {
            return self.mean.iter().zip(scaled).map(|(m, s)| m + s).collect();
        }
        let spread = self.spread();
        self.mean
            .iter()
            .zip(scaled)
            .zip(&spread)
            .map(|((m, s), d)| m + s * d)
            .collect()
    }

    pub fn scale(&self, x: &[f64]) -> Vec<f64> {
        if self.n < 2 {
            return vec![0.0; x.len()];
        }
        let spread = self.spread();
        x.iter()
            .zip(&self.mean)
            .zip(&spread)
            .map(|((v, m), s)| ((v - m) / s).clamp(-CLIP, CLIP))
            .collect()
    }

    pub fn keep(&mut self, k: &mut Keeper, path: &str) {
        k.whole(&format!("{path}/n"), &mut self.n);
        k.vector(&format!("{path}/mean"), &mut self.mean);
        k.vector(&format!("{path}/m2"), &mut self.m2);
    }
}
