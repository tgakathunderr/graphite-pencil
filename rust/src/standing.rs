//! Standing (`bib3/standing.py`): a voice inside the brain is heard as far as dopamine has
//! borne out what it promised.

use crate::keep::Keeper;
use crate::linalg::dot;

pub const DOUBT: f64 = 0.999;

#[derive(Clone, Debug)]
pub struct Standing {
    pub doubt: f64,
    pub advice: Vec<f64>,
    pub promised: f64,
    pub kept: f64,
    pub said: f64,
}

impl Standing {
    pub fn new(doubt: f64) -> Self {
        Standing {
            doubt,
            advice: Vec::new(),
            promised: 0.0,
            kept: 0.0,
            said: 0.0,
        }
    }

    pub fn wake(&mut self) {
        self.advice.clear();
        self.promised = 0.0;
    }

    pub fn commit(&mut self, credit: &[f64]) {
        self.promised = if self.advice.is_empty() {
            0.0
        } else {
            dot(&self.advice, credit)
        };
    }

    pub fn check(&mut self, dopamine: f64) {
        self.kept = self.doubt * self.kept + (1.0 - self.doubt) * self.promised * dopamine;
        self.said = self.doubt * self.said + (1.0 - self.doubt) * self.promised.powi(2);
    }

    pub fn skill(&self) -> f64 {
        if self.said <= 0.0 {
            return 0.0;
        }
        (self.kept / self.said).clamp(0.0, 1.0)
    }

    pub fn keep(&mut self, k: &mut Keeper, path: &str) {
        k.real(&format!("{path}/doubt"), &mut self.doubt);
        k.vector(&format!("{path}/advice"), &mut self.advice);
        k.real(&format!("{path}/promised"), &mut self.promised);
        k.real(&format!("{path}/kept"), &mut self.kept);
        k.real(&format!("{path}/said"), &mut self.said);
    }
}
