//! Curiosity (`bib3/curiosity.py`): novelty is the brain's own prediction error, as a z-score.

use crate::keep::Keeper;
use crate::rng::Rng;

const MEMORY: f64 = 1000.0;
const WARM_UP: i64 = 50;
const LIMIT: f64 = 3.0;
const SEED_OFFSET: u64 = 991;

#[derive(Clone, Debug)]
pub enum Novelty {
    Seeing {
        mean: f64,
        var: f64,
        n: i64,
    },
    /// Control: the same size of signal, with no information in it.
    Blind(Rng),
}

impl Novelty {
    pub fn new(seed: u64, blind: bool) -> Self {
        if blind {
            Novelty::Blind(Rng::new(seed + SEED_OFFSET))
        } else {
            Novelty::Seeing {
                mean: 0.0,
                var: 1.0,
                n: 0,
            }
        }
    }

    pub fn feel(&mut self, miss: f64) -> f64 {
        match self {
            Novelty::Blind(rng) => rng.normal1().clamp(-LIMIT, LIMIT),
            Novelty::Seeing { mean, var, n } => {
                *n += 1;
                let weight = (1.0 / *n as f64).max(1.0 / MEMORY);
                *mean += weight * (miss - *mean);
                *var += weight * ((miss - *mean).powi(2) - *var);
                if *n <= WARM_UP {
                    return 0.0;
                }
                ((miss - *mean) / (var.sqrt() + 1e-8)).clamp(-LIMIT, LIMIT)
            }
        }
    }

    pub fn keep(&mut self, k: &mut Keeper, path: &str) {
        match self {
            Novelty::Blind(rng) => k.chance(&format!("{path}/rng"), rng),
            Novelty::Seeing { mean, var, n } => {
                k.real(&format!("{path}/mean"), mean);
                k.real(&format!("{path}/var"), var);
                k.whole(&format!("{path}/n"), n);
            }
        }
    }
}
