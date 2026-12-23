//! Drives (`bib3/drives.py`): reward the body makes for itself, and the sense of life left.

use crate::keep::Keeper;
use crate::linalg::dot;

const GAIN: f64 = 10.0;
const LINGER: f64 = 0.8;

fn drive(vitals: &[f64]) -> f64 {
    vitals
        .iter()
        .map(|v| (1.0 - v.clamp(0.0, 1.0)).powi(2))
        .sum()
}

#[derive(Clone, Debug)]
pub struct Drives {
    pub intero: i64,
    pub last: Option<f64>,
}

impl Drives {
    pub fn new(intero: usize) -> Self {
        Drives {
            intero: intero as i64,
            last: None,
        }
    }

    pub fn feel(&mut self, obs: Option<&[f64]>) -> f64 {
        let Some(obs) = obs else { return 0.0 };
        if self.intero == 0 {
            return 0.0;
        }
        let now = drive(&obs[obs.len() - self.intero as usize..]);
        let relief = self.last.map_or(0.0, |last| GAIN * (last - now));
        self.last = Some(now);
        relief
    }

    pub fn rest(&mut self) {
        self.last = None;
    }

    pub fn keep(&mut self, k: &mut Keeper, path: &str) {
        k.whole(&format!("{path}/intero"), &mut self.intero);
        keep_maybe(k, &format!("{path}/last"), &mut self.last);
    }
}

/// A number that may not be there yet; only a number is kept.
pub fn keep_maybe(k: &mut Keeper, path: &str, v: &mut Option<f64>) {
    let mut x = v.unwrap_or(f64::NAN);
    let had = k.map.contains_key(path);
    if v.is_some() || had {
        k.real(path, &mut x);
        if had {
            *v = Some(x);
        }
    }
}

#[derive(Clone, Debug)]
pub struct Vitality {
    pub will: f64,
    pub gamma: f64,
    pub rate: f64,
    pub reading: Vec<f64>,
    pub trace: Vec<f64>,
    pub left: Option<f64>,
}

impl Vitality {
    pub fn new(size: usize, will: f64, gamma: f64, rate: f64) -> Self {
        Vitality {
            will,
            gamma,
            rate,
            reading: vec![0.0; size + 1],
            trace: vec![0.0; size + 1],
            left: None,
        }
    }

    pub fn feel(&mut self, x: Option<&[f64]>, last: bool, learn: bool) -> f64 {
        if self.will == 0.0 || (x.is_none() && !last) {
            self.rest();
            return 0.0;
        }
        let cue: Option<Vec<f64>> = if last {
            None
        } else {
            let mut c = x.expect("a moment that is not the last is sensed").to_vec();
            c.push(1.0);
            Some(c)
        };
        let left = cue.as_ref().map_or(0.0, |c| dot(&self.reading, c));
        let now = if last { 0.0 } else { self.will };
        let felt = match self.left {
            Some(before) if self.rate != 0.0 => {
                let felt = now + self.gamma * left - before;
                if learn {
                    let k = self.rate * felt;
                    let denom = 1.0 + dot(&self.trace, &self.trace);
                    for (r, t) in self.reading.iter_mut().zip(&self.trace) {
                        *r += k * t / denom;
                    }
                }
                felt
            }
            _ => now,
        };
        match cue {
            None => self.rest(),
            Some(c) => {
                for (t, ci) in self.trace.iter_mut().zip(&c) {
                    *t = self.gamma * LINGER * *t + ci;
                }
                self.left = Some(left);
            }
        }
        felt
    }

    pub fn rest(&mut self) {
        self.trace.iter_mut().for_each(|t| *t = 0.0);
        self.left = None;
    }

    pub fn keep(&mut self, k: &mut Keeper, path: &str) {
        k.real(&format!("{path}/will"), &mut self.will);
        k.real(&format!("{path}/gamma"), &mut self.gamma);
        k.real(&format!("{path}/rate"), &mut self.rate);
        k.vector(&format!("{path}/reading"), &mut self.reading);
        k.vector(&format!("{path}/trace"), &mut self.trace);
        keep_maybe(k, &format!("{path}/left"), &mut self.left);
    }
}
