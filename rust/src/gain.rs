//! Gain control and replay (`bib3/cortex/gain.py`): every neuron brings what reaches it to a
//! common size, and many remembered moments are learned from at once.

use crate::cortex::{Activity, Batch, Change, PredictiveCortex};
use crate::keep::Keeper;
use crate::linalg::Mat;

const RENEW: f64 = 0.001;
const FAINT: f64 = 1e-8;
pub const WIDE: usize = 256;
pub const GATHER: usize = 8;
const LOUD: f64 = 10.0;
const HUSH: f64 = 1e-3;

/// What is usual for each neuron of a layer, over the moments it has met.
#[derive(Clone, Debug)]
pub struct Gain {
    pub floor: f64,
    pub power: Vec<f64>,
    pub met: i64,
}

impl Gain {
    pub fn new(size: usize, floor: f64) -> Self {
        Gain {
            floor,
            power: vec![0.0; size],
            met: 0,
        }
    }

    /// Values at their common size, one moment per row. What is usual learns from them.
    pub fn apply(&mut self, values: &Mat) -> Mat {
        self.met += 1;
        let n = values.rows as f64;
        for j in 0..values.cols {
            let sq: f64 = (0..values.rows)
                .map(|i| values.at(i, j) * values.at(i, j))
                .sum::<f64>()
                / n;
            self.power[j] += RENEW * (sq - self.power[j]);
        }
        let debias = 1.0 - (1.0 - RENEW).powf(self.met as f64);
        let usual: Vec<f64> = self.power.iter().map(|p| (p / debias).sqrt()).collect();
        let mut out = values.clone();
        for i in 0..out.rows {
            for (v, u) in out.row_mut(i).iter_mut().zip(&usual) {
                *v = (*v / (u + self.floor)).clamp(-LOUD, LOUD);
            }
        }
        out
    }

    pub fn keep(&mut self, k: &mut Keeper, path: &str) {
        k.real(&format!("{path}/floor"), &mut self.floor);
        k.vector(&format!("{path}/power"), &mut self.power);
        k.whole(&format!("{path}/met"), &mut self.met);
    }
}

/// Learning from many remembered moments at once; each synapse changes by their average.
#[derive(Clone, Debug)]
pub struct Replay {
    pub rate: f64,
    pub heard: Vec<Gain>,
    pub taught: Vec<Gain>,
    pub waiting: Vec<(Activity, Vec<f64>)>,
}

impl Replay {
    pub fn new(cortex: &PredictiveCortex, rate: f64) -> Self {
        let n = cortex.layers();
        let shapes: Vec<(usize, usize)> = (0..n)
            .map(|i| {
                let w = cortex.weight(i);
                (w.rows, w.cols)
            })
            .collect();
        Replay {
            rate,
            heard: shapes.iter().map(|&(_, c)| Gain::new(c, HUSH)).collect(),
            taught: shapes.iter().map(|&(r, _)| Gain::new(r, FAINT)).collect(),
            waiting: Vec::new(),
        }
    }

    /// `signals`: which way each moment says its output should move.
    pub fn learn(&mut self, cortex: &mut PredictiveCortex, seen: &Batch, signals: &Mat) {
        let share = self.rate / signals.rows as f64;
        let credits = cortex.credits(seen, signals);
        let errors: Vec<Mat> = self
            .taught
            .iter_mut()
            .zip(&credits)
            .map(|(g, e)| g.apply(e))
            .collect();
        let n = seen.rates.len();
        let pre: Vec<&Mat> = seen.rates[..n - 1]
            .iter()
            .chain(std::iter::once(&seen.reading))
            .collect();
        let heard: Vec<Mat> = self
            .heard
            .iter_mut()
            .zip(pre)
            .map(|(g, r)| g.apply(r))
            .collect();
        let changes: Vec<Change> = errors
            .iter()
            .zip(&heard)
            .map(|(e, r)| {
                let mut m = e.tmatmul(r);
                m.scale(share);
                Change::Dense(m)
            })
            .collect();
        let biases: Vec<Vec<f64>> = errors
            .iter()
            .map(|e| {
                (0..e.cols)
                    .map(|j| share * (0..e.rows).map(|i| e.at(i, j)).sum::<f64>())
                    .collect()
            })
            .collect();
        let forget = vec![0.0; errors.len()];
        cortex.adjust(changes, &biases, &forget);
    }

    /// One moment as it is lived; moments wait until there are a few, then are learned together.
    pub fn live(&mut self, cortex: &mut PredictiveCortex, activity: &Activity, signal: &[f64]) {
        self.waiting.push((activity.clone(), signal.to_vec()));
        if self.waiting.len() < GATHER {
            return;
        }
        let waiting = std::mem::take(&mut self.waiting);
        let layers = waiting[0].0.rates.len();
        let stack = |pick: &dyn Fn(&Activity) -> &Vec<f64>| -> Mat {
            Mat::from_rows(
                &waiting
                    .iter()
                    .map(|(a, _)| pick(a).clone())
                    .collect::<Vec<_>>(),
            )
        };
        let seen = Batch {
            rates: (0..layers).map(|l| stack(&|a| &a.rates[l])).collect(),
            drives: (0..layers - 1).map(|l| stack(&|a| &a.drives[l])).collect(),
            output: stack(&|a| &a.output),
            reading: stack(&|a| &a.reading),
        };
        let signals = Mat::from_rows(&waiting.iter().map(|(_, s)| s.clone()).collect::<Vec<_>>());
        self.learn(cortex, &seen, &signals);
    }

    /// `waiting` is in flight and is not kept, as in Python it holds activities, not numbers.
    pub fn keep(&mut self, k: &mut Keeper, path: &str) {
        k.real(&format!("{path}/rate"), &mut self.rate);
        for (i, g) in self.heard.iter_mut().enumerate() {
            g.keep(k, &format!("{path}/heard/{i}"));
        }
        for (i, g) in self.taught.iter_mut().enumerate() {
            g.keep(k, &format!("{path}/taught/{i}"));
        }
    }
}
