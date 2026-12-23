//! Cortex: a deep stream of neurons that learns with local rules only (`bib3/cortex/pc.py`).
//!
//! Activity flows up a stream; errors flow down through separate feedback synapses that
//! learn to resemble the forward ones (Akrout et al. 2019), never through the forward
//! weights themselves. A synapse's tag is post-synaptic error times pre-synaptic rate.

use std::cell::RefCell;
use std::rc::Rc;

use crate::keep::Keeper;
use crate::linalg::{add_in, concat, mean, Mat};
use crate::rng::Rng;

pub const FAN_IN: usize = 2048;
const QUIET: f64 = 0.25;
const NORM_EPS: f64 = 1e-5;
const LEAK: f64 = 0.01;
const MIRROR: f64 = 0.384;
pub const BURST: i64 = 16;
const YOUTH: f64 = 300.0;

/// The layers between senses and muscles, shared by every body a brain is plugged into.
#[derive(Clone, Debug, Default)]
pub struct Core {
    pub weights: Vec<Mat>,
    pub biases: Vec<Vec<f64>>,
    pub feedback: Vec<Mat>,
    pub ticks: i64,
}

pub type SharedCore = Rc<RefCell<Core>>;

/// Neural state after one bottom-up sweep.
#[derive(Clone, Debug, Default)]
pub struct Activity {
    pub rates: Vec<Vec<f64>>,
    pub drives: Vec<Vec<f64>>,
    pub output: Vec<f64>,
    pub reading: Vec<f64>,
}

/// `Activity` for many moments at once, one per row.
#[derive(Clone, Debug, Default)]
pub struct Batch {
    pub rates: Vec<Mat>,
    pub drives: Vec<Mat>,
    pub output: Mat,
    pub reading: Mat,
}

/// A synaptic change for one layer.
pub enum Change<'a> {
    /// Already applied (the sparse first layer of `learn`).
    Done,
    /// `outer(post, pre)`.
    Outer(&'a [f64], &'a [f64]),
    Dense(Mat),
}

#[derive(Clone, Debug)]
pub struct PredictiveCortex {
    pub core: SharedCore,
    pub ends: [Mat; 2],
    pub end_biases: [Vec<f64>; 2],
    pub top_feedback: Mat,
    pub gain: f64,
    pub noise: Rng,
    pub ticks: i64,
    pub fading: Vec<f64>,
}

/// Python's `round`: halves go to the even neighbour.
fn round_even(x: f64) -> f64 {
    x.round_ties_even()
}

fn sparse(n_out: usize, n_in: usize, sparsity: f64, rng: &mut Rng) -> Mat {
    let bound = 1.0 / (n_in as f64).sqrt();
    let mut w = Mat::from_vec(n_out, n_in, rng.uniform(-bound, bound, n_out * n_in));
    let silent = (round_even(sparsity * n_in as f64) as usize).min(n_in.saturating_sub(1));
    for i in 0..n_out {
        let order = rng.permutation(n_in);
        let row = w.row_mut(i);
        for &j in &order[..silent] {
            row[j] = 0.0;
        }
    }
    w
}

fn wires(n_below: usize, n_above: usize, rng: &mut Rng) -> Mat {
    let bound = 1.0 / (n_above as f64).sqrt();
    Mat::from_vec(
        n_below,
        n_above,
        rng.uniform(-bound, bound, n_below * n_above),
    )
}

fn rate(value: &[f64]) -> Vec<f64> {
    let m = mean(value);
    let centred: Vec<f64> = value.iter().map(|v| v - m).collect();
    let s = (crate::linalg::var(&centred) + NORM_EPS).sqrt();
    centred
        .iter()
        .map(|c| {
            let n = c / s;
            if n > 0.0 {
                n
            } else {
                LEAK * n
            }
        })
        .collect()
}

fn rate_feedback(value: &[f64], signal: &[f64]) -> Vec<f64> {
    let m = mean(value);
    let centred: Vec<f64> = value.iter().map(|v| v - m).collect();
    let scale = (crate::linalg::var(&centred) + NORM_EPS).sqrt();
    let normed: Vec<f64> = centred.iter().map(|c| c / scale).collect();
    let through: Vec<f64> = signal
        .iter()
        .zip(&normed)
        .map(|(s, n)| s * if *n > 0.0 { 1.0 } else { LEAK })
        .collect();
    let tm = mean(&through);
    let proj = mean(
        &through
            .iter()
            .zip(&normed)
            .map(|(t, n)| t * n)
            .collect::<Vec<_>>(),
    );
    through
        .iter()
        .zip(&normed)
        .map(|(t, n)| (t - tm - n * proj) / scale)
        .collect()
}

fn rates(values: &Mat) -> Mat {
    let mut out = Mat::zeros(values.rows, values.cols);
    for i in 0..values.rows {
        out.row_mut(i).copy_from_slice(&rate(values.row(i)));
    }
    out
}

fn rates_feedback(values: &Mat, signals: &Mat) -> Mat {
    let mut out = Mat::zeros(values.rows, values.cols);
    for i in 0..values.rows {
        out.row_mut(i)
            .copy_from_slice(&rate_feedback(values.row(i), signals.row(i)));
    }
    out
}

/// The inputs that fire, when few do; None when most do.
fn firing(x: &[f64]) -> Option<Vec<usize>> {
    let live: Vec<usize> = x
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != 0.0)
        .map(|(i, _)| i)
        .collect();
    if (live.len() as f64) < QUIET * x.len() as f64 {
        Some(live)
    } else {
        None
    }
}

impl PredictiveCortex {
    /// See `PredictiveCortex.__init__`: every layer is drawn from `rng` even when `core`
    /// is given, so a body joined to another's core draws the same chances as a new one.
    pub fn new(
        inputs: usize,
        hidden: &[usize],
        outputs: usize,
        rng: &mut Rng,
        sparsity: f64,
        empty_input: bool,
        core: Option<SharedCore>,
        aside: usize,
    ) -> Self {
        assert!(
            !hidden.is_empty() && hidden.iter().all(|&h| h == hidden[0]),
            "every hidden layer of the stream must have the same width"
        );
        let sizes: Vec<usize> = std::iter::once(inputs)
            .chain(hidden.iter().copied())
            .chain(std::iter::once(outputs))
            .collect();
        let mut weights: Vec<Mat> = sizes
            .windows(2)
            .map(|p| sparse(p[1], p[0], sparsity, rng))
            .collect();
        if empty_input {
            let w = &mut weights[0];
            *w = Mat::zeros(w.rows, w.cols);
        }
        let biases: Vec<Vec<f64>> = sizes[1..].iter().map(|&n| vec![0.0; n]).collect();
        let mut feedback: Vec<Mat> = sizes[1..]
            .windows(2)
            .map(|p| wires(p[0], p[1], rng))
            .collect();
        let last = weights.pop().expect("a cortex has an output layer");
        let mut widened = Mat::zeros(outputs, last.cols + aside);
        for i in 0..outputs {
            widened.row_mut(i)[..last.cols].copy_from_slice(last.row(i));
        }
        let first = weights.remove(0);
        let top = feedback.pop().expect("a cortex has top feedback");
        let mut biases = biases;
        let end_last = biases.pop().expect("output biases");
        let end_first = biases.remove(0);
        let core = core.unwrap_or_else(|| {
            Rc::new(RefCell::new(Core {
                weights,
                biases,
                feedback,
                ticks: 0,
            }))
        });
        let n_layers = hidden.len() + 1;
        let seed = rng.integer(1 << 31) as u64;
        PredictiveCortex {
            core,
            ends: [first, widened],
            end_biases: [end_first, end_last],
            top_feedback: top,
            gain: 1.0 / (hidden.len() as f64).sqrt(),
            noise: Rng::new(seed),
            ticks: 0,
            fading: vec![1.0; n_layers],
        }
    }

    /// Number of weight layers, senses to output.
    pub fn layers(&self) -> usize {
        self.core.borrow().weights.len() + 2
    }

    pub fn outputs(&self) -> usize {
        self.ends[1].rows
    }

    pub fn inputs(&self) -> usize {
        self.ends[0].cols
    }

    /// Width of the stream at the top, without anything heard aside.
    pub fn width(&self) -> usize {
        self.ends[0].rows
    }

    /// A copy of layer `i`'s weights.
    pub fn weight(&self, i: usize) -> Mat {
        let n = self.layers();
        if i == 0 {
            self.ends[0].clone()
        } else if i == n - 1 {
            self.ends[1].clone()
        } else {
            self.core.borrow().weights[i - 1].clone()
        }
    }

    pub fn bias(&self, i: usize) -> Vec<f64> {
        let n = self.layers();
        if i == 0 {
            self.end_biases[0].clone()
        } else if i == n - 1 {
            self.end_biases[1].clone()
        } else {
            self.core.borrow().biases[i - 1].clone()
        }
    }

    /// Visit every layer's weights and biases mutably.
    pub fn each_layer(&mut self, mut f: impl FnMut(usize, &mut Mat, &mut Vec<f64>)) {
        let n = self.layers();
        let [e0, e1] = &mut self.ends;
        let [b0, b1] = &mut self.end_biases;
        f(0, e0, b0);
        {
            let mut core = self.core.borrow_mut();
            let Core {
                weights, biases, ..
            } = &mut *core;
            for (i, (w, b)) in weights.iter_mut().zip(biases.iter_mut()).enumerate() {
                f(i + 1, w, b);
            }
        }
        f(n - 1, e1, b1);
    }

    pub fn sweep(&self, x: &[f64], aside: &[f64]) -> Activity {
        let core = self.core.borrow();
        let mut rates_: Vec<Vec<f64>> = vec![x.to_vec()];
        let w0 = &self.ends[0];
        let mut d0 = match firing(x) {
            Some(live) => w0.matvec_live(x, &live),
            None => w0.matvec(x),
        };
        add_in(&mut d0, &self.end_biases[0]);
        rates_.push(rate(&d0));
        let mut drives = vec![d0];
        for (w, b) in core.weights.iter().zip(&core.biases) {
            let below = rates_.last().expect("stream");
            let mut d = w.matvec(below);
            add_in(&mut d, b);
            let r = rate(&d);
            let up: Vec<f64> = below
                .iter()
                .zip(&r)
                .map(|(s, v)| s + self.gain * v)
                .collect();
            drives.push(d);
            rates_.push(up);
        }
        let reading = concat(&[rates_.last().expect("stream"), aside]);
        let mut output = self.ends[1].matvec(&reading);
        add_in(&mut output, &self.end_biases[1]);
        Activity {
            rates: rates_,
            drives,
            output,
            reading,
        }
    }

    /// Outputs for many moments at once, given each one's drive to the first layer.
    pub fn finish(&self, drives: &Mat, aside: &[f64]) -> Mat {
        let core = self.core.borrow();
        let mut stream = rates(drives);
        for (w, b) in core.weights.iter().zip(&core.biases) {
            let mut d = w.batch(&stream);
            d.add_row(b);
            let r = rates(&d);
            stream
                .data
                .iter_mut()
                .zip(&r.data)
                .for_each(|(s, v)| *s += self.gain * v);
        }
        let mut out = self.ends[1].batch(&stream);
        out.add_row(&self.end_biases[1]);
        if !aside.is_empty() {
            let extra = self.ends[1].matvec_at(stream.cols, aside);
            out.add_row(&extra);
        }
        out
    }

    /// Outputs for many inputs at once, one per row.
    pub fn many(&self, xs: &Mat, aside: &[f64]) -> Mat {
        let mut d = self.ends[0].batch(xs);
        d.add_row(&self.end_biases[0]);
        self.finish(&d, aside)
    }

    /// `sweep` for many moments at once; `asides` may have no columns.
    pub fn sweeps(&self, xs: &Mat, asides: &Mat) -> Batch {
        let core = self.core.borrow();
        let mut d0 = self.ends[0].batch(xs);
        d0.add_row(&self.end_biases[0]);
        let mut rs = vec![xs.clone(), rates(&d0)];
        let mut drives = vec![d0];
        for (w, b) in core.weights.iter().zip(&core.biases) {
            let below = rs.last().expect("stream");
            let mut d = w.batch(below);
            d.add_row(b);
            let r = rates(&d);
            let mut up = below.clone();
            up.data
                .iter_mut()
                .zip(&r.data)
                .for_each(|(s, v)| *s += self.gain * v);
            drives.push(d);
            rs.push(up);
        }
        let top = rs.last().expect("stream");
        let reading = if asides.cols > 0 {
            Mat::hstack(&[top, asides])
        } else {
            top.clone()
        };
        let mut output = self.ends[1].batch(&reading);
        output.add_row(&self.end_biases[1]);
        Batch {
            rates: rs,
            drives,
            output,
            reading,
        }
    }

    /// The feedback synapses, `feedback[i]` carrying errors from above hidden layer `i`.
    fn wire(&self, core: &Core, i: usize) -> Mat {
        if i < core.feedback.len() {
            core.feedback[i].clone()
        } else {
            self.top_feedback.clone()
        }
    }

    /// Each layer's error for many moments at once, one per row.
    pub fn credits(&self, seen: &Batch, signals: &Mat) -> Vec<Mat> {
        let core = self.core.borrow();
        let h = seen.drives.len();
        let top = self.wire(&core, h - 1);
        let mut stream = top.batch(signals);
        let mut errors: Vec<Mat> = vec![signals.clone()];
        for i in (0..h).rev() {
            let g = if i > 0 { self.gain } else { 1.0 };
            let mut scaled = stream.clone();
            scaled.scale(g);
            let e = rates_feedback(&seen.drives[i], &scaled);
            if i > 0 {
                let below = self.wire(&core, i - 1).batch(&e);
                stream
                    .data
                    .iter_mut()
                    .zip(&below.data)
                    .for_each(|(s, v)| *s += v);
            }
            errors.insert(0, e);
        }
        errors
    }

    /// Each layer's error for a pattern of output nudges, carried down by feedback alone.
    pub fn errors(&self, activity: &Activity, signal: &[f64]) -> Vec<Vec<f64>> {
        let core = self.core.borrow();
        let h = activity.drives.len();
        let mut stream = self.wire(&core, h - 1).matvec(signal);
        let mut errors: Vec<Vec<f64>> = vec![signal.to_vec()];
        for i in (0..h).rev() {
            let g = if i > 0 { self.gain } else { 1.0 };
            let scaled: Vec<f64> = stream.iter().map(|s| g * s).collect();
            let e = rate_feedback(&activity.drives[i], &scaled);
            if i > 0 {
                let below = self.wire(&core, i - 1).matvec(&e);
                add_in(&mut stream, &below);
            }
            errors.insert(0, e);
        }
        errors
    }

    /// What each layer listens to: the stream below it, and for the top, the reading.
    pub fn pre(activity: &Activity) -> Vec<&[f64]> {
        let n = activity.rates.len();
        let mut v: Vec<&[f64]> = activity.rates[..n - 1]
            .iter()
            .map(|r| r.as_slice())
            .collect();
        v.push(&activity.reading);
        v
    }

    /// One plain step along this moment's tags.
    pub fn learn(&mut self, activity: &Activity, signal: &[f64], step: f64, forget: f64) {
        let errors: Vec<Vec<f64>> = self
            .errors(activity, signal)
            .into_iter()
            .map(|e| e.iter().map(|v| step * v).collect())
            .collect();
        let pre = Self::pre(activity);
        let mut changes: Vec<Change> = Vec::with_capacity(errors.len());
        match firing(pre[0]) {
            Some(live) => {
                let w0 = &mut self.ends[0];
                for (i, &e) in errors[0].iter().enumerate() {
                    let row = w0.row_mut(i);
                    for &j in &live {
                        row[j] += e * pre[0][j];
                    }
                }
                changes.push(Change::Done);
            }
            None => changes.push(Change::Outer(&errors[0], pre[0])),
        }
        for (e, r) in errors[1..].iter().zip(&pre[1..]) {
            changes.push(Change::Outer(e, r));
        }
        let forgets = vec![forget; errors.len()];
        self.adjust(changes, &errors, &forgets);
    }

    /// Apply synaptic changes; each feedback synapse changes as its forward partner does.
    pub fn adjust(&mut self, changes: Vec<Change>, biases: &[Vec<f64>], forget: &[f64]) {
        let n = self.layers();
        let fading = &mut self.fading;
        let layer_change = |w: &mut Mat, change: &Change| match change {
            Change::Done => {}
            Change::Outer(e, r) => {
                for (i, &ei) in e.iter().enumerate() {
                    let row = w.row_mut(i);
                    for (x, &rj) in row.iter_mut().zip(r.iter()) {
                        *x += ei * rj;
                    }
                }
            }
            Change::Dense(m) => add_in(&mut w.data, &m.data),
        };
        {
            let [e0, e1] = &mut self.ends;
            layer_change(e0, &changes[0]);
            let mut core = self.core.borrow_mut();
            for (i, w) in core.weights.iter_mut().enumerate() {
                layer_change(w, &changes[i + 1]);
            }
            layer_change(e1, &changes[n - 1]);
        }
        for i in 0..n {
            fading[i] *= 1.0 - forget[i];
        }
        {
            let [b0, b1] = &mut self.end_biases;
            add_in(b0, &biases[0]);
            let mut core = self.core.borrow_mut();
            for (i, b) in core.biases.iter_mut().enumerate() {
                add_in(b, &biases[i + 1]);
            }
            add_in(b1, &biases[n - 1]);
        }
        {
            let mut core = self.core.borrow_mut();
            let nf = core.feedback.len();
            for i in 0..=nf {
                let wire = if i < nf {
                    &mut core.feedback[i]
                } else {
                    &mut self.top_feedback
                };
                transpose_add(wire, &changes[i + 1]);
            }
        }
        self.ticks += 1;
        if self.ticks % BURST == 0 {
            self.mirror();
        }
    }

    /// A noise burst: each feedback synapse moves towards how its two neurons fired together.
    fn mirror(&mut self) {
        let youth = 1.0 / (self.ticks as f64 + YOUTH);
        let n = self.layers();
        let fading = self.fading.clone();
        self.each_layer(|i, w, _| {
            if fading[i] != 1.0 {
                w.scale(fading[i]);
            }
        });
        let mut core = self.core.borrow_mut();
        let nf = core.feedback.len();
        for i in 0..=nf {
            let fade = fading[i + 1];
            if fade != 1.0 {
                let wire = if i < nf {
                    &mut core.feedback[i]
                } else {
                    &mut self.top_feedback
                };
                wire.scale(fade);
            }
        }
        self.fading = vec![1.0; n];
        for i in 0..=nf {
            let stream = if i < nf {
                core.feedback[i].rows
            } else {
                self.top_feedback.rows
            };
            let share = 1.0 - (1.0 - (MIRROR / stream as f64).max(youth)).powf(BURST as f64);
            let below = Mat::from_vec(
                BURST as usize,
                stream,
                self.noise.normal(BURST as usize * stream),
            );
            let w = if i + 1 < n - 1 {
                &core.weights[i]
            } else {
                &self.ends[1]
            };
            let fired = w.batch(&below);
            let together = below.tmatmul(&fired);
            let wire = if i < nf {
                &mut core.feedback[i]
            } else {
                &mut self.top_feedback
            };
            let k = share / BURST as f64;
            wire.scale(1.0 - share);
            wire.data
                .iter_mut()
                .zip(&together.data)
                .for_each(|(x, t)| *x += k * t);
        }
    }

    /// This cortex as it stands now, to ask while the living one goes on changing.
    pub fn still(&self) -> PredictiveCortex {
        let core = self.core.borrow().clone();
        let mut now = self.clone();
        now.core = Rc::new(RefCell::new(core));
        now
    }

    /// Keep everything under `path`, as `bib3/lasting.py` lays it out. `feedback` is false
    /// for a still copy whose feedback is the living cortex's, already kept there.
    pub fn keep(&mut self, k: &mut Keeper, path: &str, core_seen: bool, feedback: bool) {
        self.keep_as(k, path, core_seen, feedback, true);
    }

    /// `keep`, leaving out the fading list for a still copy that shares it.
    pub fn keep_as(
        &mut self,
        k: &mut Keeper,
        path: &str,
        core_seen: bool,
        feedback: bool,
        fading: bool,
    ) {
        if !core_seen {
            let mut core = self.core.borrow_mut();
            for (i, w) in core.weights.iter_mut().enumerate() {
                k.mat(&format!("{path}/core/weights/{i}"), w);
            }
            for (i, b) in core.biases.iter_mut().enumerate() {
                k.vector(&format!("{path}/core/biases/{i}"), b);
            }
            if feedback {
                for (i, f) in core.feedback.iter_mut().enumerate() {
                    k.mat(&format!("{path}/core/feedback/{i}"), f);
                }
            }
            k.whole(&format!("{path}/core/ticks"), &mut core.ticks);
        }
        k.mat(&format!("{path}/_ends/0"), &mut self.ends[0]);
        k.mat(&format!("{path}/_ends/1"), &mut self.ends[1]);
        k.vector(&format!("{path}/_end_biases/0"), &mut self.end_biases[0]);
        k.vector(&format!("{path}/_end_biases/1"), &mut self.end_biases[1]);
        k.mat(&format!("{path}/_top_feedback"), &mut self.top_feedback);
        k.real(&format!("{path}/gain"), &mut self.gain);
        k.chance(&format!("{path}/noise"), &mut self.noise);
        k.whole(&format!("{path}/ticks"), &mut self.ticks);
        if fading {
            k.reals(&format!("{path}/fading"), &mut self.fading);
        }
    }
}

/// `wire += change[:, :wire.rows].T`: an input heard aside sends no errors back.
fn transpose_add(wire: &mut Mat, change: &Change) {
    let below = wire.rows;
    match change {
        Change::Done => {}
        Change::Outer(e, r) => {
            for (a, &ra) in r.iter().take(below).enumerate() {
                let row = wire.row_mut(a);
                for (x, &eb) in row.iter_mut().zip(e.iter()) {
                    *x += eb * ra;
                }
            }
        }
        Change::Dense(m) => {
            for a in 0..below {
                let row = wire.row_mut(a);
                for (b, x) in row.iter_mut().enumerate() {
                    *x += m.at(b, a);
                }
            }
        }
    }
}
