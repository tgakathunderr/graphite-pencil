//! Hippocampus (`bib3/hippocampus.py`): one-shot memory, recalled by similarity to the present.
//!
//! Memories are kept in single precision, as in the reference, and recalled through
//! single-precision arithmetic wherever numpy does it in single precision.

use std::cmp::Ordering;

use crate::keep::Keeper;
use crate::linalg::{dot, dot32, Mat};
use crate::rng::Rng;

const SEED_OFFSET: u64 = 3701;
const START: usize = 1024;
const DIRECT: usize = 16_384;
const LANDMARKS: usize = 256;
const VISITS: usize = 16;
const FILING: usize = 4_096;
const CHUNK: usize = 16_384;

#[derive(Clone, Copy, Debug)]
pub struct HippocampusConfig {
    pub slots: usize,
    pub recent: usize,
    pub code: usize,
    pub sharpness: f64,
    pub certainty: f64,
    pub rivals: usize,
}

impl Default for HippocampusConfig {
    fn default() -> Self {
        HippocampusConfig {
            slots: 131_072,
            recent: 32,
            code: 64,
            sharpness: 30.0,
            certainty: 20.0,
            rivals: 32,
        }
    }
}

/// A row-major single-precision table whose rows can grow.
#[derive(Clone, Debug, Default)]
pub struct Table {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Table {
    fn zeros(rows: usize, cols: usize) -> Self {
        Table {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    fn set_row(&mut self, i: usize, v: &[f64]) {
        let c = self.cols;
        for (d, s) in self.data[i * c..(i + 1) * c].iter_mut().zip(v) {
            *d = *s as f32;
        }
    }

    fn roomier(&mut self, rows: usize) {
        self.data.resize(rows * self.cols, 0.0);
        self.rows = rows;
    }

    fn keep(&mut self, k: &mut Keeper, path: &str, grows: bool) {
        k.table32(path, &mut self.rows, self.cols, &mut self.data, grows);
    }
}

fn argmax32(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// The indices of the `k` largest values (numpy's `argpartition(v, -k)[-k:]` as a set).
fn top(v: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..v.len()).collect();
    if k < order.len() {
        let larger = |a: &usize, b: &usize| {
            v[*b]
                .partial_cmp(&v[*a])
                .unwrap_or(Ordering::Equal)
                .then(a.cmp(b))
        };
        order.select_nth_unstable_by(k, larger);
        order.truncate(k);
    }
    order
}

/// Python's `%`, which is never negative for a positive modulus.
fn wrap(a: i64, m: i64) -> i64 {
    a.rem_euclid(m)
}

#[derive(Clone, Debug)]
pub struct Store {
    pub slots: usize,
    pub keys: Table,
    pub values: Table,
    pub scenes: Table,
    pub written: Vec<i64>,
    pub under: Vec<i64>,
    pub count: usize,
    pub landmarks: Table,
    pub marked: usize,
    pub filed: Table,
    pub filed_slots: Vec<i64>,
    pub filed_when: Vec<i64>,
    pub bounds: Vec<i64>,
    pub since: usize,
}

impl Store {
    pub fn new(slots: usize, code: usize, size: usize, scene: usize) -> Self {
        let room = slots.min(START);
        Store {
            slots,
            keys: Table::zeros(room, code),
            values: Table::zeros(room, size),
            scenes: Table::zeros(room, scene),
            written: vec![0; room],
            under: vec![0; room],
            count: 0,
            landmarks: Table::zeros(0, code),
            marked: 0,
            filed: Table::zeros(0, code),
            filed_slots: Vec::new(),
            filed_when: Vec::new(),
            bounds: Vec::new(),
            since: 0,
        }
    }

    fn grow(&mut self) {
        let room = self.slots.min(2 * self.keys.rows);
        self.keys.roomier(room);
        self.values.roomier(room);
        self.scenes.roomier(room);
        self.written.resize(room, 0);
        self.under.resize(room, 0);
    }

    pub fn filled(&self) -> usize {
        self.count.min(self.slots)
    }

    fn landmark_of(&self, key: &[f32]) -> i64 {
        let near: Vec<f32> = (0..self.landmarks.rows)
            .map(|j| dot32(self.landmarks.row(j), key))
            .collect();
        argmax32(&near) as i64
    }

    pub fn write(&mut self, key: &[f64], value: &[f64], scene: &[f64]) {
        if self.count >= self.keys.rows && self.keys.rows < self.slots {
            self.grow();
        }
        let slot = self.count % self.slots;
        self.keys.set_row(slot, key);
        self.values.set_row(slot, value);
        let width = self.scenes.cols;
        self.scenes.set_row(slot, &scene[..width.min(scene.len())]);
        self.written[slot] = self.count as i64;
        if self.landmarks.rows > 0 {
            self.under[slot] = self.landmark_of(self.keys.row(slot));
        }
        self.count += 1;
        if self.filled() > DIRECT
            && self.count >= self.marked + self.marked.max(DIRECT).min(self.slots)
        {
            self.mark();
        } else if self.landmarks.rows > 0 && self.count - self.since >= FILING {
            self.file();
        }
    }

    /// Choose landmarks spread across the store, and place every memory under one.
    fn mark(&mut self) {
        let filled = self.filled();
        let chosen = crate::memory::linspace(0.0, (filled - 1) as f64, LANDMARKS.min(filled));
        let mut rows: Vec<Vec<f32>> = chosen
            .iter()
            .map(|&c| self.keys.row(c as usize).to_vec())
            .collect();
        // np.unique(axis=0): rows sorted lexicographically, repeats dropped.
        rows.sort_by(|a, b| {
            a.iter()
                .zip(b)
                .map(|(x, y)| x.partial_cmp(y).unwrap_or(Ordering::Equal))
                .find(|o| *o != Ordering::Equal)
                .unwrap_or(Ordering::Equal)
        });
        rows.dedup_by(|a, b| a.iter().zip(b.iter()).all(|(x, y)| x == y));
        let code = self.keys.cols;
        self.landmarks = Table {
            rows: rows.len(),
            cols: code,
            data: rows.concat(),
        };
        for start in (0..filled).step_by(CHUNK) {
            for slot in start..(start + CHUNK).min(filled) {
                self.under[slot] = self.landmark_of(self.keys.row(slot));
            }
        }
        self.marked = self.count;
        self.file();
    }

    /// Gather each landmark's memories together, so a cue visits them in one sweep.
    fn file(&mut self) {
        let filled = self.filled();
        let mut order: Vec<usize> = (0..filled).collect();
        order.sort_by_key(|&s| self.under[s]); // stable, as numpy's kind="stable"
        let code = self.keys.cols;
        let mut filed = Vec::with_capacity(filled * code);
        for &s in &order {
            filed.extend_from_slice(self.keys.row(s));
        }
        self.filed = Table {
            rows: filled,
            cols: code,
            data: filed,
        };
        self.filed_slots = order.iter().map(|&s| s as i64).collect();
        self.filed_when = order.iter().map(|&s| self.written[s]).collect();
        let sorted: Vec<i64> = order.iter().map(|&s| self.under[s]).collect();
        self.bounds = (0..=self.landmarks.rows as i64)
            .map(|j| sorted.partition_point(|&u| u < j) as i64)
            .collect();
        self.since = self.count;
    }

    fn unfiled(&self) -> Vec<(usize, usize)> {
        if self.count == self.since {
            return Vec::new();
        }
        let (start, end) = (self.since % self.slots, self.count % self.slots);
        if start < end {
            vec![(start, end)]
        } else {
            vec![(start, self.slots), (0, end)]
        }
    }

    fn everything(&self, key: &[f32]) -> (Vec<usize>, Vec<f32>) {
        let filled = self.filled();
        (
            (0..filled).collect(),
            (0..filled).map(|s| dot32(self.keys.row(s), key)).collect(),
        )
    }

    /// The memories a cue visits: where each is kept, and how well it matches.
    pub fn nearest(&self, key: &[f32]) -> (Vec<usize>, Vec<f32>) {
        if self.landmarks.rows == 0 {
            return self.everything(key);
        }
        let visits = VISITS.min(self.landmarks.rows);
        let close: Vec<f32> = (0..self.landmarks.rows)
            .map(|j| dot32(self.landmarks.row(j), key))
            .collect();
        let mut slots = Vec::new();
        let mut matched = Vec::new();
        for j in top(&close, visits) {
            for f in self.bounds[j] as usize..self.bounds[j + 1] as usize {
                let s = self.filed_slots[f] as usize;
                if self.filed_when[f] == self.written[s] {
                    slots.push(s);
                    matched.push(dot32(self.filed.row(f), key));
                }
            }
        }
        for (a, b) in self.unfiled() {
            for s in a..b {
                slots.push(s);
                matched.push(dot32(self.keys.row(s), key));
            }
        }
        if slots.is_empty() {
            return self.everything(key);
        }
        (slots, matched)
    }

    pub fn keep(&mut self, k: &mut Keeper, path: &str) {
        let mut slots = self.slots as i64;
        k.whole(&format!("{path}/slots"), &mut slots);
        self.keys.keep(k, &format!("{path}/keys"), true);
        self.values.keep(k, &format!("{path}/values"), true);
        self.scenes.keep(k, &format!("{path}/scenes"), true);
        k.ints(&format!("{path}/written"), &mut self.written, true);
        k.ints(&format!("{path}/under"), &mut self.under, true);
        k.count(&format!("{path}/count"), &mut self.count);
        self.landmarks.keep(k, &format!("{path}/landmarks"), true);
        k.count(&format!("{path}/marked"), &mut self.marked);
        self.filed.keep(k, &format!("{path}/filed"), true);
        k.ints(&format!("{path}/filed_slots"), &mut self.filed_slots, true);
        k.ints(&format!("{path}/filed_when"), &mut self.filed_when, true);
        k.ints(&format!("{path}/bounds"), &mut self.bounds, true);
        k.count(&format!("{path}/since"), &mut self.since);
    }
}

#[derive(Clone, Debug)]
pub struct Hippocampus {
    pub size: usize,
    pub cfg: HippocampusConfig,
    pub project: Mat,
    pub lasting: Store,
    pub fresh: Store,
}

/// The closest memories: how much each counts, where each is kept, and the best match.
struct Closest {
    weights: Vec<f32>,
    slots: Vec<usize>,
    best: f64,
}

impl Hippocampus {
    pub fn new(cue: usize, size: usize, seed: u64, cfg: HippocampusConfig, scene: usize) -> Self {
        let mut rng = Rng::new(seed + SEED_OFFSET);
        let root = (cue as f64).sqrt();
        let project = rng
            .normal(cfg.code * cue)
            .iter()
            .map(|v| v / root)
            .collect();
        Hippocampus {
            size,
            cfg,
            project: Mat::from_vec(cfg.code, cue, project),
            lasting: Store::new(cfg.slots, cfg.code, size, scene),
            fresh: Store::new(cfg.recent, cfg.code, size, 0),
        }
    }

    pub fn key(&self, cue: &[f64]) -> Vec<f64> {
        let code = self.project.matvec(cue);
        let n = dot(&code, &code).sqrt() + 1e-9;
        code.iter().map(|c| c / n).collect()
    }

    pub fn store(&mut self, cue: &[f64], value: &[f64], lasting: bool, scene: &[f64]) {
        let key = self.key(cue);
        self.fresh.write(&key, value, &[]);
        if lasting {
            self.lasting.write(&key, value, scene);
        }
    }

    fn closest(&self, lasting: bool, key: &[f64]) -> Closest {
        let store = if lasting { &self.lasting } else { &self.fresh };
        let key32: Vec<f32> = key.iter().map(|&k| k as f32).collect();
        let (mut slots, mut matched) = store.nearest(&key32);
        if matched.len() > self.cfg.rivals {
            let close = top(&matched, self.cfg.rivals);
            slots = close.iter().map(|&i| slots[i]).collect();
            matched = close.iter().map(|&i| matched[i]).collect();
        }
        let best32 = matched.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sharp = self.cfg.sharpness as f32;
        let weights: Vec<f32> = matched
            .iter()
            .map(|m| (sharp * (m - best32)).exp())
            .collect();
        let total = crate::linalg::psum(&weights);
        Closest {
            weights: weights.iter().map(|w| w / total).collect(),
            slots,
            best: best32 as f64,
        }
    }

    fn blend(&self, store: &Store, c: &Closest) -> Vec<f32> {
        let mut out = vec![0.0f32; self.size];
        for (w, &s) in c.weights.iter().zip(&c.slots) {
            for (o, v) in out.iter_mut().zip(store.values.row(s)) {
                *o += w * v;
            }
        }
        out
    }

    fn familiar(&self, best: f64) -> f64 {
        (-self.cfg.certainty * (1.0 - best)).exp()
    }

    /// What one span recalls, and how familiar the moment feels.
    fn read(&self, lasting: bool, key: &[f64]) -> (Vec<f64>, f64) {
        let store = if lasting { &self.lasting } else { &self.fresh };
        if store.filled() == 0 {
            return (vec![0.0; self.size], 0.0);
        }
        let c = self.closest(lasting, key);
        let recalled = self.blend(store, &c).iter().map(|&v| v as f64).collect();
        (recalled, self.familiar(c.best))
    }

    /// What lasting memories of moments like this one say, softer when unfamiliar or divided.
    pub fn advise(&self, cue: &[f64]) -> Vec<f64> {
        if self.lasting.filled() == 0 {
            return vec![0.0; self.size];
        }
        let c = self.closest(true, &self.key(cue));
        let recalled = self.blend(&self.lasting, &c);
        let spoken: f32 = c
            .weights
            .iter()
            .zip(&c.slots)
            .map(|(w, &s)| w * dot32(self.lasting.values.row(s), self.lasting.values.row(s)).sqrt())
            .sum();
        let agreement = (dot32(&recalled, &recalled).sqrt() as f64) / (spoken as f64 + 1e-12);
        let familiar = self.familiar(c.best);
        recalled
            .iter()
            .map(|&r| ((r * agreement as f32) * familiar as f32) as f64)
            .collect()
    }

    pub fn moment(&self, slot: usize) -> Vec<f64> {
        self.lasting
            .scenes
            .row(slot)
            .iter()
            .map(|&v| v as f64)
            .collect()
    }

    pub fn moments(&self, slots: &[usize]) -> Mat {
        Mat::from_rows(&slots.iter().map(|&s| self.moment(s)).collect::<Vec<_>>())
    }

    /// Where some lasting memories are kept, never the newest.
    pub fn followed(&self, rng: &mut Rng, many: usize) -> Vec<usize> {
        let filled = self.lasting.filled() as i64;
        if filled < 2 {
            return Vec::new();
        }
        let (count, slots) = (self.lasting.count as i64, self.lasting.slots as i64);
        rng.integers(1, filled, many)
            .iter()
            .map(|a| wrap(count - 1 - a, slots) as usize)
            .collect()
    }

    pub fn earlier(&self, slot: usize) -> Option<usize> {
        let (count, slots) = (self.lasting.count, self.lasting.slots);
        let oldest = if count > slots { count % slots } else { 0 };
        if slot == oldest {
            None
        } else {
            Some(wrap(slot as i64 - 1, slots as i64) as usize)
        }
    }

    /// A lasting memory chosen to be lived again, recent ones most often.
    pub fn dream(&self, rng: &mut Rng, vivid: usize) -> (usize, Vec<f64>) {
        let filled = self.lasting.filled() as f64;
        let (count, slots) = (self.lasting.count as i64, self.lasting.slots as i64);
        let chosen: Vec<usize> = rng
            .randoms(vivid)
            .iter()
            .map(|u| wrap(count - 1 - (filled * (u * u)) as i64, slots) as usize)
            .collect();
        let taught: Vec<f32> = chosen
            .iter()
            .map(|&s| dot32(self.lasting.values.row(s), self.lasting.values.row(s)).sqrt())
            .collect();
        let slot = chosen[argmax32(&taught)];
        (slot, self.moment(slot))
    }

    pub fn after(&self, slot: usize) -> Option<Vec<f64>> {
        let (count, slots) = (self.lasting.count as i64, self.lasting.slots as i64);
        if slot as i64 == wrap(count - 1, slots) {
            return None;
        }
        Some(self.moment((slot + 1) % self.lasting.slots))
    }

    pub fn rewrite(&mut self, slot: usize, value: &[f64]) {
        self.lasting.values.set_row(slot, value);
    }

    pub fn recall(&self, cue: &[f64]) -> Vec<f64> {
        let key = self.key(cue);
        let (recent, near) = self.read(false, &key);
        let (lasting, known) = self.read(true, &key);
        let mut out = recent;
        out.push(near);
        out.extend(lasting);
        out.push(known);
        out
    }

    pub fn rest(&mut self) {
        self.fresh.count = 0;
    }

    pub fn keep(&mut self, k: &mut Keeper, path: &str) {
        let mut size = self.size as i64;
        k.whole(&format!("{path}/size"), &mut size);
        k.mat(&format!("{path}/project"), &mut self.project);
        self.lasting.keep(k, &format!("{path}/lasting"));
        self.fresh.keep(k, &format!("{path}/fresh"));
    }
}
