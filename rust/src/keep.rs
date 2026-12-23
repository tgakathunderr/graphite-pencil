//! Lasting: everything a brain has become, gathered under the paths `bib3/lasting.py` gives
//! it, and put back the same way. One walk serves both directions, so what is saved and
//! what is restored cannot drift apart. A path missing on restore is left as newly born.

use std::collections::BTreeMap;

use crate::linalg::Mat;
use crate::rng::{Rng, RngState};

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    F64(Vec<usize>, Vec<f64>),
    F32(Vec<usize>, Vec<f32>),
    I64(Vec<usize>, Vec<i64>),
    Bool(bool),
    Chance(String),
}

pub struct Keeper {
    saving: bool,
    pub map: BTreeMap<String, Value>,
    pub problems: Vec<String>,
}

impl Keeper {
    pub fn saver() -> Self {
        Keeper {
            saving: true,
            map: BTreeMap::new(),
            problems: Vec::new(),
        }
    }

    pub fn loader(map: BTreeMap<String, Value>) -> Self {
        Keeper {
            saving: false,
            map,
            problems: Vec::new(),
        }
    }

    pub fn saving(&self) -> bool {
        self.saving
    }

    fn put(&mut self, path: &str, v: Value) {
        self.map.insert(path.to_string(), v);
    }

    fn take(&mut self, path: &str) -> Option<Value> {
        self.map.get(path).cloned()
    }

    fn wrong(&mut self, path: &str) {
        self.problems.push(format!(
            "{path} has a different shape: this is another body or brain"
        ));
    }

    pub fn real(&mut self, path: &str, v: &mut f64) {
        if self.saving {
            self.put(path, Value::F64(vec![], vec![*v]));
        } else if let Some(Value::F64(s, d)) = self.take(path) {
            if s.is_empty() && d.len() == 1 {
                *v = d[0];
            }
        }
    }

    pub fn whole(&mut self, path: &str, v: &mut i64) {
        if self.saving {
            self.put(path, Value::I64(vec![], vec![*v]));
        } else if let Some(Value::I64(_, d)) = self.take(path) {
            if let Some(&x) = d.first() {
                *v = x;
            }
        }
    }

    pub fn count(&mut self, path: &str, v: &mut usize) {
        let mut w = *v as i64;
        self.whole(path, &mut w);
        *v = w.max(0) as usize;
    }

    pub fn flag(&mut self, path: &str, v: &mut bool) {
        if self.saving {
            self.put(path, Value::Bool(*v));
        } else if let Some(Value::Bool(b)) = self.take(path) {
            *v = b;
        }
    }

    /// A list of numbers kept one by one (`fading/0`, `fading/1`, ...).
    pub fn reals(&mut self, path: &str, v: &mut [f64]) {
        for (i, x) in v.iter_mut().enumerate() {
            self.real(&format!("{path}/{i}"), x);
        }
    }

    pub fn vector(&mut self, path: &str, v: &mut Vec<f64>) {
        if self.saving {
            self.put(path, Value::F64(vec![v.len()], v.clone()));
        } else if let Some(Value::F64(s, d)) = self.take(path) {
            if s.len() == 1 && (s[0] == v.len() || v.is_empty()) {
                *v = d;
            } else {
                self.wrong(path);
            }
        }
    }

    pub fn mat(&mut self, path: &str, m: &mut Mat) {
        if self.saving {
            self.put(path, Value::F64(vec![m.rows, m.cols], m.data.clone()));
        } else if let Some(Value::F64(s, d)) = self.take(path) {
            if s.len() == 2 && ((s[0] == m.rows && s[1] == m.cols) || m.data.is_empty()) {
                *m = Mat::from_vec(s[0], s[1], d);
            } else {
                self.wrong(path);
            }
        }
    }

    /// A float32 table whose rows may grow: only the width must agree.
    pub fn table32(
        &mut self,
        path: &str,
        rows: &mut usize,
        cols: usize,
        d: &mut Vec<f32>,
        grows: bool,
    ) {
        if self.saving {
            self.put(path, Value::F32(vec![*rows, cols], d.clone()));
        } else if let Some(Value::F32(s, v)) = self.take(path) {
            if s.len() == 2 && s[1] == cols && (grows || s[0] == *rows) {
                *rows = s[0];
                *d = v;
            } else {
                self.wrong(path);
            }
        }
    }

    pub fn ints(&mut self, path: &str, v: &mut Vec<i64>, grows: bool) {
        if self.saving {
            self.put(path, Value::I64(vec![v.len()], v.clone()));
        } else if let Some(Value::I64(s, d)) = self.take(path) {
            if s.len() == 1 && (grows || s[0] == v.len()) {
                *v = d;
            } else {
                self.wrong(path);
            }
        }
    }

    pub fn chance(&mut self, path: &str, rng: &mut Rng) {
        let key = format!("chance:{path}");
        if self.saving {
            let s = rng.state();
            let json = format!(
                "{{\"bit_generator\": \"PCG64\", \"state\": {{\"state\": {}, \"inc\": {}}}, \
                 \"has_uint32\": {}, \"uinteger\": {}}}",
                s.state, s.inc, s.has_uint32 as u8, s.uinteger
            );
            self.put(&key, Value::Chance(json));
        } else if let Some(Value::Chance(json)) = self.take(&key) {
            match parse_state(&json) {
                Some(s) => *rng = Rng::from_state(s),
                None => self.problems.push(format!("{key} is not a PCG64 state")),
            }
        }
    }
}

fn number_after(json: &str, name: &str) -> Option<u128> {
    let at = json.find(&format!("\"{name}\":"))? + name.len() + 3;
    let digits: String = json[at..]
        .trim_start()
        .chars()
        .take_while(char::is_ascii_digit)
        .collect();
    digits.parse().ok()
}

fn parse_state(json: &str) -> Option<RngState> {
    if !json.contains("PCG64") {
        return None;
    }
    Some(RngState {
        state: number_after(&json[json.find("{\"state\":")?..], "state")?,
        inc: number_after(json, "inc")?,
        has_uint32: number_after(json, "has_uint32")? != 0,
        uinteger: number_after(json, "uinteger")? as u32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_generator_comes_back_where_it_was() {
        let mut rng = Rng::new(7);
        rng.next_u32();
        let mut k = Keeper::saver();
        k.chance("/rng", &mut rng);
        let ahead: Vec<u64> = (0..4).map(|_| rng.clone().next_u64()).collect();
        let mut fresh = Rng::new(0);
        let mut back = Keeper::loader(k.map);
        back.chance("/rng", &mut fresh);
        assert!(back.problems.is_empty());
        assert_eq!(
            fresh.state(),
            Rng::new(7)
                .tap(|r| {
                    r.next_u32();
                })
                .state()
        );
        assert_eq!(fresh.next_u64(), ahead[0]);
    }

    trait Tap: Sized {
        fn tap(mut self, f: impl FnOnce(&mut Self)) -> Self {
            f(&mut self);
            self
        }
    }
    impl Tap for Rng {}
}
