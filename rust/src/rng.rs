//! numpy's `default_rng`, draw for draw: SeedSequence, the PCG64 bit generator and the
//! distributions the brain uses. A Rust brain seeded like a Python one is born the same and
//! draws the same chances, so the two can be compared step by step.

use std::sync::OnceLock;

use crate::zig_tables::{FI_BITS, KI, WI_BITS};

const MULT_HI: u64 = 0x2360_ED05_1FC6_5DA4;
const MULT_LO: u64 = 0x4385_DF64_9FCC_F645;

// SeedSequence constants (numpy/random/bit_generator.pyx).
const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;
const POOL: usize = 4;

/// The full state of a generator, as numpy's `bit_generator.state` holds it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RngState {
    pub state: u128,
    pub inc: u128,
    pub has_uint32: bool,
    pub uinteger: u32,
}

#[derive(Clone, Debug)]
pub struct Rng {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut v = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hash_const);
    v ^ (v >> XSHIFT)
}

fn mix(x: u32, y: u32) -> u32 {
    let r = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^ (r >> XSHIFT)
}

/// numpy's SeedSequence(seed).generate_state(4, uint64), for a non-negative integer seed.
fn seed_words(seed: u64) -> [u64; 4] {
    let mut entropy = vec![seed as u32];
    if seed >> 32 != 0 {
        entropy.push((seed >> 32) as u32);
    }
    let mut pool = [0u32; POOL];
    let mut hc = INIT_A;
    for (i, slot) in pool.iter_mut().enumerate() {
        *slot = hashmix(*entropy.get(i).unwrap_or(&0), &mut hc);
    }
    for src in 0..POOL {
        for dst in 0..POOL {
            if src != dst {
                pool[dst] = mix(pool[dst], hashmix(pool[src], &mut hc));
            }
        }
    }
    for &e in entropy.iter().skip(POOL) {
        for slot in pool.iter_mut() {
            *slot = mix(*slot, hashmix(e, &mut hc));
        }
    }
    let mut hb = INIT_B;
    let mut words = [0u32; 8];
    for (i, w) in words.iter_mut().enumerate() {
        let mut v = pool[i % POOL] ^ hb;
        hb = hb.wrapping_mul(MULT_B);
        v = v.wrapping_mul(hb);
        *w = v ^ (v >> XSHIFT);
    }
    let mut out = [0u64; 4];
    for (i, o) in out.iter_mut().enumerate() {
        *o = words[2 * i] as u64 | ((words[2 * i + 1] as u64) << 32);
    }
    out
}

const MULT: u128 = ((MULT_HI as u128) << 64) | MULT_LO as u128;

impl Rng {
    /// `np.random.default_rng(seed)`.
    pub fn new(seed: u64) -> Self {
        let w = seed_words(seed);
        let initstate = ((w[0] as u128) << 64) | w[1] as u128;
        let initseq = ((w[2] as u128) << 64) | w[3] as u128;
        let mut rng = Rng {
            state: 0,
            inc: (initseq << 1) | 1,
            has_uint32: false,
            uinteger: 0,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    pub fn from_state(s: RngState) -> Self {
        Rng {
            state: s.state,
            inc: s.inc,
            has_uint32: s.has_uint32,
            uinteger: s.uinteger,
        }
    }

    pub fn state(&self) -> RngState {
        RngState {
            state: self.state,
            inc: self.inc,
            has_uint32: self.has_uint32,
            uinteger: self.uinteger,
        }
    }

    #[inline]
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(MULT).wrapping_add(self.inc);
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        (hi ^ lo).rotate_right((self.state >> 122) as u32)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        next as u32
    }

    /// `rng.random()`: a double in [0, 1).
    #[inline]
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    pub fn randoms(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.random()).collect()
    }

    /// `rng.uniform(low, high, n)`.
    pub fn uniform(&mut self, low: f64, high: f64, n: usize) -> Vec<f64> {
        let range = high - low;
        (0..n).map(|_| low + range * self.random()).collect()
    }

    /// `rng.standard_normal()`: numpy's 256-layer ziggurat.
    pub fn normal1(&mut self) -> f64 {
        let t = tables();
        loop {
            let mut r = self.next_u64();
            let idx = (r & 0xff) as usize;
            r >>= 8;
            let sign = r & 1;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let mut x = rabs as f64 * t.wi[idx];
            if sign == 1 {
                x = -x;
            }
            if rabs < t.ki[idx] {
                return x;
            }
            if idx == 0 {
                loop {
                    let xx = -ZIG_INV_R * (-self.random()).ln_1p();
                    let yy = -(-self.random()).ln_1p();
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 1 == 1 {
                            -(ZIG_R + xx)
                        } else {
                            ZIG_R + xx
                        };
                    }
                }
            } else if (t.fi[idx - 1] - t.fi[idx]) * self.random() + t.fi[idx] < (-0.5 * x * x).exp()
            {
                return x;
            }
        }
    }

    /// `rng.normal(size=n)`.
    pub fn normal(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.normal1()).collect()
    }

    /// `rng.integers(low, high, size=n)` for int64, high exclusive (Lemire, unmasked).
    /// Ranges that fit 32 bits draw 32-bit halves through the generator's own buffer.
    pub fn integers(&mut self, low: i64, high: i64, n: usize) -> Vec<i64> {
        assert!(high > low, "integers: high must exceed low");
        let rng = (high - low - 1) as u64;
        (0..n).map(|_| low + self.bounded(rng) as i64).collect()
    }

    /// `rng.integers(high)`.
    pub fn integer(&mut self, high: i64) -> i64 {
        self.integers(0, high, 1)[0]
    }

    /// A uniform integer in [0, rng].
    fn bounded(&mut self, rng: u64) -> u64 {
        match rng {
            0 => 0,
            0xFFFF_FFFF => self.next_u32() as u64,
            r if r < 0xFFFF_FFFF => self.lemire32(r as u32) as u64,
            u64::MAX => self.next_u64(),
            r => self.lemire64(r),
        }
    }

    fn lemire32(&mut self, rng: u32) -> u32 {
        let excl = rng + 1;
        let mut m = self.next_u32() as u64 * excl as u64;
        if (m as u32) < excl {
            let threshold = excl.wrapping_neg() % excl;
            while (m as u32) < threshold {
                m = self.next_u32() as u64 * excl as u64;
            }
        }
        (m >> 32) as u32
    }

    fn lemire64(&mut self, rng: u64) -> u64 {
        let excl = rng + 1;
        let mut m = self.next_u64() as u128 * excl as u128;
        if (m as u64) < excl {
            let threshold = excl.wrapping_neg() % excl;
            while (m as u64) < threshold {
                m = self.next_u64() as u128 * excl as u128;
            }
        }
        (m >> 64) as u64
    }

    /// `rng.permutation(n)`.
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = self.interval(i as u64) as usize;
            v.swap(i, j);
        }
        v
    }

    /// A uniform integer in [0, max], by masked rejection (numpy's `random_interval`).
    fn interval(&mut self, max: u64) -> u64 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        for s in [1, 2, 4, 8, 16, 32] {
            mask |= mask >> s;
        }
        loop {
            let v = if max <= 0xFFFF_FFFF {
                self.next_u32() as u64 & mask
            } else {
                self.next_u64() & mask
            };
            if v <= max {
                return v;
            }
        }
    }

    /// `rng.choice(len(p), p=p)`: one draw from given odds.
    pub fn choice(&mut self, p: &[f64]) -> usize {
        let mut cdf = Vec::with_capacity(p.len());
        let mut total = 0.0;
        for &x in p {
            total += x;
            cdf.push(total);
        }
        let last = *cdf.last().expect("choice needs odds");
        for c in cdf.iter_mut() {
            *c /= last;
        }
        let u = self.random();
        cdf.partition_point(|&c| c <= u).min(p.len() - 1)
    }
}

#[allow(clippy::excessive_precision)] // numpy's constants, as numpy writes them
const ZIG_R: f64 = 3.654_152_885_361_008_8;
#[allow(clippy::excessive_precision)]
const ZIG_INV_R: f64 = 0.273_661_237_329_758_28;

pub struct Tables {
    pub ki: [u64; 256],
    pub wi: [f64; 256],
    pub fi: [f64; 256],
}

pub fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| Tables {
        ki: KI,
        wi: WI_BITS.map(f64::from_bits),
        fi: FI_BITS.map(f64::from_bits),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reference draws from numpy 2.5 `np.random.default_rng(42)`.

    #[test]
    fn raw_draws_match_numpy() {
        let mut r = Rng::new(42);
        let got: Vec<u64> = (0..3).map(|_| r.next_u64()).collect();
        assert_eq!(
            got,
            [
                14276969152011380360,
                8095878257575067585,
                15838336090824644132
            ]
        );
    }

    #[test]
    fn normals_match_numpy() {
        let got = Rng::new(42).normal(4);
        assert_eq!(
            got,
            [
                0.30471707975443135,
                -1.0399841062404955,
                0.7504511958064572,
                0.9405647163912139
            ]
        );
    }

    #[test]
    fn uniforms_match_numpy() {
        let got = Rng::new(42).uniform(-1.0, 1.0, 3);
        assert_eq!(
            got,
            [0.5479120971119267, -0.12224312049589536, 0.7171958398227649]
        );
    }

    #[test]
    fn integers_match_numpy_through_the_shared_32_bit_buffer() {
        let mut r = Rng::new(42);
        let single: Vec<i64> = (0..5).map(|_| r.integer(10)).collect();
        assert_eq!(single, [0, 7, 6, 4, 4]);
        assert_eq!(r.integers(1, 1000, 4), [858, 86, 697, 202]);
    }

    #[test]
    fn permutation_and_choice_match_numpy() {
        assert_eq!(Rng::new(42).permutation(10), [5, 6, 0, 7, 3, 2, 4, 9, 1, 8]);
        let mut r = Rng::new(42);
        let picks: Vec<usize> = (0..8).map(|_| r.choice(&[0.1, 0.2, 0.3, 0.4])).collect();
        assert_eq!(picks, [3, 2, 3, 3, 0, 3, 3, 3]);
    }

    #[test]
    fn state_round_trips() {
        let mut r = Rng::new(9);
        r.next_u32();
        let mut back = Rng::from_state(r.state());
        assert_eq!(back.next_u64(), r.next_u64());
    }
}
