//! Basal ganglia (`bib3/basal_ganglia.py`): learning what to do from one broadcast dopamine
//! signal, through fading eligibility traces and bounded steps.

use crate::cortex::{Activity, Change, PredictiveCortex};
use crate::forecast::FORGETTING;
use crate::keep::Keeper;
use crate::linalg::{psum_by, Mat};
use crate::motor::{Motor, Move};

#[derive(Clone, Copy, Debug)]
pub struct GangliaConfig {
    pub gamma: f64,
    pub trace_decay: f64,
    pub rate: f64,
    pub critic_caution: f64,
    pub actor_caution: f64,
    pub leak: f64,
    pub settling: f64,
    pub curiosity: f64,
    pub dopamine_gain: f64,
    pub frozen_cortex: bool,
}

impl Default for GangliaConfig {
    fn default() -> Self {
        GangliaConfig {
            gamma: 0.99,
            trace_decay: 0.8,
            rate: 1.0,
            critic_caution: 2.0,
            actor_caution: 3.0,
            leak: 0.5,
            settling: 20_000.0,
            curiosity: 0.03,
            dopamine_gain: 1.0,
            frozen_cortex: false,
        }
    }
}

/// Scales reward by the running spread of the discounted return.
#[derive(Clone, Debug)]
pub struct RewardScale {
    pub gamma: f64,
    pub ret: f64,
    pub n: i64,
    pub mean: f64,
    pub m2: f64,
}

impl RewardScale {
    fn new(gamma: f64) -> Self {
        RewardScale {
            gamma,
            ret: 0.0,
            n: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    fn scale(&mut self, reward: f64, over: bool) -> f64 {
        self.ret = self.gamma * self.ret + reward;
        self.n += 1;
        let delta = self.ret - self.mean;
        self.mean += delta / self.n as f64;
        self.m2 += delta * (self.ret - self.mean);
        if over {
            self.ret = 0.0;
        }
        let std = if self.n > 1 {
            (self.m2 / (self.n - 1) as f64).sqrt()
        } else {
            0.0
        };
        if std > 1e-8 {
            reward / std
        } else {
            reward
        }
    }

    fn keep(&mut self, k: &mut Keeper, path: &str) {
        k.real(&format!("{path}/gamma"), &mut self.gamma);
        k.real(&format!("{path}/ret"), &mut self.ret);
        k.whole(&format!("{path}/n"), &mut self.n);
        k.real(&format!("{path}/mean"), &mut self.mean);
        k.real(&format!("{path}/m2"), &mut self.m2);
    }
}

/// Eligibility traces and bounded dopamine-gated updates for one pathway.
#[derive(Clone, Debug)]
pub struct Plasticity {
    pub fade: f64,
    pub rate: f64,
    pub caution: f64,
    pub frozen: bool,
    pub settling: f64,
    pub ticks: i64,
    pub w_traces: Vec<Mat>,
    pub b_traces: Vec<Vec<f64>>,
}

impl Plasticity {
    pub fn new(
        cortex: &PredictiveCortex,
        fade: f64,
        rate: f64,
        caution: f64,
        frozen: bool,
        settling: f64,
    ) -> Self {
        let mut p = Plasticity {
            fade,
            rate,
            caution,
            frozen,
            settling,
            ticks: 0,
            w_traces: Vec::new(),
            b_traces: Vec::new(),
        };
        p.reset(cortex);
        p
    }

    pub fn reset(&mut self, cortex: &PredictiveCortex) {
        let n = cortex.layers();
        self.w_traces = (0..n)
            .map(|i| {
                let w = cortex.weight(i);
                Mat::zeros(w.rows, w.cols)
            })
            .collect();
        self.b_traces = (0..n).map(|i| vec![0.0; cortex.bias(i).len()]).collect();
    }

    /// Dopamine acts on the fading traces; `correction` acts on this tick's tags alone.
    pub fn apply(
        &mut self,
        cortex: &mut PredictiveCortex,
        activity: &Activity,
        signal: &[f64],
        dopamine: f64,
        correction: f64,
    ) {
        let errors = cortex.errors(activity, signal);
        let pre = PredictiveCortex::pre(activity);
        let n = errors.len();
        let live = |i: usize| !self.frozen || i == n - 1;
        let fade = self.fade;
        let mut spread = 0.0;
        for i in 0..n {
            let t = &mut self.w_traces[i];
            let (e, r) = (&errors[i], pre[i]);
            let on = live(i);
            for a in 0..t.rows {
                let row = t.row_mut(a);
                for (b, x) in row.iter_mut().enumerate() {
                    *x = *x * fade + if on { e[a] * r[b] } else { 0.0 };
                }
            }
            let data = &t.data;
            spread += psum_by(data.len(), &|j| data[j].abs());
        }
        for i in 0..n {
            let on = live(i);
            let tb = &mut self.b_traces[i];
            for (x, &e) in tb.iter_mut().zip(&errors[i]) {
                *x = *x * fade + if on { e } else { 0.0 };
            }
            spread += psum_by(tb.len(), &|j| tb[j].abs());
        }
        let surprise = (dopamine.abs() + correction.abs()).max(1.0);
        let step = self.rate / (self.rate * self.caution * surprise * spread).max(1.0);
        self.ticks += 1;
        let core_ticks = {
            let mut core = cortex.core.borrow_mut();
            core.ticks += 1;
            core.ticks
        };
        let steps = self.layer_steps(step, n, core_ticks);
        let changes: Vec<Change> = (0..n)
            .map(|i| {
                let (t, s) = (&self.w_traces[i], steps[i]);
                let (e, r) = (&errors[i], pre[i]);
                let mut m = Mat::zeros(t.rows, t.cols);
                let on = live(i);
                for a in 0..t.rows {
                    for b in 0..t.cols {
                        let mut c = dopamine * t.at(a, b);
                        if correction != 0.0 {
                            c += correction * if on { e[a] * r[b] } else { 0.0 };
                        }
                        m.data[a * t.cols + b] = c * s;
                    }
                }
                Change::Dense(m)
            })
            .collect();
        let biases: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let on = live(i);
                self.b_traces[i]
                    .iter()
                    .zip(&errors[i])
                    .map(|(t, e)| {
                        let mut c = dopamine * t;
                        if correction != 0.0 {
                            c += correction * if on { *e } else { 0.0 };
                        }
                        c * steps[i]
                    })
                    .collect()
            })
            .collect();
        let activity_level = (dopamine.abs() + correction.abs()).min(1.0);
        let mut fades: Vec<f64> = steps
            .iter()
            .map(|s| FORGETTING * s * activity_level)
            .collect();
        if self.frozen {
            for f in fades.iter_mut().take(n - 1) {
                *f = 0.0;
            }
        }
        cortex.adjust(changes, &biases, &fades);
    }

    /// Every layer but the last settles with age; new input wiring is young.
    fn layer_steps(&self, step: f64, n: usize, core_ticks: i64) -> Vec<f64> {
        let wiring = step / (1.0 + self.ticks as f64 / self.settling);
        let core = step / (1.0 + core_ticks as f64 / self.settling);
        let mut v = vec![wiring];
        v.extend(std::iter::repeat_n(core, n - 2));
        v.push(step);
        v
    }

    fn keep(&mut self, k: &mut Keeper, path: &str) {
        k.real(&format!("{path}/fade"), &mut self.fade);
        k.real(&format!("{path}/rate"), &mut self.rate);
        k.real(&format!("{path}/caution"), &mut self.caution);
        k.flag(&format!("{path}/frozen"), &mut self.frozen);
        k.real(&format!("{path}/settling"), &mut self.settling);
        k.whole(&format!("{path}/ticks"), &mut self.ticks);
        for (i, t) in self.w_traces.iter_mut().enumerate() {
            k.mat(&format!("{path}/w_traces/{i}"), t);
        }
        for (i, t) in self.b_traces.iter_mut().enumerate() {
            k.vector(&format!("{path}/b_traces/{i}"), t);
        }
    }
}

#[derive(Clone, Debug)]
pub struct BasalGanglia {
    pub cfg: GangliaConfig,
    pub motor: Motor,
    pub scale: RewardScale,
    pub felt: f64,
    pub actor: Plasticity,
    pub critic: Plasticity,
}

impl BasalGanglia {
    pub fn new(
        actor: &PredictiveCortex,
        critic: &PredictiveCortex,
        cfg: GangliaConfig,
        motor: Motor,
    ) -> Self {
        let fade = cfg.gamma * cfg.trace_decay;
        BasalGanglia {
            cfg,
            motor,
            scale: RewardScale::new(cfg.gamma),
            felt: 0.0,
            actor: Plasticity::new(
                actor,
                fade,
                cfg.rate,
                cfg.actor_caution,
                cfg.frozen_cortex,
                cfg.settling,
            ),
            critic: Plasticity::new(
                critic,
                fade,
                cfg.rate,
                cfg.critic_caution,
                cfg.frozen_cortex,
                cfg.settling,
            ),
        }
    }

    /// What novelty is worth as reward at this age.
    pub fn wonder(&self, novelty: f64) -> f64 {
        self.cfg.curiosity * novelty / (1.0 + self.actor.ticks as f64 / self.cfg.settling)
    }

    /// One tick of learning. Returns the dopamine signal.
    #[allow(clippy::too_many_arguments)]
    pub fn reinforce(
        &mut self,
        actor: &mut PredictiveCortex,
        critic: &mut PredictiveCortex,
        acted: &Activity,
        valued: &Activity,
        action: &Move,
        reward: f64,
        after_value: f64,
        terminal: bool,
        over: bool,
        novelty: f64,
    ) -> f64 {
        self.felt = self.scale.scale(reward, over) + self.wonder(novelty);
        let dopamine = self.dopamine(valued, self.felt, after_value, terminal);
        self.teach(actor, critic, acted, valued, action, dopamine, 1.0);
        if over {
            self.critic.reset(critic);
            self.actor.reset(actor);
        }
        dopamine
    }

    /// A remembered moment lived again in sleep; it does not age the brain.
    #[allow(clippy::too_many_arguments)]
    pub fn relive(
        &mut self,
        actor: &mut PredictiveCortex,
        critic: &mut PredictiveCortex,
        acted: &Activity,
        valued: &Activity,
        action: &Move,
        felt: f64,
        after_value: f64,
        terminal: bool,
        kinship: f64,
    ) -> f64 {
        let ages = [
            (self.actor.ticks, actor.core.borrow().ticks),
            (self.critic.ticks, critic.core.borrow().ticks),
        ];
        let dopamine = self.dopamine(valued, felt, after_value, terminal);
        self.teach(actor, critic, acted, valued, action, dopamine, kinship);
        self.actor.reset(actor);
        self.actor.ticks = ages[0].0;
        actor.core.borrow_mut().ticks = ages[0].1;
        self.critic.reset(critic);
        self.critic.ticks = ages[1].0;
        critic.core.borrow_mut().ticks = ages[1].1;
        dopamine
    }

    fn dopamine(&self, valued: &Activity, felt: f64, after_value: f64, terminal: bool) -> f64 {
        let future = if terminal {
            0.0
        } else {
            self.cfg.gamma * after_value
        };
        self.cfg.dopamine_gain * (felt + future - valued.output[0])
    }

    #[allow(clippy::too_many_arguments)]
    fn teach(
        &mut self,
        actor: &mut PredictiveCortex,
        critic: &mut PredictiveCortex,
        acted: &Activity,
        valued: &Activity,
        action: &Move,
        dopamine: f64,
        share: f64,
    ) {
        self.critic.apply(critic, valued, &[1.0], dopamine, 0.0);
        let chosen = self.motor.credit(&acted.output, action);
        let leak =
            self.cfg.leak * dopamine.abs().min(1.0) * self.motor.strength(&acted.output, action);
        self.actor
            .apply(actor, acted, &chosen, share * dopamine, -share * leak);
    }

    pub fn keep(&mut self, k: &mut Keeper, path: &str) {
        self.scale.keep(k, &format!("{path}/scale"));
        k.real(&format!("{path}/felt"), &mut self.felt);
        self.actor.keep(k, &format!("{path}/actor"));
        self.critic.keep(k, &format!("{path}/critic"));
    }
}
