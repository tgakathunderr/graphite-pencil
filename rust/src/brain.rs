//! The brain (`bib3/brain.py`): wiring only. One tick = sense, feel, learn, choose.

use crate::basal_ganglia::BasalGanglia;
use crate::cerebellum::Cerebellum;
use crate::config::{BrainConfig, Muscles, Nerves};
use crate::cortex::{Activity, PredictiveCortex, SharedCore};
use crate::curiosity::Novelty;
use crate::drives::{Drives, Vitality};
use crate::forecast::Forecast;
use crate::hippocampus::Hippocampus;
use crate::imagination::{Imagination, Mind};
use crate::keep::Keeper;
use crate::linalg::{concat, Mat};
use crate::memory::WorkingMemory;
use crate::motor::{Motor, Move};
use crate::rng::Rng;
use crate::socket::SensoryNorm;
use crate::striatum::Striatum;

const LESSON_SEED: u64 = 17;
const OVERDUE: i64 = 2;
const DREAM_SEED: u64 = 29;
const IMAGINING_SEED: u64 = 41;

/// The cores a brain shares across bodies: acting, valuing, guessing, weighing.
#[derive(Clone, Default)]
pub struct Cores {
    pub acting: Option<SharedCore>,
    pub valuing: Option<SharedCore>,
    pub guessing: Option<SharedCore>,
    pub weighing: Option<SharedCore>,
}

/// The critic's judgement and the actor's wishes, lent to imagination.
struct Judges<'a> {
    actor: &'a PredictiveCortex,
    critic: &'a PredictiveCortex,
    reading: &'a [f64],
    discrete: bool,
}

impl Mind for Judges<'_> {
    fn value(&self, scene: &[f64]) -> f64 {
        self.critic.sweep(scene, self.reading).output[0]
    }

    fn intent(&self, scenes: &Mat, before: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
        if self.discrete {
            return before;
        }
        let out = self.actor.many(scenes, self.reading);
        (0..out.rows).map(|i| out.row(i).to_vec()).collect()
    }
}

pub struct Brain {
    pub cfg: BrainConfig,
    pub rng: Rng,
    pub felt: Vec<f64>,
    pub norm: SensoryNorm,
    pub drives: Drives,
    pub vitality: Vitality,
    pub categorical: bool,
    pub working: WorkingMemory,
    pub actor: PredictiveCortex,
    pub critic: PredictiveCortex,
    pub motor: Motor,
    pub ganglia: BasalGanglia,
    pub novelty: Novelty,
    pub foresight: Forecast,
    pub habit: f64,
    pub lessons: Hippocampus,
    pub discrete: bool,
    pub striatum: Option<Striatum>,
    pub held: Vec<f64>,
    pub planning: f64,
    pub cerebellum: Cerebellum,
    pub imagination: Imagination,
    pub dreamer: Rng,
    pub awake: i64,
    pub slept: i64,
    pub cue: Vec<f64>,
    pub sensed: Vec<f64>,
    pub before: Option<(Activity, Activity)>,
    pub action: Move,
}

impl Brain {
    pub fn new(
        nerves: &Nerves,
        muscles: &Muscles,
        seed: u64,
        cfg: BrainConfig,
        cores: Cores,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let categorical = nerves.kind == "categorical";
        let width = if categorical {
            0
        } else {
            cfg.felt * muscles.size
        };
        let size = nerves.size + width;
        let empty = !cfg.ganglia.frozen_cortex;
        let held_width = cfg.held.width;
        let working = WorkingMemory::new(size, seed, cfg.held);
        let actor = PredictiveCortex::new(
            size,
            &cfg.hidden,
            muscles.size,
            &mut rng,
            0.9,
            empty,
            cores.acting,
            held_width,
        );
        let critic = PredictiveCortex::new(
            size,
            &cfg.hidden,
            1,
            &mut rng,
            0.9,
            empty,
            cores.valuing,
            held_width,
        );
        let motor = Motor::for_kind(&muscles.kind);
        let ganglia = BasalGanglia::new(&actor, &critic, cfg.ganglia, motor);
        let foresight = Forecast::new(
            size,
            cfg.memory,
            seed,
            cfg.forecast.clone(),
            categorical,
            held_width,
            cores.guessing,
        );
        let continuous = muscles.kind == "continuous";
        let mut lesson_cfg = cfg.forecast.episodes;
        lesson_cfg.slots = cfg.lessons;
        let did = if continuous { muscles.size } else { 1 };
        let moment = if cfg.sleep != 0 {
            size + 1 + held_width + did + 4
        } else {
            0
        };
        let lessons = Hippocampus::new(
            size + 1,
            muscles.size,
            seed + LESSON_SEED,
            lesson_cfg,
            moment,
        );
        let discrete = !continuous;
        let striatum = (discrete
            && !categorical
            && cfg.sleep != 0
            && cfg.habit != 0.0
            && cfg.striatum.say != 0.0)
            .then(|| {
                Striatum::new(
                    size - width,
                    muscles.size,
                    held_width,
                    seed,
                    cfg.striatum.clone(),
                    cfg.ganglia.gamma,
                    cores.weighing,
                    width,
                )
            });
        let imagination = Imagination::new(
            motor,
            cfg.ganglia.gamma,
            cfg.depth,
            seed + IMAGINING_SEED,
            cfg.beyond,
            cfg.course,
            cfg.paths,
            muscles.size,
        );
        Brain {
            felt: vec![0.0; width],
            norm: SensoryNorm::new(size),
            drives: Drives::new(if cfg.vitals { nerves.intero } else { 0 }),
            vitality: Vitality::new(size, cfg.will, cfg.ganglia.gamma, cfg.vitality),
            categorical,
            working,
            actor,
            critic,
            motor,
            ganglia,
            novelty: Novelty::new(seed, cfg.blind_curiosity),
            foresight,
            habit: cfg.habit,
            lessons,
            discrete,
            striatum,
            held: vec![0.0; held_width],
            planning: if categorical { 0.0 } else { cfg.foresight },
            cerebellum: Cerebellum::new(size, muscles.size, seed, cfg.cerebellum.clone()),
            imagination,
            dreamer: Rng::new(seed + DREAM_SEED),
            awake: 0,
            slept: 0,
            cue: vec![0.0; size + 1],
            sensed: vec![0.0; size],
            before: None,
            action: Move::Index(0),
            rng,
            cfg,
        }
    }

    pub fn cores(&self) -> Cores {
        Cores {
            acting: Some(self.actor.core.clone()),
            valuing: Some(self.critic.core.clone()),
            guessing: Some(self.foresight.cortex.core.clone()),
            weighing: self.striatum.as_ref().map(|s| s.cortex.core.clone()),
        }
    }

    fn scaled(&mut self, obs: &[f64], learn: bool) -> Vec<f64> {
        if learn {
            self.norm.observe(obs);
        }
        self.norm.scale(obs)
    }

    fn value(&self, x: &[f64]) -> f64 {
        self.critic.sweep(x, &self.working.reading).output[0]
    }

    fn voices_check(&mut self, dopamine: f64) {
        if self.planning != 0.0 {
            self.imagination.standing.check(dopamine);
        }
        if let Some(s) = self.striatum.as_mut() {
            s.standing.check(dopamine);
        }
    }

    fn reinforce(&mut self, felt: f64, value: f64, terminal: bool, over: bool, novel: f64) {
        let (acted, valued) = self.before.clone().expect("a moment to learn from");
        let dopamine = self.ganglia.reinforce(
            &mut self.actor,
            &mut self.critic,
            &acted,
            &valued,
            &self.action,
            felt,
            value,
            terminal,
            over,
            novel,
        );
        self.awake += 1;
        self.voices_check(dopamine);
        if self.habit != 0.0 {
            let lesson: Vec<f64> = self
                .motor
                .credit(&acted.output, &self.action)
                .iter()
                .map(|c| dopamine * c)
                .collect();
            let moment = self.moment(terminal, over);
            let cue = self.cue.clone();
            self.lessons.store(&cue, &lesson, true, &moment);
        }
    }

    /// The cerebellum learns what the last action led to.
    fn foresee(&mut self, after: &[f64], ended: bool) {
        if self.planning == 0.0 {
            return;
        }
        let (acted, _) = self.before.as_ref().expect("a moment to learn from");
        let command = self.motor.command(&acted.output, &self.action);
        let x = self.cue[..self.cue.len() - 1].to_vec();
        self.cerebellum
            .learn(&x, &command, after, self.ganglia.felt, ended);
    }

    /// What the cortex wants, plus what similar moments taught and what actions are worth.
    fn intend(&mut self, x: &[f64], held: &[f64]) -> Activity {
        let mut acted = self.actor.sweep(x, held);
        if self.habit != 0.0 {
            let advice = self.lessons.advise(&cue_of(x));
            let habit = self.habit as f32;
            for (o, a) in acted.output.iter_mut().zip(&advice) {
                *o += (habit * *a as f32) as f64;
            }
        }
        if let Some(s) = self.striatum.as_mut() {
            let worth = s.advice(&x[self.felt.len()..], held);
            for (o, w) in acted.output.iter_mut().zip(&worth) {
                *o += w;
            }
        }
        acted
    }

    /// Lean towards the actions imagination expects to turn out best.
    fn plan(&mut self, x: &[f64], mut acted: Activity, learn: bool) -> Activity {
        let trust = self.cerebellum.trust();
        if self.planning == 0.0 || trust <= 0.0 {
            return acted;
        }
        let judges = Judges {
            actor: &self.actor,
            critic: &self.critic,
            reading: &self.working.reading,
            discrete: self.discrete,
        };
        if self.imagination.rehearses() {
            let intended = self.motor.intend(&acted.output);
            let planned = self
                .imagination
                .rehearse(&self.cerebellum, &judges, x, &intended);
            let mixed: Vec<f64> = intended
                .iter()
                .zip(&planned)
                .map(|(i, p)| i + trust * (p - i))
                .collect();
            acted.output = self.motor.drive(&mixed);
        } else if learn || self.imagination.skill() > 0.0 {
            let lean = self
                .imagination
                .lean(&self.cerebellum, &judges, x, &acted.output);
            for (o, l) in acted.output.iter_mut().zip(&lean) {
                *o += self.planning * l;
            }
        }
        acted
    }

    /// One moment of life: sense, feel, learn from the last moment, choose.
    pub fn tick(
        &mut self,
        obs: Option<&[f64]>,
        reward: f64,
        learn: bool,
        pause: bool,
        last: bool,
    ) -> Option<Move> {
        let obs: Option<Vec<f64>> = obs.map(|o| {
            if self.felt.is_empty() {
                o.to_vec()
            } else {
                concat(&[&self.felt, o])
            }
        });
        let felt =
            reward + self.drives.feel(obs.as_deref()) + self.alive(obs.as_deref(), last, learn);
        if pause || last {
            self.close(obs.as_deref(), felt, last, learn);
            self.felt.iter_mut().for_each(|f| *f = 0.0);
            return None;
        }
        let obs = obs.expect("a moment that goes on is sensed");
        let x = self.scaled(&obs, learn);
        let sensed = if self.categorical {
            obs.clone()
        } else {
            x.clone()
        };
        let held = self.working.sense(&sensed);
        let novel = if learn {
            let m = self.foresight.miss(&sensed);
            self.novelty.feel(m)
        } else {
            0.0
        };
        let state = self.working.state.clone();
        self.foresight.sense(&sensed, learn, &state);
        if learn && self.before.is_some() {
            let value = self.value(&x);
            self.reinforce(felt, value, false, false, novel);
            self.foresee(&x, false);
            if self.cfg.sleep != 0 && self.awake >= OVERDUE * self.cfg.sleep {
                self.sleep();
            }
        }
        let intended = self.intend(&x, &held);
        let acted = self.plan(&x, intended, learn);
        let valued = self.critic.sweep(&x, &held);
        self.cue = cue_of(&x);
        self.held = held;
        self.sensed = obs;
        self.action = self.motor.choose(&acted.output, learn, &mut self.rng);
        if !self.felt.is_empty() {
            let sent = self.motor.command(&acted.output, &self.action);
            let keep = self.felt.len() - sent.len();
            self.felt = concat(&[&sent, &self.felt[..keep]]);
        }
        if learn {
            let credit = self.motor.credit(&acted.output, &self.action);
            if self.planning != 0.0 {
                self.imagination.standing.commit(&credit);
            }
            if let Some(s) = self.striatum.as_mut() {
                s.standing.commit(&credit);
            }
        }
        self.before = Some((acted, valued));
        Some(self.action.clone())
    }

    /// What being alive, and likely to stay so, is worth at this moment.
    fn alive(&mut self, obs: Option<&[f64]>, last: bool, learn: bool) -> f64 {
        if self.categorical || self.cfg.will == 0.0 {
            return if last { 0.0 } else { self.cfg.will };
        }
        let x = obs.map(|o| self.norm.scale(o));
        self.vitality.feel(x.as_deref(), last, learn)
    }

    /// The last moment before a pause is learned from, and the brain rests.
    fn close(&mut self, obs: Option<&[f64]>, felt: f64, last: bool, learn: bool) {
        if learn && self.before.is_some() {
            let (mut value, mut novel) = (0.0, 0.0);
            if let (Some(o), false) = (obs, last) {
                let x = self.scaled(o, learn);
                let sensed = if self.categorical {
                    o.to_vec()
                } else {
                    x.clone()
                };
                value = self.value(&x);
                let m = self.foresight.miss(&sensed);
                novel = self.novelty.feel(m);
            }
            self.reinforce(felt, value, last, true, novel);
            if let Some(o) = obs {
                let after = self.norm.scale(o);
                self.foresee(&after, last);
            }
        }
        self.before = None;
        self.imagination.rest();
        self.drives.rest();
        self.vitality.rest();
        self.foresight.rest();
        if learn && self.cfg.sleep != 0 && self.awake >= self.cfg.sleep {
            self.sleep();
        }
    }

    /// Everything needed to live the last moment again; senses kept as they came in.
    fn moment(&self, terminal: bool, over: bool) -> Vec<f64> {
        if self.cfg.sleep == 0 {
            return Vec::new();
        }
        let (acted, _) = self.before.as_ref().expect("a moment to keep");
        let likely = self.motor.likelihood(&acted.output, &self.action);
        let flag = |b: bool| if b { 1.0 } else { 0.0 };
        concat(&[
            &cue_of(&self.sensed),
            &self.held,
            &self.action.numbers(),
            &[self.ganglia.felt, flag(terminal), flag(over), likely],
        ])
    }

    /// What was sensed, what was held in mind, what was done, and how it turned out.
    fn relived(&self, moment: &[f64]) -> (Vec<f64>, Vec<f64>, Move, [f64; 4]) {
        let (senses, memory) = (self.cue.len(), self.held.len());
        let n = moment.len();
        let did = &moment[senses + memory..n - 4];
        let action = if self.discrete {
            Move::Index(did[0] as usize)
        } else {
            Move::Vector(did.to_vec())
        };
        (
            self.norm.scale(&moment[..senses - 1]),
            moment[senses..senses + memory].to_vec(),
            action,
            [moment[n - 4], moment[n - 3], moment[n - 2], moment[n - 1]],
        )
    }

    /// Consolidation: remembered moments are lived again.
    pub fn sleep(&mut self) {
        let mut left = self.cfg.dreams.min(self.lessons.lasting.filled());
        while left > 0 {
            let (mut slot, mut moment) = self.lessons.dream(&mut self.dreamer, self.cfg.vivid);
            let mut came = 0.0;
            for _ in 0..self.cfg.thread.min(left) {
                left -= 1;
                let Some(carried) = self.dream(slot, &moment, came) else {
                    break;
                };
                came = carried;
                match self.lessons.earlier(slot) {
                    None => break,
                    Some(s) => slot = s,
                }
                moment = self.lessons.moment(slot);
                if self.relived(&moment).3[2] != 0.0 {
                    break;
                }
            }
        }
        if let Some(s) = self.striatum.as_mut() {
            s.sleep(&self.lessons, self.awake, &self.norm);
        }
        self.awake = 0;
        self.slept += 1;
    }

    fn dream(&mut self, slot: usize, moment: &[f64], came: f64) -> Option<f64> {
        let (x, held, action, [felt, terminal, over, likely]) = self.relived(moment);
        let later = if terminal != 0.0 {
            None
        } else {
            self.lessons.after(slot)
        };
        if terminal == 0.0 && (over != 0.0 || later.is_none()) {
            return None;
        }
        let mut value = 0.0;
        if let Some(l) = later {
            let (after, holding, _, _) = self.relived(&l);
            value = self.critic.sweep(&after, &holding).output[0];
        }
        let acted = self.intend(&x, &held);
        let kinship = (self.motor.likelihood(&acted.output, &action) - likely)
            .min(0.0)
            .exp();
        let valued = self.critic.sweep(&x, &held);
        let carried = value + self.cfg.ganglia.trace_decay * came;
        let dopamine = self.ganglia.relive(
            &mut self.actor,
            &mut self.critic,
            &acted,
            &valued,
            &action,
            felt,
            carried,
            terminal != 0.0,
            kinship,
        );
        if self.habit != 0.0 {
            let credit: Vec<f64> = self
                .motor
                .credit(&acted.output, &action)
                .iter()
                .map(|c| kinship * dopamine * c)
                .collect();
            self.lessons.rewrite(slot, &credit);
        }
        Some(kinship * dopamine)
    }

    pub fn predict(&self) -> Vec<f64> {
        let guess = self.foresight.expected();
        if self.categorical {
            return guess;
        }
        self.norm.restore(&guess)[self.felt.len()..].to_vec()
    }

    /// Let go of what is in flight before becoming a brain that was saved.
    pub fn wake(&mut self) {
        self.before = None;
        self.foresight.wake();
        if self.planning != 0.0 {
            self.imagination.standing.wake();
        }
        if let Some(s) = self.striatum.as_mut() {
            s.standing.wake();
        }
    }

    /// Everything this brain has become, under `bib3/lasting.py`'s paths.
    pub fn keep(&mut self, k: &mut Keeper) {
        k.chance("/rng", &mut self.rng);
        k.vector("/felt", &mut self.felt);
        self.norm.keep(k, "/norm");
        self.drives.keep(k, "/drives");
        self.vitality.keep(k, "/vitality");
        k.flag("/categorical", &mut self.categorical);
        self.working.keep(k, "/working");
        self.actor.keep(k, "/actor", false, true);
        self.critic.keep(k, "/critic", false, true);
        self.ganglia.keep(k, "/ganglia");
        self.novelty.keep(k, "/novelty");
        self.foresight.keep(k, "/foresight", false);
        k.real("/habit", &mut self.habit);
        self.lessons.keep(k, "/lessons");
        k.flag("/discrete", &mut self.discrete);
        if let Some(s) = self.striatum.as_mut() {
            s.keep(k, "/striatum", false);
        }
        k.vector("/held", &mut self.held);
        k.real("/planning", &mut self.planning);
        self.cerebellum.keep(k, "/cerebellum");
        self.imagination.keep(k, "/imagination");
        k.chance("/dreamer", &mut self.dreamer);
        k.whole("/awake", &mut self.awake);
        k.whole("/slept", &mut self.slept);
        k.vector("/cue", &mut self.cue);
        k.vector("/sensed", &mut self.sensed);
        if !k.saving() {
            // A body that moves keeps a vector here once it has acted, and a number before.
            if let Some(crate::keep::Value::F64(s, d)) = k.map.get("/action") {
                if s.len() == 1 {
                    self.action = Move::Vector(d.clone());
                }
            }
        }
        match &mut self.action {
            Move::Index(i) => {
                let mut v = *i as i64;
                k.whole("/action", &mut v);
                *i = v.max(0) as usize;
            }
            Move::Vector(v) => k.vector("/action", v),
        }
    }
}

/// The constant lets strength of sensation count, not only its pattern.
fn cue_of(x: &[f64]) -> Vec<f64> {
    let mut c = x.to_vec();
    c.push(1.0);
    c
}
