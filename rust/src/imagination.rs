//! Imagination (`bib3/imagination.py`): trying actions in the head before the body commits.

use crate::cerebellum::Cerebellum;
use crate::keep::Keeper;
use crate::linalg::{max, mean, psum, Mat};
use crate::motor::{Motor, Move};
use crate::rng::Rng;
use crate::standing::{Standing, DOUBT};

const IMAGINED: usize = 256;
const WANDER: f64 = 0.5;
const FOCUS: f64 = 2.0;

/// What the brain lends imagination: the critic's judgement of a scene, and what the actor
/// would want in each of many scenes given what it wanted in the scene before each.
pub trait Mind {
    fn value(&self, scene: &[f64]) -> f64;
    fn intent(&self, scenes: &Mat, before: Vec<Vec<f64>>) -> Vec<Vec<f64>>;
}

#[derive(Clone, Debug)]
pub struct Imagination {
    pub motor: Motor,
    pub gamma: f64,
    pub depth: i64,
    pub beyond: f64,
    pub rng: Rng,
    pub standing: Standing,
    pub course: usize,
    pub paths: usize,
    pub plan: Mat,
}

impl Imagination {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        motor: Motor,
        gamma: f64,
        depth: usize,
        seed: u64,
        beyond: f64,
        course: usize,
        paths: usize,
        size: usize,
    ) -> Self {
        Imagination {
            motor,
            gamma,
            depth: depth as i64,
            beyond,
            rng: Rng::new(seed),
            standing: Standing::new(DOUBT),
            course,
            paths,
            plan: Mat::zeros(course, size),
        }
    }

    pub fn rehearses(&self) -> bool {
        self.course > 0 && self.motor.smooth()
    }

    /// The movement to make now, found by rehearsing whole courses of movement (MPPI).
    pub fn rehearse(
        &mut self,
        model: &Cerebellum,
        mind: &dyn Mind,
        x: &[f64],
        intended: &[f64],
    ) -> Vec<f64> {
        let (h, size, paths) = (self.course, self.plan.cols, self.paths);
        let mut ahead = Mat::zeros(h, size);
        for t in 0..h {
            ahead
                .row_mut(t)
                .copy_from_slice(self.plan.row((t + 1).min(h - 1)));
        }
        let noise = self.rng.normal(paths * h * size);
        let mut courses: Vec<Mat> = (0..paths)
            .map(|p| {
                let mut c = ahead.clone();
                for (i, v) in c.data.iter_mut().enumerate() {
                    *v = (*v + WANDER * noise[p * h * size + i]).clamp(-1.0, 1.0);
                }
                c
            })
            .collect();
        courses[0] = ahead.clone();
        courses[1] = ahead;
        courses[1].row_mut(0).copy_from_slice(intended);
        let mut scenes = Mat::from_rows(&vec![x.to_vec(); paths]);
        let mut worth = vec![0.0; paths];
        let mut still = vec![1.0; paths];
        for tick in 0..h {
            let commands = Mat::from_rows(
                &courses
                    .iter()
                    .map(|c| c.row(tick).to_vec())
                    .collect::<Vec<_>>(),
            );
            let fan = model.fan(&scenes, &commands, 1);
            for p in 0..paths {
                worth[p] += still[p] * fan.reward[p];
                still[p] = still[p] * self.gamma * (1.0 - fan.ending[p]);
            }
            scenes = fan.senses;
        }
        if self.beyond != 0.0 {
            for p in 0..paths {
                worth[p] += self.beyond * still[p] * mind.value(scenes.row(p));
            }
        }
        let top = max(&worth);
        let m = mean(&worth);
        let spread = (psum(
            &worth
                .iter()
                .map(|w| (w - m).abs().powi(2))
                .collect::<Vec<_>>(),
        ) / paths as f64)
            .sqrt();
        let pull: Vec<f64> = worth
            .iter()
            .map(|w| (FOCUS * (w - top) / (spread + 1e-12)).exp())
            .collect();
        let total = psum(&pull);
        let mut plan = Mat::zeros(h, size);
        for (p, c) in courses.iter().enumerate() {
            let wgt = pull[p] / total;
            for (v, cv) in plan.data.iter_mut().zip(&c.data) {
                *v += wgt * cv;
            }
        }
        self.plan = plan;
        self.plan.row(0).to_vec()
    }

    pub fn rest(&mut self) {
        self.plan.data.iter_mut().for_each(|v| *v = 0.0);
    }

    fn deepest(breadth: usize, mut depth: usize) -> usize {
        while depth > 1 && (breadth as f64).powi(depth as i32) > IMAGINED as f64 {
            depth -= 1;
        }
        depth
    }

    /// Each action open from here, and what taking it is expected to be worth.
    fn worth(
        &mut self,
        model: &Cerebellum,
        mind: &dyn Mind,
        x: &[f64],
        output: &[f64],
    ) -> (Vec<Move>, Vec<f64>) {
        let n = x.len();
        let mut scenes = Mat::from_rows(&[x.to_vec()]);
        let mut wants = vec![output.to_vec()];
        let mut levels: Vec<(Vec<Vec<Move>>, Vec<f64>, Vec<f64>, usize)> = Vec::new();
        let mut depth = self.depth as usize;
        for level in 0..self.depth as usize {
            let options: Vec<Vec<Move>> = wants
                .iter()
                .map(|w| self.motor.options(w, &mut self.rng))
                .collect();
            if level == 0 {
                depth = Self::deepest(options[0].len(), depth);
            }
            let tried = options[0].len();
            let mut rows = Vec::with_capacity(wants.len() * tried);
            for (w, open) in wants.iter().zip(&options) {
                for a in open {
                    rows.push(self.motor.command(w, a));
                }
            }
            let fan = model.fan(&scenes, &Mat::from_rows(&rows), tried);
            levels.push((options.clone(), fan.reward, fan.ending, tried));
            scenes = Mat::from_vec(fan.senses.rows, n, fan.senses.data);
            if level + 1 == depth {
                break;
            }
            let before: Vec<Vec<f64>> = wants
                .iter()
                .zip(&options)
                .flat_map(|(w, open)| std::iter::repeat_n(w.clone(), open.len()))
                .collect();
            wants = mind.intent(&scenes, before);
        }
        let mut later: Vec<f64> = if self.beyond != 0.0 {
            (0..scenes.rows)
                .map(|i| self.beyond * mind.value(scenes.row(i)))
                .collect()
        } else {
            vec![0.0; scenes.rows]
        };
        let trust = model.trust();
        let mut first: (Vec<Move>, Vec<f64>) = (Vec::new(), Vec::new());
        for (options, reward, ending, tried) in levels.iter().rev() {
            let worth: Vec<f64> = reward
                .iter()
                .zip(ending)
                .zip(&later)
                .map(|((r, e), l)| r + self.gamma * trust * (1.0 - e) * l)
                .collect();
            later = worth.chunks(*tried).map(max).collect();
            first = (options[0].clone(), worth[..*tried].to_vec());
        }
        first
    }

    /// How imagination would shift what the cortex wants, in the cortex's own terms.
    pub fn lean(
        &mut self,
        model: &Cerebellum,
        mind: &dyn Mind,
        x: &[f64],
        output: &[f64],
    ) -> Vec<f64> {
        let (options, worth) = self.worth(model, mind, x, output);
        self.standing.advice = self.motor.lean(output, &options, &worth);
        let k = self.skill() * model.trust();
        self.standing.advice.iter().map(|a| k * a).collect()
    }

    pub fn skill(&self) -> f64 {
        self.standing.skill()
    }

    pub fn keep(&mut self, k: &mut Keeper, path: &str) {
        k.real(&format!("{path}/gamma"), &mut self.gamma);
        k.whole(&format!("{path}/depth"), &mut self.depth);
        k.real(&format!("{path}/beyond"), &mut self.beyond);
        k.chance(&format!("{path}/rng"), &mut self.rng);
        self.standing.keep(k, &format!("{path}/standing"));
        let (mut course, mut paths) = (self.course as i64, self.paths as i64);
        k.whole(&format!("{path}/course"), &mut course);
        k.whole(&format!("{path}/paths"), &mut paths);
        k.mat(&format!("{path}/plan"), &mut self.plan);
    }
}
