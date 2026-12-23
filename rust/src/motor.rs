//! Motor systems (`bib3/motor.py`): cortical output into action, and action back into credit.

use crate::linalg::{argmax, mean, policy};
use crate::rng::Rng;

const SPREAD: f64 = 0.3;
const TRIED: usize = 6;
const REACH: f64 = 0.995;

/// An action: one of a set, or a vector of movements.
#[derive(Clone, Debug, PartialEq)]
pub enum Move {
    Index(usize),
    Vector(Vec<f64>),
}

impl Move {
    pub fn index(&self) -> usize {
        match self {
            Move::Index(i) => *i,
            Move::Vector(_) => panic!("a movement is not one of a set"),
        }
    }

    /// The action as numbers, as `np.atleast_1d(action)` sees it.
    pub fn numbers(&self) -> Vec<f64> {
        match self {
            Move::Index(i) => vec![*i as f64],
            Move::Vector(v) => v.clone(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Motor {
    /// One of a set of discrete actions.
    Choice,
    /// A vector of continuous movements, each within reach (-1 to 1).
    Movement,
}

fn one_hot(n: usize, i: usize) -> Vec<f64> {
    let mut v = vec![0.0; n];
    v[i] = 1.0;
    v
}

fn intended(output: &[f64]) -> Vec<f64> {
    output.iter().map(|o| o.tanh()).collect()
}

/// A push on the movement, as felt by the drive behind it.
fn through(output: &[f64], push: &[f64]) -> Vec<f64> {
    output
        .iter()
        .zip(push)
        .map(|(o, p)| p * (1.0 - o.tanh().powi(2)))
        .collect()
}

impl Motor {
    pub fn for_kind(kind: &str) -> Self {
        if kind == "continuous" {
            Motor::Movement
        } else {
            Motor::Choice
        }
    }

    pub fn smooth(&self) -> bool {
        matches!(self, Motor::Movement)
    }

    pub fn intend(&self, output: &[f64]) -> Vec<f64> {
        intended(output)
    }

    /// The drive that intends a movement.
    pub fn drive(&self, movement: &[f64]) -> Vec<f64> {
        movement
            .iter()
            .map(|m| m.clamp(-REACH, REACH).atanh())
            .collect()
    }

    pub fn choose(&self, output: &[f64], learn: bool, rng: &mut Rng) -> Move {
        match self {
            Motor::Choice => Move::Index(if learn {
                rng.choice(&policy(output))
            } else {
                argmax(output)
            }),
            Motor::Movement => {
                let aim = intended(output);
                if !learn {
                    return Move::Vector(aim);
                }
                let noise = rng.normal(output.len());
                Move::Vector(
                    aim.iter()
                        .zip(&noise)
                        .map(|(a, n)| a + SPREAD * n)
                        .collect(),
                )
            }
        }
    }

    pub fn credit(&self, output: &[f64], action: &Move) -> Vec<f64> {
        match self {
            Motor::Choice => {
                let p = policy(output);
                one_hot(output.len(), action.index())
                    .iter()
                    .zip(&p)
                    .map(|(e, q)| e - q)
                    .collect()
            }
            Motor::Movement => {
                let aim = intended(output);
                let push: Vec<f64> = action
                    .numbers()
                    .iter()
                    .zip(&aim)
                    .map(|(a, i)| (a - i) / SPREAD)
                    .collect();
                through(output, &push)
            }
        }
    }

    pub fn strength(&self, output: &[f64], action: &Move) -> f64 {
        match self {
            Motor::Choice => output[action.index()],
            Motor::Movement => 0.0,
        }
    }

    pub fn likelihood(&self, output: &[f64], action: &Move) -> f64 {
        match self {
            Motor::Choice => (policy(output)[action.index()] + 1e-12).ln(),
            Motor::Movement => {
                let aim = intended(output);
                let missed: f64 = action
                    .numbers()
                    .iter()
                    .zip(&aim)
                    .map(|(a, i)| (a - i).powi(2))
                    .sum();
                -missed / (2.0 * SPREAD.powi(2))
            }
        }
    }

    pub fn options(&self, output: &[f64], rng: &mut Rng) -> Vec<Move> {
        match self {
            Motor::Choice => (0..output.len()).map(Move::Index).collect(),
            Motor::Movement => {
                let aim = intended(output);
                let mut out = vec![Move::Vector(aim.clone())];
                for _ in 0..TRIED {
                    let noise = rng.normal(output.len());
                    out.push(Move::Vector(
                        aim.iter()
                            .zip(&noise)
                            .map(|(a, n)| a + SPREAD * n)
                            .collect(),
                    ));
                }
                out
            }
        }
    }

    /// The copy of an action that is sent to the cerebellum.
    pub fn command(&self, output: &[f64], action: &Move) -> Vec<f64> {
        match self {
            Motor::Choice => one_hot(output.len(), action.index()),
            Motor::Movement => action.numbers(),
        }
    }

    /// The change in output that favours the options imagined to be worth most.
    pub fn lean(&self, output: &[f64], options: &[Move], worth: &[f64]) -> Vec<f64> {
        let m = mean(worth);
        let better: Vec<f64> = worth.iter().map(|w| w - m).collect();
        match self {
            Motor::Choice => better,
            Motor::Movement => {
                let aim = intended(output);
                let mut push = vec![0.0; output.len()];
                for (b, o) in better.iter().zip(options) {
                    for ((p, v), i) in push.iter_mut().zip(o.numbers()).zip(&aim) {
                        *p += b * (v - i);
                    }
                }
                let push: Vec<f64> = push.iter().map(|p| p / SPREAD).collect();
                through(output, &push)
            }
        }
    }
}
