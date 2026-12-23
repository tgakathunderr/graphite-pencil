//! Python bindings: the brain, and the parts of it the parity tests reach into.

use std::collections::BTreeMap;

use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use crate::basal_ganglia::GangliaConfig;
use crate::brain::{Brain as Inner, Cores};
use crate::cerebellum::CerebellumConfig;
use crate::config::{BrainConfig, Muscles, Nerves};
use crate::context::ContextConfig;
use crate::cortex::{Activity, PredictiveCortex};
use crate::forecast::ForecastConfig;
use crate::hippocampus::HippocampusConfig;
use crate::keep::{Keeper, Value};
use crate::memory::MemoryConfig;
use crate::motor::Move;
use crate::rng::Rng;
use crate::striatum::StriatumConfig;

/// Everything kept, as a dict of numpy arrays under `bib3/lasting.py`'s paths.
pub fn to_dict<'py>(
    py: Python<'py>,
    map: &BTreeMap<String, Value>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for (path, v) in map {
        match v {
            Value::F64(s, d) => {
                out.set_item(path, d.clone().into_pyarray(py).reshape(s.clone())?)?
            }
            Value::F32(s, d) => {
                out.set_item(path, d.clone().into_pyarray(py).reshape(s.clone())?)?
            }
            Value::I64(s, d) => {
                out.set_item(path, d.clone().into_pyarray(py).reshape(s.clone())?)?
            }
            Value::Bool(b) => out.set_item(
                path,
                vec![*b].into_pyarray(py).reshape(Vec::<usize>::new())?,
            )?,
            Value::Chance(j) => out.set_item(path, PyString::new(py, j))?,
        }
    }
    Ok(out)
}

/// The arrays of a dict like `to_dict` makes, back as values.
pub fn from_dict(d: &Bound<'_, PyDict>) -> PyResult<BTreeMap<String, Value>> {
    let mut map = BTreeMap::new();
    for (k, v) in d.iter() {
        let path: String = k.extract()?;
        let value = if let Ok(s) = v.extract::<String>() {
            Value::Chance(s)
        } else if let Ok(a) = v.extract::<PyReadonlyArrayDyn<f64>>() {
            Value::F64(a.shape().to_vec(), a.as_array().iter().copied().collect())
        } else if let Ok(a) = v.extract::<PyReadonlyArrayDyn<f32>>() {
            Value::F32(a.shape().to_vec(), a.as_array().iter().copied().collect())
        } else if let Ok(a) = v.extract::<PyReadonlyArrayDyn<i64>>() {
            Value::I64(a.shape().to_vec(), a.as_array().iter().copied().collect())
        } else if let Ok(a) = v.extract::<PyReadonlyArrayDyn<bool>>() {
            Value::Bool(*a.as_array().iter().next().unwrap_or(&false))
        } else {
            return Err(PyValueError::new_err(format!(
                "{path}: unsupported kind of array"
            )));
        };
        map.insert(path, value);
    }
    Ok(map)
}

fn vec_of(a: PyReadonlyArrayDyn<f64>) -> Vec<f64> {
    a.as_array().iter().copied().collect()
}

/// A lone cortex, for testing it against `bib3.cortex.pc.PredictiveCortex`.
#[pyclass(unsendable)]
pub struct Cortex {
    inner: PredictiveCortex,
    rng: Rng,
}

#[pymethods]
impl Cortex {
    #[new]
    #[pyo3(signature = (inputs, hidden, outputs, seed, sparsity=0.9, empty_input=false, aside=0))]
    fn new(
        inputs: usize,
        hidden: Vec<usize>,
        outputs: usize,
        seed: u64,
        sparsity: f64,
        empty_input: bool,
        aside: usize,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let inner = PredictiveCortex::new(
            inputs,
            &hidden,
            outputs,
            &mut rng,
            sparsity,
            empty_input,
            None,
            aside,
        );
        Cortex { inner, rng }
    }

    fn sweep<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArrayDyn<f64>,
        aside: PyReadonlyArrayDyn<f64>,
    ) -> Bound<'py, PyArrayDyn<f64>> {
        let a = self.inner.sweep(&vec_of(x), &vec_of(aside));
        a.output.into_pyarray(py).to_dyn().clone()
    }

    /// Sweep then learn from `signal`, as `cortex.learn(cortex.sweep(x, aside), ...)`.
    fn learn(
        &mut self,
        x: PyReadonlyArrayDyn<f64>,
        aside: PyReadonlyArrayDyn<f64>,
        signal: PyReadonlyArrayDyn<f64>,
        step: f64,
        forget: f64,
    ) {
        let a: Activity = self.inner.sweep(&vec_of(x), &vec_of(aside));
        self.inner.learn(&a, &vec_of(signal), step, forget);
    }

    fn state<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut k = Keeper::saver();
        self.inner.keep(&mut k, "", false, true);
        k.chance("/rng", &mut self.rng);
        to_dict(py, &k.map)
    }
}

/// A field of a settings dict, or its default when the dict leaves it out.
fn field<'py, T: FromPyObject<'py>>(d: &Bound<'py, PyDict>, name: &str, default: T) -> PyResult<T> {
    match d.get_item(name)? {
        Some(v) => v.extract(),
        None => Ok(default),
    }
}

fn sub<'py>(d: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyDict>> {
    match d.get_item(name)? {
        Some(v) => Ok(v.downcast_into::<PyDict>()?),
        None => Ok(PyDict::new(d.py())),
    }
}

fn hippocampus_config(d: &Bound<'_, PyDict>) -> PyResult<HippocampusConfig> {
    let z = HippocampusConfig::default();
    Ok(HippocampusConfig {
        slots: field(d, "slots", z.slots)?,
        recent: field(d, "recent", z.recent)?,
        code: field(d, "code", z.code)?,
        sharpness: field(d, "sharpness", z.sharpness)?,
        certainty: field(d, "certainty", z.certainty)?,
        rivals: field(d, "rivals", z.rivals)?,
    })
}

fn context_config(d: &Bound<'_, PyDict>) -> PyResult<ContextConfig> {
    let z = ContextConfig::default();
    Ok(ContextConfig {
        width: field(d, "width", z.width)?,
        rate: field(d, "rate", z.rate)?,
        settling: field(d, "settling", z.settling)?,
        leak: field(d, "leak", z.leak)?,
        fade: field(d, "fade", z.fade)?,
        kept: field(d, "kept", z.kept)?,
        sharpness: field(d, "sharpness", z.sharpness)?,
        staleness: field(d, "staleness", z.staleness)?,
    })
}

/// `dataclasses.asdict(BrainConfig(...))`, read into Rust settings.
pub fn brain_config(d: &Bound<'_, PyDict>) -> PyResult<BrainConfig> {
    let z = BrainConfig::default();
    let g = sub(d, "ganglia")?;
    let gz = GangliaConfig::default();
    let ganglia = GangliaConfig {
        gamma: field(&g, "gamma", gz.gamma)?,
        trace_decay: field(&g, "trace_decay", gz.trace_decay)?,
        rate: field(&g, "rate", gz.rate)?,
        critic_caution: field(&g, "critic_caution", gz.critic_caution)?,
        actor_caution: field(&g, "actor_caution", gz.actor_caution)?,
        leak: field(&g, "leak", gz.leak)?,
        settling: field(&g, "settling", gz.settling)?,
        curiosity: field(&g, "curiosity", gz.curiosity)?,
        dopamine_gain: field(&g, "dopamine_gain", gz.dopamine_gain)?,
        frozen_cortex: field(&g, "frozen_cortex", gz.frozen_cortex)?,
    };
    let f = sub(d, "forecast")?;
    let fz = ForecastConfig::default();
    let forecast = ForecastConfig {
        hidden: field(&f, "hidden", fz.hidden)?,
        rate: field(&f, "rate", fz.rate)?,
        settling: field(&f, "settling", fz.settling)?,
        episodes: hippocampus_config(&sub(&f, "episodes")?)?,
        spans: field(&f, "spans", fz.spans)?,
        context: context_config(&sub(&f, "context")?)?,
    };
    let h = sub(d, "held")?;
    let hz = MemoryConfig::default();
    let held = MemoryConfig {
        width: field(&h, "width", hz.width)?,
        echo: field(&h, "echo", hz.echo)?,
        longest: field(&h, "longest", hz.longest)?,
    };
    let c = sub(d, "cerebellum")?;
    let cz = CerebellumConfig::default();
    let cerebellum = CerebellumConfig {
        hidden: field(&c, "hidden", cz.hidden)?,
        rate: field(&c, "rate", cz.rate)?,
        settling: field(&c, "settling", cz.settling)?,
        doubt: field(&c, "doubt", cz.doubt)?,
        kept: field(&c, "kept", cz.kept)?,
        rehearsals: field(&c, "rehearsals", cz.rehearsals)?,
        batch_rate: field(&c, "batch_rate", cz.batch_rate)?,
        batch_settling: field(&c, "batch_settling", cz.batch_settling)?,
        adaptive: field(&c, "adaptive", cz.adaptive)?,
    };
    let st = sub(d, "striatum")?;
    let sz = StriatumConfig::default();
    let striatum = StriatumConfig {
        hidden: field(&st, "hidden", sz.hidden)?,
        rate: field(&st, "rate", sz.rate)?,
        batch: field(&st, "batch", sz.batch)?,
        replays: field(&st, "replays", sz.replays)?,
        settling: field(&st, "settling", sz.settling)?,
        say: field(&st, "say", sz.say)?,
        doubt: field(&st, "doubt", sz.doubt)?,
    };
    Ok(BrainConfig {
        hidden: field(d, "hidden", z.hidden)?,
        ganglia,
        blind_curiosity: field(d, "blind_curiosity", z.blind_curiosity)?,
        memory: field(d, "memory", z.memory)?,
        forecast,
        held,
        habit: field(d, "habit", z.habit)?,
        lessons: field(d, "lessons", z.lessons)?,
        sleep: field(d, "sleep", z.sleep)?,
        dreams: field(d, "dreams", z.dreams)?,
        vivid: field(d, "vivid", z.vivid)?,
        thread: field(d, "thread", z.thread)?,
        foresight: field(d, "foresight", z.foresight)?,
        depth: field(d, "depth", z.depth)?,
        course: field(d, "course", z.course)?,
        paths: field(d, "paths", z.paths)?,
        beyond: field(d, "beyond", z.beyond)?,
        cerebellum,
        striatum,
        vitals: field(d, "vitals", z.vitals)?,
        will: field(d, "will", z.will)?,
        vitality: field(d, "vitality", z.vitality)?,
        felt: field(d, "felt", z.felt)?,
    })
}

/// One brain plugged into one body.
#[pyclass(unsendable)]
pub struct Body {
    inner: Inner,
}

fn move_to_py(py: Python<'_>, m: Move) -> PyResult<PyObject> {
    Ok(match m {
        Move::Index(i) => i.into_pyobject(py)?.into_any().unbind(),
        Move::Vector(v) => v.into_pyarray(py).into_any().unbind(),
    })
}

fn obs_of(obs: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f64>>> {
    match obs {
        None => Ok(None),
        Some(o) if o.is_none() => Ok(None),
        Some(o) => {
            let np = o.py().import("numpy")?;
            let arr = np
                .call_method1("asarray", (o, "float64"))?
                .call_method0("ravel")?;
            Ok(Some(
                arr.extract::<PyReadonlyArrayDyn<f64>>()?
                    .as_array()
                    .iter()
                    .copied()
                    .collect(),
            ))
        }
    }
}

#[pymethods]
impl Body {
    #[pyo3(signature = (obs, reward=0.0, learn=true, pause=false, last=false))]
    fn tick(
        &mut self,
        py: Python<'_>,
        obs: Option<Bound<'_, PyAny>>,
        reward: f64,
        learn: bool,
        pause: bool,
        last: bool,
    ) -> PyResult<PyObject> {
        let o = obs_of(obs.as_ref())?;
        match self.inner.tick(o.as_deref(), reward, learn, pause, last) {
            Some(m) => move_to_py(py, m),
            None => Ok(py.None()),
        }
    }

    fn act(
        &mut self,
        py: Python<'_>,
        obs: Bound<'_, PyAny>,
        reward: f64,
        learn: bool,
    ) -> PyResult<PyObject> {
        self.tick(py, Some(obs), reward, learn, false, false)
    }

    #[pyo3(signature = (obs, reward, terminal, learn))]
    fn end(
        &mut self,
        obs: Option<Bound<'_, PyAny>>,
        reward: f64,
        terminal: bool,
        learn: bool,
    ) -> PyResult<()> {
        let o = obs_of(obs.as_ref())?;
        self.inner.tick(o.as_deref(), reward, learn, true, terminal);
        Ok(())
    }

    fn predict<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner.predict().into_pyarray(py)
    }

    fn sleep(&mut self) {
        self.inner.sleep();
    }

    /// Everything this brain has become, under `bib3/lasting.py`'s paths.
    fn state<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut k = Keeper::saver();
        self.inner.keep(&mut k);
        to_dict(py, &k.map)
    }

    /// Become the brain that was kept. It must have been grown for the same body.
    fn restore(&mut self, saved: &Bound<'_, PyDict>) -> PyResult<()> {
        self.inner.wake();
        let mut k = Keeper::loader(from_dict(saved)?);
        self.inner.keep(&mut k);
        match k.problems.first() {
            Some(p) => Err(PyValueError::new_err(p.clone())),
            None => Ok(()),
        }
    }

    #[getter]
    fn slept(&self) -> i64 {
        self.inner.slept
    }

    #[getter]
    fn awake(&self) -> i64 {
        self.inner.awake
    }
}

/// One brain. Each `plug` grows nerves and muscles for that body and joins them to the same
/// core, so learning in one body carries to the others.
#[pyclass(unsendable)]
pub struct Mind {
    cfg: BrainConfig,
    cores: Cores,
}

#[pymethods]
impl Mind {
    #[new]
    fn new(cfg: &Bound<'_, PyDict>) -> PyResult<Self> {
        Ok(Mind {
            cfg: brain_config(cfg)?,
            cores: Cores::default(),
        })
    }

    #[pyo3(signature = (size, kind, intero, actions, action_kind, seed))]
    fn plug(
        &mut self,
        size: usize,
        kind: String,
        intero: usize,
        actions: usize,
        action_kind: String,
        seed: u64,
    ) -> Body {
        let nerves = Nerves { size, kind, intero };
        let muscles = Muscles {
            size: actions,
            kind: action_kind,
        };
        let inner = Inner::new(
            &nerves,
            &muscles,
            seed,
            self.cfg.clone(),
            self.cores.clone(),
        );
        let mut cores = inner.cores();
        if cores.weighing.is_none() {
            cores.weighing = self.cores.weighing.clone();
        }
        self.cores = cores;
        Body { inner }
    }
}

#[pymodule]
fn bib3_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Cortex>()?;
    m.add_class::<Mind>()?;
    m.add_class::<Body>()?;
    Ok(())
}
