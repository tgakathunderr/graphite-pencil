//! Settings, mirroring `bib3.brain.BrainConfig` and the configs nested in it.

use crate::basal_ganglia::GangliaConfig;
use crate::cerebellum::CerebellumConfig;
use crate::forecast::ForecastConfig;
use crate::memory::MemoryConfig;
use crate::striatum::StriatumConfig;

#[derive(Clone, Debug)]
pub struct BrainConfig {
    pub hidden: Vec<usize>,
    pub ganglia: GangliaConfig,
    pub blind_curiosity: bool,
    pub memory: usize,
    pub forecast: ForecastConfig,
    pub held: MemoryConfig,
    pub habit: f64,
    pub lessons: usize,
    pub sleep: i64,
    pub dreams: usize,
    pub vivid: usize,
    pub thread: usize,
    pub foresight: f64,
    pub depth: usize,
    pub course: usize,
    pub paths: usize,
    pub beyond: f64,
    pub cerebellum: CerebellumConfig,
    pub striatum: StriatumConfig,
    pub vitals: bool,
    pub will: f64,
    pub vitality: f64,
    pub felt: usize,
}

impl Default for BrainConfig {
    fn default() -> Self {
        BrainConfig {
            hidden: vec![128, 128],
            ganglia: GangliaConfig::default(),
            blind_curiosity: false,
            memory: 4,
            forecast: ForecastConfig::default(),
            held: MemoryConfig::default(),
            habit: 3.0,
            lessons: 131_072,
            sleep: 2_000,
            dreams: 1_000,
            vivid: 1,
            thread: 1,
            foresight: 10.0,
            depth: 3,
            course: 20,
            paths: 64,
            beyond: 0.0,
            cerebellum: CerebellumConfig::default(),
            striatum: StriatumConfig::default(),
            vitals: true,
            will: 0.0,
            vitality: 0.0,
            felt: 4,
        }
    }
}

/// What a body senses: how many numbers, of what kind, and how many report its own state.
#[derive(Clone, Debug)]
pub struct Nerves {
    pub size: usize,
    pub kind: String,
    pub intero: usize,
}

/// What a body can do: how many actions or movements, and of what kind.
#[derive(Clone, Debug)]
pub struct Muscles {
    pub size: usize,
    pub kind: String,
}
