//! The subset of the host contract used by the tensor engine.

pub const MAX_BATCH: usize = 8;

pub enum StemsEngineKind {
    Native,
}

pub enum StemsPrecision {
    Full,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum StemsLayout {
    Four,
    Six,
}

impl StemsLayout {
    pub fn stems(self) -> &'static [&'static str] {
        match self {
            Self::Four => &["drums", "bass", "vocals", "other"],
            Self::Six => &["drums", "bass", "vocals", "guitar", "piano", "other"],
        }
    }
}

pub struct EngineInfo {
    pub kind: StemsEngineKind,
    pub precision: StemsPrecision,
    pub threads: usize,
}

pub trait Stage1Engine {
    fn step(&mut self, input: &[f32], out: &mut [f32]) -> Result<(), String>;
    fn configure_layout(&mut self, layout: StemsLayout) -> Result<(), String>;
    fn max_batch(&self) -> usize;
    fn step_batch(&mut self, input: &[f32], out: &mut [f32]) -> Result<(), String>;
    fn reset(&mut self);
    fn threads(&self) -> usize;
    fn describe(&self) -> EngineInfo;
}
