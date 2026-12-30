//! Python bindings for the native tensor engine.
extern crate self as audivane_protocol;
pub mod model;
pub use model as ipc;

pub mod native {
    pub mod kernels;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    mod wasm;
    #[cfg(target_arch = "x86_64")]
    mod x86;
}

// The DSP model catalog also uses this module's bundle_info re-export.
#[allow(dead_code, unused_imports)]
mod tensor;

use model::{Stage1Engine, StemsLayout};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use tensor::{HOP, TensorEngine};

fn read_model(path: &Path, limit: u64) -> PyResult<Vec<u8>> {
    let mut bytes = Vec::new();
    let file = File::open(path)
        .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
    file.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(PyValueError::new_err(format!(
            "{} is too large",
            path.display()
        )));
    }
    Ok(bytes)
}

#[pyclass(module = "audivane_stems._native")]
struct Engine {
    net: TensorEngine,
    layout: StemsLayout,
}

#[pymethods]
impl Engine {
    #[new]
    fn new(model: PathBuf, stems: usize) -> PyResult<Self> {
        let layout = match stems {
            4 => StemsLayout::Four,
            6 => StemsLayout::Six,
            _ => return Err(PyValueError::new_err("stems must be 4 or 6")),
        };
        let directory = read_model(&model.join("model.json"), tensor::MAX_DIRECTORY)?;
        let weights = read_model(&model.join("weights.bin"), tensor::MAX_PAYLOAD)?;
        let mut net = TensorEngine::load(&directory, &weights).map_err(PyValueError::new_err)?;
        net.configure_layout(layout)
            .map_err(PyValueError::new_err)?;
        Ok(Self { net, layout })
    }

    #[getter]
    fn names(&self) -> Vec<&'static str> {
        self.layout.stems().to_vec()
    }

    #[getter]
    fn alignment(&self) -> usize {
        self.net.alignment()
    }

    fn reset(&mut self) {
        self.net.reset();
    }

    // Flattened planar hops in, flattened (hop, stem, channel, sample) out.
    fn process<'py>(
        &mut self,
        py: Python<'py>,
        audio: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let samples = audio.as_slice()?.to_vec();
        if samples.is_empty() || !samples.len().is_multiple_of(2 * HOP) {
            return Err(PyValueError::new_err("expected complete stereo hops"));
        }
        let output = py
            .detach(|| {
                let n = self.net.stems();
                let batch = self.net.max_batch() * 2 * HOP;
                let mut out = vec![0.; samples.len() * n];
                for (x, y) in samples.chunks(batch).zip(out.chunks_mut(batch * n)) {
                    self.net.step_batch(x, y)?;
                }
                Ok::<_, String>(out)
            })
            .map_err(PyValueError::new_err)?;
        Ok(output.into_pyarray(py))
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("HOP", HOP)?;
    module.add_class::<Engine>()
}
