//! One separator per Web Worker. The host copies data through exported
//! buffers and never supplies a raw pointer to Rust.
extern crate self as audivane_protocol;
#[path = "../../src/model.rs"]
pub mod model;
pub use model as ipc;
pub mod native;

#[allow(dead_code, unused_imports)]
#[path = "../../src/tensor/mod.rs"]
mod tensor;

use model::{Stage1Engine, StemsLayout};
use std::cell::RefCell;
use std::ptr;
use tensor::{HOP, MAX_DIRECTORY, MAX_PAYLOAD, TensorEngine};

const HOPS: usize = 32;
const STEREO: usize = 2 * HOP;
const SIX: usize = 6 * STEREO;

enum Session {
    Empty,
    Reserved {
        model: Vec<u8>,
        weights: Vec<u8>,
    },
    Ready {
        engine: Box<TensorEngine>,
        input: Vec<f32>,
        output: Vec<f32>,
    },
}

thread_local! {
    static SESSION: RefCell<Session> = const { RefCell::new(Session::Empty) };
}

#[unsafe(no_mangle)]
pub extern "C" fn reserve(model_len: usize, weights_len: usize) -> u32 {
    SESSION.set(Session::Empty);
    if !(1..=MAX_DIRECTORY as usize).contains(&model_len)
        || !(1..=MAX_PAYLOAD as usize).contains(&weights_len)
    {
        return 0;
    }
    SESSION.set(Session::Reserved {
        model: vec![0; model_len],
        weights: vec![0; weights_len],
    });
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn model_ptr() -> *mut u8 {
    SESSION.with_borrow_mut(|state| match state {
        Session::Reserved { model, .. } => model.as_mut_ptr(),
        _ => ptr::null_mut(),
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn weights_ptr() -> *mut u8 {
    SESSION.with_borrow_mut(|state| match state {
        Session::Reserved { weights, .. } => weights.as_mut_ptr(),
        _ => ptr::null_mut(),
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn load() -> u32 {
    let Session::Reserved { model, weights } = SESSION.replace(Session::Empty) else {
        return 0;
    };
    let Ok(mut engine) = TensorEngine::load(&model, &weights) else {
        return 0;
    };
    if engine.configure_layout(StemsLayout::Six).is_err() {
        return 0;
    }
    SESSION.set(Session::Ready {
        engine: Box::new(engine),
        input: vec![0.; HOPS * STEREO],
        output: vec![0.; HOPS * SIX],
    });
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn alignment() -> usize {
    SESSION.with_borrow(|state| match state {
        Session::Ready { engine, .. } => engine.alignment(),
        _ => 0,
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn input_ptr() -> *mut f32 {
    SESSION.with_borrow_mut(|state| match state {
        Session::Ready { input, .. } => input.as_mut_ptr(),
        _ => ptr::null_mut(),
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn output_ptr() -> *const f32 {
    SESSION.with_borrow(|state| match state {
        Session::Ready { output, .. } => output.as_ptr(),
        _ => ptr::null(),
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn process(hops: usize) -> u32 {
    if !(1..=HOPS).contains(&hops) {
        return 0;
    }
    SESSION.with_borrow_mut(|state| {
        let Session::Ready {
            engine,
            input,
            output,
        } = state
        else {
            return 0;
        };
        // Validate before the first sub-batch can advance the history.
        let samples = &input[..hops * STEREO];
        if !samples.iter().all(|x| x.is_finite()) {
            return 0;
        }
        let batch = engine.max_batch();
        let chunks = samples.chunks(batch * STEREO);
        for (x, y) in chunks.zip(output[..hops * SIX].chunks_mut(batch * SIX)) {
            if engine.step_batch(x, y).is_err() {
                output.fill(0.);
                engine.reset();
                return 0;
            }
        }
        1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn reset() {
    SESSION.with_borrow_mut(|state| {
        if let Session::Ready {
            engine,
            input,
            output,
        } = state
        {
            engine.reset();
            input.fill(0.);
            output.fill(0.);
        }
    });
}
