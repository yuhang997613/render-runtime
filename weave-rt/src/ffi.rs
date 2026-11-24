use crate::{WeaveDevice, DeviceConfig, QisProgram, ExecResult, LlmScheduler, LlmConfig, LlmInput, LlmOutput};
use std::ptr;

#[no_mangle]
pub extern "C" fn weave_device_create() -> *mut WeaveDevice {
    let config = DeviceConfig::default();
    let device = Box::new(WeaveDevice::new(config));
    Box::into_raw(device)
}

#[no_mangle]
pub extern "C" fn weave_device_destroy(device: *mut WeaveDevice) {
    if !device.is_null() {
        unsafe { Box::from_raw(device); }
    }
}

#[no_mangle]
pub extern "C" fn weave_qis_load(
    device: *mut WeaveDevice,
    binary: *const u8,
    binary_len: usize,
) -> *mut QisProgram {
    if device.is_null() || binary.is_null() {
        return ptr::null_mut();
    }

    unsafe {
        let device_ref = &*device;
        let binary_slice = std::slice::from_raw_parts(binary, binary_len);
        match device_ref.load_qis_program(binary_slice) {
            Ok(program) => Box::into_raw(Box::new(program)),
            Err(_) => ptr::null_mut(),
        }
    }
}

#[no_mangle]
pub extern "C" fn weave_qis_execute(
    device: *mut WeaveDevice,
    program: *mut QisProgram,
    inputs: *const f32,
    input_len: usize,
    outputs: *mut f32,
    output_len: usize,
) -> i32 {
    if device.is_null() || program.is_null() || inputs.is_null() || outputs.is_null() {
        return -1;
    }

    unsafe {
        let device_ref = &mut *device;
        let program_ref = &*program;
        let input_slice = std::slice::from_raw_parts(inputs, input_len);
        let output_slice = std::slice::from_raw_parts_mut(outputs, output_len);

        let float_inputs: Vec<(u8, f64)> = input_slice
            .iter()
            .enumerate()
            .take(16)
            .map(|(i, &v)| (i as u8, v as f64))
            .collect();

        match device_ref.execute_qis_with_inputs(program_ref, &float_inputs) {
            Ok(result) => {
                for (i, &val) in result.final_regs.iter().enumerate() {
                    if i < output_len {
                        output_slice[i] = val as f32;
                    }
                }
                0
            }
            Err(_) => -1,
        }
    }
}

#[no_mangle]
pub extern "C" fn weave_qis_unload(
    _device: *mut WeaveDevice,
    program: *mut QisProgram,
) {
    if !program.is_null() {
        unsafe { Box::from_raw(program); }
    }
}

#[no_mangle]
pub extern "C" fn weave_llm_scheduler_create(
    vocab_size: usize,
    dim: usize,
    n_layers: usize,
    n_heads: usize,
    max_seq_len: usize,
) -> *mut LlmScheduler {
    let config = LlmConfig {
        vocab_size,
        dim,
        n_layers,
        n_heads,
        max_seq_len,
        rope_freq_base: 10000.0,
    };

    let memory_manager = crate::memory::MemoryManager::new(64.0);
    let pcu_array = crate::pcu::PcuArray::new(256, 256);
    let noc = crate::noc::NocScheduler::new(256, 256);

    let scheduler = Box::new(LlmScheduler::new(config, memory_manager, pcu_array, noc));
    Box::into_raw(scheduler)
}

#[no_mangle]
pub extern "C" fn weave_llm_scheduler_destroy(scheduler: *mut LlmScheduler) {
    if !scheduler.is_null() {
        unsafe { Box::from_raw(scheduler); }
    }
}

#[no_mangle]
pub extern "C" fn weave_llm_prefill(
    scheduler: *mut LlmScheduler,
    tokens: *const u32,
    token_count: usize,
    logits: *mut f32,
    logits_len: usize,
) -> i32 {
    if scheduler.is_null() || tokens.is_null() || logits.is_null() {
        return -1;
    }

    unsafe {
        let scheduler_ref = &mut *scheduler;
        let tokens_slice = std::slice::from_raw_parts(tokens, token_count);

        let input = LlmInput {
            tokens: tokens_slice.to_vec(),
            input_positions: (0..token_count as u32).collect(),
        };

        match scheduler_ref.prefill(&input) {
            Ok(output) => {
                let logits_slice = std::slice::from_raw_parts_mut(logits, logits_len);
                for (i, &val) in output.logits.iter().enumerate() {
                    if i < logits_len {
                        logits_slice[i] = val;
                    }
                }
                0
            }
            Err(_) => -1,
        }
    }
}

#[no_mangle]
pub extern "C" fn weave_llm_decode(
    scheduler: *mut LlmScheduler,
    prev_token: u32,
    position: usize,
    logits: *mut f32,
    logits_len: usize,
) -> i32 {
    if scheduler.is_null() || logits.is_null() {
        return -1;
    }

    unsafe {
        let scheduler_ref = &mut *scheduler;

        match scheduler_ref.decode(prev_token, position) {
            Ok(output) => {
                let logits_slice = std::slice::from_raw_parts_mut(logits, logits_len);
                for (i, &val) in output.logits.iter().enumerate() {
                    if i < logits_len {
                        logits_slice[i] = val;
                    }
                }
                0
            }
            Err(_) => -1,
        }
    }
}

#[no_mangle]
pub extern "C" fn weave_llm_generate(
    scheduler: *mut LlmScheduler,
    prompt: *const u32,
    prompt_len: usize,
    max_new_tokens: usize,
    temperature: f32,
    output_tokens: *mut u32,
    output_len: usize,
) -> i32 {
    if scheduler.is_null() || prompt.is_null() || output_tokens.is_null() {
        return -1;
    }

    unsafe {
        let scheduler_ref = &mut *scheduler;
        let prompt_slice = std::slice::from_raw_parts(prompt, prompt_len);

        match scheduler_ref.generate(prompt_slice, max_new_tokens, temperature) {
            Ok(tokens) => {
                let output_slice = std::slice::from_raw_parts_mut(output_tokens, output_len);
                let copy_len = tokens.len().min(output_len);
                output_slice[..copy_len].copy_from_slice(&tokens[..copy_len]);
                tokens.len() as i32
            }
            Err(_) => -1,
        }
    }
}