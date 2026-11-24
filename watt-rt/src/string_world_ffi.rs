use crate::fusion_render::{HeatWaveTracer, FusionMode, FusionQuality, WaveFieldPattern};
use std::ptr;
use std::slice;

#[repr(C)]
#[derive(Debug)]
pub struct StringWorldConfig {
    pub width: usize,
    pub height: usize,
    pub mode: u32,
    pub n_modes: usize,
    pub string_tension: f32,
    pub camera_angle: f32,
    pub zoom: f32,
}

#[repr(C)]
#[derive(Debug)]
pub struct RenderResult {
    pub psi: *mut f32,
    pub phase: *mut f32,
    pub rgb: *mut u8,
    pub size: usize,
}

#[repr(C)]
#[derive(Debug)]
pub struct RenderStats {
    pub total_rays: u64,
    pub trace_time_us: f32,
    pub interference_events: u64,
    pub bayesian_updates: u64,
    pub energy: f32,
}

#[no_mangle]
pub extern "C" fn string_world_create(config: *const StringWorldConfig) -> *mut HeatWaveTracer {
    if config.is_null() {
        return ptr::null_mut();
    }

    unsafe {
        let cfg = &*config;
        let fusion_mode = match cfg.mode {
            0 => FusionMode::HeatOnly,
            1 => FusionMode::WaveOnly,
            2 => FusionMode::HeatWave,
            3 => FusionMode::BayesianHeat,
            4 => FusionMode::CraneGuided,
            _ => FusionMode::FullFusion,
        };
        let quality = FusionQuality::draft();
        let tracer = Box::new(HeatWaveTracer::new(cfg.width, cfg.height, fusion_mode, quality));
        Box::into_raw(tracer)
    }
}

#[no_mangle]
pub extern "C" fn string_world_destroy(tracer: *mut HeatWaveTracer) {
    if !tracer.is_null() {
        unsafe { Box::from_raw(tracer); }
    }
}

#[no_mangle]
pub extern "C" fn string_world_render(
    tracer: *mut HeatWaveTracer,
    input_psi: *const f32,
    input_phase: *const f32,
    input_size: usize,
    result: *mut RenderResult,
    stats: *mut RenderStats,
) -> i32 {
    if tracer.is_null() || input_psi.is_null() || input_phase.is_null() || result.is_null() {
        return -1;
    }

    unsafe {
        let tracer_ref = &mut *tracer;
        let psi_slice = slice::from_raw_parts(input_psi, input_size);
        let phase_slice = slice::from_raw_parts(input_phase, input_size);

        let mut wf = WaveFieldPattern {
            psi: psi_slice.to_vec(),
            phase: phase_slice.to_vec(),
            width: tracer_ref.width,
            height: tracer_ref.height,
        };

        tracer_ref.render(&wf);

        let n = tracer_ref.width * tracer_ref.height;

        let psi_buf = Vec::from_iter(tracer_ref.fusion_buffer.iter().map(|c| (c[0] + c[1] + c[2]) / 3.0));
        let phase_buf: Vec<f32> = tracer_ref.coherence_buffer.iter().map(|c| *c * 2.0 - 1.0).collect();

        let psi_ptr = Box::<[f32]>::into_raw(psi_buf.into_boxed_slice()) as *mut f32;
        let phase_ptr = Box::<[f32]>::into_raw(phase_buf.into_boxed_slice()) as *mut f32;

        let mut rgb_buf: Vec<u8> = Vec::with_capacity(n * 3);
        for c in &tracer_ref.fusion_buffer {
            // 曝光补偿 + Reinhard tone mapping + gamma 校正
            let exposure = 1.5;
            let r_hdr = c[0].max(0.0) * exposure;
            let g_hdr = c[1].max(0.0) * exposure;
            let b_hdr = c[2].max(0.0) * exposure;
            let r_tonemapped = r_hdr / (1.0 + r_hdr);
            let g_tonemapped = g_hdr / (1.0 + g_hdr);
            let b_tonemapped = b_hdr / (1.0 + b_hdr);
            // gamma 2.2 校正，提亮暗部
            let r = (r_tonemapped.powf(1.0 / 2.2) * 255.0) as u8;
            let g = (g_tonemapped.powf(1.0 / 2.2) * 255.0) as u8;
            let b = (b_tonemapped.powf(1.0 / 2.2) * 255.0) as u8;
            rgb_buf.push(r);
            rgb_buf.push(g);
            rgb_buf.push(b);
        }
        let rgb_ptr = Box::<[u8]>::into_raw(rgb_buf.into_boxed_slice()) as *mut u8;

        (*result).psi = psi_ptr;
        (*result).phase = phase_ptr;
        (*result).rgb = rgb_ptr;
        (*result).size = n;

        if !stats.is_null() {
            (*stats).total_rays = tracer_ref.stats.total_rays;
            (*stats).trace_time_us = tracer_ref.stats.trace_time_us;
            (*stats).interference_events = tracer_ref.stats.interference_events;
            (*stats).bayesian_updates = tracer_ref.stats.bayesian_updates;
            (*stats).energy = tracer_ref.to_psi().iter().map(|x| x * x).sum::<f32>();
        }

        0
    }
}

#[no_mangle]
pub extern "C" fn string_world_free_result(result: *mut RenderResult) {
    if result.is_null() {
        return;
    }
    unsafe {
        let r = &*result;
        if !r.psi.is_null() {
            let _ = Vec::from_raw_parts(r.psi, r.size, r.size);
        }
        if !r.phase.is_null() {
            let _ = Vec::from_raw_parts(r.phase, r.size, r.size);
        }
        if !r.rgb.is_null() {
            let _ = Vec::from_raw_parts(r.rgb, r.size * 3, r.size * 3);
        }
    }
}

#[no_mangle]
pub extern "C" fn string_world_generate_wavefield(
    width: usize,
    height: usize,
    pattern_type: i32,
    seed: u64,
    psi_out: *mut f32,
    phase_out: *mut f32,
) -> i32 {
    if psi_out.is_null() || phase_out.is_null() {
        return -1;
    }

    let pattern_name = match pattern_type {
        0 => "gradient",
        1 => "radial",
        2 => "checker",
        3 => "sine_wave",
        4 => "noise",
        5 => "vortex",
        6 => "gaussian",
        7 => "wavelet",
        8 => "string_vibration",
        9 => "calabi_yau",
        10 => "brane",
        11 => "quantum_state",
        _ => "noise",
    };

    let wf = WaveFieldPattern::generate(width, height, pattern_name, seed);

    unsafe {
        let psi_slice = slice::from_raw_parts_mut(psi_out, wf.psi.len());
        let phase_slice = slice::from_raw_parts_mut(phase_out, wf.phase.len());
        psi_slice.copy_from_slice(&wf.psi);
        phase_slice.copy_from_slice(&wf.phase);
    }

    0
}

#[no_mangle]
pub extern "C" fn string_world_fusion_modes_count() -> u32 {
    6
}

#[no_mangle]
pub extern "C" fn string_world_benchmark(
    width: usize,
    height: usize,
    iterations: usize,
    times_ms: *mut f64,
) -> i32 {
    if times_ms.is_null() {
        return -1;
    }

    let wf = WaveFieldPattern::generate(width, height, "sine_wave", 42);
    let modes = [
        FusionMode::HeatOnly,
        FusionMode::WaveOnly,
        FusionMode::HeatWave,
        FusionMode::BayesianHeat,
        FusionMode::CraneGuided,
        FusionMode::FullFusion,
    ];

    unsafe {
        for (i, mode) in modes.iter().enumerate() {
            if i >= iterations {
                break;
            }
            let mut tracer = HeatWaveTracer::new(width, height, *mode, FusionQuality::draft());
            let start = std::time::Instant::now();
            tracer.render(&wf);
            times_ms.add(i).write(start.elapsed().as_secs_f64() * 1000.0);
        }
    }

    0
}