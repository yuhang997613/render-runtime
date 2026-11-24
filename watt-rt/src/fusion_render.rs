use crate::tensor::XorShift64;

/// 将波长 (380-780nm) 映射到 RGB 颜色
fn wavelength_to_rgb(wl: f32) -> (f32, f32, f32) {
    let r: f32;
    let g: f32;
    let b: f32;
    if wl < 440.0 {
        r = -(wl - 440.0) / 60.0;
        g = 0.0;
        b = 1.0;
    } else if wl < 490.0 {
        r = 0.0;
        g = (wl - 440.0) / 50.0;
        b = 1.0;
    } else if wl < 510.0 {
        r = 0.0;
        g = 1.0;
        b = -(wl - 510.0) / 20.0;
    } else if wl < 580.0 {
        r = (wl - 510.0) / 70.0;
        g = 1.0;
        b = 0.0;
    } else if wl < 645.0 {
        r = 1.0;
        g = -(wl - 645.0) / 65.0;
        b = 0.0;
    } else {
        r = 1.0;
        g = 0.0;
        b = 0.0;
    }
    // 强度衰减
    let factor = if wl < 420.0 {
        0.3 + 0.7 * (wl - 380.0) / 40.0
    } else if wl > 700.0 {
        0.3 + 0.7 * (780.0 - wl) / 80.0
    } else {
        1.0
    };
    (r * factor, g * factor, b * factor)
}

#[derive(Debug, Clone)]
pub struct HeatWaveState {
    pub heat: [f32; 3],
    pub wave_phase: f32,
    pub wave_amplitude: f32,
    pub wave_coherence: f32,
    pub bayesian_prior: f32,
    pub crane_attention: f32,
    pub wavelength: f32,
    pub temperature_k: f32,
    pub interference_term: f32,
    pub ray_depth: u32,
}

impl Default for HeatWaveState {
    fn default() -> Self {
        Self {
            heat: [0.0; 3],
            wave_phase: 0.0,
            wave_amplitude: 0.0,
            wave_coherence: 0.5,
            bayesian_prior: 0.5,
            crane_attention: 0.0,
            wavelength: 550.0,
            temperature_k: 300.0,
            interference_term: 0.0,
            ray_depth: 0,
        }
    }
}

impl HeatWaveState {
    pub fn blend_luminance(&self, alpha: f32) -> f32 {
        let wave_lum = self.wave_amplitude * self.wave_coherence;
        let heat_lum = (self.heat[0] + self.heat[1] + self.heat[2]) / 3.0;
        alpha * wave_lum + (1.0 - alpha) * heat_lum
    }

    pub fn apply_bayesian_update(&mut self, observed: f32, prior_weight: f32) {
        let posterior = prior_weight * self.bayesian_prior + (1.0 - prior_weight) * observed;
        self.bayesian_prior = posterior.clamp(0.0, 1.0);
        self.wave_coherence *= 0.5 + 0.5 * self.bayesian_prior;
    }

    pub fn apply_crane_focus(&mut self, attention: f32, boost: f32) {
        self.crane_attention = attention;
        self.wave_amplitude *= 1.0 + (boost - 1.0) * attention;
        for c in &mut self.heat {
            *c *= 1.0 + (boost - 1.0) * attention * 0.5;
        }
    }

    pub fn compute_interference(&mut self, other: &HeatWaveState) -> f32 {
        let dphase = (self.wave_phase - other.wave_phase).abs();
        let coherence_product = self.wave_coherence * other.wave_coherence;
        self.interference_term = coherence_product * (dphase * 2.0 * std::f32::consts::PI).cos();
        self.interference_term
    }

    pub fn heat_radiance(&self) -> [f32; 3] {
        let wave_factor = self.wave_amplitude * self.wave_coherence;
        let interf = self.interference_term * 0.3;
        [
            self.heat[0] * (0.7 + 0.3 * wave_factor + interf),
            self.heat[1] * (0.7 + 0.3 * wave_factor + interf * 0.8),
            self.heat[2] * (0.7 + 0.3 * wave_factor + interf * 0.6),
        ]
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FusionMode {
    HeatOnly,
    WaveOnly,
    HeatWave,
    BayesianHeat,
    CraneGuided,
    FullFusion,
}

impl FusionMode {
    fn fusion_alpha(self) -> f32 {
        match self {
            FusionMode::HeatOnly => 0.0,
            FusionMode::WaveOnly => 1.0,
            FusionMode::HeatWave => 0.5,
            FusionMode::BayesianHeat => 0.3,
            FusionMode::CraneGuided => 0.4,
            FusionMode::FullFusion => 0.5,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FusionQuality {
    pub spp: u32,
    pub max_depth: u32,
    pub shadow_rays: u32,
    pub crane_weight: f32,
}

impl FusionQuality {
    pub fn draft() -> Self { Self { spp: 1, max_depth: 2, shadow_rays: 1, crane_weight: 0.3 } }
    pub fn low() -> Self { Self { spp: 4, max_depth: 4, shadow_rays: 2, crane_weight: 0.5 } }
    pub fn medium() -> Self { Self { spp: 16, max_depth: 8, shadow_rays: 4, crane_weight: 0.7 } }
    pub fn high() -> Self { Self { spp: 32, max_depth: 16, shadow_rays: 8, crane_weight: 0.9 } }
    pub fn ultra() -> Self { Self { spp: 64, max_depth: 32, shadow_rays: 16, crane_weight: 1.0 } }
}

#[derive(Debug, Clone)]
pub struct WaveFieldPattern {
    pub psi: Vec<f32>,
    pub phase: Vec<f32>,
    pub width: usize,
    pub height: usize,
}

impl WaveFieldPattern {
    pub fn generate(width: usize, height: usize, pattern_type: &str, seed: u64) -> Self {
        let n = width * height;
        let mut psi = vec![0.0f32; n];
        let mut rng = XorShift64::new(seed);

        for y in 0..height {
            for x in 0..width {
                let idx = y * width + x;
                let nx = x as f32 / width as f32;
                let ny = y as f32 / height as f32;
                psi[idx] = match pattern_type {
                    "gradient" => (nx + ny) * 0.5,
                    "radial" => {
                        let dx = nx - 0.5;
                        let dy = ny - 0.5;
                        ((dx * dx + dy * dy).sqrt() * 2.0).min(1.0)
                    }
                    "checker" => 0.5 + 0.5 * ((x / 4 + y / 4) % 2) as f32 * 2.0 - 0.5,
                    "sine_wave" => ((nx * 8.0 * std::f32::consts::PI).sin() * 0.5 + 0.5) *
                                  ((ny * 6.0 * std::f32::consts::PI).cos() * 0.5 + 0.5),
                    "noise" => rng.next_f32(),
                    "vortex" => {
                        let dx = nx - 0.5;
                        let dy = ny - 0.5;
                        let r = (dx * dx + dy * dy).sqrt();
                        let theta = dy.atan2(dx);
                        (r * 2.0).min(1.0) * ((theta * 4.0 + r * 10.0).sin() * 0.5 + 0.5)
                    }
                    "gaussian" => {
                        let dx = nx - 0.5;
                        let dy = ny - 0.5;
                        (-((dx * dx + dy * dy) * 8.0)).exp()
                    }
                    "wavelet" => {
                        let dx = nx - 0.5;
                        let dy = ny - 0.5;
                        let r = (dx * dx + dy * dy).sqrt().max(0.01);
                        ((r * 20.0).sin() / (r * 20.0)) * (-r * 8.0).exp() * 0.5 + 0.5
                    }
                    "string_vibration" => {
                        let t = seed as f32 * 0.001;
                        ((nx * 16.0 * std::f32::consts::PI - t).sin() * 0.5 + 0.5) *
                        ((ny * 12.0 * std::f32::consts::PI).cos() * 0.5 + 0.5)
                    }
                    "calabi_yau" => {
                        let dx = nx - 0.5;
                        let dy = ny - 0.5;
                        let r = (dx * dx + dy * dy).sqrt();
                        let theta = dy.atan2(dx);
                        let s1 = ((r * 12.0).sin() * (theta * 4.0).cos() * 0.5 + 0.5);
                        let s2 = ((r * 8.0).cos() * (theta * 6.0).sin() * 0.5 + 0.5);
                        (s1 * s2).sqrt()
                    }
                    "brane" => {
                        let dx = nx - 0.5;
                        let dy = ny - 0.5;
                        let dist = (dx * dx + dy * dy).sqrt();
                        let stripe = ((ny * 20.0 + seed as f32 * 0.01).sin() * 0.5 + 0.5);
                        let edge = (1.0 - dist * 2.0).max(0.0);
                        edge * stripe + (1.0 - edge) * 0.3
                    }
                    "quantum_state" => {
                        let t = seed as f32 * 0.001;
                        let dx = nx - 0.5;
                        let dy = ny - 0.5;
                        let r = (dx * dx + dy * dy).sqrt();
                        let g1 = (-r * r * 16.0).exp() * ((t + r * 8.0).sin() * 0.5 + 0.5);
                        let g2 = (-((nx - 0.25) * (nx - 0.25) + (ny - 0.3) * (ny - 0.3)) * 12.0).exp();
                        let g3 = (-((nx - 0.75) * (nx - 0.75) + (ny - 0.7) * (ny - 0.7)) * 12.0).exp();
                        (g1 + g2 + g3).min(1.0)
                    }
                    _ => 0.5,
                };
            }
        }

        let mut phase = vec![0.0f32; n];
        for (i, p) in psi.iter().enumerate() {
            phase[i] = (p * 2.0 * std::f32::consts::PI + i as f32 * 0.01).sin();
        }

        Self { psi, phase, width, height }
    }

    pub fn gaussian_smooth(&mut self, radius: usize) {
        let w = self.width;
        let h = self.height;
        let mut new_psi = vec![0.0f32; w * h];
        let sigma = radius as f32 * 0.75;
        let sigma2 = sigma * sigma;
        for y in 0..h {
            for x in 0..w {
                let mut weight_sum = 0.0f32;
                let mut val = 0.0f32;
                for dy in -(radius as i32)..=radius as i32 {
                    for dx in -(radius as i32)..=radius as i32 {
                        let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                        let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                        let dist2 = (dx * dx + dy * dy) as f32;
                        let wt = (-dist2 / (2.0 * sigma2)).exp();
                        val += wt * self.psi[ny * w + nx];
                        weight_sum += wt;
                    }
                }
                new_psi[y * w + x] = val / weight_sum.max(1e-8);
            }
        }
        self.psi = new_psi;
        for (i, p) in self.psi.iter().enumerate() {
            self.phase[i] = (p * 2.0 * std::f32::consts::PI + i as f32 * 0.01).sin();
        }
    }

    pub fn get_at(&self, x: usize, y: usize) -> (f32, f32) {
        if x >= self.width || y >= self.height {
            return (0.5, 0.0);
        }
        let idx = y * self.width + x;
        (self.psi[idx], self.phase[idx])
    }
}

#[derive(Debug, Clone)]
pub struct HeatWaveTracer {
    pub mode: FusionMode,
    pub quality: FusionQuality,
    pub width: usize,
    pub height: usize,
    pub heat_buffer: Vec<[f32; 3]>,
    pub wave_buffer: Vec<[f32; 3]>,
    pub coherence_buffer: Vec<f32>,
    pub fusion_buffer: Vec<[f32; 3]>,
    pub attention_map: Option<Vec<f32>>,
    pub stats: TracerStats,
}

#[derive(Debug, Clone, Default)]
pub struct TracerStats {
    pub total_rays: u64,
    pub total_hits: u64,
    pub total_bounces: u64,
    pub misses: u64,
    pub interference_events: u64,
    pub bayesian_updates: u64,
    pub crane_guided_bounces: u64,
    pub trace_time_us: f32,
}

impl HeatWaveTracer {
    pub fn new(width: usize, height: usize, mode: FusionMode, quality: FusionQuality) -> Self {
        let n = width * height;
        Self {
            mode, quality, width, height,
            heat_buffer: vec![[0.0; 3]; n],
            wave_buffer: vec![[0.0; 3]; n],
            coherence_buffer: vec![0.0f32; n],
            fusion_buffer: vec![[0.0; 3]; n],
            attention_map: None,
            stats: TracerStats::default(),
        }
    }

    pub fn set_attention_map(&mut self, attention: Vec<f32>) {
        self.attention_map = Some(attention);
    }

    fn get_attention(&self, x: usize, y: usize) -> f32 {
        if let Some(ref am) = self.attention_map {
            let ay = ((y as f32 / self.height as f32) * (am.len() as f32).sqrt()).floor() as usize;
            let ax = ((x as f32 / self.width as f32) * (am.len() as f32).sqrt()).floor() as usize;
            let dim = (am.len() as f32).sqrt() as usize;
            let idx = (ay * dim + ax).min(am.len() - 1);
            am[idx]
        } else {
            0.5
        }
    }

    pub fn trace_pixel(&mut self, x: usize, y: usize, wave_field: &WaveFieldPattern) -> HeatWaveState {
        let mut hw = HeatWaveState::default();
        let (psi_val, phase_val) = wave_field.get_at(x, y);

        let lum = psi_val.max(0.02); // 最小亮度 2%，避免完全黑色
        // 基于波长映射到 RGB，不同 psi 值产生不同色调
        let wavelength = 380.0 + 400.0 * psi_val;
        let (wr, wg, wb) = wavelength_to_rgb(wavelength);
        hw.heat = [lum * wr, lum * wg, lum * wb];
        hw.wave_phase = phase_val;
        hw.wave_amplitude = psi_val;
        hw.wave_coherence = 0.5 + 0.5 * phase_val.abs();
        hw.bayesian_prior = psi_val;
        hw.crane_attention = self.get_attention(x, y);
        hw.wavelength = wavelength;
        hw.temperature_k = 300.0 + 5000.0 * psi_val;

        self.stats.total_rays += 1;
        self.stats.total_hits += 1;

        if self.mode == FusionMode::CraneGuided || self.mode == FusionMode::FullFusion {
            hw.apply_crane_focus(hw.crane_attention, 1.0 + self.quality.crane_weight);
            self.stats.crane_guided_bounces += 1;
        }

        if self.mode == FusionMode::BayesianHeat || self.mode == FusionMode::FullFusion {
            hw.apply_bayesian_update(psi_val, 0.3);
            self.stats.bayesian_updates += 1;
        }

        for bounce in 0..self.quality.max_depth {
            hw.ray_depth = bounce;
            hw.wave_coherence *= 0.85;
            hw.wave_phase = (hw.wave_phase + 0.1 * ((x + y + bounce as usize) as f32 * 0.01).sin()) % 1.0;

            let wave_factor = hw.wave_amplitude * hw.wave_coherence;
            let bounce_f = bounce as f32;
            let bounce_light = 0.1 * (-bounce_f * 0.5).exp();
            for c in &mut hw.heat {
                *c += bounce_light * wave_factor;
            }
            self.stats.total_bounces += 1;
        }

        let parent = hw.clone();
        hw.compute_interference(&parent);
        self.stats.interference_events += 1;

        hw
    }

    pub fn render(&mut self, wave_field: &WaveFieldPattern) {
        use std::time::Instant;
        let t0 = Instant::now();
        let spp = self.quality.spp as usize;
        let n = self.width * self.height;

        // 重置 buffer，避免多次调用累加
        for i in 0..n {
            self.heat_buffer[i] = [0.0; 3];
            self.wave_buffer[i] = [0.0; 3];
            self.coherence_buffer[i] = 0.0;
        }
        self.stats = TracerStats::default();

        for _s in 0..spp {
            for y in 0..self.height {
                for x in 0..self.width {
                    let idx = y * self.width + x;
                    let hw = self.trace_pixel(x, y, wave_field);
                    let radiance = hw.heat_radiance();
                    for c in 0..3 {
                        self.heat_buffer[idx][c] += radiance[c] / spp as f32;
                        self.wave_buffer[idx][c] += hw.wave_amplitude * hw.wave_coherence / spp as f32;
                    }
                    self.coherence_buffer[idx] += hw.wave_coherence / spp as f32;
                }
            }
        }

        let alpha = self.mode.fusion_alpha();
        for idx in 0..n {
            let coh = self.coherence_buffer[idx];
            for c in 0..3 {
                let wave_val = self.wave_buffer[idx][c] * coh;
                self.fusion_buffer[idx][c] = alpha * wave_val + (1.0 - alpha) * self.heat_buffer[idx][c];
                self.fusion_buffer[idx][c] = self.fusion_buffer[idx][c].clamp(0.0, 2.0);
            }
        }

        self.stats.trace_time_us = t0.elapsed().as_micros() as f32;
    }

    pub fn to_psi(&self) -> Vec<f32> {
        self.fusion_buffer.iter().map(|c| (c[0] + c[1] + c[2]) / 3.0).collect()
    }
}

pub fn run_fusion_bench(width: usize, height: usize) {
        let wf = WaveFieldPattern::generate(width, height, "gradient", 42);

        let modes = [
            ("Heat Only", FusionMode::HeatOnly),
            ("Wave Only", FusionMode::WaveOnly),
            ("Heat+Wave", FusionMode::HeatWave),
            ("Bayesian Heat", FusionMode::BayesianHeat),
            ("Crane Guided", FusionMode::CraneGuided),
            ("Full Fusion", FusionMode::FullFusion),
        ];

        println!("--- Fusion Mode Comparison ({}x{}, DRAFT) ---", width, height);
        println!("  {:20} {:>10} {:>10} {:>10} {:>12}",
                 "Mode", "Time(ms)", "Rays", "MRays/s", "Energy_uJ");
        println!("  {}", "-".repeat(66));
        for (name, mode) in &modes {
            let mut tracer = HeatWaveTracer::new(width, height, *mode, FusionQuality::draft());
            let mut attn = vec![0.5f32; 64];
            for (i, a) in attn.iter_mut().enumerate() {
                *a = (i as f32 * 0.1).sin() * 0.5 + 0.5;
            }
            tracer.set_attention_map(attn);
            tracer.render(&wf);
            let ms = tracer.stats.trace_time_us as f64 / 1000.0;
            let mrays = tracer.stats.total_rays as f64 / 1_000_000.0;
            let mrays_s = if ms > 0.0 { mrays / (ms / 1000.0) } else { 0.0 };
            let energy_uj = tracer.stats.total_rays as f64 * 0.001;
            let rays_u64 = tracer.stats.total_rays;
            println!("  {:20} {:10.3} {:10} {:10.3} {:12.4}",
                     name, ms, rays_u64, mrays_s, energy_uj);
        }
    }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wavefield_generate() {
        let wf = WaveFieldPattern::generate(16, 16, "gradient", 42);
        assert_eq!(wf.psi.len(), 256);
        assert!(wf.psi[0] >= 0.0 && wf.psi[0] <= 1.0);
    }

    #[test]
    fn test_heatwave_state() {
        let mut hw = HeatWaveState::default();
        hw.wave_amplitude = 0.5;
        hw.apply_bayesian_update(0.8, 0.5);
        assert!(hw.bayesian_prior > 0.5);
        let amp_before = hw.wave_amplitude;
        hw.apply_crane_focus(0.9, 1.5);
        assert!(hw.wave_amplitude > amp_before);
    }

    #[test]
    fn test_fusion_render() {
        let wf = WaveFieldPattern::generate(8, 8, "sine_wave", 42);
        let mut tracer = HeatWaveTracer::new(8, 8, FusionMode::FullFusion, FusionQuality::draft());
        tracer.render(&wf);
        assert!(tracer.stats.total_rays > 0);
        assert!(tracer.stats.trace_time_us > 0.0);
        assert_eq!(tracer.fusion_buffer.len(), 64);
    }

    #[test]
    fn test_interference() {
        let mut a = HeatWaveState::default();
        a.wave_phase = 0.0;
        a.wave_coherence = 1.0;
        a.wave_amplitude = 1.0;
        let mut b = HeatWaveState::default();
        b.wave_phase = 0.0;
        b.wave_coherence = 1.0;
        let interf = a.compute_interference(&b);
        assert!((interf - 1.0).abs() < 0.1);
    }
}
