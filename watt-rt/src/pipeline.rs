use crate::bayesian_render::{AdaptiveRenderConfig, AdaptiveRenderer, SampleDistribution};
use crate::crane_wave::{CraneWaveModel, SphereEmbedding};
use crate::denoiser::{Denoiser, DenoiserConfig};
use crate::framegen::{FrameGenConfig, FrameGenerator};
use crate::model::{ModelRegistry, ModelType};
use crate::quality::{QualityLevel, QualityProfile, UpscaleRatio};
use crate::scheduler::{NeuralScheduler, NeuralTask};
use crate::tensor::ComplexWaveTensor;
use crate::upscale::{Upscaler, UpscalerConfig};
use crate::Result;
use std::collections::VecDeque;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct WattPipelineConfig {
    pub quality: QualityProfile,
    pub resolution: (usize, usize),
    pub display_resolution: (usize, usize),
    pub vrr_enabled: bool,
    pub reflex_latency_reduction: bool,
    pub enable_crane: bool,
}

impl Default for WattPipelineConfig {
    fn default() -> Self {
        Self {
            quality: QualityProfile::balanced(),
            resolution: (1920, 1080),
            display_resolution: (2560, 1440),
            vrr_enabled: true,
            reflex_latency_reduction: true,
            enable_crane: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProcessedFrame {
    pub output: ComplexWaveTensor,
    pub upscale_time_us: f32,
    pub fg_time_us: f32,
    pub denoise_time_us: f32,
    pub crane_processing_us: f32,
    pub total_latency_ms: f32,
    pub upscaled_res: (usize, usize),
    pub adaptive_sample_dist: Option<SampleDistribution>,
}

#[derive(Debug, Clone)]
pub struct EstimatedPerf {
    pub fps: f32,
    pub latency_ms: f32,
    pub power_w: f32,
}

#[derive(Debug, Clone)]
pub struct WattPipeline {
    pub config: WattPipelineConfig,
    pub upscaler: Upscaler,
    pub framegen: FrameGenerator,
    pub denoiser: Denoiser,
    pub scheduler: NeuralScheduler,
    pub crane: Option<CraneWaveModel>,
    pub bayesian_render: Option<AdaptiveRenderer>,
    pub crane_temporal_hidden: Vec<SphereEmbedding>,
    pub frame_count: u64,
    fps_history: VecDeque<f32>,
    last_upscaled: Option<ComplexWaveTensor>,
}

impl WattPipeline {
    pub fn new(config: WattPipelineConfig) -> Result<Self> {
        let registry = ModelRegistry::new();

        let upscaler_name = registry.auto_select(
            ModelType::Upscaler,
            config.resolution,
            config.display_resolution,
        );
        let upscaler_config = UpscalerConfig {
            ratio: config.quality.upscale_ratio,
            model_name: upscaler_name,
            sharpening: 0.3,
            hdr: true,
        };
        let upscaler = Upscaler::new(upscaler_config, &registry)?;

        let fg_config = FrameGenConfig {
            enabled: config.quality.frame_gen_enabled,
            motion_vector_scale: 1.0,
            hud_fix: true,
            latency_reduction: config.reflex_latency_reduction,
        };
        let framegen = FrameGenerator::new(fg_config, &registry)?;

        let dn_config = DenoiserConfig {
            strength: config.quality.denoise_strength,
            temporal_accumulation: true,
            spatial_filter: true,
            ray_reconstruction: config.quality.ray_reconstruction,
        };
        let denoiser = Denoiser::new(dn_config, &registry)?;

        let scheduler = NeuralScheduler::new(8192);

        let crane = if config.enable_crane {
            Some(CraneWaveModel::new(8, 8))
        } else {
            None
        };

        let bayesian_render = if config.enable_crane {
            Some(AdaptiveRenderer::new(
                AdaptiveRenderConfig::default(),
                config.resolution.0,
                config.resolution.1,
            ))
        } else {
            None
        };

        Ok(Self {
            config,
            upscaler,
            framegen,
            denoiser,
            scheduler,
            crane,
            bayesian_render,
            crane_temporal_hidden: Vec::new(),
            frame_count: 0,
            fps_history: VecDeque::with_capacity(60),
            last_upscaled: None,
        })
    }

    pub fn enable_crane_rendering(&mut self, emb_dim: usize, hid_dim: usize) {
        self.crane = Some(CraneWaveModel::new(emb_dim, hid_dim));
        self.config.enable_crane = true;
        if self.bayesian_render.is_none() {
            self.bayesian_render = Some(AdaptiveRenderer::new(
                AdaptiveRenderConfig::default(),
                self.config.resolution.0,
                self.config.resolution.1,
            ));
        }
    }

    pub fn enable_bayesian_adaptive(&mut self, config: AdaptiveRenderConfig) {
        self.bayesian_render = Some(AdaptiveRenderer::new(
            config,
            self.config.resolution.0,
            self.config.resolution.1,
        ));
    }

    fn output_resolution(&self) -> (usize, usize) {
        let (w, h) = self.config.resolution;
        match self.config.quality.upscale_ratio {
            UpscaleRatio::Native => (w, h),
            UpscaleRatio::R2x => (w * 2, h * 2),
            UpscaleRatio::R3x => (w * 3, h * 3),
            UpscaleRatio::R4x => (w * 4, h * 4),
            UpscaleRatio::R8x => (w * 8, h * 8),
        }
    }

    pub fn process_frame(
        &mut self,
        raw_render: &ComplexWaveTensor,
        depth: Option<&ComplexWaveTensor>,
        motion: Option<&ComplexWaveTensor>,
        albedo: Option<&ComplexWaveTensor>,
        normal: Option<&ComplexWaveTensor>,
    ) -> Result<ProcessedFrame> {
        let total_start = Instant::now();
        let mut crane_us = 0.0f32;
        let mut adaptive_dist = None;

        let dn_start = Instant::now();
        let denoised = self.denoiser.denoise(raw_render, albedo, normal, depth, motion)?;
        let dn_us = dn_start.elapsed().as_micros() as f32;

        let mut working_tensor = denoised.clone();

        if let (Some(ref crane), Some(ref mut bayesian)) = (&self.crane, &mut self.bayesian_render) {
            let crane_start = Instant::now();
            let (raw_r, _raw_i) = raw_render.to_complex();
            let n_pixels = raw_render.len() / 3;
            let mut feature_map = Vec::with_capacity(n_pixels);

            for p in 0..n_pixels {
                let r = if p * 3 < raw_r.len() { raw_r[p * 3] } else { 0.0 };
                let g = if p * 3 + 1 < raw_r.len() { raw_r[p * 3 + 1] } else { 0.0 };
                let b = if p * 3 + 2 < raw_r.len() { raw_r[p * 3 + 2] } else { 0.0 };
                let w = self.config.resolution.0 as f32;
                let h = self.config.resolution.1 as f32;
                let x = ((p % self.config.resolution.0) as f32) / w;
                let y = ((p / self.config.resolution.0) as f32) / h;
                let emb = crane.embed_pixel(r, g, b, x, y);
                feature_map.push(emb);
            }

            let processed = crane.process_frame_wave(&feature_map, &mut self.crane_temporal_hidden);

            let mut motion_mag = vec![0.5f32; n_pixels];
            if let Some(mv) = motion {
                let (mvr, _) = mv.to_complex();
                for p in 0..n_pixels.min(mvr.len() / 3) {
                    let mx = if p * 3 < mvr.len() { mvr[p * 3] } else { 0.0 };
                    let my = if p * 3 + 1 < mvr.len() { mvr[p * 3 + 1] } else { 0.0 };
                    motion_mag[p] = (mx * mx + my * my).sqrt().min(1.0);
                }
            }

            adaptive_dist = Some(bayesian.compute_sample_distribution(self.frame_count as u32, &motion_mag));

            let mut neural_wave = ComplexWaveTensor::new(&denoised.dims)?;
            for p in 0..n_pixels.min(processed.len()) {
                let pt = processed[p].to_wave_tensor();
                for c in 0..3 {
                    let idx = p * 3 + c;
                    if idx < neural_wave.len() && c < pt.len() {
                        neural_wave.amplitude[idx] = pt.amplitude[c];
                        neural_wave.phase[idx] = pt.phase[c];
                    }
                }
            }

            for p in 0..n_pixels {
                let samples = vec![if p < raw_r.len() / 3 { raw_r[p * 3].abs() } else { 0.0 }; 4];
                let x = p % self.config.resolution.0;
                let y = p / self.config.resolution.0;
                bayesian.update_with_samples(x, y, &samples, 0.1);
            }

            working_tensor = bayesian.blend_neural_raytraced(&neural_wave, &denoised)?;
            bayesian.next_frame();

            crane_us = crane_start.elapsed().as_micros() as f32;
        }

        let up_start = Instant::now();
        let upscaled = self.upscaler.upscale(&working_tensor, depth, motion)?;
        let up_us = up_start.elapsed().as_micros() as f32;

        let fg_start = Instant::now();
        let next_dummy = upscaled.clone();
        let zero_mv = ComplexWaveTensor::zeros(&upscaled.dims)?;
        let mv_for_fg = motion.unwrap_or(&zero_mv);
        let depth_dummy = ComplexWaveTensor::zeros(&[self.output_resolution().1, self.output_resolution().0, 1])?;
        let depth_for_fg = depth.unwrap_or(&depth_dummy);

        let prev = self.last_upscaled.as_ref().unwrap_or(&upscaled);
        let final_frame = if self.config.quality.frame_gen_enabled && self.frame_count > 0 {
            self.framegen.generate_frame(prev, &next_dummy, mv_for_fg, depth_for_fg)?
        } else {
            next_dummy.clone()
        };
        let fg_us = fg_start.elapsed().as_micros() as f32;

        let total_ms = total_start.elapsed().as_micros() as f32 / 1000.0;

        let out_res = self.output_resolution();
        self.last_upscaled = Some(upscaled.clone());
        self.frame_count += 1;

        let frame_time_ms = total_ms;
        if frame_time_ms > 0.0 {
            let instantaneous_fps = 1000.0 / frame_time_ms;
            if self.fps_history.len() >= 60 {
                self.fps_history.pop_front();
            }
            self.fps_history.push_back(instantaneous_fps);

            if self.config.vrr_enabled {
                let avg_fps = self.fps_history.iter().sum::<f32>() / self.fps_history.len() as f32;
                if avg_fps < self.config.quality.target_fps as f32 * 0.85 {
                    self.downgrade_quality();
                }
            }
        }

        let denoise_task = NeuralTask {
            task_type: if self.config.quality.ray_reconstruction {
                ModelType::RayReconstructor
            } else {
                ModelType::Denoiser
            },
            input_tensor: denoised.clone(),
            priority: 192,
            target_latency_ms: 4.0,
        };
        self.scheduler.submit(denoise_task);
        let _ = self.scheduler.tick();

        Ok(ProcessedFrame {
            output: final_frame,
            upscale_time_us: up_us,
            fg_time_us: fg_us,
            denoise_time_us: dn_us,
            crane_processing_us: crane_us,
            total_latency_ms: total_ms,
            upscaled_res: out_res,
            adaptive_sample_dist: adaptive_dist,
        })
    }

    fn downgrade_quality(&mut self) {
        match self.config.quality.upscale_ratio {
            UpscaleRatio::Native => self.config.quality.upscale_ratio = UpscaleRatio::R2x,
            UpscaleRatio::R2x => self.config.quality.upscale_ratio = UpscaleRatio::R4x,
            _ => {}
        }
        self.upscaler.config.ratio = self.config.quality.upscale_ratio;
    }

    pub fn current_fps(&self) -> f32 {
        if self.fps_history.is_empty() {
            return 0.0;
        }
        self.fps_history.iter().sum::<f32>() / self.fps_history.len() as f32
    }

    pub fn estimate_perf(
        pcu_count: u32,
        res_in: (usize, usize),
        res_out: (usize, usize),
    ) -> EstimatedPerf {
        let in_pixels = (res_in.0 * res_in.1) as f32;
        let out_pixels = (res_out.0 * res_out.1) as f32;
        let ratio = out_pixels / in_pixels;

        let pcu_scale = (pcu_count as f32 / 8192.0).sqrt();
        let base_latency = 2.0 + ratio * 2.5;
        let latency_ms = base_latency / pcu_scale;
        let fps = 1000.0 / latency_ms * 0.9;
        let power_w = 15.0 + ratio * 10.0 / pcu_scale;

        EstimatedPerf {
            fps,
            latency_ms,
            power_w,
        }
    }

    pub fn set_quality(&mut self, level: QualityLevel) {
        self.config.quality = QualityProfile::from_preset(level);
        self.upscaler.config.ratio = self.config.quality.upscale_ratio;
        self.denoiser.config.strength = self.config.quality.denoise_strength;
        self.denoiser.config.ray_reconstruction = self.config.quality.ray_reconstruction;
        self.framegen.config.enabled = self.config.quality.frame_gen_enabled;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::DeviceType;

    fn make_small_config() -> WattPipelineConfig {
        WattPipelineConfig {
            quality: QualityProfile::performance(),
            resolution: (8, 8),
            display_resolution: (32, 32),
            vrr_enabled: false,
            reflex_latency_reduction: true,
            enable_crane: false,
        }
    }

    #[test]
    fn test_pipeline_new() {
        let config = make_small_config();
        let pipeline = WattPipeline::new(config);
        assert!(pipeline.is_ok());
    }

    #[test]
    fn test_process_frame() {
        let config = make_small_config();
        let mut pipeline = WattPipeline::new(config).unwrap();
        let raw = ComplexWaveTensor::random(&[8, 8, 3], 42).unwrap();
        let depth = ComplexWaveTensor::random(&[8, 8, 1], 43).unwrap();
        let motion = ComplexWaveTensor::random(&[8, 8, 3], 44).unwrap();
        let result = pipeline.process_frame(&raw, Some(&depth), Some(&motion), None, None);
        assert!(result.is_ok());
        let frame = result.unwrap();
        assert!(frame.total_latency_ms >= 0.0);
        assert_eq!(frame.upscaled_res, (32, 32));
    }

    #[test]
    fn test_full_pipeline_end_to_end() {
        let config = WattPipelineConfig {
            quality: QualityProfile::balanced(),
            resolution: (8, 8),
            display_resolution: (32, 32),
            vrr_enabled: false,
            reflex_latency_reduction: false,
            enable_crane: false,
        };
        let mut pipeline = WattPipeline::new(config).unwrap();
        for i in 0..3 {
            let raw = ComplexWaveTensor::random(&[8, 8, 3], 100 + i).unwrap();
            let depth = ComplexWaveTensor::random(&[8, 8, 1], 200 + i).unwrap();
            let motion = ComplexWaveTensor::random(&[8, 8, 3], 300 + i).unwrap();
            let frame = pipeline
                .process_frame(&raw, Some(&depth), Some(&motion), None, None)
                .unwrap();
            assert_eq!(frame.output.dims.len(), 3);
            assert!(frame.total_latency_ms > 0.0);
        }
        assert!(pipeline.frame_count == 3);
    }

    #[test]
    fn test_quality_switching() {
        let config = make_small_config();
        let mut pipeline = WattPipeline::new(config).unwrap();
        pipeline.set_quality(QualityLevel::UltraQuality);
        assert!(pipeline.config.quality.ray_reconstruction);
        assert_eq!(pipeline.config.quality.upscale_ratio, UpscaleRatio::Native);
    }

    #[test]
    fn test_estimate_perf() {
        let perf = WattPipeline::estimate_perf(8192, (1920, 1080), (3840, 2160));
        assert!(perf.fps > 0.0);
        assert!(perf.latency_ms > 0.0);
        assert!(perf.power_w > 0.0);

        let perf_fast = WattPipeline::estimate_perf(16384, (1920, 1080), (2560, 1440));
        let perf_slow = WattPipeline::estimate_perf(2048, (640, 360), (2560, 1440));
        assert!(perf_fast.fps > perf_slow.fps);
    }

    #[test]
    fn test_fps_tracking() {
        let config = make_small_config();
        let mut pipeline = WattPipeline::new(config).unwrap();
        assert_eq!(pipeline.current_fps(), 0.0);
        for i in 0..3 {
            let raw = ComplexWaveTensor::random(&[8, 8, 3], 400 + i).unwrap();
            let _ = pipeline.process_frame(&raw, None, None, None, None).unwrap();
        }
        assert!(pipeline.current_fps() > 0.0);
    }

    #[test]
    fn test_device_type() {
        assert_eq!(DeviceType::Cpu as i32, 0);
    }

    #[test]
    fn test_crane_pipeline_integration() {
        let mut quality = QualityProfile::performance();
        quality.upscale_ratio = UpscaleRatio::R2x;
        let config = WattPipelineConfig {
            quality,
            resolution: (8, 8),
            display_resolution: (16, 16),
            vrr_enabled: false,
            reflex_latency_reduction: false,
            enable_crane: true,
        };
        let mut pipeline = WattPipeline::new(config).unwrap();
        pipeline.bayesian_render = Some(AdaptiveRenderer::new(
            AdaptiveRenderConfig::default(),
            8,
            8,
        ));
        assert!(pipeline.crane.is_some());
        assert!(pipeline.bayesian_render.is_some());

        let raw = ComplexWaveTensor::random(&[8, 8, 3], 999).unwrap();
        let depth = ComplexWaveTensor::random(&[8, 8, 1], 1000).unwrap();
        let motion = ComplexWaveTensor::random(&[8, 8, 3], 1001).unwrap();

        for _ in 0..3 {
            let frame = pipeline.process_frame(&raw, Some(&depth), Some(&motion), None, None).unwrap();
            assert!(frame.crane_processing_us >= 0.0);
            assert!(frame.adaptive_sample_dist.is_some());
            assert!(frame.output.len() > 0);
        }
        assert!(pipeline.frame_count == 3);
    }

    #[test]
    fn test_enable_crane_methods() {
        let config = make_small_config();
        let mut pipeline = WattPipeline::new(config).unwrap();
        assert!(pipeline.crane.is_none());
        pipeline.enable_crane_rendering(8, 8);
        assert!(pipeline.crane.is_some());
        assert!(pipeline.config.enable_crane);
        assert!(pipeline.bayesian_render.is_some());

        let bayes_config = AdaptiveRenderConfig::default();
        pipeline.enable_bayesian_adaptive(bayes_config);
        assert!(pipeline.bayesian_render.is_some());
    }
}
