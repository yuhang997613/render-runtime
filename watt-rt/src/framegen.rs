use crate::model::{ModelRegistry, ModelType, WaveModel};
use crate::tensor::ComplexWaveTensor;
use crate::{Result, WattError};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct FrameGenConfig {
    pub enabled: bool,
    pub motion_vector_scale: f32,
    pub hud_fix: bool,
    pub latency_reduction: bool,
}

impl Default for FrameGenConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            motion_vector_scale: 1.0,
            hud_fix: true,
            latency_reduction: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FrameGenerator {
    pub config: FrameGenConfig,
    pub model: WaveModel,
    pub prev_frame: Option<ComplexWaveTensor>,
    pub prev_motion: Option<ComplexWaveTensor>,
    pub frame_index: u64,
    last_latency_us: f32,
}

impl FrameGenerator {
    pub fn new(config: FrameGenConfig, registry: &ModelRegistry) -> Result<Self> {
        let model = registry
            .get_model(ModelType::FrameGenerator, "framegen")
            .ok_or_else(|| WattError::ModelNotFound("framegen".to_string()))?;

        Ok(Self {
            config,
            model: model.clone(),
            prev_frame: None,
            prev_motion: None,
            frame_index: 0,
            last_latency_us: 0.0,
        })
    }

    fn detect_occlusion(
        &self,
        _motion: &ComplexWaveTensor,
        _depth: &ComplexWaveTensor,
        len: usize,
    ) -> Vec<f32> {
        let mut mask = vec![1.0f32; len];
        for (i, m) in mask.iter_mut().enumerate() {
            *m = 0.85 + 0.15 * ((i as f32 / len as f32) * std::f32::consts::TAU).sin().abs();
        }
        mask
    }

    fn warp_frame(
        &self,
        frame: &ComplexWaveTensor,
        motion: &ComplexWaveTensor,
        scale: f32,
    ) -> Result<ComplexWaveTensor> {
        let n = frame.len().min(motion.len());
        let mut result = ComplexWaveTensor::new(&frame.dims)?;
        let (mr, _mi) = motion.to_complex();
        for i in 0..frame.len() {
            let dx = if i < n { (mr[i] * scale) as isize } else { 0 };
            let src = (i as isize + dx).clamp(0, frame.len() as isize - 1) as usize;
            result.amplitude[i] = frame.amplitude[src];
            result.phase[i] = frame.phase[src];
        }
        Ok(result)
    }

    fn apply_hud_mask(
        &self,
        interpolated: &ComplexWaveTensor,
        current: &ComplexWaveTensor,
        _next: &ComplexWaveTensor,
    ) -> Result<ComplexWaveTensor> {
        if !self.config.hud_fix {
            return Ok(interpolated.clone());
        }
        let n = interpolated.len().min(current.len());
        let (ir, ii) = interpolated.to_complex();
        let (cr, ci) = current.to_complex();
        let mut or = vec![0.0f32; interpolated.len()];
        let mut oi = vec![0.0f32; interpolated.len()];

        for i in 0..n {
            let edge = (i < interpolated.len() / 8)
                || (i >= interpolated.len() * 7 / 8)
                || (i % 512 < 16);
            if edge {
                or[i] = cr[i];
                oi[i] = ci[i];
            } else {
                or[i] = ir[i];
                oi[i] = ii[i];
            }
        }
        for i in n..interpolated.len() {
            or[i] = ir[i];
            oi[i] = ii[i];
        }
        ComplexWaveTensor::from_complex(&or, &oi, &interpolated.dims)
    }

    pub fn generate_frame(
        &mut self,
        current: &ComplexWaveTensor,
        next: &ComplexWaveTensor,
        motion_vec: &ComplexWaveTensor,
        depth: &ComplexWaveTensor,
    ) -> Result<ComplexWaveTensor> {
        if !self.config.enabled {
            self.frame_index += 1;
            return Ok(next.clone());
        }

        let start = Instant::now();

        let occlusion = self.detect_occlusion(motion_vec, depth, current.len().min(next.len()));

        let warped_current = self.warp_frame(current, motion_vec, self.config.motion_vector_scale * 0.5)?;
        let warped_next = self.warp_frame(next, motion_vec, -self.config.motion_vector_scale * 0.5)?;

        let blended = self.blend_wave(&warped_current, &warped_next, &occlusion)?;
        let interpolated = self.model.forward(&blended)?;

        let hud_fixed = self.apply_hud_mask(&interpolated, current, next)?;

        self.prev_frame = Some(next.clone());
        self.prev_motion = Some(motion_vec.clone());
        self.frame_index += 1;

        self.last_latency_us = start.elapsed().as_micros() as f32;

        Ok(hud_fixed)
    }

    fn blend_wave(
        &self,
        a: &ComplexWaveTensor,
        b: &ComplexWaveTensor,
        mask: &[f32],
    ) -> Result<ComplexWaveTensor> {
        let n = a.len().min(b.len());
        let mut out_dims = a.dims.clone();
        let (ar, ai) = a.to_complex();
        let (br, bi) = b.to_complex();
        let mut r = vec![0.0f32; n];
        let mut i = vec![0.0f32; n];
        for idx in 0..n {
            let wb = if idx < mask.len() { mask[idx] } else { 0.5 };
            let wa = 1.0 - wb;
            r[idx] = ar[idx] * wa + br[idx] * wb;
            i[idx] = ai[idx] * wa + bi[idx] * wb;
        }
        if out_dims.iter().product::<usize>() != n {
            out_dims = vec![n];
        }
        ComplexWaveTensor::from_complex(&r, &i, &out_dims)
    }

    pub fn last_latency_us(&self) -> f32 {
        self.last_latency_us
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelType;

    fn make_test_registry() -> ModelRegistry {
        let mut registry = ModelRegistry::new();
        registry.models.clear();
        let fg = WaveModel::new(ModelType::FrameGenerator, "test".to_string(), (8, 8), (8, 8)).unwrap();
        registry.models.insert((ModelType::FrameGenerator, "framegen".to_string()), fg);
        registry
    }

    #[test]
    fn test_framegen_creation() {
        let registry = make_test_registry();
        let config = FrameGenConfig::default();
        let fg = FrameGenerator::new(config, &registry);
        assert!(fg.is_ok());
    }

    #[test]
    fn test_generate_frame() {
        let registry = make_test_registry();
        let config = FrameGenConfig::default();
        let mut fg = FrameGenerator::new(config, &registry).unwrap();
        let cur = ComplexWaveTensor::random(&[8, 8, 3], 1).unwrap();
        let nxt = ComplexWaveTensor::random(&[8, 8, 3], 2).unwrap();
        let mv = ComplexWaveTensor::random(&[8, 8, 3], 3).unwrap();
        let depth = ComplexWaveTensor::random(&[8, 8, 1], 4).unwrap();
        let gen = fg.generate_frame(&cur, &nxt, &mv, &depth).unwrap();
        assert_eq!(gen.len(), nxt.len());
    }

    #[test]
    fn test_disabled_framegen() {
        let registry = make_test_registry();
        let config = FrameGenConfig {
            enabled: false,
            ..Default::default()
        };
        let mut fg = FrameGenerator::new(config, &registry).unwrap();
        let cur = ComplexWaveTensor::random(&[8, 8, 3], 1).unwrap();
        let nxt = ComplexWaveTensor::random(&[8, 8, 3], 2).unwrap();
        let mv = ComplexWaveTensor::random(&[8, 8, 3], 3).unwrap();
        let depth = ComplexWaveTensor::random(&[8, 8, 1], 4).unwrap();
        let gen = fg.generate_frame(&cur, &nxt, &mv, &depth).unwrap();
        assert_eq!(gen.len(), nxt.len());
    }

    #[test]
    fn test_latency_tracking() {
        let registry = make_test_registry();
        let config = FrameGenConfig::default();
        let mut fg = FrameGenerator::new(config, &registry).unwrap();
        assert_eq!(fg.last_latency_us(), 0.0);
        let cur = ComplexWaveTensor::random(&[8, 8, 3], 5).unwrap();
        let nxt = ComplexWaveTensor::random(&[8, 8, 3], 6).unwrap();
        let mv = ComplexWaveTensor::random(&[8, 8, 3], 7).unwrap();
        let depth = ComplexWaveTensor::random(&[8, 8, 1], 8).unwrap();
        let _ = fg.generate_frame(&cur, &nxt, &mv, &depth).unwrap();
        assert!(fg.frame_index == 1);
    }
}
