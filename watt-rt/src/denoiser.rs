use crate::model::{ModelRegistry, ModelType, WaveModel};
use crate::tensor::ComplexWaveTensor;
use crate::Result;
use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct DenoiserConfig {
    pub strength: f32,
    pub temporal_accumulation: bool,
    pub spatial_filter: bool,
    pub ray_reconstruction: bool,
}

impl Default for DenoiserConfig {
    fn default() -> Self {
        Self {
            strength: 0.7,
            temporal_accumulation: true,
            spatial_filter: true,
            ray_reconstruction: false,
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct NalLike {
    frame_data: ComplexWaveTensor,
    confidence: f32,
}

#[derive(Debug, Clone)]
pub struct Denoiser {
    pub config: DenoiserConfig,
    pub model: Option<WaveModel>,
    temporal_history: VecDeque<(ComplexWaveTensor, NalLike)>,
    pub accumulated_samples: u32,
}

impl Denoiser {
    pub fn new(config: DenoiserConfig, registry: &ModelRegistry) -> Result<Self> {
        let model_name = if config.ray_reconstruction {
            "rayrecon"
        } else {
            "denoiser"
        };
        let model = registry.get_model(
            if config.ray_reconstruction {
                ModelType::RayReconstructor
            } else {
                ModelType::Denoiser
            },
            model_name,
        ).cloned();

        Ok(Self {
            config,
            model,
            temporal_history: VecDeque::with_capacity(8),
            accumulated_samples: 0,
        })
    }

    fn spatial_filter(&self, input: &ComplexWaveTensor) -> Result<ComplexWaveTensor> {
        if !self.config.spatial_filter {
            return Ok(input.clone());
        }
        let blurred = input.wconv(3)?;
        let n = input.len();
        let (r_in, i_in) = input.to_complex();
        let (r_blur, i_blur) = blurred.to_complex();
        let strength = self.config.strength;
        let mut r = vec![0.0f32; n];
        let mut i = vec![0.0f32; n];
        for idx in 0..n {
            r[idx] = r_in[idx] * (1.0 - strength) + r_blur[idx] * strength;
            i[idx] = i_in[idx] * (1.0 - strength) + i_blur[idx] * strength;
        }
        ComplexWaveTensor::from_complex(&r, &i, &input.dims)
    }

    fn temporal_accumulate(
        &mut self,
        current: &ComplexWaveTensor,
        motion: Option<&ComplexWaveTensor>,
    ) -> Result<ComplexWaveTensor> {
        if !self.config.temporal_accumulation {
            return Ok(current.clone());
        }

        let n = current.len();
        let mut acc_r = vec![0.0f32; n];
        let mut acc_i = vec![0.0f32; n];
        let mut total_w = 0.0f32;

        let (cr, ci) = current.to_complex();
        for idx in 0..n {
            acc_r[idx] += cr[idx];
            acc_i[idx] += ci[idx];
        }
        total_w += 1.0;

        let max_history = 7;
        for (h_idx, (hist, _nal)) in self.temporal_history.iter().enumerate() {
            if h_idx >= max_history {
                break;
            }
            let w = 1.0 / ((h_idx + 2) as f32);
            let (hr, hi) = hist.to_complex();
            let copy_len = n.min(hist.len());
            for idx in 0..copy_len {
                let motion_w = if let Some(mv) = motion {
                    if idx < mv.len() {
                        let (mvr, _) = mv.to_complex();
                        1.0 / (1.0 + mvr[idx].abs() * 10.0)
                    } else {
                        w
                    }
                } else {
                    w
                };
                acc_r[idx] += hr[idx] * motion_w;
                acc_i[idx] += hi[idx] * motion_w;
                total_w += motion_w;
            }
        }

        if total_w > 0.0 {
            for idx in 0..n {
                acc_r[idx] /= total_w;
                acc_i[idx] /= total_w;
            }
        }

        let nal = NalLike {
            frame_data: current.clone(),
            confidence: 1.0 - 1.0 / (self.accumulated_samples as f32 + 2.0),
        };

        if self.temporal_history.len() >= 8 {
            self.temporal_history.pop_front();
        }
        self.temporal_history.push_back((current.clone(), nal));
        self.accumulated_samples += 1;

        ComplexWaveTensor::from_complex(&acc_r, &acc_i, &current.dims)
    }

    fn ray_reconstruct(
        &self,
        noisy: &ComplexWaveTensor,
        albedo: Option<&ComplexWaveTensor>,
        normal: Option<&ComplexWaveTensor>,
        depth: Option<&ComplexWaveTensor>,
    ) -> Result<ComplexWaveTensor> {
        if !self.config.ray_reconstruction {
            return Ok(noisy.clone());
        }
        let mut result = noisy.clone();

        if let Some(alb) = albedo {
            let blended = self.guided_blend(&result, alb, 0.3)?;
            result = blended;
        }
        if let Some(norm) = normal {
            let blended = self.guided_blend(&result, norm, 0.2)?;
            result = blended;
        }
        if let Some(d) = depth {
            let _ = d;
        }

        if let Some(model) = &self.model {
            result = model.forward(&result)?;
        }

        Ok(result)
    }

    fn guided_blend(
        &self,
        base: &ComplexWaveTensor,
        guide: &ComplexWaveTensor,
        weight: f32,
    ) -> Result<ComplexWaveTensor> {
        let n = base.len().min(guide.len());
        let (br, bi) = base.to_complex();
        let (gr, gi) = guide.to_complex();
        let mut r = vec![0.0f32; base.len()];
        let mut i = vec![0.0f32; base.len()];
        for idx in 0..n {
            r[idx] = br[idx] * (1.0 - weight) + gr[idx] * weight;
            i[idx] = bi[idx] * (1.0 - weight) + gi[idx] * weight;
        }
        for idx in n..base.len() {
            r[idx] = br[idx];
            i[idx] = bi[idx];
        }
        ComplexWaveTensor::from_complex(&r, &i, &base.dims)
    }

    pub fn denoise(
        &mut self,
        noisy: &ComplexWaveTensor,
        albedo: Option<&ComplexWaveTensor>,
        normal: Option<&ComplexWaveTensor>,
        depth: Option<&ComplexWaveTensor>,
        motion: Option<&ComplexWaveTensor>,
    ) -> Result<ComplexWaveTensor> {
        let mut result = noisy.clone();

        if self.config.ray_reconstruction {
            result = self.ray_reconstruct(&result, albedo, normal, depth)?;
        }

        result = self.spatial_filter(&result)?;
        result = self.temporal_accumulate(&result, motion)?;

        Ok(result)
    }

    pub fn reset_history(&mut self) {
        self.temporal_history.clear();
        self.accumulated_samples = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_registry() -> ModelRegistry {
        let mut registry = ModelRegistry::new();
        registry.models.clear();
        let dn = WaveModel::new(ModelType::Denoiser, "test".to_string(), (8, 8), (8, 8)).unwrap();
        let rr = WaveModel::new(ModelType::RayReconstructor, "test".to_string(), (8, 8), (8, 8)).unwrap();
        registry.models.insert((ModelType::Denoiser, "denoiser".to_string()), dn);
        registry.models.insert((ModelType::RayReconstructor, "rayrecon".to_string()), rr);
        registry
    }

    #[test]
    fn test_denoiser_creation() {
        let registry = make_test_registry();
        let config = DenoiserConfig::default();
        let denoiser = Denoiser::new(config, &registry);
        assert!(denoiser.is_ok());
    }

    #[test]
    fn test_basic_denoise() {
        let registry = make_test_registry();
        let config = DenoiserConfig::default();
        let mut denoiser = Denoiser::new(config, &registry).unwrap();
        let noisy = ComplexWaveTensor::random(&[8, 8, 3], 42).unwrap();
        let clean = denoiser.denoise(&noisy, None, None, None, None).unwrap();
        assert_eq!(clean.len(), noisy.len());
        assert!(denoiser.accumulated_samples == 1);
    }

    #[test]
    fn test_temporal_accumulation() {
        let registry = make_test_registry();
        let config = DenoiserConfig::default();
        let mut denoiser = Denoiser::new(config, &registry).unwrap();
        let input = ComplexWaveTensor::random(&[8, 8, 3], 100).unwrap();
        for _ in 0..5 {
            let _ = denoiser.denoise(&input, None, None, None, None).unwrap();
        }
        assert!(denoiser.accumulated_samples >= 5);
    }

    #[test]
    fn test_ray_reconstruction() {
        let registry = make_test_registry();
        let config = DenoiserConfig {
            ray_reconstruction: true,
            ..Default::default()
        };
        let mut denoiser = Denoiser::new(config, &registry).unwrap();
        let noisy = ComplexWaveTensor::random(&[8, 8, 3], 101).unwrap();
        let albedo = ComplexWaveTensor::random(&[8, 8, 3], 102).unwrap();
        let normal = ComplexWaveTensor::random(&[8, 8, 3], 103).unwrap();
        let depth = ComplexWaveTensor::random(&[8, 8, 1], 104).unwrap();
        let out = denoiser.denoise(&noisy, Some(&albedo), Some(&normal), Some(&depth), None).unwrap();
        assert_eq!(out.len(), noisy.len());
    }

    #[test]
    fn test_reset_history() {
        let registry = make_test_registry();
        let config = DenoiserConfig::default();
        let mut denoiser = Denoiser::new(config, &registry).unwrap();
        let input = ComplexWaveTensor::random(&[8, 8, 3], 105).unwrap();
        let _ = denoiser.denoise(&input, None, None, None, None).unwrap();
        denoiser.reset_history();
        assert_eq!(denoiser.accumulated_samples, 0);
    }
}
