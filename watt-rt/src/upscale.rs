use crate::model::{ModelRegistry, ModelType, WaveModel};
use crate::quality::UpscaleRatio;
use crate::tensor::ComplexWaveTensor;
use crate::{Result, WattError};
use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct UpscalerConfig {
    pub ratio: UpscaleRatio,
    pub model_name: String,
    pub sharpening: f32,
    pub hdr: bool,
}

impl Default for UpscalerConfig {
    fn default() -> Self {
        Self {
            ratio: UpscaleRatio::R4x,
            model_name: "upscaler-4x".to_string(),
            sharpening: 0.3,
            hdr: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Upscaler {
    pub config: UpscalerConfig,
    pub model: WaveModel,
    pub warmup_frames: u32,
    pub history: VecDeque<ComplexWaveTensor>,
}

impl Upscaler {
    pub fn new(config: UpscalerConfig, registry: &ModelRegistry) -> Result<Self> {
        let model = registry
            .get_model(ModelType::Upscaler, &config.model_name)
            .ok_or_else(|| WattError::ModelNotFound(config.model_name.clone()))?;

        Ok(Self {
            config,
            model: model.clone(),
            warmup_frames: 3,
            history: VecDeque::with_capacity(4),
        })
    }

    fn upsample_nearest(
        &self,
        input: &ComplexWaveTensor,
        _factor: usize,
        out_h: usize,
        out_w: usize,
    ) -> Result<ComplexWaveTensor> {
        let in_dims = &input.dims;
        let channels = if in_dims.len() >= 3 { in_dims[2] } else { 1 };
        let in_h = if in_dims.len() >= 2 { in_dims[0] } else { 1 };
        let in_w = if in_dims.len() >= 2 { in_dims[1] } else { in_dims[0] };
        let out_dims = vec![out_h, out_w, channels];
        let mut out = ComplexWaveTensor::new(&out_dims)?;

        for y in 0..out_h {
            for x in 0..out_w {
                for c in 0..channels {
                    let src_y = (y * in_h) / out_h;
                    let src_x = (x * in_w) / out_w;
                    let src_idx = (src_y * in_w + src_x) * channels + c;
                    let dst_idx = (y * out_w + x) * channels + c;
                    if src_idx < input.len() && dst_idx < out.len() {
                        out.amplitude[dst_idx] = input.amplitude[src_idx];
                        out.phase[dst_idx] = input.phase[src_idx];
                    }
                }
            }
        }
        Ok(out)
    }

    fn sharpen(&self, tensor: &ComplexWaveTensor, amount: f32) -> Result<ComplexWaveTensor> {
        if amount <= 0.0 {
            return Ok(tensor.clone());
        }
        let blurred = tensor.wconv(3)?;
        let n = tensor.len();
        let out_dims = tensor.dims.clone();
        let (r_t, i_t) = tensor.to_complex();
        let (r_b, i_b) = blurred.to_complex();
        let mut r = vec![0.0f32; n];
        let mut i = vec![0.0f32; n];
        for idx in 0..n {
            r[idx] = r_t[idx] + amount * (r_t[idx] - r_b[idx]);
            i[idx] = i_t[idx] + amount * (i_t[idx] - i_b[idx]);
        }
        ComplexWaveTensor::from_complex(&r, &i, &out_dims)
    }

    fn jitter_compensate(
        &self,
        current: &ComplexWaveTensor,
        history: &VecDeque<ComplexWaveTensor>,
    ) -> ComplexWaveTensor {
        if history.is_empty() {
            return current.clone();
        }
        let mut acc_real = vec![0.0f32; current.len()];
        let mut acc_imag = vec![0.0f32; current.len()];
        let (cr, ci) = current.to_complex();
        let total_w = 1.0 + history.len() as f32 * 0.25;

        for idx in 0..current.len() {
            acc_real[idx] += cr[idx];
            acc_imag[idx] += ci[idx];
        }

        for (h_idx, hist) in history.iter().enumerate() {
            let w = 0.25 / (h_idx + 1) as f32;
            let (hr, hi) = hist.to_complex();
            let copy_len = current.len().min(hist.len());
            for idx in 0..copy_len {
                acc_real[idx] += hr[idx] * w;
                acc_imag[idx] += hi[idx] * w;
            }
        }

        for idx in 0..current.len() {
            acc_real[idx] /= total_w;
            acc_imag[idx] /= total_w;
        }

        ComplexWaveTensor::from_complex(&acc_real, &acc_imag, &current.dims)
            .unwrap_or_else(|_| current.clone())
    }

    pub fn upscale(
        &mut self,
        input: &ComplexWaveTensor,
        _depth: Option<&ComplexWaveTensor>,
        _motion: Option<&ComplexWaveTensor>,
    ) -> Result<ComplexWaveTensor> {
        let factor = self.config.ratio.factor() as usize;

        let in_h = if input.dims.len() >= 2 {
            input.dims[0]
        } else {
            (input.len() as f32).sqrt() as usize
        };
        let in_w = if input.dims.len() >= 2 {
            input.dims[1]
        } else {
            input.len() / in_h.max(1)
        };
        let channels = if input.dims.len() >= 3 { input.dims[2] } else { 1 };

        let out_h = in_h * factor;
        let out_w = in_w * factor;

        let stabilized = self.jitter_compensate(input, &self.history);

        let features = stabilized.wconv(3)?;
        let attn = features.watt_attention(if features.len() % 4 == 0 { 4 } else { 1 })?;

        let mut reconstructed = if factor > 1 {
            self.upsample_nearest(&attn, factor, out_h, out_w)?
        } else {
            attn
        };

        if out_dims_match(&reconstructed.dims, out_h, out_w, channels) {
            let reconv = reconstructed.wconv(3)?;
            reconstructed = reconv;
        }

        let sharpened = self.sharpen(&reconstructed, self.config.sharpening)?;

        if self.history.len() >= 4 {
            self.history.pop_front();
        }
        self.history.push_back(input.clone());

        Ok(sharpened)
    }
}

fn out_dims_match(dims: &[usize], h: usize, w: usize, c: usize) -> bool {
    if dims.len() >= 3 {
        dims[0] == h && dims[1] == w && dims[2] == c
    } else {
        dims.iter().product::<usize>() == h * w * c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_registry() -> ModelRegistry {
        let mut registry = ModelRegistry::new();
        let small_up = WaveModel::new(ModelType::Upscaler, "test".to_string(), (8, 8), (32, 32)).unwrap();
        registry.models.clear();
        registry.models.insert((ModelType::Upscaler, "upscaler-4x".to_string()), small_up);
        registry
    }

    #[test]
    fn test_upscaler_creation() {
        let registry = make_test_registry();
        let config = UpscalerConfig::default();
        let upscaler = Upscaler::new(config, &registry);
        assert!(upscaler.is_ok());
    }

    #[test]
    fn test_upscale_2x() {
        let registry = make_test_registry();
        let config = UpscalerConfig {
            ratio: UpscaleRatio::R2x,
            model_name: "upscaler-4x".to_string(),
            ..Default::default()
        };
        let mut upscaler = Upscaler::new(config, &registry).unwrap();
        let input = ComplexWaveTensor::random(&[8, 8, 3], 42).unwrap();
        let output = upscaler.upscale(&input, None, None).unwrap();
        assert_eq!(output.len(), 16 * 16 * 3);
    }

    #[test]
    fn test_upscale_4x() {
        let registry = make_test_registry();
        let config = UpscalerConfig::default();
        let mut upscaler = Upscaler::new(config, &registry).unwrap();
        let input = ComplexWaveTensor::random(&[8, 8, 3], 123).unwrap();
        let output = upscaler.upscale(&input, None, None).unwrap();
        assert_eq!(output.len(), 32 * 32 * 3);
    }

    #[test]
    fn test_sharpen() {
        let registry = make_test_registry();
        let config = UpscalerConfig::default();
        let upscaler = Upscaler::new(config, &registry).unwrap();
        let t = ComplexWaveTensor::random(&[8, 8, 3], 456).unwrap();
        let sharp = upscaler.sharpen(&t, 0.5).unwrap();
        assert_eq!(sharp.len(), t.len());
    }

    #[test]
    fn test_jitter_history() {
        let registry = make_test_registry();
        let mut config = UpscalerConfig::default();
        config.sharpening = 0.0;
        let mut upscaler = Upscaler::new(config, &registry).unwrap();
        let input = ComplexWaveTensor::random(&[8, 8, 3], 789).unwrap();
        for _ in 0..5 {
            let _ = upscaler.upscale(&input, None, None).unwrap();
        }
        assert_eq!(upscaler.history.len(), 4);
    }
}
