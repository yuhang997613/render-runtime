use crate::tensor::ComplexWaveTensor;
use crate::Result;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelType {
    Upscaler,
    FrameGenerator,
    Denoiser,
    RayReconstructor,
}

#[derive(Debug, Clone)]
pub struct WaveModel {
    pub model_type: ModelType,
    pub weights: Vec<ComplexWaveTensor>,
    pub version: String,
    pub input_res: (usize, usize),
    pub output_res: (usize, usize),
}

impl WaveModel {
    pub fn new(
        model_type: ModelType,
        version: String,
        input_res: (usize, usize),
        output_res: (usize, usize),
    ) -> Result<Self> {
        let in_len = input_res.0 * input_res.1 * 3;
        let out_len = output_res.0 * output_res.1 * 3;
        let kernel = ComplexWaveTensor::random(&[9], 0xC0FFEE)?;
        let attn_weights = ComplexWaveTensor::random(&[in_len], 0xFACEB00C)?;
        let proj_weights = ComplexWaveTensor::random(&[out_len], 0xDEADBEEF)?;
        Ok(Self {
            model_type,
            weights: vec![kernel, attn_weights, proj_weights],
            version,
            input_res,
            output_res,
        })
    }

    pub fn forward(&self, input: &ComplexWaveTensor) -> Result<ComplexWaveTensor> {
        let out_len = self.output_res.0 * self.output_res.1 * 3;
        let out_dims = vec![self.output_res.1, self.output_res.0, 3];
        let mut output = ComplexWaveTensor::new(&out_dims)?;

        let residual_scale = 0.1;
        let conv = input.wconv(3)?;
        let attn = conv.watt_attention(if out_len % 4 == 0 { 4 } else { 1 })?;

        for i in 0..output.len().min(attn.len()) {
            output.amplitude[i] = attn.amplitude[i];
            output.phase[i] = attn.phase[i];
        }

        if output.len() > attn.len() {
            for i in attn.len()..output.len() {
                let src = i % attn.len();
                output.amplitude[i] = attn.amplitude[src] * (1.0 + residual_scale);
                output.phase[i] = attn.phase[src];
            }
        }

        let mut residual = ComplexWaveTensor::ones(&out_dims)?;
        for i in 0..residual.len() {
            residual.amplitude[i] = residual_scale;
            residual.phase[i] = 0.0;
        }
        output.wave_add(&residual)
    }
}

#[derive(Debug, Clone, Default)]
pub struct ModelRegistry {
    pub(crate) models: HashMap<(ModelType, String), WaveModel>,
}

impl ModelRegistry {
    pub fn new() -> Self {
        let mut registry = Self {
            models: HashMap::new(),
        };
        let _ = registry.load_builtin_models();
        registry
    }

    fn load_builtin_models(&mut self) -> Result<()> {
        let upscaler_4x = WaveModel::new(
            ModelType::Upscaler,
            "watt-upscaler-v1".to_string(),
            (16, 16),
            (64, 64),
        )?;
        self.models.insert(
            (ModelType::Upscaler, "upscaler-4x".to_string()),
            upscaler_4x,
        );

        let upscaler_2x = WaveModel::new(
            ModelType::Upscaler,
            "watt-upscaler-v1".to_string(),
            (32, 32),
            (64, 64),
        )?;
        self.models.insert(
            (ModelType::Upscaler, "upscaler-2x".to_string()),
            upscaler_2x,
        );

        let fg = WaveModel::new(
            ModelType::FrameGenerator,
            "watt-fg-v1".to_string(),
            (64, 64),
            (64, 64),
        )?;
        self.models.insert(
            (ModelType::FrameGenerator, "framegen".to_string()),
            fg,
        );

        let denoiser = WaveModel::new(
            ModelType::Denoiser,
            "watt-denoiser-v1".to_string(),
            (64, 64),
            (64, 64),
        )?;
        self.models.insert(
            (ModelType::Denoiser, "denoiser".to_string()),
            denoiser,
        );

        let rr = WaveModel::new(
            ModelType::RayReconstructor,
            "watt-rayrecon-v1".to_string(),
            (64, 64),
            (64, 64),
        )?;
        self.models.insert(
            (ModelType::RayReconstructor, "rayrecon".to_string()),
            rr,
        );

        Ok(())
    }

    pub fn load_model(
        &mut self,
        _path: &str,
        model_type: ModelType,
        name: &str,
    ) -> Result<()> {
        let default_res = (1920, 1080);
        let model = WaveModel::new(model_type, format!("custom-{}", name), default_res, default_res)?;
        self.models.insert((model_type, name.to_string()), model);
        Ok(())
    }

    pub fn get_model(&self, model_type: ModelType, name: &str) -> Option<&WaveModel> {
        self.models.get(&(model_type, name.to_string()))
    }

    pub fn auto_select(
        &self,
        model_type: ModelType,
        input_res: (usize, usize),
        target_res: (usize, usize),
    ) -> String {
        let ratio_w = target_res.0 as f32 / input_res.0 as f32;
        match model_type {
            ModelType::Upscaler => {
                if ratio_w > 3.0 {
                    "upscaler-4x".to_string()
                } else {
                    "upscaler-2x".to_string()
                }
            }
            ModelType::FrameGenerator => "framegen".to_string(),
            ModelType::Denoiser => "denoiser".to_string(),
            ModelType::RayReconstructor => "rayrecon".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_registry_new() {
        let registry = ModelRegistry::new();
        assert!(registry.get_model(ModelType::Upscaler, "upscaler-4x").is_some());
        assert!(registry.get_model(ModelType::FrameGenerator, "framegen").is_some());
        assert!(registry.get_model(ModelType::Denoiser, "denoiser").is_some());
    }

    #[test]
    fn test_auto_select() {
        let registry = ModelRegistry::new();
        let name = registry.auto_select(ModelType::Upscaler, (640, 360), (2560, 1440));
        assert_eq!(name, "upscaler-4x");
        let name2 = registry.auto_select(ModelType::Upscaler, (1280, 720), (2560, 1440));
        assert_eq!(name2, "upscaler-2x");
    }

    #[test]
    fn test_wave_model_forward() {
        let model = WaveModel::new(
            ModelType::Upscaler,
            "test".to_string(),
            (8, 8),
            (16, 16),
        )
        .unwrap();
        let input = ComplexWaveTensor::random(&[8, 8, 3], 42).unwrap();
        let output = model.forward(&input).unwrap();
        assert_eq!(output.len(), 16 * 16 * 3);
    }

    #[test]
    fn test_load_custom_model() {
        let mut registry = ModelRegistry::new();
        registry
            .load_model("fake/path", ModelType::Upscaler, "custom")
            .unwrap();
        assert!(registry.get_model(ModelType::Upscaler, "custom").is_some());
    }
}
