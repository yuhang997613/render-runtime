use crate::wave_gemm::*;
use crate::wave_nn::*;
use crate::tensor::*;
use crate::profiler::Profiler;

#[derive(Debug, Clone)]
pub enum WaveLayerType {
    Linear { in_features: usize, out_features: usize },
    ReLU,
    Sigmoid,
    Tanh,
    LeakyReLU { alpha: f32 },
    GELU,
    Softmax,
    LayerNorm { dim: usize, eps: f32 },
}

#[derive(Debug, Clone)]
pub struct WaveLayer {
    pub layer_type: WaveLayerType,
    pub weight: Option<Vec<f32>>,
    pub bias: Option<Vec<f32>>,
    pub gamma: Option<Vec<f32>>,
    pub beta: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct WaveMLP {
    pub layers: Vec<WaveLayer>,
    pub gemm_config: WaveGemmConfig,
    pub profiler: Option<Profiler>,
}

impl WaveMLP {
    pub fn new(sizes: &[usize], activations: &[&str], seed: u64, gemm_config: WaveGemmConfig) -> Self {
        assert!(sizes.len() >= 2, "MLP needs at least input and output sizes");
        assert_eq!(activations.len(), sizes.len() - 1, "Number of activations must match number of layers");

        let mut rng = XorShift64::new(seed);
        let mut layers = Vec::new();

        for i in 0..sizes.len() - 1 {
            let in_features = sizes[i];
            let out_features = sizes[i + 1];
            let layer_seed = rng.next_u64();
            let mut layer_rng = XorShift64::new(layer_seed);

            let scale = 1.0 / (in_features as f32).sqrt();
            let mut weight_ref = Vec::with_capacity(out_features * in_features);
            for _ in 0..out_features * in_features {
                let v = layer_rng.next_f32();
                weight_ref.push((v * 2.0 - 1.0) * scale);
            }
            let mut bias_data = Vec::with_capacity(out_features);
            for _ in 0..out_features {
                let v = layer_rng.next_f32();
                bias_data.push((v * 2.0 - 1.0) * scale);
            }

            let mut weight_data = vec![0.0f32; in_features * out_features];
            for k in 0..in_features {
                for j in 0..out_features {
                    weight_data[k * out_features + j] = weight_ref[j * in_features + k];
                }
            }

            layers.push(WaveLayer {
                layer_type: WaveLayerType::Linear { in_features, out_features },
                weight: Some(weight_data),
                bias: Some(bias_data),
                gamma: None,
                beta: None,
            });

            match activations[i] {
                "relu" => layers.push(WaveLayer { layer_type: WaveLayerType::ReLU, weight: None, bias: None, gamma: None, beta: None }),
                "sigmoid" => layers.push(WaveLayer { layer_type: WaveLayerType::Sigmoid, weight: None, bias: None, gamma: None, beta: None }),
                "tanh" => layers.push(WaveLayer { layer_type: WaveLayerType::Tanh, weight: None, bias: None, gamma: None, beta: None }),
                "leaky_relu" => layers.push(WaveLayer { layer_type: WaveLayerType::LeakyReLU { alpha: 0.01 }, weight: None, bias: None, gamma: None, beta: None }),
                "gelu" => layers.push(WaveLayer { layer_type: WaveLayerType::GELU, weight: None, bias: None, gamma: None, beta: None }),
                "softmax" => layers.push(WaveLayer { layer_type: WaveLayerType::Softmax, weight: None, bias: None, gamma: None, beta: None }),
                "" => {}
                other => panic!("Unknown activation: {}", other),
            }
        }

        WaveMLP { layers, gemm_config, profiler: None }
    }

    pub fn from_weights(layers: Vec<WaveLayer>, gemm_config: WaveGemmConfig) -> Self {
        WaveMLP { layers, gemm_config, profiler: None }
    }

    pub fn with_profiler(mut self, profiler: Profiler) -> Self {
        self.profiler = Some(profiler);
        self
    }

    pub fn forward(&mut self, input: &Tensor) -> MLPCallResult {
        let (output, layer_stats) = self.forward_detailed(input);

        let total_wave_ops: u64 = layer_stats.iter().map(|s| s.wave_ops).sum();
        let total_gemm_wave_ops: u64 = layer_stats.iter().filter(|s| s.layer_type == "Linear").map(|s| s.wave_ops).sum();
        let total_activation_wave_ops: u64 = layer_stats.iter().filter(|s| s.layer_type != "Linear").map(|s| s.wave_ops).sum();

        MLPCallResult {
            output,
            total_wave_ops,
            total_gemm_wave_ops,
            total_activation_wave_ops,
            num_layers: self.layers.len(),
            layer_stats,
        }
    }

    pub fn forward_detailed(&mut self, input: &Tensor) -> (Tensor, Vec<LayerPerfStats>) {
        let mut x = input.clone();
        let mut layer_stats = Vec::new();

        if let Some(prof) = self.profiler.as_mut() {
            prof.begin_range("Inference");
        }

        for (idx, layer) in self.layers.iter().enumerate() {
            let layer_name = format!("layer_{}_{}", idx, match &layer.layer_type {
                WaveLayerType::Linear {..} => "Linear",
                WaveLayerType::ReLU => "ReLU",
                WaveLayerType::Sigmoid => "Sigmoid",
                WaveLayerType::Tanh => "Tanh",
                WaveLayerType::LeakyReLU {..} => "LeakyReLU",
                WaveLayerType::GELU => "GELU",
                WaveLayerType::Softmax => "Softmax",
                WaveLayerType::LayerNorm {..} => "LayerNorm",
            });

            if let Some(prof) = self.profiler.as_mut() {
                prof.begin_range(&layer_name);
            }

            let input_shape = x.shape.dims.clone();
            let (output, wave_ops, layer_type_str) = match &layer.layer_type {
                WaveLayerType::Linear { in_features, out_features } => {
                    let rank = x.shape.rank();
                    let batch_dims = &x.shape.dims[..rank - 1];
                    let batch_size: usize = batch_dims.iter().product();

                    let weight = layer.weight.as_ref().unwrap();
                    let bias = layer.bias.as_ref().unwrap();

                    let mut c = vec![0.0f32; batch_size * out_features];

                    let result = wave_gemm(
                        batch_size, *out_features, *in_features,
                        1.0, &x.data, *in_features,
                        weight, *out_features,
                        0.0, &mut c, *out_features,
                        &self.gemm_config,
                    );

                    let mut output_data = vec![0.0f32; batch_size * out_features];
                    for b in 0..batch_size {
                        for j in 0..*out_features {
                            output_data[b * out_features + j] = c[b * out_features + j] + bias[j];
                        }
                    }

                    let mut out_shape = batch_dims.to_vec();
                    out_shape.push(*out_features);
                    (Tensor::from_data(&out_shape, &output_data), result.wave_ops, "Linear")
                }
                WaveLayerType::ReLU => {
                    let numel = x.data.len();
                    let wave_ops = estimate_elementwise_wave_ops(numel, self.gemm_config.wave_size);
                    (Tensor::from_data(&x.shape.dims, &wave_relu(&x.data)), wave_ops, "ReLU")
                }
                WaveLayerType::Sigmoid => {
                    let numel = x.data.len();
                    let wave_ops = estimate_elementwise_wave_ops(numel, self.gemm_config.wave_size);
                    (Tensor::from_data(&x.shape.dims, &wave_sigmoid(&x.data)), wave_ops, "Sigmoid")
                }
                WaveLayerType::Tanh => {
                    let numel = x.data.len();
                    let wave_ops = estimate_elementwise_wave_ops(numel, self.gemm_config.wave_size);
                    (Tensor::from_data(&x.shape.dims, &wave_tanh(&x.data)), wave_ops, "Tanh")
                }
                WaveLayerType::LeakyReLU { alpha } => {
                    let numel = x.data.len();
                    let wave_ops = estimate_elementwise_wave_ops(numel, self.gemm_config.wave_size);
                    (Tensor::from_data(&x.shape.dims, &wave_leaky_relu(&x.data, *alpha)), wave_ops, "LeakyReLU")
                }
                WaveLayerType::GELU => {
                    let numel = x.data.len();
                    let wave_ops = estimate_elementwise_wave_ops(numel, self.gemm_config.wave_size);
                    (Tensor::from_data(&x.shape.dims, &wave_gelu(&x.data)), wave_ops, "GELU")
                }
                WaveLayerType::Softmax => {
                    let rank = x.shape.rank();
                    let last_dim = x.shape.dims[rank - 1];
                    let numel = x.data.len();
                    let wave_ops = estimate_elementwise_wave_ops(numel, self.gemm_config.wave_size);
                    (Tensor::from_data(&x.shape.dims, &wave_softmax(&x.data, last_dim)), wave_ops, "Softmax")
                }
                WaveLayerType::LayerNorm { dim, eps } => {
                    let numel = x.data.len();
                    let wave_ops = estimate_elementwise_wave_ops(numel, self.gemm_config.wave_size);
                    let normalized = wave_layer_norm(&x.data, *dim, *eps);
                    let gamma = layer.gamma.as_ref().unwrap();
                    let beta = layer.beta.as_ref().unwrap();

                    let mut output_data = vec![0.0f32; numel];
                    let num_rows = numel / dim;
                    for row in 0..num_rows {
                        for i in 0..*dim {
                            let idx = row * dim + i;
                            output_data[idx] = gamma[i] * normalized[idx] + beta[i];
                        }
                    }

                    (Tensor::from_data(&x.shape.dims, &output_data), wave_ops, "LayerNorm")
                }
            };

            layer_stats.push(LayerPerfStats {
                layer_name: format!("layer_{}_{}", idx, layer_type_str),
                layer_type: layer_type_str.to_string(),
                wave_ops,
                input_shape,
                output_shape: output.shape.dims.clone(),
            });

            if let Some(prof) = self.profiler.as_mut() {
                prof.end_range(&layer_name);
            }

            x = output;
        }

        if let Some(prof) = self.profiler.as_mut() {
            prof.end_range("Inference");
        }

        (x, layer_stats)
    }
}

fn estimate_elementwise_wave_ops(num_elements: usize, wave_size: u32) -> u64 {
    let ws = wave_size as usize;
    ((num_elements + ws - 1) / ws) as u64
}

#[derive(Debug, Clone)]
pub struct MLPCallResult {
    pub output: Tensor,
    pub total_wave_ops: u64,
    pub total_gemm_wave_ops: u64,
    pub total_activation_wave_ops: u64,
    pub num_layers: usize,
    pub layer_stats: Vec<LayerPerfStats>,
}

#[derive(Debug, Clone)]
pub struct LayerPerfStats {
    pub layer_name: String,
    pub layer_type: String,
    pub wave_ops: u64,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct WaveHardwareSpec {
    pub name: String,
    pub num_pcus: u32,
    pub wave_size: u32,
    pub frequency_ghz: f32,
    pub mem_bandwidth_gbs: f32,
    pub shared_mem_kb_per_pcu: f32,
    pub fp32_tflops_peak: f32,
}

impl WaveHardwareSpec {
    pub fn zeus_pc() -> Self {
        WaveHardwareSpec {
            name: "ZEUS-PC".to_string(),
            num_pcus: 1024,
            wave_size: 32,
            frequency_ghz: 2.0,
            mem_bandwidth_gbs: 256.0,
            shared_mem_kb_per_pcu: 64.0,
            fp32_tflops_peak: 65.536,
        }
    }

    pub fn zeus_mobile() -> Self {
        WaveHardwareSpec {
            name: "ZEUS-Mobile".to_string(),
            num_pcus: 256,
            wave_size: 32,
            frequency_ghz: 1.5,
            mem_bandwidth_gbs: 64.0,
            shared_mem_kb_per_pcu: 32.0,
            fp32_tflops_peak: 24.576,
        }
    }
}

pub struct WavePerfAnalyzer {
    pub hardware: WaveHardwareSpec,
}

impl WavePerfAnalyzer {
    pub fn new(hardware: WaveHardwareSpec) -> Self {
        WavePerfAnalyzer { hardware }
    }

    pub fn analyze_gemm(&self, m: usize, n: usize, k: usize) -> GemmProfileResult {
        let config = WaveGemmConfig::default();
        let wave_ops = estimate_wave_gemm_ops(m, n, k, &config);
        let flops = 2u64 * m as u64 * n as u64 * k as u64;
        let time_s = wave_ops as f32 / (self.hardware.num_pcus as f32 * self.hardware.frequency_ghz * 1e9);
        let tflops = flops as f32 / time_s / 1e12;

        GemmProfileResult {
            m, n, k,
            wave_ops,
            time_ms: time_s * 1000.0,
            tflops,
            peak_util: tflops / self.hardware.fp32_tflops_peak,
            flops,
        }
    }

    pub fn analyze_mlp(&self, sizes: &[usize], batch_size: usize) -> MLPProfileResult {
        let mut total_wave_ops = 0u64;
        let mut layer_times_ms = Vec::new();

        for i in 0..sizes.len() - 1 {
            let (m, k, n) = (batch_size, sizes[i], sizes[i + 1]);
            let result = self.analyze_gemm(m, n, k);
            total_wave_ops += result.wave_ops;
            layer_times_ms.push((format!("Linear_{}_{}", sizes[i], sizes[i + 1]), result.time_ms));
        }

        let total_time_ms = layer_times_ms.iter().map(|(_, t)| t).sum::<f32>();
        let compute_bound = total_time_ms > 0.0;

        MLPProfileResult {
            total_time_ms,
            total_wave_ops,
            compute_time_ms: total_time_ms,
            memory_time_ms: 0.0,
            bound_by: if compute_bound { "compute" } else { "memory" }.to_string(),
            achieved_tflops: 0.0,
            peak_utilization: 0.0,
            layer_times_ms,
        }
    }

    pub fn analyze_conv2d(&self, n: usize, c_in: usize, h: usize, w: usize,
                          c_out: usize, kh: usize, kw: usize,
                          stride: (usize, usize), padding: (usize, usize)) -> ConvProfileResult {
        let h_out = (h + 2 * padding.0 - kh) / stride.0 + 1;
        let w_out = (w + 2 * padding.1 - kw) / stride.1 + 1;
        let flops = 2u64 * n as u64 * c_out as u64 * h_out as u64 * w_out as u64 * c_in as u64 * kh as u64 * kw as u64;

        let config = WaveGemmConfig::default();
        let gemm_m = n * h_out * w_out;
        let gemm_n = c_out;
        let gemm_k = c_in * kh * kw;
        let wave_ops = estimate_wave_gemm_ops(gemm_m, gemm_n, gemm_k, &config);

        let time_s = wave_ops as f32 / (self.hardware.num_pcus as f32 * self.hardware.frequency_ghz * 1e9);
        let tflops = flops as f32 / time_s / 1e12;
        let arithmetic_intensity = flops as f32 / (gemm_m as f32 * gemm_k as f32 * 4.0 + gemm_n as f32 * gemm_k as f32 * 4.0);

        ConvProfileResult {
            output_shape: [n, c_out, h_out, w_out],
            wave_ops,
            time_ms: time_s * 1000.0,
            tflops,
            peak_util: tflops / self.hardware.fp32_tflops_peak,
            arithmetic_intensity,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MLPProfileResult {
    pub total_time_ms: f32,
    pub total_wave_ops: u64,
    pub compute_time_ms: f32,
    pub memory_time_ms: f32,
    pub bound_by: String,
    pub achieved_tflops: f32,
    pub peak_utilization: f32,
    pub layer_times_ms: Vec<(String, f32)>,
}

#[derive(Debug, Clone)]
pub struct GemmProfileResult {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub wave_ops: u64,
    pub time_ms: f32,
    pub tflops: f32,
    pub peak_util: f32,
    pub flops: u64,
}

#[derive(Debug, Clone)]
pub struct ConvProfileResult {
    pub output_shape: [usize; 4],
    pub wave_ops: u64,
    pub time_ms: f32,
    pub tflops: f32,
    pub peak_util: f32,
    pub arithmetic_intensity: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave_mlp_creation() {
        let sizes = &[4, 8, 4, 2];
        let activations = &["relu", "relu", ""];
        let gemm_config = WaveGemmConfig::default();
        let mlp = WaveMLP::new(sizes, activations, 42, gemm_config);

        assert_eq!(mlp.layers.len(), 5);
        assert!(matches!(mlp.layers[0].layer_type, WaveLayerType::Linear { in_features: 4, out_features: 8 }));
        assert!(matches!(mlp.layers[1].layer_type, WaveLayerType::ReLU));
        assert!(matches!(mlp.layers[2].layer_type, WaveLayerType::Linear { in_features: 8, out_features: 4 }));
        assert!(matches!(mlp.layers[3].layer_type, WaveLayerType::ReLU));
        assert!(matches!(mlp.layers[4].layer_type, WaveLayerType::Linear { in_features: 4, out_features: 2 }));
    }

    #[test]
    fn test_wave_mlp_forward() {
        let sizes = &[4, 8, 2];
        let activations = &["relu", ""];
        let gemm_config = WaveGemmConfig::default();
        let mut mlp = WaveMLP::new(sizes, activations, 42, gemm_config);

        let input = Tensor::rand(&[2, 4], 123);
        let result = mlp.forward(&input);

        assert_eq!(result.output.shape.dims, vec![2, 2]);
        assert_eq!(result.num_layers, 3);
        assert!(result.total_wave_ops > 0);
    }

    #[test]
    fn test_wave_mlp_vs_reference() {
        let sizes = &[4, 8, 2];
        let activations = &["relu", ""];
        let gemm_config = WaveGemmConfig::default();
        let mut mlp = WaveMLP::new(sizes, activations, 42, gemm_config);

        let ref_mlp = MLP::new(sizes, 42);

        let input = Tensor::rand(&[2, 4], 123);
        let wave_result = mlp.forward(&input);
        let ref_result = ref_mlp.forward(&input);

        assert_eq!(wave_result.output.shape.dims, ref_result.shape.dims);

        for i in 0..wave_result.output.data.len() {
            let diff = (wave_result.output.data[i] - ref_result.data[i]).abs();
            assert!(diff < 1e-4, "Mismatch at {}: wave={}, ref={}, diff={}", i, wave_result.output.data[i], ref_result.data[i], diff);
        }
    }

    #[test]
    fn test_layer_perf_stats() {
        let sizes = &[4, 8, 2];
        let activations = &["relu", ""];
        let gemm_config = WaveGemmConfig::default();
        let mut mlp = WaveMLP::new(sizes, activations, 42, gemm_config);

        let input = Tensor::rand(&[2, 4], 123);
        let (output, stats) = mlp.forward_detailed(&input);

        assert_eq!(output.shape.dims, vec![2, 2]);
        assert_eq!(stats.len(), 3);
        assert_eq!(stats[0].layer_type, "Linear");
        assert_eq!(stats[1].layer_type, "ReLU");
        assert_eq!(stats[2].layer_type, "Linear");
    }

    #[test]
    fn test_hardware_spec() {
        let zeus_pc = WaveHardwareSpec::zeus_pc();
        assert_eq!(zeus_pc.name, "ZEUS-PC");
        assert_eq!(zeus_pc.num_pcus, 1024);
        assert_eq!(zeus_pc.wave_size, 32);
        assert_eq!(zeus_pc.frequency_ghz, 2.0);
        assert_eq!(zeus_pc.mem_bandwidth_gbs, 256.0);
        assert_eq!(zeus_pc.fp32_tflops_peak, 65.536);
    }

    #[test]
    fn test_analyze_gemm() {
        let hw = WaveHardwareSpec::zeus_pc();
        let analyzer = WavePerfAnalyzer::new(hw);
        let result = analyzer.analyze_gemm(1024, 1024, 1024);

        assert!(result.wave_ops > 0);
        assert!(result.time_ms > 0.0);
        assert!(result.tflops > 0.0);
        assert!(result.peak_util > 0.0);
    }

    #[test]
    fn test_analyze_mlp() {
        let hw = WaveHardwareSpec::zeus_pc();
        let analyzer = WavePerfAnalyzer::new(hw);
        let sizes = &[784, 512, 256, 10];
        let result = analyzer.analyze_mlp(sizes, 32);

        assert!(result.total_wave_ops > 0);
        assert!(result.total_time_ms > 0.0);
        assert_eq!(result.layer_times_ms.len(), 3);
    }

    #[test]
    fn test_analyze_conv2d() {
        let hw = WaveHardwareSpec::zeus_pc();
        let analyzer = WavePerfAnalyzer::new(hw);
        let result = analyzer.analyze_conv2d(16, 64, 64, 64, 128, 3, 3, (1, 1), (1, 1));

        assert_eq!(result.output_shape[0], 16);
        assert_eq!(result.output_shape[1], 128);
        assert_eq!(result.output_shape[2], 64);
        assert_eq!(result.output_shape[3], 64);
        assert!(result.wave_ops > 0);
    }

    #[test]
    fn test_bound_by_compute_or_memory() {
        let hw = WaveHardwareSpec::zeus_pc();
        let analyzer = WavePerfAnalyzer::new(hw);
        let result = analyzer.analyze_mlp(&[784, 1024, 10], 32);

        assert!(result.bound_by == "compute" || result.bound_by == "memory");
    }

    #[test]
    fn test_different_hardware() {
        let zeus_pc = WaveHardwareSpec::zeus_pc();
        let zeus_mobile = WaveHardwareSpec::zeus_mobile();

        let analyzer_pc = WavePerfAnalyzer::new(zeus_pc);
        let analyzer_mobile = WavePerfAnalyzer::new(zeus_mobile);

        let result_pc = analyzer_pc.analyze_gemm(1024, 1024, 1024);
        let result_mobile = analyzer_mobile.analyze_gemm(1024, 1024, 1024);

        assert!(result_mobile.time_ms > result_pc.time_ms);
    }

    #[test]
    fn test_tflops_calculation() {
        let hw = WaveHardwareSpec::zeus_pc();
        let analyzer = WavePerfAnalyzer::new(hw.clone());
        let result = analyzer.analyze_gemm(1024, 1024, 1024);

        assert!(result.tflops > 0.0);
        assert!(result.wave_ops > 0);
        assert!(result.time_ms > 0.0);
    }

    #[test]
    fn test_small_mlp() {
        let sizes = &[2, 4, 1];
        let activations = &["sigmoid", ""];
        let gemm_config = WaveGemmConfig::default();
        let mut mlp = WaveMLP::new(sizes, activations, 42, gemm_config);

        let input = Tensor::from_data(&[1, 2], &[0.5, -0.5]);
        let result = mlp.forward(&input);

        assert_eq!(result.output.shape.dims, vec![1, 1]);
        assert_eq!(result.num_layers, 3);
        assert!(result.total_wave_ops > 0);
    }

    #[test]
    fn test_wave_mlp_with_profiler() {
        let sizes = &[4, 8, 2];
        let activations = &["relu", ""];
        let gemm_config = WaveGemmConfig::default();
        let profiler = Profiler::new();
        let mut mlp = WaveMLP::new(sizes, activations, 42, gemm_config).with_profiler(profiler);

        let input = Tensor::rand(&[2, 4], 123);
        let result = mlp.forward(&input);

        assert_eq!(result.output.shape.dims, vec![2, 2]);
        assert!(mlp.profiler.is_some());

        let stats = mlp.profiler.as_ref().unwrap().get_stats();
        assert!(stats.contains_key("Inference"));
        assert!(stats.contains_key("layer_0_Linear"));
        assert!(stats.contains_key("layer_1_ReLU"));
        assert!(stats.contains_key("layer_2_Linear"));
    }
}