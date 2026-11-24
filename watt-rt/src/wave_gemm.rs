use crate::wave_tensor::{WaveLayout, WaveTensor};
use crate::tensor::Tensor;

#[derive(Debug, Clone)]
pub struct WaveGemmConfig {
    pub wave_size: u32,
    pub m_tile: u32,
    pub n_tile: u32,
    pub k_unroll: u32,
    pub use_fma: bool,
}

impl Default for WaveGemmConfig {
    fn default() -> Self {
        WaveGemmConfig {
            wave_size: 32,
            m_tile: 1,
            n_tile: 32,
            k_unroll: 4,
            use_fma: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WaveGemmResult {
    pub c: Vec<f32>,
    pub wave_ops: u64,
    pub num_waves: u64,
    pub k_iterations: u64,
    pub compute_util: f32,
}

fn wave_gemm_micro_kernel(
    k: usize,
    a_row: &[f32],
    b_cols: &[f32],
) -> ([f32; 32], u64) {
    let mut accum = [0.0f32; 32];

    for k_idx in 0..k {
        let a_val = a_row[k_idx];
        let b_base = k_idx * 32;
        for lane in 0..32 {
            accum[lane] += a_val * b_cols[b_base + lane];
        }
    }

    let wave_ops = k as u64;
    (accum, wave_ops)
}

pub fn estimate_wave_gemm_ops(
    m: usize,
    n: usize,
    k: usize,
    config: &WaveGemmConfig,
) -> u64 {
    let m_tile = config.m_tile as usize;
    let n_tile = config.n_tile as usize;
    let num_m_tiles = (m + m_tile - 1) / m_tile;
    let num_n_tiles = (n + n_tile - 1) / n_tile;
    (num_m_tiles * num_n_tiles * k) as u64
}

pub fn wave_gemm(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
    config: &WaveGemmConfig,
) -> WaveGemmResult {
    assert!(m > 0 && n > 0 && k > 0, "Matrix dimensions must be positive");
    assert!(a.len() >= m * lda, "Matrix A is too small");
    assert!(b.len() >= k * ldb, "Matrix B is too small");
    assert!(c.len() >= m * ldc, "Matrix C is too small");

    let wave_size = config.wave_size as usize;
    let m_tile = config.m_tile as usize;
    let n_tile = config.n_tile as usize;

    let num_m_tiles = (m + m_tile - 1) / m_tile;
    let num_n_tiles = (n + n_tile - 1) / n_tile;
    let total_waves = (num_m_tiles * num_n_tiles) as u64;

    let mut total_wave_ops: u64 = 0;
    let mut active_lanes_total: u64 = 0;
    let mut max_lanes_total: u64 = 0;

    for m_tile_idx in 0..num_m_tiles {
        let m_start = m_tile_idx * m_tile;
        let m_end = (m_start + m_tile).min(m);
        let m_count = m_end - m_start;

        for n_tile_idx in 0..num_n_tiles {
            let n_start = n_tile_idx * n_tile;
            let n_end = (n_start + n_tile).min(n);
            let n_count = n_end - n_start;

            for row_in_tile in 0..m_count {
                let m_row = m_start + row_in_tile;
                let a_row = &a[m_row * lda..];

                let mut b_cols = vec![0.0f32; k * wave_size];
                for k_idx in 0..k {
                    for lane in 0..n_count {
                        b_cols[k_idx * wave_size + lane] = b[k_idx * ldb + n_start + lane];
                    }
                }

                let (accum, wave_ops) = wave_gemm_micro_kernel(k, a_row, &b_cols);
                total_wave_ops += wave_ops;

                active_lanes_total += n_count as u64;
                max_lanes_total += wave_size as u64;

                for lane in 0..n_count {
                    let c_idx = m_row * ldc + n_start + lane;
                    c[c_idx] = alpha * accum[lane] + beta * c[c_idx];
                }
            }
        }
    }

    let compute_util = if max_lanes_total > 0 {
        active_lanes_total as f32 / max_lanes_total as f32
    } else {
        0.0
    };

    WaveGemmResult {
        c: c.to_vec(),
        wave_ops: total_wave_ops,
        num_waves: total_waves,
        k_iterations: k as u64,
        compute_util,
    }
}

pub fn wave_gemm_tensor(
    a: &WaveTensor,
    b: &WaveTensor,
    c: &mut WaveTensor,
    alpha: f32,
    beta: f32,
    config: &WaveGemmConfig,
) -> WaveGemmResult {
    assert_eq!(a.shape.len(), 2, "A must be 2D");
    assert_eq!(b.shape.len(), 2, "B must be 2D");
    assert_eq!(c.shape.len(), 2, "C must be 2D");

    let m = a.shape[0];
    let k_a = a.shape[1];
    let k_b = b.shape[0];
    let n = b.shape[1];

    assert_eq!(k_a, k_b, "Inner dimensions must match");
    assert_eq!(c.shape[0], m, "C rows must match A rows");
    assert_eq!(c.shape[1], n, "C cols must match B cols");

    let a_tensor = a.to_tensor();
    let b_tensor = b.to_tensor();

    let mut c_data = c.data.clone();
    let c_ldc = c.wave_shape[1];

    let result = wave_gemm(
        m,
        n,
        k_a,
        alpha,
        &a_tensor.data,
        k_a,
        &b_tensor.data,
        n,
        beta,
        &mut c_data,
        c_ldc,
        config,
    );

    let c_result_tensor = Tensor::from_data(&[m, n], &result.c[..m * n]);
    match c.layout {
        WaveLayout::RowMajor => {
            let wt = WaveTensor::from_data(&[m, n], WaveLayout::RowMajor, &c_result_tensor.data);
            c.data.copy_from_slice(&wt.data);
        }
        WaveLayout::WaveChannel32 => {
            let wt = WaveTensor::from_tensor_channel_last(&c_result_tensor);
            c.data.copy_from_slice(&wt.data);
        }
        WaveLayout::WaveTileMk => {
            let wt = WaveTensor::from_data(&[m, n], WaveLayout::RowMajor, &c_result_tensor.data);
            c.data.copy_from_slice(&wt.data);
        }
    }

    result
}

pub fn wave_gemm_vs_reference(
    m: usize,
    n: usize,
    k: usize,
) -> (f32, WaveGemmResult) {
    use crate::sgemm::sgemm_reference;

    let mut rng = crate::tensor::XorShift64::new(42);
    let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
    let b: Vec<f32> = (0..k * n).map(|_| rng.next_f32()).collect();
    let c_init: Vec<f32> = (0..m * n).map(|_| rng.next_f32()).collect();

    let alpha = 1.0;
    let beta = 0.0;

    let mut c_ref = c_init.clone();
    sgemm_reference(m, n, k, alpha, &a, k, &b, n, beta, &mut c_ref, n);

    let mut c_wave = c_init.clone();
    let config = WaveGemmConfig::default();
    let result = wave_gemm(m, n, k, alpha, &a, k, &b, n, beta, &mut c_wave, n, &config);

    let mut max_err = 0.0f32;
    for i in 0..m * n {
        let err = (c_ref[i] - c_wave[i]).abs();
        if err > max_err {
            max_err = err;
        }
    }

    (max_err, result)
}

pub struct WaveGemmPerfModel {
    pub frequency_ghz: f32,
    pub wave_size: u32,
    pub num_pcus: u32,
}

impl WaveGemmPerfModel {
    pub fn default_zeus() -> Self {
        WaveGemmPerfModel {
            frequency_ghz: 2.0,
            wave_size: 32,
            num_pcus: 1024,
        }
    }

    pub fn estimate_runtime_s(&self, m: usize, n: usize, k: usize) -> f32 {
        let config = WaveGemmConfig::default();
        let total_wave_ops = estimate_wave_gemm_ops(m, n, k, &config) as f32;
        let waves_per_cycle = self.num_pcus as f32;
        let cycles = total_wave_ops / waves_per_cycle;
        cycles / (self.frequency_ghz * 1e9)
    }

    pub fn estimate_tflops(&self, m: usize, n: usize, k: usize) -> f32 {
        let flops = 2.0 * m as f32 * n as f32 * k as f32;
        let time_s = self.estimate_runtime_s(m, n, k);
        flops / time_s / 1e12
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sgemm::sgemm_reference;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps * (1.0 + a.abs().max(b.abs()))
    }

    fn matrices_equal(c1: &[f32], c2: &[f32], m: usize, n: usize, eps: f32) -> bool {
        for i in 0..m {
            for j in 0..n {
                if !approx_eq(c1[i * n + j], c2[i * n + j], eps) {
                    return false;
                }
            }
        }
        true
    }

    #[test]
    fn test_micro_kernel() {
        let k = 4;
        let a_row = vec![1.0, 2.0, 3.0, 4.0];
        let mut b_cols = vec![0.0f32; 4 * 32];
        for k_idx in 0..4 {
            for lane in 0..32 {
                b_cols[k_idx * 32 + lane] = (k_idx * 32 + lane) as f32;
            }
        }

        let (result, ops) = wave_gemm_micro_kernel(k, &a_row, &b_cols);
        assert_eq!(ops, 4);

        for lane in 0..32 {
            let mut expected = 0.0f32;
            for k_idx in 0..4 {
                expected += a_row[k_idx] * b_cols[k_idx * 32 + lane];
            }
            assert!((result[lane] - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn test_wave_gemm_4x4() {
        let m = 4;
        let n = 4;
        let k = 4;
        let alpha = 1.0;
        let beta = 0.0;

        let a: Vec<f32> = (1..=16).map(|x| x as f32).collect();
        let b: Vec<f32> = (1..=16).map(|x| x as f32).collect();
        let mut c = vec![0.0f32; m * n];

        let config = WaveGemmConfig::default();
        let result = wave_gemm(m, n, k, alpha, &a, k, &b, n, beta, &mut c, n, &config);

        let expected = [
            90.0, 100.0, 110.0, 120.0,
            202.0, 228.0, 254.0, 280.0,
            314.0, 356.0, 398.0, 440.0,
            426.0, 484.0, 542.0, 600.0,
        ];

        for i in 0..m * n {
            assert!(
                approx_eq(c[i], expected[i], 1e-4),
                "Mismatch at {}: got {}, expected {}",
                i,
                c[i],
                expected[i]
            );
        }

        assert!(result.wave_ops > 0);
        assert!(result.num_waves > 0);
    }

    #[test]
    fn test_wave_gemm_32x32x32() {
        let m = 32;
        let n = 32;
        let k = 32;
        let alpha = 1.0;
        let beta = 0.0;

        let mut rng = crate::tensor::XorShift64::new(123);
        let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.next_f32()).collect();
        let mut c_ref = vec![0.0f32; m * n];
        let mut c_wave = vec![0.0f32; m * n];

        sgemm_reference(m, n, k, alpha, &a, k, &b, n, beta, &mut c_ref, n);

        let config = WaveGemmConfig::default();
        let result = wave_gemm(m, n, k, alpha, &a, k, &b, n, beta, &mut c_wave, n, &config);

        assert!(
            matrices_equal(&c_ref, &c_wave, m, n, 1e-4),
            "32x32x32 WaveGEMM result mismatch"
        );

        assert_eq!(result.num_waves, 32);
        assert_eq!(result.k_iterations, 32);
        assert!((result.compute_util - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_wave_gemm_64x64x64() {
        let m = 64;
        let n = 64;
        let k = 64;
        let alpha = 1.0;
        let beta = 0.0;

        let mut rng = crate::tensor::XorShift64::new(456);
        let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.next_f32()).collect();
        let mut c_ref = vec![0.0f32; m * n];
        let mut c_wave = vec![0.0f32; m * n];

        sgemm_reference(m, n, k, alpha, &a, k, &b, n, beta, &mut c_ref, n);

        let config = WaveGemmConfig::default();
        wave_gemm(m, n, k, alpha, &a, k, &b, n, beta, &mut c_wave, n, &config);

        assert!(
            matrices_equal(&c_ref, &c_wave, m, n, 1e-4),
            "64x64x64 WaveGEMM result mismatch"
        );
    }

    #[test]
    fn test_wave_gemm_correctness() {
        let m = 128;
        let n = 96;
        let k = 64;

        let (max_err, _) = wave_gemm_vs_reference(m, n, k);
        assert!(
            max_err < 1e-4,
            "Max error {} exceeds threshold 1e-4",
            max_err
        );
    }

    #[test]
    fn test_wave_gemm_alpha_beta() {
        let m = 16;
        let n = 16;
        let k = 16;
        let alpha = 2.5;
        let beta = 3.0;

        let mut rng = crate::tensor::XorShift64::new(789);
        let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.next_f32()).collect();
        let c_init: Vec<f32> = (0..m * n).map(|_| rng.next_f32()).collect();

        let mut c_ref = c_init.clone();
        sgemm_reference(m, n, k, alpha, &a, k, &b, n, beta, &mut c_ref, n);

        let mut c_wave = c_init.clone();
        let config = WaveGemmConfig::default();
        wave_gemm(m, n, k, alpha, &a, k, &b, n, beta, &mut c_wave, n, &config);

        assert!(
            matrices_equal(&c_ref, &c_wave, m, n, 1e-4),
            "Alpha/beta scaling mismatch"
        );
    }

    #[test]
    fn test_estimate_wave_ops() {
        let config = WaveGemmConfig::default();

        let ops_32 = estimate_wave_gemm_ops(32, 32, 32, &config);
        assert_eq!(ops_32, 32 * 1 * 32);

        let ops_64 = estimate_wave_gemm_ops(64, 64, 64, &config);
        assert_eq!(ops_64, 64 * 2 * 64);

        let ops_rect = estimate_wave_gemm_ops(16, 64, 32, &config);
        assert_eq!(ops_rect, 16 * 2 * 32);

        let ops_small = estimate_wave_gemm_ops(4, 4, 4, &config);
        assert_eq!(ops_small, 4 * 1 * 4);
    }

    #[test]
    fn test_wave_gemm_tensor() {
        let m = 32;
        let n = 32;
        let k = 32;
        let alpha = 1.0;
        let beta = 0.0;

        let mut rng = crate::tensor::XorShift64::new(111);
        let a_data: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let b_data: Vec<f32> = (0..k * n).map(|_| rng.next_f32()).collect();

        let a = WaveTensor::from_data(&[m, k], WaveLayout::RowMajor, &a_data);
        let b = WaveTensor::from_data(&[k, n], WaveLayout::RowMajor, &b_data);
        let mut c = WaveTensor::zeros(&[m, n], WaveLayout::WaveChannel32);

        let config = WaveGemmConfig::default();
        let result = wave_gemm_tensor(&a, &b, &mut c, alpha, beta, &config);

        assert!(result.wave_ops > 0);

        let c_tensor = c.to_tensor();
        let mut c_ref = vec![0.0f32; m * n];
        sgemm_reference(m, n, k, alpha, &a_data, k, &b_data, n, beta, &mut c_ref, n);

        assert!(
            matrices_equal(&c_ref, &c_tensor.data, m, n, 1e-4),
            "WaveTensor GEMM result mismatch"
        );
    }

    #[test]
    fn test_perf_model() {
        let model = WaveGemmPerfModel::default_zeus();
        assert_eq!(model.frequency_ghz, 2.0);
        assert_eq!(model.wave_size, 32);
        assert_eq!(model.num_pcus, 1024);

        let runtime = model.estimate_runtime_s(1024, 1024, 1024);
        assert!(runtime > 0.0);

        let tflops = model.estimate_tflops(1024, 1024, 1024);
        assert!(tflops > 0.0);
    }

    #[test]
    fn test_rectangular() {
        let m = 16;
        let n = 64;
        let k = 32;
        let alpha = 1.0;
        let beta = 0.0;

        let mut rng = crate::tensor::XorShift64::new(222);
        let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.next_f32()).collect();
        let mut c_ref = vec![0.0f32; m * n];
        let mut c_wave = vec![0.0f32; m * n];

        sgemm_reference(m, n, k, alpha, &a, k, &b, n, beta, &mut c_ref, n);

        let config = WaveGemmConfig::default();
        wave_gemm(m, n, k, alpha, &a, k, &b, n, beta, &mut c_wave, n, &config);

        assert!(
            matrices_equal(&c_ref, &c_wave, m, n, 1e-4),
            "Rectangular GEMM result mismatch"
        );
    }
}
