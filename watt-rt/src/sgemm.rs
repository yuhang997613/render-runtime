#[derive(Debug, Clone)]
pub struct SgemmConfig {
    pub block_size_m: u32,
    pub block_size_n: u32,
    pub block_size_k: u32,
    pub use_wave_accum: bool,
}

impl Default for SgemmConfig {
    fn default() -> Self {
        Self {
            block_size_m: 64,
            block_size_n: 64,
            block_size_k: 16,
            use_wave_accum: true,
        }
    }
}

const WAVE_LANE_COUNT: usize = 32;

pub fn sgemm_reference(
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
) {
    assert!(m > 0 && n > 0 && k > 0, "Matrix dimensions must be positive");
    assert!(a.len() >= m * lda, "Matrix A is too small");
    assert!(b.len() >= k * ldb, "Matrix B is too small");
    assert!(c.len() >= m * ldc, "Matrix C is too small");

    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                sum += a[i * lda + p] * b[p * ldb + j];
            }
            c[i * ldc + j] = alpha * sum + beta * c[i * ldc + j];
        }
    }
}

pub fn sgemm_tiled(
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
    config: &SgemmConfig,
) -> u64 {
    assert!(m > 0 && n > 0 && k > 0, "Matrix dimensions must be positive");
    assert!(a.len() >= m * lda, "Matrix A is too small");
    assert!(b.len() >= k * ldb, "Matrix B is too small");
    assert!(c.len() >= m * ldc, "Matrix C is too small");

    let bm = config.block_size_m as usize;
    let bn = config.block_size_n as usize;
    let bk = config.block_size_k as usize;

    let mut wave_ops: u64 = 0;

    for i in (0..m).step_by(bm) {
        let im = (i + bm).min(m) - i;
        for j in (0..n).step_by(bn) {
            let jn = (j + bn).min(n) - j;

            let mut c_block = vec![0.0f32; im * jn];

            for p in (0..k).step_by(bk) {
                let pk = (p + bk).min(k) - p;

                wave_ops += micro_kernel(
                    im,
                    jn,
                    pk,
                    &a[i * lda + p..],
                    lda,
                    &b[p * ldb + j..],
                    ldb,
                    &mut c_block,
                    jn,
                    config.use_wave_accum,
                );
            }

            for ii in 0..im {
                for jj in 0..jn {
                    let c_idx = (i + ii) * ldc + (j + jj);
                    c[c_idx] = alpha * c_block[ii * jn + jj] + beta * c[c_idx];
                }
            }
        }
    }

    wave_ops
}

fn micro_kernel(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    use_wave_accum: bool,
) -> u64 {
    let num_waves = (n + WAVE_LANE_COUNT - 1) / WAVE_LANE_COUNT;
    let ops = (m * k * num_waves) as u64;

    if use_wave_accum && n >= WAVE_LANE_COUNT {
        for i in 0..m {
            let mut j = 0;
            while j < n {
                let j_end = (j + WAVE_LANE_COUNT).min(n);
                let j_count = j_end - j;

                let mut accum = vec![0.0f32; WAVE_LANE_COUNT];

                for p in 0..k {
                    let a_val = a[i * lda + p];
                    for lane in 0..j_count {
                        accum[lane] += a_val * b[p * ldb + j + lane];
                    }
                }

                for lane in 0..j_count {
                    c[i * ldc + j + lane] += accum[lane];
                }

                j += WAVE_LANE_COUNT;
            }
        }
    } else {
        for i in 0..m {
            for p in 0..k {
                let a_val = a[i * lda + p];
                for j in 0..n {
                    c[i * ldc + j] += a_val * b[p * ldb + j];
                }
            }
        }
    }

    ops
}

pub fn sgemm_wave_simd(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
) -> u64 {
    assert!(m > 0 && n > 0 && k > 0, "Matrix dimensions must be positive");
    assert!(a.len() >= m * k, "Matrix A is too small");
    assert!(b.len() >= k * n, "Matrix B is too small");
    assert!(c.len() >= m * n, "Matrix C is too small");

    let num_waves = (n + WAVE_LANE_COUNT - 1) / WAVE_LANE_COUNT;
    let wave_ops = (m * k * num_waves) as u64;

    for i in 0..m {
        let mut j = 0;
        while j < n {
            let j_end = (j + WAVE_LANE_COUNT).min(n);
            let j_count = j_end - j;

            let mut accum = vec![0.0f32; WAVE_LANE_COUNT];

            for p in 0..k {
                let a_val = a[i * k + p];
                for lane in 0..j_count {
                    accum[lane] += a_val * b[p * n + j + lane];
                }
            }

            for lane in 0..j_count {
                c[i * n + j + lane] = alpha * accum[lane] + c[i * n + j + lane];
            }

            j += WAVE_LANE_COUNT;
        }
    }

    wave_ops
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn test_sgemm_reference_4x4() {
        let m = 4;
        let n = 4;
        let k = 4;
        let alpha = 1.0;
        let beta = 0.0;

        let a: Vec<f32> = (1..=16).map(|x| x as f32).collect();
        let b: Vec<f32> = (1..=16).map(|x| x as f32).collect();
        let mut c = vec![0.0f32; m * n];

        sgemm_reference(m, n, k, alpha, &a, k, &b, n, beta, &mut c, n);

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
    }

    #[test]
    fn test_sgemm_reference_64x64() {
        let m = 64;
        let n = 64;
        let k = 64;
        let alpha = 0.5;
        let beta = 2.0;

        let mut rng = crate::tensor::XorShift64::new(42);
        let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.next_f32()).collect();
        let mut c1: Vec<f32> = (0..m * n).map(|_| rng.next_f32()).collect();
        let c2 = c1.clone();

        sgemm_reference(m, n, k, alpha, &a, k, &b, n, beta, &mut c1, n);

        let mut c_naive = c2;
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a[i * k + p] * b[p * n + j];
                }
                c_naive[i * n + j] = alpha * sum + beta * c_naive[i * n + j];
            }
        }

        assert!(
            matrices_equal(&c1, &c_naive, m, n, 1e-4),
            "64x64 reference SGEMM result mismatch"
        );
    }

    #[test]
    fn test_sgemm_tiled_correctness() {
        let m = 128;
        let n = 128;
        let k = 96;
        let alpha = 1.0;
        let beta = 0.0;

        let mut rng = crate::tensor::XorShift64::new(123);
        let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.next_f32()).collect();
        let mut c_ref = vec![0.0f32; m * n];
        let mut c_tiled = vec![0.0f32; m * n];

        sgemm_reference(m, n, k, alpha, &a, k, &b, n, beta, &mut c_ref, n);

        let config = SgemmConfig::default();
        let ops = sgemm_tiled(
            m, n, k, alpha, &a, k, &b, n, beta, &mut c_tiled, n, &config,
        );

        assert!(ops > 0, "wave_ops should be greater than 0");
        assert!(
            matrices_equal(&c_ref, &c_tiled, m, n, 1e-4),
            "Tiled SGEMM result mismatch with reference"
        );
    }

    #[test]
    fn test_sgemm_tiled_non_block_multiple() {
        let m = 50;
        let n = 70;
        let k = 30;
        let alpha = 1.0;
        let beta = 1.0;

        let mut rng = crate::tensor::XorShift64::new(999);
        let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.next_f32()).collect();
        let c_init: Vec<f32> = (0..m * n).map(|_| rng.next_f32()).collect();
        let mut c_ref = c_init.clone();
        let mut c_tiled = c_init.clone();

        sgemm_reference(m, n, k, alpha, &a, k, &b, n, beta, &mut c_ref, n);

        let config = SgemmConfig {
            block_size_m: 32,
            block_size_n: 32,
            block_size_k: 16,
            use_wave_accum: true,
        };
        sgemm_tiled(
            m, n, k, alpha, &a, k, &b, n, beta, &mut c_tiled, n, &config,
        );

        assert!(
            matrices_equal(&c_ref, &c_tiled, m, n, 1e-4),
            "Non-block-multiple tiled SGEMM mismatch"
        );
    }

    #[test]
    fn test_sgemm_wave_simd_correctness() {
        let m = 32;
        let n = 64;
        let k = 48;
        let alpha = 1.0;

        let mut rng = crate::tensor::XorShift64::new(777);
        let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.next_f32()).collect();
        let mut c_ref = vec![0.0f32; m * n];
        let mut c_wave = vec![0.0f32; m * n];

        sgemm_reference(m, n, k, alpha, &a, k, &b, n, 0.0, &mut c_ref, n);
        let ops = sgemm_wave_simd(m, n, k, alpha, &a, &b, &mut c_wave);

        assert!(ops > 0, "wave_ops should be greater than 0");
        assert!(
            matrices_equal(&c_ref, &c_wave, m, n, 1e-4),
            "Wave-SIMD SGEMM result mismatch with reference"
        );
    }

    #[test]
    fn test_sgemm_128x128_perf() {
        let m = 128;
        let n = 128;
        let k = 128;
        let alpha = 1.0;
        let beta = 0.0;

        let mut rng = crate::tensor::XorShift64::new(2024);
        let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.next_f32()).collect();
        let mut c_tiled = vec![0.0f32; m * n];
        let mut c_wave = vec![0.0f32; m * n];

        let config = SgemmConfig::default();
        let tiled_ops = sgemm_tiled(
            m, n, k, alpha, &a, k, &b, n, beta, &mut c_tiled, n, &config,
        );

        let wave_ops = sgemm_wave_simd(m, n, k, alpha, &a, &b, &mut c_wave);

        assert!(tiled_ops > 0, "Tiled wave_ops should be > 0");
        assert!(wave_ops > 0, "Wave-SIMD wave_ops should be > 0");

        assert!(
            matrices_equal(&c_tiled, &c_wave, m, n, 1e-4),
            "Performance test: tiled vs wave_simd results differ"
        );

        let theoretical_min = (m * n * k / WAVE_LANE_COUNT) as u64;
        assert!(
            wave_ops >= theoretical_min,
            "Wave ops ({}) should be >= theoretical minimum ({})",
            wave_ops,
            theoretical_min
        );
    }

    #[test]
    fn test_sgemm_config_default() {
        let config = SgemmConfig::default();
        assert_eq!(config.block_size_m, 64);
        assert_eq!(config.block_size_n, 64);
        assert_eq!(config.block_size_k, 16);
        assert!(config.use_wave_accum);
    }

    #[test]
    fn test_sgemm_alpha_beta() {
        let m = 8;
        let n = 8;
        let k = 8;
        let alpha = 2.0;
        let beta = 3.0;

        let mut rng = crate::tensor::XorShift64::new(555);
        let a: Vec<f32> = (0..m * k).map(|_| rng.next_f32()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.next_f32()).collect();
        let c_init: Vec<f32> = (0..m * n).map(|_| rng.next_f32()).collect();
        let mut c_ref = c_init.clone();
        let mut c_tiled = c_init.clone();

        sgemm_reference(m, n, k, alpha, &a, k, &b, n, beta, &mut c_ref, n);

        let config = SgemmConfig::default();
        sgemm_tiled(
            m, n, k, alpha, &a, k, &b, n, beta, &mut c_tiled, n, &config,
        );

        assert!(
            matrices_equal(&c_ref, &c_tiled, m, n, 1e-4),
            "Alpha/beta scaling mismatch"
        );
    }

    #[test]
    fn test_sgemm_1x1() {
        let m = 1;
        let n = 1;
        let k = 1;
        let alpha = 1.0;
        let beta = 0.0;

        let a = vec![2.0f32];
        let b = vec![3.0f32];
        let mut c = vec![0.0f32];

        sgemm_reference(m, n, k, alpha, &a, k, &b, n, beta, &mut c, n);
        assert!((c[0] - 6.0).abs() < 1e-6);

        let mut c2 = vec![0.0f32];
        sgemm_wave_simd(m, n, k, alpha, &a, &b, &mut c2);
        assert!((c2[0] - 6.0).abs() < 1e-6);
    }
}
