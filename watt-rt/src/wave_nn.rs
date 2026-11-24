use crate::wave_gemm::{wave_gemm, estimate_wave_gemm_ops, WaveGemmConfig, WaveGemmResult};
use crate::tensor::Tensor;

pub fn wave_relu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

pub fn wave_relu(x: &[f32]) -> Vec<f32> {
    let mut result = x.to_vec();
    wave_relu_inplace(&mut result);
    result
}

pub fn wave_sigmoid_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = 1.0 / (1.0 + (-*v).exp());
    }
}

pub fn wave_sigmoid(x: &[f32]) -> Vec<f32> {
    let mut result = x.to_vec();
    wave_sigmoid_inplace(&mut result);
    result
}

pub fn wave_tanh_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = v.tanh();
    }
}

pub fn wave_tanh(x: &[f32]) -> Vec<f32> {
    let mut result = x.to_vec();
    wave_tanh_inplace(&mut result);
    result
}

pub fn wave_leaky_relu_inplace(x: &mut [f32], alpha: f32) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v *= alpha;
        }
    }
}

pub fn wave_leaky_relu(x: &[f32], alpha: f32) -> Vec<f32> {
    let mut result = x.to_vec();
    wave_leaky_relu_inplace(&mut result, alpha);
    result
}

pub fn wave_gelu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        let t = 1.0 / (1.0 + (-1.702 * *v).exp());
        *v = *v * t;
    }
}

pub fn wave_gelu(x: &[f32]) -> Vec<f32> {
    let mut result = x.to_vec();
    wave_gelu_inplace(&mut result);
    result
}

pub fn wave_softmax(x: &[f32], last_dim: usize) -> Vec<f32> {
    assert!(last_dim > 0, "last_dim must be positive");
    assert_eq!(x.len() % last_dim, 0, "x length must be divisible by last_dim");
    let num_rows = x.len() / last_dim;
    let mut result = vec![0.0f32; x.len()];

    for row in 0..num_rows {
        let start = row * last_dim;
        let end = start + last_dim;
        let slice = &x[start..end];

        let max_val = slice.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));

        let mut exp_sum = 0.0f32;
        for &v in slice {
            exp_sum += (v - max_val).exp();
        }

        let inv_sum = 1.0 / exp_sum;
        for i in 0..last_dim {
            result[start + i] = (x[start + i] - max_val).exp() * inv_sum;
        }
    }

    result
}

pub fn wave_layer_norm(x: &[f32], last_dim: usize, eps: f32) -> Vec<f32> {
    assert!(last_dim > 0, "last_dim must be positive");
    assert_eq!(x.len() % last_dim, 0, "x length must be divisible by last_dim");
    let num_rows = x.len() / last_dim;
    let mut result = vec![0.0f32; x.len()];

    for row in 0..num_rows {
        let start = row * last_dim;
        let end = start + last_dim;
        let slice = &x[start..end];

        let mut sum = 0.0f32;
        for &v in slice {
            sum += v;
        }
        let mean = sum / last_dim as f32;

        let mut var_sum = 0.0f32;
        for &v in slice {
            let diff = v - mean;
            var_sum += diff * diff;
        }
        let var = var_sum / last_dim as f32;
        let inv_std = 1.0 / (var + eps).sqrt();

        for i in 0..last_dim {
            result[start + i] = (x[start + i] - mean) * inv_std;
        }
    }

    result
}

pub fn wave_im2col(
    input: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    stride: (usize, usize),
    padding: (usize, usize),
) -> (Vec<f32>, usize, usize) {
    let (stride_h, stride_w) = stride;
    let (pad_h, pad_w) = padding;

    let h_out = (h + 2 * pad_h - kh) / stride_h + 1;
    let w_out = (w + 2 * pad_w - kw) / stride_w + 1;

    let rows = c_in * kh * kw;
    let cols = h_out * w_out;
    let mut result = vec![0.0f32; rows * cols];

    for c in 0..c_in {
        for kh_idx in 0..kh {
            for kw_idx in 0..kw {
                let row = c * kh * kw + kh_idx * kw + kw_idx;
                for oh in 0..h_out {
                    for ow in 0..w_out {
                        let col = oh * w_out + ow;
                        let ih = oh as isize * stride_h as isize + kh_idx as isize - pad_h as isize;
                        let iw = ow as isize * stride_w as isize + kw_idx as isize - pad_w as isize;
                        let val = if ih >= 0 && ih < h as isize && iw >= 0 && iw < w as isize {
                            input[c * h * w + ih as usize * w + iw as usize]
                        } else {
                            0.0
                        };
                        result[row * cols + col] = val;
                    }
                }
            }
        }
    }

    (result, rows, cols)
}

pub fn wave_conv2d(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&[f32]>,
    stride: (usize, usize),
    padding: (usize, usize),
    config: &WaveGemmConfig,
) -> (Tensor, WaveGemmResult) {
    assert_eq!(input.shape.rank(), 4, "Input must be 4D [N, C_in, H, W]");
    assert_eq!(weight.shape.rank(), 4, "Weight must be 4D [C_out, C_in, kH, kW]");

    let n = input.shape.dims[0];
    let c_in = input.shape.dims[1];
    let h = input.shape.dims[2];
    let w = input.shape.dims[3];

    let c_out = weight.shape.dims[0];
    assert_eq!(c_in, weight.shape.dims[1], "Input channels mismatch");
    let kh = weight.shape.dims[2];
    let kw = weight.shape.dims[3];

    let (stride_h, stride_w) = stride;
    let (pad_h, pad_w) = padding;

    let h_out = (h + 2 * pad_h - kh) / stride_h + 1;
    let w_out = (w + 2 * pad_w - kw) / stride_w + 1;

    let mut output = Tensor::zeros(&[n, c_out, h_out, w_out]);
    let mut total_wave_ops: u64 = 0;
    let mut total_num_waves: u64 = 0;
    let mut total_k_iterations: u64 = 0;
    let mut total_compute_util_sum: f32 = 0.0;
    let mut batch_count: u64 = 0;

    let k = c_in * kh * kw;
    let m = c_out;
    let n_cols = h_out * w_out;

    let weight_reshaped: Vec<f32> = weight.data.clone();

    for batch in 0..n {
        let input_slice = &input.data[batch * c_in * h * w..(batch + 1) * c_in * h * w];
        let (col_data, rows, cols) = wave_im2col(input_slice, c_in, h, w, kh, kw, stride, padding);
        assert_eq!(rows, k);
        assert_eq!(cols, n_cols);

        let mut gemm_out = vec![0.0f32; m * n_cols];
        let result = wave_gemm(
            m,
            n_cols,
            k,
            1.0,
            &weight_reshaped,
            k,
            &col_data,
            n_cols,
            0.0,
            &mut gemm_out,
            n_cols,
            config,
        );
        total_wave_ops += result.wave_ops;
        total_num_waves += result.num_waves;
        total_k_iterations += result.k_iterations;
        total_compute_util_sum += result.compute_util;
        batch_count += 1;

        if let Some(b) = bias {
            for oc in 0..c_out {
                for j in 0..n_cols {
                    gemm_out[oc * n_cols + j] += b[oc];
                }
            }
        }

        let out_start = batch * c_out * h_out * w_out;
        output.data[out_start..out_start + c_out * h_out * w_out].copy_from_slice(&gemm_out);
    }

    let avg_compute_util = if batch_count > 0 {
        total_compute_util_sum / batch_count as f32
    } else {
        0.0
    };

    let result_data = output.data.clone();

    (
        output,
        WaveGemmResult {
            c: result_data,
            wave_ops: total_wave_ops,
            num_waves: total_num_waves,
            k_iterations: total_k_iterations,
            compute_util: avg_compute_util,
        },
    )
}

pub fn wave_maxpool2d(
    input: &[f32],
    h: usize,
    w: usize,
    pool_h: usize,
    pool_w: usize,
    stride: (usize, usize),
    channels: usize,
) -> Vec<f32> {
    let (stride_h, stride_w) = stride;
    let h_out = (h - pool_h) / stride_h + 1;
    let w_out = (w - pool_w) / stride_w + 1;
    let mut output = vec![0.0f32; channels * h_out * w_out];

    for ch in 0..channels {
        let ch_in_start = ch * h * w;
        let ch_out_start = ch * h_out * w_out;
        for oh in 0..h_out {
            for ow in 0..w_out {
                let mut max_val = f32::NEG_INFINITY;
                for ph in 0..pool_h {
                    for pw in 0..pool_w {
                        let ih = oh * stride_h + ph;
                        let iw = ow * stride_w + pw;
                        let idx = ch_in_start + ih * w + iw;
                        max_val = max_val.max(input[idx]);
                    }
                }
                output[ch_out_start + oh * w_out + ow] = max_val;
            }
        }
    }

    output
}

pub fn wave_avgpool2d(
    input: &[f32],
    h: usize,
    w: usize,
    pool_h: usize,
    pool_w: usize,
    stride: (usize, usize),
    channels: usize,
) -> Vec<f32> {
    let (stride_h, stride_w) = stride;
    let h_out = (h - pool_h) / stride_h + 1;
    let w_out = (w - pool_w) / stride_w + 1;
    let pool_size = (pool_h * pool_w) as f32;
    let mut output = vec![0.0f32; channels * h_out * w_out];

    for ch in 0..channels {
        let ch_in_start = ch * h * w;
        let ch_out_start = ch * h_out * w_out;
        for oh in 0..h_out {
            for ow in 0..w_out {
                let mut sum = 0.0f32;
                for ph in 0..pool_h {
                    for pw in 0..pool_w {
                        let ih = oh * stride_h + ph;
                        let iw = ow * stride_w + pw;
                        let idx = ch_in_start + ih * w + iw;
                        sum += input[idx];
                    }
                }
                output[ch_out_start + oh * w_out + ow] = sum / pool_size;
            }
        }
    }

    output
}

pub fn estimate_conv2d_wave_ops(
    c_out: usize,
    c_in: usize,
    h_out: usize,
    w_out: usize,
    kh: usize,
    kw: usize,
    config: &WaveGemmConfig,
) -> u64 {
    let m = c_out;
    let k = c_in * kh * kw;
    let n = h_out * w_out;
    estimate_wave_gemm_ops(m, n, k, config)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps * (1.0 + a.abs().max(b.abs()))
    }

    fn vecs_equal(a: &[f32], b: &[f32], eps: f32) -> bool {
        if a.len() != b.len() {
            return false;
        }
        for i in 0..a.len() {
            if !approx_eq(a[i], b[i], eps) {
                return false;
            }
        }
        true
    }

    #[test]
    fn test_wave_relu() {
        let x = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
        let r = wave_relu(&x);
        assert_eq!(r, vec![0.0, 0.0, 0.0, 1.0, 2.0]);

        let mut x2 = x.clone();
        wave_relu_inplace(&mut x2);
        assert_eq!(x2, vec![0.0, 0.0, 0.0, 1.0, 2.0]);
    }

    #[test]
    fn test_wave_sigmoid() {
        let x = vec![0.0, 1.0, -1.0, 10.0, -10.0];
        let r = wave_sigmoid(&x);
        assert!((r[0] - 0.5).abs() < 1e-5);
        assert!(r[1] > 0.5);
        assert!(r[2] < 0.5);
        assert!(r[3] > 0.99);
        assert!(r[4] < 0.01);
    }

    #[test]
    fn test_wave_tanh() {
        let x = vec![0.0, 1.0, -1.0, 10.0, -10.0];
        let r = wave_tanh(&x);
        assert!((r[0] - 0.0).abs() < 1e-5);
        assert!(r[1] > 0.0 && r[1] < 1.0);
        assert!(r[2] < 0.0 && r[2] > -1.0);
        assert!(r[3] > 0.99);
        assert!(r[4] < -0.99);
    }

    #[test]
    fn test_wave_leaky_relu() {
        let x = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
        let alpha = 0.1;
        let r = wave_leaky_relu(&x, alpha);
        let expected = vec![-0.2, -0.1, 0.0, 1.0, 2.0];
        for i in 0..5 {
            assert!((r[i] - expected[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_wave_gelu() {
        let x = vec![0.0, 1.0, -1.0, 2.0, -2.0];
        let r = wave_gelu(&x);
        assert!((r[0] - 0.0).abs() < 0.1);
        assert!(r[1] > 0.0 && r[1] < 1.0);
        assert!(r[2] < 0.0 && r[2] > -1.0);
        assert!(r[3] > 1.0);
        assert!(r[4] < 0.0);
    }

    #[test]
    fn test_wave_softmax() {
        let x = vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0];
        let r = wave_softmax(&x, 3);
        assert_eq!(r.len(), 6);

        let sum1: f32 = r[0..3].iter().sum();
        let sum2: f32 = r[3..6].iter().sum();
        assert!((sum1 - 1.0).abs() < 1e-5);
        assert!((sum2 - 1.0).abs() < 1e-5);

        assert!(r[0] < r[1] && r[1] < r[2]);
        assert!(r[3] < r[4] && r[4] < r[5]);
    }

    #[test]
    fn test_wave_layer_norm() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let r = wave_layer_norm(&x, 3, 1e-5);
        assert_eq!(r.len(), 6);

        let mean1: f32 = r[0..3].iter().sum::<f32>() / 3.0;
        let mean2: f32 = r[3..6].iter().sum::<f32>() / 3.0;
        assert!(mean1.abs() < 1e-4);
        assert!(mean2.abs() < 1e-4);

        let var1: f32 = r[0..3].iter().map(|v| v * v).sum::<f32>() / 3.0;
        let var2: f32 = r[3..6].iter().map(|v| v * v).sum::<f32>() / 3.0;
        assert!((var1 - 1.0).abs() < 1e-3);
        assert!((var2 - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_wave_im2col() {
        let input = [
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0,
            9.0, 10.0, 11.0, 12.0,
            13.0, 14.0, 15.0, 16.0,
        ];
        let (col_data, rows, cols) = wave_im2col(&input, 1, 4, 4, 2, 2, (1, 1), (0, 0));
        assert_eq!(rows, 1 * 2 * 2);
        assert_eq!(cols, 3 * 3);
        assert_eq!(col_data.len(), rows * cols);
    }

    fn direct_conv2d_single(
        input: &[f32],
        c_in: usize,
        h: usize,
        w: usize,
        weight: &[f32],
        c_out: usize,
        kh: usize,
        kw: usize,
        stride: (usize, usize),
        padding: (usize, usize),
    ) -> Vec<f32> {
        let (stride_h, stride_w) = stride;
        let (pad_h, pad_w) = padding;
        let h_out = (h + 2 * pad_h - kh) / stride_h + 1;
        let w_out = (w + 2 * pad_w - kw) / stride_w + 1;
        let mut output = vec![0.0f32; c_out * h_out * w_out];

        for oc in 0..c_out {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let mut sum = 0.0f32;
                    for ic in 0..c_in {
                        for kh_idx in 0..kh {
                            for kw_idx in 0..kw {
                                let ih = oh as isize * stride_h as isize + kh_idx as isize - pad_h as isize;
                                let iw = ow as isize * stride_w as isize + kw_idx as isize - pad_w as isize;
                                if ih >= 0 && ih < h as isize && iw >= 0 && iw < w as isize {
                                    let input_idx = ic * h * w + ih as usize * w + iw as usize;
                                    let weight_idx = oc * c_in * kh * kw + ic * kh * kw + kh_idx * kw + kw_idx;
                                    sum += input[input_idx] * weight[weight_idx];
                                }
                            }
                        }
                    }
                    output[oc * h_out * w_out + oh * w_out + ow] = sum;
                }
            }
        }
        output
    }

    #[test]
    fn test_wave_conv2d_1x1() {
        let input = Tensor::rand(&[1, 3, 4, 4], 42);
        let weight = Tensor::rand(&[2, 3, 1, 1], 123);
        let config = WaveGemmConfig::default();

        let (output, result) = wave_conv2d(&input, &weight, None, (1, 1), (0, 0), &config);
        assert_eq!(output.shape.dims, vec![1, 2, 4, 4]);
        assert!(result.wave_ops > 0);

        let expected = direct_conv2d_single(
            &input.data, 3, 4, 4, &weight.data, 2, 1, 1, (1, 1), (0, 0),
        );
        assert!(
            vecs_equal(&output.data, &expected, 1e-4),
            "1x1 conv mismatch"
        );
    }

    #[test]
    fn test_wave_conv2d_3x3() {
        let input = Tensor::rand(&[1, 2, 5, 5], 456);
        let weight = Tensor::rand(&[3, 2, 3, 3], 789);
        let config = WaveGemmConfig::default();

        let (output, _result) = wave_conv2d(&input, &weight, None, (1, 1), (1, 1), &config);
        assert_eq!(output.shape.dims, vec![1, 3, 5, 5]);

        let expected = direct_conv2d_single(
            &input.data, 2, 5, 5, &weight.data, 3, 3, 3, (1, 1), (1, 1),
        );
        assert!(
            vecs_equal(&output.data, &expected, 1e-4),
            "3x3 conv mismatch"
        );
    }

    #[test]
    fn test_batched_conv2d() {
        let input = Tensor::rand(&[2, 2, 4, 4], 111);
        let weight = Tensor::rand(&[3, 2, 2, 2], 222);
        let bias = vec![0.1, 0.2, 0.3];
        let config = WaveGemmConfig::default();

        let (output, _result) = wave_conv2d(&input, &weight, Some(&bias), (1, 1), (0, 0), &config);
        assert_eq!(output.shape.dims, vec![2, 3, 3, 3]);

        for batch in 0..2 {
            let in_start = batch * 2 * 4 * 4;
            let in_end = in_start + 2 * 4 * 4;
            let out_start = batch * 3 * 3 * 3;
            let out_end = out_start + 3 * 3 * 3;

            let mut expected = direct_conv2d_single(
                &input.data[in_start..in_end], 2, 4, 4, &weight.data, 3, 2, 2, (1, 1), (0, 0),
            );
            for oc in 0..3 {
                for j in 0..9 {
                    expected[oc * 9 + j] += bias[oc];
                }
            }

            assert!(
                vecs_equal(&output.data[out_start..out_end], &expected, 1e-4),
                "Batched conv mismatch for batch {}",
                batch
            );
        }
    }

    #[test]
    fn test_wave_maxpool2d() {
        let input = vec![
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0,
            9.0, 10.0, 11.0, 12.0,
            13.0, 14.0, 15.0, 16.0,
        ];
        let output = wave_maxpool2d(&input, 4, 4, 2, 2, (2, 2), 1);
        assert_eq!(output.len(), 1 * 2 * 2);
        assert_eq!(output[0], 6.0);
        assert_eq!(output[1], 8.0);
        assert_eq!(output[2], 14.0);
        assert_eq!(output[3], 16.0);
    }

    #[test]
    fn test_wave_avgpool2d() {
        let input = vec![
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0,
            9.0, 10.0, 11.0, 12.0,
            13.0, 14.0, 15.0, 16.0,
        ];
        let output = wave_avgpool2d(&input, 4, 4, 2, 2, (2, 2), 1);
        assert_eq!(output.len(), 1 * 2 * 2);
        assert!((output[0] - 3.5).abs() < 1e-5);
        assert!((output[1] - 5.5).abs() < 1e-5);
        assert!((output[2] - 11.5).abs() < 1e-5);
        assert!((output[3] - 13.5).abs() < 1e-5);
    }

    #[test]
    fn test_estimate_conv2d_ops() {
        let config = WaveGemmConfig::default();
        let ops = estimate_conv2d_wave_ops(16, 8, 4, 4, 3, 3, &config);
        assert!(ops > 0);

        let m = 16;
        let k = 8 * 3 * 3;
        let n = 4 * 4;
        let expected = estimate_wave_gemm_ops(m, n, k, &config);
        assert_eq!(ops, expected);
    }

    #[test]
    fn test_wave_gemm_basic() {
        let m = 4;
        let n = 4;
        let k = 4;
        let a: Vec<f32> = (1..=16).map(|x| x as f32).collect();
        let b: Vec<f32> = (1..=16).map(|x| x as f32).collect();
        let mut c = vec![0.0f32; m * n];
        let config = WaveGemmConfig::default();

        let result = wave_gemm(m, n, k, 1.0, &a, k, &b, n, 0.0, &mut c, n, &config);
        assert!(result.wave_ops > 0);

        let expected = [
            90.0, 100.0, 110.0, 120.0,
            202.0, 228.0, 254.0, 280.0,
            314.0, 356.0, 398.0, 440.0,
            426.0, 484.0, 542.0, 600.0,
        ];
        assert!(vecs_equal(&c, &expected, 1e-4));
    }
}
