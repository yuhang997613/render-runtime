pub fn is_power_of_two(n: usize) -> bool {
    n > 0 && (n & (n - 1)) == 0
}

pub fn next_power_of_two(n: usize) -> usize {
    if n == 0 {
        return 1;
    }
    if is_power_of_two(n) {
        return n;
    }
    let mut result = 1;
    while result < n {
        result <<= 1;
    }
    result
}

pub fn conv2d_direct(
    input: &[f32],
    input_h: usize,
    input_w: usize,
    kernel: &[f32],
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
    padding_h: usize,
    padding_w: usize,
) -> Vec<f32> {
    let output_h = (input_h + 2 * padding_h - kernel_h) / stride_h + 1;
    let output_w = (input_w + 2 * padding_w - kernel_w) / stride_w + 1;
    let mut output = vec![0.0f32; output_h * output_w];

    for oh in 0..output_h {
        for ow in 0..output_w {
            let mut sum = 0.0f32;
            for kh in 0..kernel_h {
                for kw in 0..kernel_w {
                    let ih = oh as isize * stride_h as isize + kh as isize - padding_h as isize;
                    let iw = ow as isize * stride_w as isize + kw as isize - padding_w as isize;
                    if ih >= 0 && ih < input_h as isize && iw >= 0 && iw < input_w as isize {
                        sum += input[ih as usize * input_w + iw as usize] * kernel[kh * kernel_w + kw];
                    }
                }
            }
            output[oh * output_w + ow] = sum;
        }
    }

    output
}

pub fn im2col(
    input: &[f32],
    input_h: usize,
    input_w: usize,
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
    padding_h: usize,
    padding_w: usize,
) -> Vec<f32> {
    let output_h = (input_h + 2 * padding_h - kernel_h) / stride_h + 1;
    let output_w = (input_w + 2 * padding_w - kernel_w) / stride_w + 1;
    let cols = output_h * output_w;
    let rows = kernel_h * kernel_w;
    let mut result = vec![0.0f32; rows * cols];

    for oh in 0..output_h {
        for ow in 0..output_w {
            let col_idx = oh * output_w + ow;
            for kh in 0..kernel_h {
                for kw in 0..kernel_w {
                    let row_idx = kh * kernel_w + kw;
                    let ih = oh as isize * stride_h as isize + kh as isize - padding_h as isize;
                    let iw = ow as isize * stride_w as isize + kw as isize - padding_w as isize;
                    let val = if ih >= 0 && ih < input_h as isize && iw >= 0 && iw < input_w as isize {
                        input[ih as usize * input_w + iw as usize]
                    } else {
                        0.0
                    };
                    result[row_idx * cols + col_idx] = val;
                }
            }
        }
    }

    result
}

pub fn conv2d_im2col(
    input: &[f32],
    input_h: usize,
    input_w: usize,
    kernel: &[f32],
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
    padding_h: usize,
    padding_w: usize,
) -> Vec<f32> {
    let output_h = (input_h + 2 * padding_h - kernel_h) / stride_h + 1;
    let output_w = (input_w + 2 * padding_w - kernel_w) / stride_w + 1;
    let cols = output_h * output_w;
    let k_size = kernel_h * kernel_w;

    let col_matrix = im2col(
        input, input_h, input_w, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w,
    );

    let mut output = vec![0.0f32; cols];

    for j in 0..cols {
        let mut sum = 0.0f32;
        for p in 0..k_size {
            sum += kernel[p] * col_matrix[p * cols + j];
        }
        output[j] = sum;
    }

    output
}

pub fn maxpool2d(
    input: &[f32],
    input_h: usize,
    input_w: usize,
    pool_h: usize,
    pool_w: usize,
    stride_h: usize,
    stride_w: usize,
) -> Vec<f32> {
    let output_h = (input_h - pool_h) / stride_h + 1;
    let output_w = (input_w - pool_w) / stride_w + 1;
    let mut output = vec![0.0f32; output_h * output_w];

    for oh in 0..output_h {
        for ow in 0..output_w {
            let mut max_val = f32::NEG_INFINITY;
            for ph in 0..pool_h {
                for pw in 0..pool_w {
                    let ih = oh * stride_h + ph;
                    let iw = ow * stride_w + pw;
                    let val = input[ih * input_w + iw];
                    if val > max_val {
                        max_val = val;
                    }
                }
            }
            output[oh * output_w + ow] = max_val;
        }
    }

    output
}

pub fn avgpool2d(
    input: &[f32],
    input_h: usize,
    input_w: usize,
    pool_h: usize,
    pool_w: usize,
    stride_h: usize,
    stride_w: usize,
) -> Vec<f32> {
    let output_h = (input_h - pool_h) / stride_h + 1;
    let output_w = (input_w - pool_w) / stride_w + 1;
    let mut output = vec![0.0f32; output_h * output_w];
    let pool_size = (pool_h * pool_w) as f32;

    for oh in 0..output_h {
        for ow in 0..output_w {
            let mut sum = 0.0f32;
            for ph in 0..pool_h {
                for pw in 0..pool_w {
                    let ih = oh * stride_h + ph;
                    let iw = ow * stride_w + pw;
                    sum += input[ih * input_w + iw];
                }
            }
            output[oh * output_w + ow] = sum / pool_size;
        }
    }

    output
}

fn bit_reverse(n: usize, bits: usize) -> usize {
    let mut result = 0;
    let mut n = n;
    for _ in 0..bits {
        result = (result << 1) | (n & 1);
        n >>= 1;
    }
    result
}

pub fn fft_1d(real: &[f32], imag: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = real.len();
    assert!(is_power_of_two(n), "FFT input length must be power of two");
    assert_eq!(imag.len(), n, "real and imag must have same length");

    let bits = n.trailing_zeros() as usize;
    let mut re = vec![0.0f32; n];
    let mut im = vec![0.0f32; n];

    for i in 0..n {
        let j = bit_reverse(i, bits);
        re[j] = real[i];
        im[j] = imag[i];
    }

    let mut m = 1;
    while m < n {
        let mh = m;
        m <<= 1;
        let theta = -2.0 * std::f32::consts::PI / (m as f32);
        let wr0 = theta.cos();
        let wi0 = theta.sin();

        for k in (0..n).step_by(m) {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;

            for j in 0..mh {
                let idx1 = k + j;
                let idx2 = k + j + mh;

                let t_r = wr * re[idx2] - wi * im[idx2];
                let t_i = wr * im[idx2] + wi * re[idx2];

                re[idx2] = re[idx1] - t_r;
                im[idx2] = im[idx1] - t_i;
                re[idx1] = re[idx1] + t_r;
                im[idx1] = im[idx1] + t_i;

                let new_wr = wr * wr0 - wi * wi0;
                let new_wi = wr * wi0 + wi * wr0;
                wr = new_wr;
                wi = new_wi;
            }
        }
    }

    (re, im)
}

pub fn ifft_1d(real: &[f32], imag: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let n = real.len();
    let conj_im: Vec<f32> = imag.iter().map(|&x| -x).collect();

    let (mut re, mut im) = fft_1d(real, &conj_im);

    let n_inv = 1.0 / (n as f32);
    for i in 0..n {
        re[i] *= n_inv;
        im[i] = -im[i] * n_inv;
    }

    (re, im)
}

pub fn fft_2d(real: &[f32], rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(real.len(), rows * cols, "real length must be rows * cols");
    assert!(is_power_of_two(rows), "rows must be power of two");
    assert!(is_power_of_two(cols), "cols must be power of two");

    let mut re = real.to_vec();
    let mut im = vec![0.0f32; rows * cols];

    for r in 0..rows {
        let row_start = r * cols;
        let row_re: Vec<f32> = re[row_start..row_start + cols].to_vec();
        let row_im: Vec<f32> = im[row_start..row_start + cols].to_vec();
        let (fft_re, fft_im) = fft_1d(&row_re, &row_im);
        for c in 0..cols {
            re[row_start + c] = fft_re[c];
            im[row_start + c] = fft_im[c];
        }
    }

    for c in 0..cols {
        let mut col_re = vec![0.0f32; rows];
        let mut col_im = vec![0.0f32; rows];
        for r in 0..rows {
            col_re[r] = re[r * cols + c];
            col_im[r] = im[r * cols + c];
        }
        let (fft_re, fft_im) = fft_1d(&col_re, &col_im);
        for r in 0..rows {
            re[r * cols + c] = fft_re[r];
            im[r * cols + c] = fft_im[r];
        }
    }

    (re, im)
}

pub fn ifft_2d(real: &[f32], imag: &[f32], rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
    assert_eq!(real.len(), rows * cols, "real length must be rows * cols");
    assert_eq!(imag.len(), rows * cols, "imag length must be rows * cols");
    assert!(is_power_of_two(rows), "rows must be power of two");
    assert!(is_power_of_two(cols), "cols must be power of two");

    let mut re = real.to_vec();
    let mut im = imag.to_vec();

    for r in 0..rows {
        let row_start = r * cols;
        let row_re: Vec<f32> = re[row_start..row_start + cols].to_vec();
        let row_im: Vec<f32> = im[row_start..row_start + cols].to_vec();
        let (ifft_re, ifft_im) = ifft_1d(&row_re, &row_im);
        for c in 0..cols {
            re[row_start + c] = ifft_re[c];
            im[row_start + c] = ifft_im[c];
        }
    }

    for c in 0..cols {
        let mut col_re = vec![0.0f32; rows];
        let mut col_im = vec![0.0f32; rows];
        for r in 0..rows {
            col_re[r] = re[r * cols + c];
            col_im[r] = im[r * cols + c];
        }
        let (ifft_re, ifft_im) = ifft_1d(&col_re, &col_im);
        for r in 0..rows {
            re[r * cols + c] = ifft_re[r];
            im[r * cols + c] = ifft_im[r];
        }
    }

    (re, im)
}

pub fn conv2d_fft(
    input: &[f32],
    input_h: usize,
    input_w: usize,
    kernel: &[f32],
    kernel_h: usize,
    kernel_w: usize,
) -> Vec<f32> {
    let output_h = input_h + kernel_h - 1;
    let output_w = input_w + kernel_w - 1;

    let fft_h = next_power_of_two(output_h);
    let fft_w = next_power_of_two(output_w);

    let mut padded_input = vec![0.0f32; fft_h * fft_w];
    for r in 0..input_h {
        for c in 0..input_w {
            padded_input[r * fft_w + c] = input[r * input_w + c];
        }
    }

    let mut padded_kernel = vec![0.0f32; fft_h * fft_w];
    for r in 0..kernel_h {
        for c in 0..kernel_w {
            let kr = kernel_h - 1 - r;
            let kc = kernel_w - 1 - c;
            padded_kernel[kr * fft_w + kc] = kernel[r * kernel_w + c];
        }
    }

    let (input_re, input_im) = fft_2d(&padded_input, fft_h, fft_w);
    let (kernel_re, kernel_im) = fft_2d(&padded_kernel, fft_h, fft_w);

    let mut mul_re = vec![0.0f32; fft_h * fft_w];
    let mut mul_im = vec![0.0f32; fft_h * fft_w];
    for i in 0..fft_h * fft_w {
        mul_re[i] = input_re[i] * kernel_re[i] - input_im[i] * kernel_im[i];
        mul_im[i] = input_re[i] * kernel_im[i] + input_im[i] * kernel_re[i];
    }

    let (result_re, _result_im) = ifft_2d(&mul_re, &mul_im, fft_h, fft_w);

    let mut output = vec![0.0f32; output_h * output_w];
    for r in 0..output_h {
        for c in 0..output_w {
            output[r * output_w + c] = result_re[r * fft_w + c];
        }
    }

    output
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
    fn test_conv2d_direct_3x3() {
        let input = [
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0,
        ];
        let kernel = [
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        ];
        let output = conv2d_direct(&input, 3, 3, &kernel, 3, 3, 1, 1, 0, 0);
        assert_eq!(output.len(), 1);
        assert!((output[0] - 15.0).abs() < 1e-6, "Expected 15.0, got {}", output[0]);
    }

    #[test]
    fn test_conv2d_padding() {
        let input = [
            1.0, 2.0,
            3.0, 4.0,
        ];
        let kernel = [1.0];
        let output = conv2d_direct(&input, 2, 2, &kernel, 1, 1, 1, 1, 1, 1);
        assert_eq!(output.len(), 4 * 4);
        assert_eq!(output[0], 0.0);
        assert_eq!(output[5], 1.0);
        assert_eq!(output[6], 2.0);
        assert_eq!(output[9], 3.0);
        assert_eq!(output[10], 4.0);
    }

    #[test]
    fn test_conv2d_stride() {
        let input = [
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0,
            9.0, 10.0, 11.0, 12.0,
            13.0, 14.0, 15.0, 16.0,
        ];
        let kernel = [1.0];
        let output = conv2d_direct(&input, 4, 4, &kernel, 1, 1, 2, 2, 0, 0);
        assert_eq!(output.len(), 2 * 2);
        assert_eq!(output[0], 1.0);
        assert_eq!(output[1], 3.0);
        assert_eq!(output[2], 9.0);
        assert_eq!(output[3], 11.0);
    }

    #[test]
    fn test_conv2d_im2col_correctness() {
        let input = [
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0,
            9.0, 10.0, 11.0, 12.0,
            13.0, 14.0, 15.0, 16.0,
        ];
        let kernel = [
            1.0, 2.0,
            3.0, 4.0,
        ];
        let direct = conv2d_direct(&input, 4, 4, &kernel, 2, 2, 1, 1, 0, 0);
        let im2col_result = conv2d_im2col(&input, 4, 4, &kernel, 2, 2, 1, 1, 0, 0);
        assert!(
            vecs_equal(&direct, &im2col_result, 1e-6),
            "im2col result mismatch with direct"
        );
    }

    #[test]
    fn test_im2col_shape() {
        let input = [
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0,
            9.0, 10.0, 11.0, 12.0,
            13.0, 14.0, 15.0, 16.0,
        ];
        let result = im2col(&input, 4, 4, 2, 2, 1, 1, 0, 0);
        let expected_rows = 2 * 2;
        let expected_cols = 3 * 3;
        assert_eq!(result.len(), expected_rows * expected_cols);
    }

    #[test]
    fn test_maxpool2d() {
        let input = [
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0,
            9.0, 10.0, 11.0, 12.0,
            13.0, 14.0, 15.0, 16.0,
        ];
        let output = maxpool2d(&input, 4, 4, 2, 2, 2, 2);
        assert_eq!(output.len(), 2 * 2);
        assert_eq!(output[0], 6.0);
        assert_eq!(output[1], 8.0);
        assert_eq!(output[2], 14.0);
        assert_eq!(output[3], 16.0);
    }

    #[test]
    fn test_avgpool2d() {
        let input = [
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0,
            9.0, 10.0, 11.0, 12.0,
            13.0, 14.0, 15.0, 16.0,
        ];
        let output = avgpool2d(&input, 4, 4, 2, 2, 2, 2);
        assert_eq!(output.len(), 2 * 2);
        assert!((output[0] - 3.5).abs() < 1e-6);
        assert!((output[1] - 5.5).abs() < 1e-6);
        assert!((output[2] - 11.5).abs() < 1e-6);
        assert!((output[3] - 13.5).abs() < 1e-6);
    }

    #[test]
    fn test_fft_1d_2pt() {
        let real = [1.0, 2.0];
        let imag = [0.0, 0.0];
        let (re, im) = fft_1d(&real, &imag);
        assert_eq!(re.len(), 2);
        assert!((re[0] - 3.0).abs() < 1e-6, "re[0] = {}", re[0]);
        assert!((re[1] - (-1.0)).abs() < 1e-6, "re[1] = {}", re[1]);
        assert!(im[0].abs() < 1e-6, "im[0] = {}", im[0]);
        assert!(im[1].abs() < 1e-6, "im[1] = {}", im[1]);
    }

    #[test]
    fn test_fft_1d_8pt() {
        let n = 8;
        let real: Vec<f32> = (0..n).map(|x| x as f32).collect();
        let imag = vec![0.0f32; n];
        let (re, im) = fft_1d(&real, &imag);
        assert_eq!(re.len(), n);
        assert!((re[0] - 28.0).abs() < 1e-4, "DC component should be 28.0, got {}", re[0]);
        assert!(im[0].abs() < 1e-4, "DC imaginary should be 0");
    }

    #[test]
    fn test_fft_ifft_roundtrip() {
        let n = 8;
        let real: Vec<f32> = (0..n).map(|x| x as f32 * 0.5 + 1.0).collect();
        let imag = vec![0.0f32; n];

        let (fft_re, fft_im) = fft_1d(&real, &imag);
        let (ifft_re, ifft_im) = ifft_1d(&fft_re, &fft_im);

        assert!(vecs_equal(&real, &ifft_re, 1e-4), "Roundtrip real mismatch");
        assert!(vecs_equal(&imag, &ifft_im, 1e-4), "Roundtrip imag mismatch");
    }

    #[test]
    fn test_fft_2d() {
        let rows = 4;
        let cols = 4;
        let mut real = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                real[r * cols + c] = (r + c) as f32;
            }
        }

        let (re, im) = fft_2d(&real, rows, cols);
        assert_eq!(re.len(), rows * cols);
        assert_eq!(im.len(), rows * cols);

        let dc_expected: f32 = (0..rows).map(|r| (0..cols).map(|c| (r + c) as f32).sum::<f32>()).sum();
        assert!(
            (re[0] - dc_expected).abs() < 1e-3,
            "2D FFT DC should be {}, got {}",
            dc_expected,
            re[0]
        );
    }

    #[test]
    fn test_conv2d_fft_correctness() {
        let input = [
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0,
            7.0, 8.0, 9.0,
        ];
        let kernel = [
            1.0, 0.0,
            0.0, 1.0,
        ];

        let full_output = conv2d_fft(&input, 3, 3, &kernel, 2, 2);

        let direct = conv2d_direct(&input, 3, 3, &kernel, 2, 2, 1, 1, 1, 1);

        assert_eq!(full_output.len(), direct.len());
        assert!(
            vecs_equal(&full_output, &direct, 1e-3),
            "FFT conv result mismatch with direct"
        );
    }

    #[test]
    fn test_next_power_of_two() {
        assert_eq!(next_power_of_two(0), 1);
        assert_eq!(next_power_of_two(1), 1);
        assert_eq!(next_power_of_two(2), 2);
        assert_eq!(next_power_of_two(3), 4);
        assert_eq!(next_power_of_two(4), 4);
        assert_eq!(next_power_of_two(5), 8);
        assert_eq!(next_power_of_two(7), 8);
        assert_eq!(next_power_of_two(8), 8);
        assert_eq!(next_power_of_two(15), 16);
        assert_eq!(next_power_of_two(16), 16);
    }
}
