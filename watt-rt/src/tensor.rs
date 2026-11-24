use crate::{Result, WattError};
use std::fmt;
use std::ops::{Add, Mul};

pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x123456789ABCDEF0 } else { seed },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    pub fn next_f32(&mut self) -> f32 {
        let v = self.next_u64();
        (v >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceType {
    Cpu,
    Pcu,
}

#[derive(Debug, Clone)]
pub struct ComplexWaveTensor {
    pub amplitude: Vec<f32>,
    pub phase: Vec<f32>,
    pub dims: Vec<usize>,
    pub device: DeviceType,
}

impl ComplexWaveTensor {
    pub fn new(dims: &[usize]) -> Result<Self> {
        let len: usize = dims.iter().product();
        if len == 0 {
            return Err(WattError::InvalidDimensions(
                "Tensor dimensions cannot be zero".to_string(),
            ));
        }
        Ok(Self {
            amplitude: vec![0.0; len],
            phase: vec![0.0; len],
            dims: dims.to_vec(),
            device: DeviceType::Cpu,
        })
    }

    pub fn zeros(dims: &[usize]) -> Result<Self> {
        Self::new(dims)
    }

    pub fn ones(dims: &[usize]) -> Result<Self> {
        let mut t = Self::new(dims)?;
        for a in &mut t.amplitude {
            *a = 1.0;
        }
        Ok(t)
    }

    pub fn random(dims: &[usize], seed: u64) -> Result<Self> {
        let mut t = Self::new(dims)?;
        let mut rng = XorShift64::new(seed);
        for i in 0..t.len() {
            t.amplitude[i] = rng.next_f32();
            t.phase[i] = rng.next_f32() * std::f32::consts::TAU;
        }
        Ok(t)
    }

    pub fn from_complex(real: &[f32], imag: &[f32], dims: &[usize]) -> Result<Self> {
        if real.len() != imag.len() {
            return Err(WattError::DimensionMismatch(
                "Real and imaginary parts must have same length".to_string(),
            ));
        }
        let len: usize = dims.iter().product();
        if len != real.len() {
            return Err(WattError::DimensionMismatch(
                "Dimensions product must match data length".to_string(),
            ));
        }
        let mut t = Self::new(dims)?;
        for i in 0..len {
            let r = real[i];
            let im = imag[i];
            t.amplitude[i] = (r * r + im * im).sqrt();
            t.phase[i] = im.atan2(r);
        }
        Ok(t)
    }

    pub fn to_complex(&self) -> (Vec<f32>, Vec<f32>) {
        let mut real = vec![0.0f32; self.len()];
        let mut imag = vec![0.0f32; self.len()];
        for i in 0..self.len() {
            real[i] = self.amplitude[i] * self.phase[i].cos();
            imag[i] = self.amplitude[i] * self.phase[i].sin();
        }
        (real, imag)
    }

    pub fn len(&self) -> usize {
        self.amplitude.len()
    }

    pub fn is_empty(&self) -> bool {
        self.amplitude.is_empty()
    }

    pub fn reshape(&mut self, dims: &[usize]) -> Result<()> {
        let new_len: usize = dims.iter().product();
        if new_len != self.len() {
            return Err(WattError::DimensionMismatch(
                "New dimensions product must match current length".to_string(),
            ));
        }
        self.dims = dims.to_vec();
        Ok(())
    }

    pub fn wave_mul(&self, other: &Self) -> Result<Self> {
        if self.len() != other.len() {
            return Err(WattError::DimensionMismatch(
                "Tensors must have same length for wave_mul".to_string(),
            ));
        }
        let mut result = Self::new(&self.dims)?;
        for i in 0..self.len() {
            result.amplitude[i] = self.amplitude[i] * other.amplitude[i];
            result.phase[i] = (self.phase[i] + other.phase[i]) % std::f32::consts::TAU;
        }
        Ok(result)
    }

    pub fn wave_add(&self, other: &Self) -> Result<Self> {
        if self.len() != other.len() {
            return Err(WattError::DimensionMismatch(
                "Tensors must have same length for wave_add".to_string(),
            ));
        }
        let (r1, i1) = self.to_complex();
        let (r2, i2) = other.to_complex();
        let mut real_sum = vec![0.0f32; self.len()];
        let mut imag_sum = vec![0.0f32; self.len()];
        for i in 0..self.len() {
            real_sum[i] = r1[i] + r2[i];
            imag_sum[i] = i1[i] + i2[i];
        }
        Self::from_complex(&real_sum, &imag_sum, &self.dims)
    }

    pub fn wave_norm(&self) -> f32 {
        let mut sum_sq = 0.0f32;
        for &a in &self.amplitude {
            sum_sq += a * a;
        }
        sum_sq.sqrt()
    }

    pub fn wconv(&self, kernel_size: usize) -> Result<Self> {
        if kernel_size == 0 || kernel_size % 2 == 0 {
            return Err(WattError::InvalidConfig(
                "Kernel size must be odd and positive".to_string(),
            ));
        }
        let mut result = Self::new(&self.dims)?;
        let n = self.len();
        let pad = kernel_size / 2;
        let kernel_sum = (kernel_size * kernel_size) as f32;

        for i in 0..n {
            let mut amp_sum = 0.0f32;
            let mut phase_cos = 0.0f32;
            let mut phase_sin = 0.0f32;

            for ki in 0..kernel_size {
                for kj in 0..kernel_size {
                    let offset_i = (ki as isize - pad as isize) * (self.dims.last().copied().unwrap_or(1) as isize);
                    let offset_j = kj as isize - pad as isize;
                    let idx = i as isize + offset_i + offset_j;
                    if idx >= 0 && idx < n as isize {
                        let idx = idx as usize;
                        amp_sum += self.amplitude[idx];
                        phase_cos += self.phase[idx].cos();
                        phase_sin += self.phase[idx].sin();
                    }
                }
            }

            result.amplitude[i] = amp_sum / kernel_sum;
            result.phase[i] = phase_sin.atan2(phase_cos);
        }
        Ok(result)
    }

    pub fn watt_attention(&self, heads: u8) -> Result<Self> {
        if heads == 0 || self.len() % heads as usize != 0 {
            return Err(WattError::InvalidConfig(
                "Heads must divide tensor length evenly".to_string(),
            ));
        }
        let head_dim = self.len() / heads as usize;
        let mut result = Self::new(&self.dims)?;
        let scale = 1.0 / (head_dim as f32).sqrt();

        for h in 0..heads as usize {
            let start = h * head_dim;
            let end = start + head_dim;
            let head_amp: Vec<f32> = self.amplitude[start..end].to_vec();
            let head_phase: Vec<f32> = self.phase[start..end].to_vec();

            let mut energy = 0.0f32;
            for &a in &head_amp {
                energy += a * a;
            }
            energy = (energy * scale).sqrt().max(1e-8);

            for i in 0..head_dim {
                result.amplitude[start + i] = (head_amp[i] / energy).tanh() * head_amp[i];
                result.phase[start + i] = head_phase[i];
            }
        }

        let mut residual = Self::ones(&self.dims)?;
        for i in 0..self.len() {
            residual.amplitude[i] = 0.1;
            residual.phase[i] = 0.0;
        }
        self.wave_add(&result)
    }

    pub fn wpool(&self, pool_size: usize) -> Result<Self> {
        if pool_size == 0 {
            return Err(WattError::InvalidConfig("Pool size must be positive".to_string()));
        }
        let n = self.len();
        let out_len = (n + pool_size - 1) / pool_size;
        let mut out_dims = self.dims.clone();
        if let Some(last) = out_dims.last_mut() {
            *last = (*last + pool_size - 1) / pool_size;
        }
        let mut result = Self::new(&out_dims)?;

        for i in 0..out_len {
            let mut max_amp = 0.0f32;
            let mut best_phase = 0.0f32;
            let start = i * pool_size;
            let end = ((i + 1) * pool_size).min(n);

            for j in start..end {
                if self.amplitude[j] > max_amp {
                    max_amp = self.amplitude[j];
                    best_phase = self.phase[j];
                }
            }
            result.amplitude[i] = max_amp;
            result.phase[i] = best_phase;
        }
        Ok(result)
    }
}

impl Add for &ComplexWaveTensor {
    type Output = Result<ComplexWaveTensor>;

    fn add(self, rhs: Self) -> Self::Output {
        self.wave_add(rhs)
    }
}

impl Add for ComplexWaveTensor {
    type Output = Result<ComplexWaveTensor>;

    fn add(self, rhs: Self) -> Self::Output {
        self.wave_add(&rhs)
    }
}

impl Mul for &ComplexWaveTensor {
    type Output = Result<ComplexWaveTensor>;

    fn mul(self, rhs: Self) -> Self::Output {
        self.wave_mul(rhs)
    }
}

impl Mul for ComplexWaveTensor {
    type Output = Result<ComplexWaveTensor>;

    fn mul(self, rhs: Self) -> Self::Output {
        self.wave_mul(&rhs)
    }
}

// ============================================================================
// G5 张量抽象与神经网络层
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub struct TensorShape {
    pub dims: Vec<usize>,
}

impl TensorShape {
    pub fn new(dims: &[usize]) -> Self {
        TensorShape {
            dims: dims.to_vec(),
        }
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn numel(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn get(&self, idx: usize) -> Option<&usize> {
        self.dims.get(idx)
    }

    pub fn as_slice(&self) -> &[usize] {
        &self.dims
    }
}

impl fmt::Display for TensorShape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        for (i, d) in self.dims.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{}", d)?;
        }
        write!(f, "]")
    }
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub shape: TensorShape,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn zeros(shape: &[usize]) -> Self {
        let s = TensorShape::new(shape);
        let numel = s.numel();
        Tensor {
            shape: s,
            data: vec![0.0; numel],
        }
    }

    pub fn ones(shape: &[usize]) -> Self {
        let s = TensorShape::new(shape);
        let numel = s.numel();
        Tensor {
            shape: s,
            data: vec![1.0; numel],
        }
    }

    pub fn from_data(shape: &[usize], data: &[f32]) -> Self {
        let s = TensorShape::new(shape);
        let numel = s.numel();
        assert_eq!(data.len(), numel, "Data length must match shape product");
        Tensor {
            shape: s,
            data: data.to_vec(),
        }
    }

    pub fn rand(shape: &[usize], seed: u64) -> Self {
        let s = TensorShape::new(shape);
        let numel = s.numel();
        let mut rng = XorShift64::new(seed);
        let mut data = Vec::with_capacity(numel);
        for _ in 0..numel {
            let v = rng.next_f32();
            data.push(v * 2.0 - 1.0);
        }
        Tensor { shape: s, data }
    }

    fn linear_index(&self, indices: &[usize]) -> usize {
        assert_eq!(
            indices.len(),
            self.shape.rank(),
            "Indices rank must match tensor rank"
        );
        let mut idx = 0;
        for (i, &d) in indices.iter().enumerate() {
            assert!(
                d < self.shape.dims[i],
                "Index {} out of bounds for dimension {} of size {}",
                d,
                i,
                self.shape.dims[i]
            );
            idx = idx * self.shape.dims[i] + d;
        }
        idx
    }

    pub fn get(&self, indices: &[usize]) -> f32 {
        let idx = self.linear_index(indices);
        self.data[idx]
    }

    pub fn set(&mut self, indices: &[usize], value: f32) {
        let idx = self.linear_index(indices);
        self.data[idx] = value;
    }

    pub fn flatten(&self) -> &[f32] {
        &self.data
    }

    pub fn reshape(&self, new_shape: &[usize]) -> Tensor {
        let new_s = TensorShape::new(new_shape);
        assert_eq!(
            new_s.numel(),
            self.shape.numel(),
            "Reshape must have same number of elements"
        );
        Tensor {
            shape: new_s,
            data: self.data.clone(),
        }
    }

    pub fn t(&self) -> Tensor {
        assert_eq!(self.shape.rank(), 2, "Transpose requires 2D tensor");
        let m = self.shape.dims[0];
        let n = self.shape.dims[1];
        let mut result = Tensor::zeros(&[n, m]);
        for i in 0..m {
            for j in 0..n {
                result.data[j * m + i] = self.data[i * n + j];
            }
        }
        result
    }

    pub fn add(&self, other: &Tensor) -> Tensor {
        assert_eq!(
            self.shape.dims, other.shape.dims,
            "Shape mismatch for element-wise add"
        );
        let mut result = self.clone();
        for i in 0..self.data.len() {
            result.data[i] += other.data[i];
        }
        result
    }

    pub fn mul(&self, other: &Tensor) -> Tensor {
        assert_eq!(
            self.shape.dims, other.shape.dims,
            "Shape mismatch for element-wise mul"
        );
        let mut result = self.clone();
        for i in 0..self.data.len() {
            result.data[i] *= other.data[i];
        }
        result
    }

    pub fn scale(&self, scalar: f32) -> Tensor {
        let mut result = self.clone();
        for v in &mut result.data {
            *v *= scalar;
        }
        result
    }

    pub fn matmul(&self, other: &Tensor) -> Tensor {
        assert_eq!(self.shape.rank(), 2, "matmul requires 2D tensors");
        assert_eq!(other.shape.rank(), 2, "matmul requires 2D tensors");
        let m = self.shape.dims[0];
        let k = self.shape.dims[1];
        let k2 = other.shape.dims[0];
        let n = other.shape.dims[1];
        assert_eq!(k, k2, "Inner dimensions must match for matmul");
        let mut result = Tensor::zeros(&[m, n]);
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += self.data[i * k + p] * other.data[p * n + j];
                }
                result.data[i * n + j] = sum;
            }
        }
        result
    }

    pub fn sum(&self) -> f32 {
        self.data.iter().sum()
    }

    pub fn mean(&self) -> f32 {
        if self.data.is_empty() {
            0.0
        } else {
            self.sum() / self.data.len() as f32
        }
    }
}

pub struct LinearLayer {
    pub weight: Tensor,
    pub bias: Tensor,
}

impl LinearLayer {
    pub fn new(in_features: usize, out_features: usize, seed: u64) -> Self {
        let mut rng = XorShift64::new(seed);
        let scale = 1.0 / (in_features as f32).sqrt();
        let mut weight_data = Vec::with_capacity(out_features * in_features);
        for _ in 0..out_features * in_features {
            let v = rng.next_f32();
            weight_data.push((v * 2.0 - 1.0) * scale);
        }
        let mut bias_data = Vec::with_capacity(out_features);
        for _ in 0..out_features {
            let v = rng.next_f32();
            bias_data.push((v * 2.0 - 1.0) * scale);
        }
        LinearLayer {
            weight: Tensor::from_data(&[out_features, in_features], &weight_data),
            bias: Tensor::from_data(&[out_features], &bias_data),
        }
    }

    pub fn from_weights(weight: Tensor, bias: Tensor) -> Self {
        LinearLayer { weight, bias }
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        let rank = input.shape.rank();
        assert!(rank >= 2, "Linear input must be at least 2D [batch, features]");
        let batch_dims = &input.shape.dims[..rank - 1];
        let in_features = input.shape.dims[rank - 1];
        let out_features = self.weight.shape.dims[0];
        assert_eq!(
            in_features, self.weight.shape.dims[1],
            "Input features must match weight in_features"
        );

        let batch_size: usize = batch_dims.iter().product();
        let mut out_shape = batch_dims.to_vec();
        out_shape.push(out_features);
        let mut result = Tensor::zeros(&out_shape);

        for b in 0..batch_size {
            for j in 0..out_features {
                let mut sum = 0.0f32;
                for k in 0..in_features {
                    sum += input.data[b * in_features + k]
                        * self.weight.data[j * in_features + k];
                }
                result.data[b * out_features + j] = sum + self.bias.data[j];
            }
        }

        result
    }
}

pub fn relu(input: &Tensor) -> Tensor {
    let mut result = input.clone();
    for v in &mut result.data {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
    result
}

pub fn sigmoid(input: &Tensor) -> Tensor {
    let mut result = input.clone();
    for v in &mut result.data {
        *v = 1.0 / (1.0 + (-*v).exp());
    }
    result
}

pub fn tanh_activation(input: &Tensor) -> Tensor {
    let mut result = input.clone();
    for v in &mut result.data {
        *v = v.tanh();
    }
    result
}

pub fn softmax(input: &Tensor) -> Tensor {
    let rank = input.shape.rank();
    assert!(rank >= 1, "Softmax requires at least 1D tensor");
    let last_dim = input.shape.dims[rank - 1];
    let prefix_size: usize = input.shape.dims[..rank - 1].iter().product();
    let mut result = input.clone();

    for b in 0..prefix_size {
        let start = b * last_dim;
        let end = start + last_dim;
        let slice = &result.data[start..end];

        let max_val = slice.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));

        let mut exp_sum = 0.0f32;
        for v in slice.iter() {
            exp_sum += (v - max_val).exp();
        }

        for i in 0..last_dim {
            result.data[start + i] = (result.data[start + i] - max_val).exp() / exp_sum;
        }
    }

    result
}

pub struct Conv2dLayer {
    pub weight: Tensor,
    pub bias: Tensor,
    pub stride: (usize, usize),
    pub padding: (usize, usize),
}

impl Conv2dLayer {
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_h: usize,
        kernel_w: usize,
        stride: (usize, usize),
        padding: (usize, usize),
        seed: u64,
    ) -> Self {
        let mut rng = XorShift64::new(seed);
        let fan_in = in_channels * kernel_h * kernel_w;
        let scale = 1.0 / (fan_in as f32).sqrt();
        let num_weights = out_channels * in_channels * kernel_h * kernel_w;
        let mut weight_data = Vec::with_capacity(num_weights);
        for _ in 0..num_weights {
            let v = rng.next_f32();
            weight_data.push((v * 2.0 - 1.0) * scale);
        }
        let mut bias_data = Vec::with_capacity(out_channels);
        for _ in 0..out_channels {
            let v = rng.next_f32();
            bias_data.push((v * 2.0 - 1.0) * scale);
        }
        Conv2dLayer {
            weight: Tensor::from_data(
                &[out_channels, in_channels, kernel_h, kernel_w],
                &weight_data,
            ),
            bias: Tensor::from_data(&[out_channels], &bias_data),
            stride,
            padding,
        }
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        assert_eq!(input.shape.rank(), 4, "Conv2d input must be 4D [N, C, H, W]");
        let n = input.shape.dims[0];
        let c_in = input.shape.dims[1];
        let h = input.shape.dims[2];
        let w = input.shape.dims[3];

        let c_out = self.weight.shape.dims[0];
        assert_eq!(c_in, self.weight.shape.dims[1], "Input channels mismatch");
        let kh = self.weight.shape.dims[2];
        let kw = self.weight.shape.dims[3];

        let (pad_h, pad_w) = self.padding;
        let (stride_h, stride_w) = self.stride;

        let h_out = (h + 2 * pad_h - kh) / stride_h + 1;
        let w_out = (w + 2 * pad_w - kw) / stride_w + 1;

        let mut output = Tensor::zeros(&[n, c_out, h_out, w_out]);

        for batch in 0..n {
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
                                        let ih = ih as usize;
                                        let iw = iw as usize;
                                        let input_idx =
                                            batch * c_in * h * w + ic * h * w + ih * w + iw;
                                        let weight_idx = oc * c_in * kh * kw
                                            + ic * kh * kw
                                            + kh_idx * kw
                                            + kw_idx;
                                        sum += input.data[input_idx] * self.weight.data[weight_idx];
                                    }
                                }
                            }
                        }
                        let out_idx =
                            batch * c_out * h_out * w_out + oc * h_out * w_out + oh * w_out + ow;
                        output.data[out_idx] = sum + self.bias.data[oc];
                    }
                }
            }
        }

        output
    }
}

pub struct MaxPool2d {
    pub kernel_size: (usize, usize),
    pub stride: (usize, usize),
}

impl MaxPool2d {
    pub fn new(kernel_h: usize, kernel_w: usize, stride_h: usize, stride_w: usize) -> Self {
        MaxPool2d {
            kernel_size: (kernel_h, kernel_w),
            stride: (stride_h, stride_w),
        }
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        assert_eq!(input.shape.rank(), 4, "MaxPool2d input must be 4D [N, C, H, W]");
        let n = input.shape.dims[0];
        let c = input.shape.dims[1];
        let h = input.shape.dims[2];
        let w = input.shape.dims[3];

        let (kh, kw) = self.kernel_size;
        let (stride_h, stride_w) = self.stride;

        let h_out = (h - kh) / stride_h + 1;
        let w_out = (w - kw) / stride_w + 1;

        let mut output = Tensor::zeros(&[n, c, h_out, w_out]);

        for batch in 0..n {
            for ch in 0..c {
                for oh in 0..h_out {
                    for ow in 0..w_out {
                        let mut max_val = f32::NEG_INFINITY;
                        for kh_idx in 0..kh {
                            for kw_idx in 0..kw {
                                let ih = oh * stride_h + kh_idx;
                                let iw = ow * stride_w + kw_idx;
                                if ih < h && iw < w {
                                    let input_idx =
                                        batch * c * h * w + ch * h * w + ih * w + iw;
                                    max_val = max_val.max(input.data[input_idx]);
                                }
                            }
                        }
                        let out_idx =
                            batch * c * h_out * w_out + ch * h_out * w_out + oh * w_out + ow;
                        output.data[out_idx] = max_val;
                    }
                }
            }
        }

        output
    }
}

pub struct MLP {
    pub layers: Vec<LinearLayer>,
}

impl MLP {
    pub fn new(sizes: &[usize], seed: u64) -> Self {
        assert!(sizes.len() >= 2, "MLP needs at least input and output sizes");
        let mut layers = Vec::new();
        let mut rng = XorShift64::new(seed);
        for i in 0..sizes.len() - 1 {
            let layer_seed = rng.next_u64();
            layers.push(LinearLayer::new(sizes[i], sizes[i + 1], layer_seed));
        }
        MLP { layers }
    }

    pub fn forward(&self, input: &Tensor) -> Tensor {
        let mut x = input.clone();
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(&x);
            if i < self.layers.len() - 1 {
                x = relu(&x);
            }
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tensor_new() {
        let t = ComplexWaveTensor::new(&[2, 3]).unwrap();
        assert_eq!(t.len(), 6);
        assert_eq!(t.dims, vec![2, 3]);
    }

    #[test]
    fn test_tensor_zeros_ones_old() {
        let z = ComplexWaveTensor::zeros(&[4]).unwrap();
        assert!(z.amplitude.iter().all(|&a| a == 0.0));

        let o = ComplexWaveTensor::ones(&[4]).unwrap();
        assert!(o.amplitude.iter().all(|&a| a == 1.0));
    }

    #[test]
    fn test_tensor_random() {
        let t = ComplexWaveTensor::random(&[8], 42).unwrap();
        assert_eq!(t.len(), 8);
        assert!(t.amplitude.iter().all(|&a| a >= 0.0 && a <= 1.0));
    }

    #[test]
    fn test_complex_roundtrip() {
        let real = vec![1.0, 0.0, -1.0, 0.0];
        let imag = vec![0.0, 1.0, 0.0, -1.0];
        let t = ComplexWaveTensor::from_complex(&real, &imag, &[4]).unwrap();
        let (r, i) = t.to_complex();
        for idx in 0..4 {
            assert!((r[idx] - real[idx]).abs() < 1e-5);
            assert!((i[idx] - imag[idx]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_wave_mul() {
        let a = ComplexWaveTensor::ones(&[2]).unwrap();
        let b = ComplexWaveTensor::ones(&[2]).unwrap();
        let c = a.wave_mul(&b).unwrap();
        assert!((c.amplitude[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_wave_add() {
        let real1 = vec![1.0, 2.0];
        let imag1 = vec![0.0, 0.0];
        let real2 = vec![3.0, 4.0];
        let imag2 = vec![0.0, 0.0];
        let a = ComplexWaveTensor::from_complex(&real1, &imag1, &[2]).unwrap();
        let b = ComplexWaveTensor::from_complex(&real2, &imag2, &[2]).unwrap();
        let c = a.wave_add(&b).unwrap();
        let (r, _) = c.to_complex();
        assert!((r[0] - 4.0).abs() < 1e-5);
        assert!((r[1] - 6.0).abs() < 1e-5);
    }

    #[test]
    fn test_wconv() {
        let t = ComplexWaveTensor::random(&[16], 123).unwrap();
        let conv = t.wconv(3).unwrap();
        assert_eq!(conv.len(), t.len());
    }

    #[test]
    fn test_watt_attention() {
        let t = ComplexWaveTensor::random(&[16], 456).unwrap();
        let attn = t.watt_attention(4).unwrap();
        assert_eq!(attn.len(), 16);
    }

    #[test]
    fn test_wpool() {
        let t = ComplexWaveTensor::ones(&[8]).unwrap();
        let pooled = t.wpool(2).unwrap();
        assert_eq!(pooled.len(), 4);
        assert!((pooled.amplitude[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_reshape() {
        let mut t = ComplexWaveTensor::ones(&[2, 3]).unwrap();
        t.reshape(&[6]).unwrap();
        assert_eq!(t.dims, vec![6]);
    }

    #[test]
    fn test_wave_norm() {
        let t = ComplexWaveTensor::ones(&[4]).unwrap();
        let norm = t.wave_norm();
        assert!((norm - 2.0).abs() < 1e-5);
    }

    // ===== G5 Tensor 测试 =====

    #[test]
    fn test_tensor_zeros_ones() {
        let z = Tensor::zeros(&[2, 3]);
        assert_eq!(z.shape.dims, vec![2, 3]);
        assert_eq!(z.data.len(), 6);
        assert!(z.data.iter().all(|&v| v == 0.0));

        let o = Tensor::ones(&[3, 2]);
        assert_eq!(o.shape.dims, vec![3, 2]);
        assert_eq!(o.data.len(), 6);
        assert!(o.data.iter().all(|&v| v == 1.0));
    }

    #[test]
    fn test_tensor_get_set() {
        let mut t = Tensor::zeros(&[2, 3]);
        t.set(&[0, 1], 5.0);
        t.set(&[1, 2], 10.0);
        assert_eq!(t.get(&[0, 1]), 5.0);
        assert_eq!(t.get(&[1, 2]), 10.0);
        assert_eq!(t.get(&[0, 0]), 0.0);
    }

    #[test]
    fn test_tensor_reshape() {
        let t = Tensor::from_data(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let r = t.reshape(&[3, 2]);
        assert_eq!(r.shape.dims, vec![3, 2]);
        assert_eq!(r.data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn test_tensor_matmul() {
        let a = Tensor::from_data(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let b = Tensor::from_data(&[2, 2], &[5.0, 6.0, 7.0, 8.0]);
        let c = a.matmul(&b);
        assert_eq!(c.shape.dims, vec![2, 2]);
        assert!((c.data[0] - 19.0).abs() < 1e-6);
        assert!((c.data[1] - 22.0).abs() < 1e-6);
        assert!((c.data[2] - 43.0).abs() < 1e-6);
        assert!((c.data[3] - 50.0).abs() < 1e-6);
    }

    #[test]
    fn test_linear_forward() {
        let weight = Tensor::from_data(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let bias = Tensor::from_data(&[2], &[0.1, 0.2]);
        let layer = LinearLayer::from_weights(weight, bias);
        let input = Tensor::from_data(&[1, 3], &[1.0, 2.0, 3.0]);
        let output = layer.forward(&input);
        assert_eq!(output.shape.dims, vec![1, 2]);
        assert!((output.data[0] - (1.0 + 4.0 + 9.0 + 0.1)).abs() < 1e-5);
        assert!((output.data[1] - (4.0 + 10.0 + 18.0 + 0.2)).abs() < 1e-5);
    }

    #[test]
    fn test_relu() {
        let t = Tensor::from_data(&[4], &[-2.0, -1.0, 0.0, 1.0]);
        let r = relu(&t);
        assert_eq!(r.data, vec![0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn test_sigmoid() {
        let t = Tensor::from_data(&[3], &[0.0, 1.0, -1.0]);
        let r = sigmoid(&t);
        assert!((r.data[0] - 0.5).abs() < 1e-5);
        assert!(r.data[1] > 0.5);
        assert!(r.data[2] < 0.5);
    }

    #[test]
    fn test_softmax() {
        let t = Tensor::from_data(&[3], &[1.0, 2.0, 3.0]);
        let r = softmax(&t);
        let sum: f32 = r.data.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(r.data[0] < r.data[1] && r.data[1] < r.data[2]);
    }

    #[test]
    fn test_conv2d_forward() {
        let weight = Tensor::from_data(&[1, 1, 1, 1], &[2.0]);
        let bias = Tensor::from_data(&[1], &[3.0]);
        let conv = Conv2dLayer {
            weight,
            bias,
            stride: (1, 1),
            padding: (0, 0),
        };
        let input = Tensor::from_data(&[1, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0]);
        let output = conv.forward(&input);
        assert_eq!(output.shape.dims, vec![1, 1, 2, 2]);
        assert!((output.data[0] - 5.0).abs() < 1e-5);
        assert!((output.data[1] - 7.0).abs() < 1e-5);
        assert!((output.data[2] - 9.0).abs() < 1e-5);
        assert!((output.data[3] - 11.0).abs() < 1e-5);
    }

    #[test]
    fn test_maxpool2d_forward() {
        let pool = MaxPool2d::new(2, 2, 2, 2);
        let input = Tensor::from_data(
            &[1, 1, 4, 4],
            &[
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0,
            ],
        );
        let output = pool.forward(&input);
        assert_eq!(output.shape.dims, vec![1, 1, 2, 2]);
        assert_eq!(output.data[0], 6.0);
        assert_eq!(output.data[1], 8.0);
        assert_eq!(output.data[2], 14.0);
        assert_eq!(output.data[3], 16.0);
    }

    #[test]
    fn test_mlp_forward() {
        let mlp = MLP::new(&[4, 8, 4, 2], 42);
        let input = Tensor::rand(&[2, 4], 123);
        let output = mlp.forward(&input);
        assert_eq!(output.shape.dims, vec![2, 2]);
    }

    #[test]
    fn test_tensor_add_mul() {
        let a = Tensor::from_data(&[3], &[1.0, 2.0, 3.0]);
        let b = Tensor::from_data(&[3], &[4.0, 5.0, 6.0]);
        let add = a.add(&b);
        let mul = a.mul(&b);
        assert_eq!(add.data, vec![5.0, 7.0, 9.0]);
        assert_eq!(mul.data, vec![4.0, 10.0, 18.0]);
    }

    #[test]
    fn test_rand_deterministic() {
        let a = Tensor::rand(&[3, 3], 42);
        let b = Tensor::rand(&[3, 3], 42);
        assert_eq!(a.data, b.data);
        let c = Tensor::rand(&[3, 3], 43);
        assert_ne!(a.data, c.data);
    }
}
