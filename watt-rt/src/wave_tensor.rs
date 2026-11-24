use crate::tensor::Tensor;

const WAVE_SIZE: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WaveLayout {
    RowMajor,
    WaveChannel32,
    WaveTileMk,
}

#[derive(Debug, Clone)]
pub struct WaveTensor {
    pub shape: Vec<usize>,
    pub wave_shape: Vec<usize>,
    pub layout: WaveLayout,
    pub data: Vec<f32>,
    pub wave_size: u32,
}

impl WaveTensor {
    pub fn from_tensor_channel_last(tensor: &Tensor) -> Self {
        let shape = tensor.shape.dims.clone();
        let wave_size = WAVE_SIZE as u32;
        let wave_shape = compute_wave_shape(&shape, WaveLayout::WaveChannel32, wave_size);
        let total_elements: usize = wave_shape.iter().product();
        let mut data = vec![0.0f32; total_elements];

        let rank = shape.len();
        if rank == 0 {
            return WaveTensor {
                shape,
                wave_shape,
                layout: WaveLayout::WaveChannel32,
                data,
                wave_size,
            };
        }

        let last_dim = shape[rank - 1];
        let wave_last_dim = wave_shape[rank - 1];
        let prefix_size: usize = shape[..rank - 1].iter().product();

        for p in 0..prefix_size {
            for c in 0..last_dim {
                let src_idx = p * last_dim + c;
                let dst_idx = p * wave_last_dim + c;
                data[dst_idx] = tensor.data[src_idx];
            }
        }

        WaveTensor {
            shape,
            wave_shape,
            layout: WaveLayout::WaveChannel32,
            data,
            wave_size,
        }
    }

    pub fn from_tensor_for_gemm_a(tensor: &Tensor) -> Self {
        assert_eq!(tensor.shape.rank(), 2, "GEMM A must be 2D");
        let shape = tensor.shape.dims.clone();
        let wave_size = WAVE_SIZE as u32;
        let wave_shape = shape.clone();
        let data = tensor.data.clone();

        WaveTensor {
            shape,
            wave_shape,
            layout: WaveLayout::RowMajor,
            data,
            wave_size,
        }
    }

    pub fn from_tensor_for_gemm_b(tensor: &Tensor) -> Self {
        assert_eq!(tensor.shape.rank(), 2, "GEMM B must be 2D");
        let k = tensor.shape.dims[0];
        let n = tensor.shape.dims[1];
        let shape = vec![n, k];
        let wave_size = WAVE_SIZE as u32;
        let wave_shape = shape.clone();
        let mut data = vec![0.0f32; n * k];

        for i in 0..k {
            for j in 0..n {
                data[j * k + i] = tensor.data[i * n + j];
            }
        }

        WaveTensor {
            shape,
            wave_shape,
            layout: WaveLayout::RowMajor,
            data,
            wave_size,
        }
    }

    pub fn num_waves(&self) -> usize {
        let total: usize = self.wave_shape.iter().product();
        total / self.wave_size as usize
    }

    pub fn get_wave_data(&self, wave_idx: usize) -> &[f32] {
        let ws = self.wave_size as usize;
        let start = wave_idx * ws;
        &self.data[start..start + ws]
    }

    pub fn get_wave_data_mut(&mut self, wave_idx: usize) -> &mut [f32] {
        let ws = self.wave_size as usize;
        let start = wave_idx * ws;
        &mut self.data[start..start + ws]
    }

    pub fn to_tensor(&self) -> Tensor {
        let rank = self.shape.len();
        let total_elements: usize = self.shape.iter().product();
        let mut data = vec![0.0f32; total_elements];

        if rank == 0 {
            return Tensor::from_data(&[], &[]);
        }

        match self.layout {
            WaveLayout::RowMajor => {
                data.copy_from_slice(&self.data[..total_elements]);
            }
            WaveLayout::WaveChannel32 => {
                let last_dim = self.shape[rank - 1];
                let wave_last_dim = self.wave_shape[rank - 1];
                let prefix_size: usize = self.shape[..rank - 1].iter().product();

                for p in 0..prefix_size {
                    for c in 0..last_dim {
                        let src_idx = p * wave_last_dim + c;
                        let dst_idx = p * last_dim + c;
                        data[dst_idx] = self.data[src_idx];
                    }
                }
            }
            WaveLayout::WaveTileMk => {
                data.copy_from_slice(&self.data[..total_elements]);
            }
        }

        Tensor::from_data(&self.shape, &data)
    }

    pub fn zeros(shape: &[usize], layout: WaveLayout) -> Self {
        let wave_size = WAVE_SIZE as u32;
        let wave_shape = compute_wave_shape(shape, layout, wave_size);
        let total_elements: usize = wave_shape.iter().product();
        let data = vec![0.0f32; total_elements];

        WaveTensor {
            shape: shape.to_vec(),
            wave_shape,
            layout,
            data,
            wave_size,
        }
    }

    pub fn from_data(shape: &[usize], layout: WaveLayout, data: &[f32]) -> Self {
        let wave_size = WAVE_SIZE as u32;
        let wave_shape = compute_wave_shape(shape, layout, wave_size);
        let total_elements: usize = wave_shape.iter().product();
        assert!(
            data.len() >= total_elements,
            "Data length must be at least wave-aligned total elements"
        );

        WaveTensor {
            shape: shape.to_vec(),
            wave_shape,
            layout,
            data: data[..total_elements].to_vec(),
            wave_size,
        }
    }

    #[allow(dead_code)]
    fn logical_to_physical(&self, indices: &[usize]) -> usize {
        assert_eq!(
            indices.len(),
            self.shape.len(),
            "Indices rank must match tensor rank"
        );

        let rank = self.shape.len();
        if rank == 0 {
            return 0;
        }

        match self.layout {
            WaveLayout::RowMajor => {
                let mut idx = 0;
                for (i, &d) in indices.iter().enumerate() {
                    assert!(d < self.shape[i], "Index out of bounds");
                    idx = idx * self.wave_shape[i] + d;
                }
                idx
            }
            WaveLayout::WaveChannel32 => {
                let mut idx = 0;
                for i in 0..rank - 1 {
                    assert!(indices[i] < self.shape[i], "Index out of bounds");
                    idx = idx * self.wave_shape[i] + indices[i];
                }
                assert!(indices[rank - 1] < self.shape[rank - 1], "Index out of bounds");
                idx = idx * self.wave_shape[rank - 1] + indices[rank - 1];
                idx
            }
            WaveLayout::WaveTileMk => {
                let mut idx = 0;
                for (i, &d) in indices.iter().enumerate() {
                    assert!(d < self.shape[i], "Index out of bounds");
                    idx = idx * self.wave_shape[i] + d;
                }
                idx
            }
        }
    }

    #[allow(dead_code)]
    fn physical_to_logical(&self, phys_idx: usize) -> Vec<usize> {
        let rank = self.shape.len();
        if rank == 0 {
            return vec![];
        }

        let mut indices = vec![0usize; rank];
        let mut remaining = phys_idx;

        match self.layout {
            WaveLayout::RowMajor | WaveLayout::WaveTileMk => {
                for i in (0..rank).rev() {
                    indices[i] = remaining % self.wave_shape[i];
                    remaining /= self.wave_shape[i];
                }
            }
            WaveLayout::WaveChannel32 => {
                for i in (0..rank).rev() {
                    indices[i] = remaining % self.wave_shape[i];
                    remaining /= self.wave_shape[i];
                }
            }
        }

        indices
    }
}

fn compute_wave_shape(shape: &[usize], layout: WaveLayout, wave_size: u32) -> Vec<usize> {
    let mut wave_shape = shape.to_vec();

    match layout {
        WaveLayout::RowMajor => {}
        WaveLayout::WaveChannel32 => {
            if let Some(last) = wave_shape.last_mut() {
                *last = align_to_wave(*last, wave_size);
            }
        }
        WaveLayout::WaveTileMk => {
            if wave_shape.len() >= 2 {
                let m = wave_shape.len() - 2;
                wave_shape[m] = align_to_wave(wave_shape[m], wave_size);
            }
        }
    }

    wave_shape
}

pub fn align_to_wave(size: usize, wave_size: u32) -> usize {
    let ws = wave_size as usize;
    if size == 0 {
        0
    } else {
        ((size + ws - 1) / ws) * ws
    }
}

#[derive(Debug, Clone)]
pub struct WaveGemmLayout {
    pub a_layout: WaveLayout,
    pub b_layout: WaveLayout,
    pub c_layout: WaveLayout,
    pub m_tile: u32,
    pub n_tile: u32,
}

impl Default for WaveGemmLayout {
    fn default() -> Self {
        WaveGemmLayout {
            a_layout: WaveLayout::RowMajor,
            b_layout: WaveLayout::RowMajor,
            c_layout: WaveLayout::WaveChannel32,
            m_tile: 1,
            n_tile: 32,
        }
    }
}

pub fn wave_add(a: &WaveTensor, b: &WaveTensor) -> WaveTensor {
    assert_eq!(
        a.wave_shape, b.wave_shape,
        "Wave shape mismatch for element-wise add"
    );
    assert_eq!(a.layout, b.layout, "Layout mismatch for element-wise add");

    let mut result = a.clone();
    for i in 0..result.data.len() {
        result.data[i] += b.data[i];
    }
    result
}

pub fn wave_mul(a: &WaveTensor, b: &WaveTensor) -> WaveTensor {
    assert_eq!(
        a.wave_shape, b.wave_shape,
        "Wave shape mismatch for element-wise mul"
    );
    assert_eq!(a.layout, b.layout, "Layout mismatch for element-wise mul");

    let mut result = a.clone();
    for i in 0..result.data.len() {
        result.data[i] *= b.data[i];
    }
    result
}

pub fn wave_scale(a: &WaveTensor, scalar: f32) -> WaveTensor {
    let mut result = a.clone();
    for v in &mut result.data {
        *v *= scalar;
    }
    result
}

pub fn wave_relu(x: &WaveTensor) -> WaveTensor {
    let mut result = x.clone();
    for v in &mut result.data {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
    result
}

pub fn wave_sigmoid(x: &WaveTensor) -> WaveTensor {
    let mut result = x.clone();
    for v in &mut result.data {
        *v = 1.0 / (1.0 + (-*v).exp());
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Tensor;

    #[test]
    fn test_wave_tensor_zeros() {
        let wt = WaveTensor::zeros(&[2, 3], WaveLayout::RowMajor);
        assert_eq!(wt.shape, vec![2, 3]);
        assert_eq!(wt.wave_shape, vec![2, 3]);
        assert_eq!(wt.data.len(), 6);
        assert!(wt.data.iter().all(|&v| v == 0.0));

        let wt_ch = WaveTensor::zeros(&[2, 40], WaveLayout::WaveChannel32);
        assert_eq!(wt_ch.shape, vec![2, 40]);
        assert_eq!(wt_ch.wave_shape, vec![2, 64]);
        assert_eq!(wt_ch.data.len(), 128);
        assert!(wt_ch.data.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_align_to_wave() {
        assert_eq!(align_to_wave(0, 32), 0);
        assert_eq!(align_to_wave(1, 32), 32);
        assert_eq!(align_to_wave(31, 32), 32);
        assert_eq!(align_to_wave(32, 32), 32);
        assert_eq!(align_to_wave(33, 32), 64);
        assert_eq!(align_to_wave(64, 32), 64);
        assert_eq!(align_to_wave(100, 32), 128);
    }

    #[test]
    fn test_from_tensor_channel_last() {
        let data: Vec<f32> = (1..=40).map(|x| x as f32).collect();
        let tensor = Tensor::from_data(&[2, 20], &data);
        let wt = WaveTensor::from_tensor_channel_last(&tensor);

        assert_eq!(wt.shape, vec![2, 20]);
        assert_eq!(wt.wave_shape, vec![2, 32]);
        assert_eq!(wt.layout, WaveLayout::WaveChannel32);
        assert_eq!(wt.data.len(), 64);

        for i in 0..2 {
            for j in 0..20 {
                let phys_idx = i * 32 + j;
                assert_eq!(wt.data[phys_idx], (i * 20 + j + 1) as f32);
            }
            for j in 20..32 {
                let phys_idx = i * 32 + j;
                assert_eq!(wt.data[phys_idx], 0.0);
            }
        }
    }

    #[test]
    fn test_from_tensor_roundtrip() {
        let data: Vec<f32> = (1..=50).map(|x| x as f32).collect();
        let tensor = Tensor::from_data(&[5, 10], &data);
        let wt = WaveTensor::from_tensor_channel_last(&tensor);
        let recovered = wt.to_tensor();

        assert_eq!(recovered.shape.dims, vec![5, 10]);
        assert_eq!(recovered.data.len(), 50);
        for i in 0..50 {
            assert!((recovered.data[i] - data[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_wave_add() {
        let a_data: Vec<f32> = (1..=32).map(|x| x as f32).collect();
        let b_data: Vec<f32> = (101..=132).map(|x| x as f32).collect();
        let a = WaveTensor::from_data(&[4, 8], WaveLayout::RowMajor, &a_data);
        let b = WaveTensor::from_data(&[4, 8], WaveLayout::RowMajor, &b_data);

        let c = wave_add(&a, &b);
        assert_eq!(c.shape, vec![4, 8]);
        for i in 0..32 {
            assert_eq!(c.data[i], a_data[i] + b_data[i]);
        }

        let tensor_a = a.to_tensor();
        let tensor_b = b.to_tensor();
        let tensor_c = tensor_a.add(&tensor_b);
        let c_from_tensor = c.to_tensor();
        for i in 0..32 {
            assert!((c_from_tensor.data[i] - tensor_c.data[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_wave_mul() {
        let a_data: Vec<f32> = (1..=32).map(|x| x as f32).collect();
        let b_data: Vec<f32> = (2..=33).map(|x| x as f32).collect();
        let a = WaveTensor::from_data(&[4, 8], WaveLayout::RowMajor, &a_data);
        let b = WaveTensor::from_data(&[4, 8], WaveLayout::RowMajor, &b_data);

        let c = wave_mul(&a, &b);
        assert_eq!(c.shape, vec![4, 8]);
        for i in 0..32 {
            assert_eq!(c.data[i], a_data[i] * b_data[i]);
        }
    }

    #[test]
    fn test_wave_relu() {
        let data = vec![-2.0, -1.0, 0.0, 1.0, 2.0, -0.5, 0.5, -3.0];
        let mut padded = data.clone();
        padded.extend_from_slice(&[0.0; 24]);
        let wt = WaveTensor::from_data(&[2, 4], WaveLayout::RowMajor, &padded);

        let result = wave_relu(&wt);
        let expected = vec![0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.5, 0.0];
        for i in 0..8 {
            assert_eq!(result.data[i], expected[i]);
        }
    }

    #[test]
    fn test_wave_sigmoid() {
        let data = vec![0.0, 1.0, -1.0, 2.0, -2.0];
        let mut padded = data.clone();
        padded.extend_from_slice(&[0.0; 27]);
        let wt = WaveTensor::from_data(&[1, 5], WaveLayout::RowMajor, &padded);

        let result = wave_sigmoid(&wt);
        assert!((result.data[0] - 0.5).abs() < 1e-5);
        assert!(result.data[1] > 0.5);
        assert!(result.data[2] < 0.5);
        assert!(result.data[3] > result.data[1]);
        assert!(result.data[4] < result.data[2]);
    }

    #[test]
    fn test_gemm_layout_default() {
        let layout = WaveGemmLayout::default();
        assert_eq!(layout.a_layout, WaveLayout::RowMajor);
        assert_eq!(layout.b_layout, WaveLayout::RowMajor);
        assert_eq!(layout.c_layout, WaveLayout::WaveChannel32);
        assert_eq!(layout.m_tile, 1);
        assert_eq!(layout.n_tile, 32);
    }

    #[test]
    fn test_get_wave_data() {
        let data: Vec<f32> = (0..64).map(|x| x as f32).collect();
        let wt = WaveTensor::from_data(&[2, 32], WaveLayout::RowMajor, &data);

        assert_eq!(wt.num_waves(), 2);

        let wave0 = wt.get_wave_data(0);
        assert_eq!(wave0.len(), 32);
        assert_eq!(wave0[0], 0.0);
        assert_eq!(wave0[31], 31.0);

        let wave1 = wt.get_wave_data(1);
        assert_eq!(wave1.len(), 32);
        assert_eq!(wave1[0], 32.0);
        assert_eq!(wave1[31], 63.0);
    }

    #[test]
    fn test_2d_tensor_wave() {
        let a = Tensor::from_data(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let wt_a = WaveTensor::from_tensor_for_gemm_a(&a);
        assert_eq!(wt_a.shape, vec![2, 3]);
        assert_eq!(wt_a.layout, WaveLayout::RowMajor);
        assert_eq!(wt_a.data, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let b = Tensor::from_data(&[3, 2], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        let wt_b = WaveTensor::from_tensor_for_gemm_b(&b);
        assert_eq!(wt_b.shape, vec![2, 3]);
        assert_eq!(wt_b.layout, WaveLayout::RowMajor);
        assert_eq!(wt_b.data, vec![7.0, 9.0, 11.0, 8.0, 10.0, 12.0]);
    }

    #[test]
    fn test_num_waves() {
        let wt1 = WaveTensor::zeros(&[32], WaveLayout::RowMajor);
        assert_eq!(wt1.num_waves(), 1);

        let wt2 = WaveTensor::zeros(&[64], WaveLayout::RowMajor);
        assert_eq!(wt2.num_waves(), 2);

        let wt3 = WaveTensor::zeros(&[2, 3, 32], WaveLayout::WaveChannel32);
        assert_eq!(wt3.num_waves(), 6);

        let wt4 = WaveTensor::zeros(&[2, 3, 40], WaveLayout::WaveChannel32);
        assert_eq!(wt4.wave_shape, vec![2, 3, 64]);
        assert_eq!(wt4.num_waves(), 12);
    }

    #[test]
    fn test_get_wave_data_mut() {
        let data: Vec<f32> = (0..32).map(|x| x as f32).collect();
        let mut wt = WaveTensor::from_data(&[1, 32], WaveLayout::RowMajor, &data);

        {
            let wave0 = wt.get_wave_data_mut(0);
            wave0[0] = 100.0;
            wave0[31] = 200.0;
        }

        assert_eq!(wt.data[0], 100.0);
        assert_eq!(wt.data[31], 200.0);
    }

    #[test]
    fn test_logical_to_physical() {
        let wt = WaveTensor::zeros(&[2, 40], WaveLayout::WaveChannel32);
        assert_eq!(wt.logical_to_physical(&[0, 0]), 0);
        assert_eq!(wt.logical_to_physical(&[0, 39]), 39);
        assert_eq!(wt.logical_to_physical(&[1, 0]), 64);
        assert_eq!(wt.logical_to_physical(&[1, 39]), 103);
    }

    #[test]
    fn test_physical_to_logical() {
        let wt = WaveTensor::zeros(&[2, 40], WaveLayout::WaveChannel32);
        assert_eq!(wt.physical_to_logical(0), vec![0, 0]);
        assert_eq!(wt.physical_to_logical(39), vec![0, 39]);
        assert_eq!(wt.physical_to_logical(64), vec![1, 0]);
        assert_eq!(wt.physical_to_logical(103), vec![1, 39]);
    }
}
