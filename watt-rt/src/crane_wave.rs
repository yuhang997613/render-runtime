use crate::tensor::{ComplexWaveTensor, XorShift64};

#[derive(Debug, Clone)]
pub struct SphereEmbedding {
    pub dim: usize,
    pub data: Vec<f32>,
}

impl SphereEmbedding {
    pub fn new(dim: usize, data: Vec<f32>) -> Self {
        let mut emb = Self { dim, data };
        emb.normalize();
        emb
    }

    pub fn random(dim: usize, seed: u64) -> Self {
        let mut rng = XorShift64::new(seed);
        let data: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
        Self::new(dim, data)
    }

    pub fn normalize(&mut self) {
        let norm: f32 = self.data.iter().map(|&x| x * x).sum::<f32>().sqrt();
        if norm > 1e-8 {
            for x in &mut self.data {
                *x /= norm;
            }
        } else {
            self.data[0] = 1.0;
            for i in 1..self.dim {
                self.data[i] = 0.0;
            }
        }
    }

    pub fn from_real_vec(v: &[f32]) -> Self {
        let dim = v.len();
        Self::new(dim, v.to_vec())
    }

    pub fn to_wave_tensor(&self) -> ComplexWaveTensor {
        let n = self.dim;
        let mut amplitude = vec![0.0f32; n];
        let mut phase = vec![0.0f32; n];
        for i in 0..n {
            let val = self.data[i];
            amplitude[i] = val.abs();
            phase[i] = if val >= 0.0 { 0.0 } else { std::f32::consts::PI };
        }
        let dims = vec![n];
        let mut wt = ComplexWaveTensor::new(&dims).unwrap();
        wt.amplitude = amplitude;
        wt.phase = phase;
        wt
    }

    pub fn from_wave_tensor(wt: &ComplexWaveTensor) -> Self {
        let n = wt.len();
        let mut data = vec![0.0f32; n];
        for i in 0..n {
            let sign = if wt.phase[i].cos() >= 0.0 { 1.0 } else { -1.0 };
            data[i] = wt.amplitude[i] * sign;
        }
        Self::new(n, data)
    }

    pub fn cosine_similarity(&self, other: &Self) -> f32 {
        let n = self.dim.min(other.dim);
        let mut dot = 0.0f32;
        for i in 0..n {
            dot += self.data[i] * other.data[i];
        }
        dot
    }

    pub fn geodesic_interpolate(&self, other: &Self, t: f32) -> Self {
        let dot = self.cosine_similarity(other).clamp(-1.0, 1.0);
        let omega = dot.acos();
        if omega.abs() < 1e-8 {
            return self.clone();
        }
        let sin_omega = omega.sin();
        let scale_self = ((1.0 - t) * omega).sin() / sin_omega;
        let scale_other = (t * omega).sin() / sin_omega;
        let n = self.dim;
        let mut data = vec![0.0f32; n];
        for i in 0..n {
            data[i] = scale_self * self.data[i] + scale_other * other.data[i];
        }
        Self::new(n, data)
    }
}

#[derive(Debug, Clone)]
pub struct GruWeights {
    pub wz: Vec<f32>,
    pub wr: Vec<f32>,
    pub wh: Vec<f32>,
    pub uz: Vec<f32>,
    pub ur: Vec<f32>,
    pub uh: Vec<f32>,
    pub bz: Vec<f32>,
    pub br: Vec<f32>,
    pub bh: Vec<f32>,
}

impl GruWeights {
    pub fn new(input_dim: usize, hidden_dim: usize, seed: u64) -> Self {
        let mut rng = XorShift64::new(seed);
        let scale = (6.0 / (input_dim + hidden_dim) as f32).sqrt();
        let random_matrix = |rows: usize, cols: usize, rng: &mut XorShift64| -> Vec<f32> {
            (0..rows * cols).map(|_| (rng.next_f32() * 2.0 - 1.0) * scale).collect()
        };
        let random_bias = |dim: usize| -> Vec<f32> { vec![0.0f32; dim] };

        Self {
            wz: random_matrix(hidden_dim, input_dim, &mut rng),
            wr: random_matrix(hidden_dim, input_dim, &mut rng),
            wh: random_matrix(hidden_dim, input_dim, &mut rng),
            uz: random_matrix(hidden_dim, hidden_dim, &mut rng),
            ur: random_matrix(hidden_dim, hidden_dim, &mut rng),
            uh: random_matrix(hidden_dim, hidden_dim, &mut rng),
            bz: random_bias(hidden_dim),
            br: random_bias(hidden_dim),
            bh: random_bias(hidden_dim),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CraneWaveModel {
    pub embedding_dim: usize,
    pub hidden_dim: usize,
    pub gru_weights: GruWeights,
}

impl CraneWaveModel {
    pub fn new(embedding_dim: usize, hidden_dim: usize) -> Self {
        let gru_weights = GruWeights::new(embedding_dim, hidden_dim, 0xCAFEBEEF);
        Self {
            embedding_dim,
            hidden_dim,
            gru_weights,
        }
    }

    pub fn embed_pixel(&self, r: f32, g: f32, b: f32, x: f32, y: f32) -> SphereEmbedding {
        let mut data = vec![0.0f32; self.embedding_dim];
        if self.embedding_dim >= 5 {
            data[0] = r;
            data[1] = g;
            data[2] = b;
            data[3] = x;
            data[4] = y;
        }
        let mut rng = XorShift64::new(((r.to_bits() as u64) << 32) | g.to_bits() as u64);
        for i in 5..self.embedding_dim {
            data[i] = (rng.next_f32() * 2.0 - 1.0) * 0.1;
        }
        SphereEmbedding::new(self.embedding_dim, data)
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn mat_vec(weights: &[f32], x: &[f32], bias: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; out_dim];
        for i in 0..out_dim {
            out[i] = bias[i];
            for j in 0..in_dim {
                out[i] += weights[i * in_dim + j] * x[j];
            }
        }
        out
    }

    fn element_mul(a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).collect()
    }

    fn element_add(a: &[f32], b: &[f32]) -> Vec<f32> {
        a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
    }

    fn element_sub_one(a: &[f32]) -> Vec<f32> {
        a.iter().map(|&x| 1.0 - x).collect()
    }

    fn tanh_vec(v: &mut [f32]) {
        for x in v {
            *x = x.tanh();
        }
    }

    fn sigmoid_vec(v: &mut [f32]) {
        for x in v {
            *x = Self::sigmoid(*x);
        }
    }

    pub fn forward_step(&self, emb: &SphereEmbedding, hidden: &mut SphereEmbedding) -> SphereEmbedding {
        let x = &emb.data;
        let h = &hidden.data;
        let d = self.hidden_dim;
        let ed = self.embedding_dim;

        let wzx = Self::mat_vec(&self.gru_weights.wz, x, &self.gru_weights.bz, d, ed);
        let uzh = Self::mat_vec(&self.gru_weights.uz, h, &vec![0.0; d], d, d);
        let mut z = Self::element_add(&wzx, &uzh);
        Self::sigmoid_vec(&mut z);

        let wrx = Self::mat_vec(&self.gru_weights.wr, x, &self.gru_weights.br, d, ed);
        let urh = Self::mat_vec(&self.gru_weights.ur, h, &vec![0.0; d], d, d);
        let mut r = Self::element_add(&wrx, &urh);
        Self::sigmoid_vec(&mut r);

        let rh = Self::element_mul(&r, h);
        let whx = Self::mat_vec(&self.gru_weights.wh, x, &self.gru_weights.bh, d, ed);
        let uhrh = Self::mat_vec(&self.gru_weights.uh, &rh, &vec![0.0; d], d, d);
        let mut h_tilde = Self::element_add(&whx, &uhrh);
        Self::tanh_vec(&mut h_tilde);

        let one_minus_z = Self::element_sub_one(&z);
        let zh = Self::element_mul(&z, &h_tilde);
        let omzh = Self::element_mul(&one_minus_z, h);
        let h_new = Self::element_add(&omzh, &zh);

        let new_emb = SphereEmbedding::new(d, h_new);
        hidden.data = new_emb.data.clone();
        new_emb
    }

    pub fn wave_attention(
        query: &SphereEmbedding,
        keys: &[SphereEmbedding],
        values: &[SphereEmbedding],
    ) -> SphereEmbedding {
        let n = keys.len().min(values.len());
        if n == 0 {
            return query.clone();
        }
        let dim = query.dim;
        let mut weights = vec![0.0f32; n];
        let mut max_weight = -f32::INFINITY;
        for i in 0..n {
            let sim = query.cosine_similarity(&keys[i]);
            let dist = (1.0 - sim).max(0.0);
            weights[i] = (-dist * 2.0).exp();
            if weights[i] > max_weight {
                max_weight = weights[i];
            }
        }
        let sum_w: f32 = weights.iter().sum();
        if sum_w < 1e-8 {
            return values[0].clone();
        }
        let mut out_data = vec![0.0f32; dim];
        for i in 0..n {
            let w = weights[i] / sum_w;
            for j in 0..dim {
                out_data[j] += w * values[i].data[j];
            }
        }
        SphereEmbedding::new(dim, out_data)
    }

    pub fn process_frame_wave(
        &self,
        feature_map: &[SphereEmbedding],
        temporal_hidden: &mut Vec<SphereEmbedding>,
    ) -> Vec<SphereEmbedding> {
        let n = feature_map.len();
        if temporal_hidden.len() != n {
            temporal_hidden.clear();
            for _ in 0..n {
                temporal_hidden.push(SphereEmbedding::random(self.hidden_dim, 0x5EED));
            }
        }
        let mut output = Vec::with_capacity(n);
        for i in 0..n {
            let out = self.forward_step(&feature_map[i], &mut temporal_hidden[i]);
            output.push(out);
        }
        output
    }
}

#[derive(Debug, Clone)]
pub struct BayesianConfidenceMap {
    pub confidence: Vec<f32>,
    pub width: usize,
    pub height: usize,
    pub mean: Vec<f32>,
    pub variance: Vec<f32>,
}

impl BayesianConfidenceMap {
    pub fn new(w: usize, h: usize) -> Self {
        let n = w * h;
        Self {
            confidence: vec![0.5f32; n],
            width: w,
            height: h,
            mean: vec![0.0f32; n],
            variance: vec![1.0f32; n],
        }
    }

    pub fn observe(&mut self, x: usize, y: usize, value: f32, noise: f32) {
        let idx = y * self.width + x;
        if idx >= self.confidence.len() {
            return;
        }
        let old_var = self.variance[idx];
        let new_var = 1.0 / (1.0 / old_var + 1.0 / noise);
        let new_mean = new_var * (self.mean[idx] / old_var + value / noise);
        self.mean[idx] = new_mean;
        self.variance[idx] = new_var;
        self.confidence[idx] = (1.0 / (1.0 + new_var)).clamp(0.0, 1.0);
    }

    pub fn predict(&self, x: usize, y: usize) -> (f32, f32) {
        let idx = y * self.width + x;
        if idx >= self.confidence.len() {
            return (0.0, 1.0);
        }
        (self.mean[idx], self.variance[idx])
    }

    pub fn get_confidence(&self, x: usize, y: usize) -> f32 {
        let idx = y * self.width + x;
        if idx >= self.confidence.len() {
            return 0.0;
        }
        self.confidence[idx]
    }

    pub fn update_kernel(&mut self, measurement_x: usize, measurement_y: usize, sigma: f32) {
        let sigma2 = sigma * sigma;
        let center_val = self.mean[measurement_y * self.width + measurement_x];
        let center_conf = self.confidence[measurement_y * self.width + measurement_x];
        for y in 0..self.height {
            for x in 0..self.width {
                let dx = x as f32 - measurement_x as f32;
                let dy = y as f32 - measurement_y as f32;
                let dist2 = dx * dx + dy * dy;
                let w = (-dist2 / (2.0 * sigma2)).exp();
                let idx = y * self.width + x;
                self.mean[idx] = self.mean[idx] * (1.0 - w) + center_val * w;
                self.variance[idx] *= 1.0 - w * center_conf * 0.5;
                self.confidence[idx] = (1.0 / (1.0 + self.variance[idx])).clamp(0.0, 1.0);
            }
        }
    }

    pub fn get_uncertainty_map(&self) -> Vec<f32> {
        self.variance.iter().map(|&v| 1.0 - (1.0 / (1.0 + v)).clamp(0.0, 1.0)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sphere_embedding_normalize() {
        let data = vec![3.0f32, 4.0];
        let emb = SphereEmbedding::new(2, data);
        let norm: f32 = emb.data.iter().map(|&x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_sphere_slerp() {
        let a = SphereEmbedding::new(3, vec![1.0, 0.0, 0.0]);
        let b = SphereEmbedding::new(3, vec![0.0, 1.0, 0.0]);
        let mid = a.geodesic_interpolate(&b, 0.5);
        let norm: f32 = mid.data.iter().map(|&x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        assert!((mid.cosine_similarity(&a) - mid.cosine_similarity(&b)).abs() < 1e-5);
    }

    #[test]
    fn test_crane_gru_step() {
        let model = CraneWaveModel::new(8, 8);
        let emb = SphereEmbedding::random(8, 42);
        let mut hidden = SphereEmbedding::random(8, 123);
        let out = model.forward_step(&emb, &mut hidden);
        let norm: f32 = out.data.iter().map(|&x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_wave_attention() {
        let dim = 4;
        let q = SphereEmbedding::new(dim, vec![1.0, 0.0, 0.0, 0.0]);
        let k1 = SphereEmbedding::new(dim, vec![1.0, 0.0, 0.0, 0.0]);
        let k2 = SphereEmbedding::new(dim, vec![0.0, 1.0, 0.0, 0.0]);
        let v1 = SphereEmbedding::new(dim, vec![1.0, 0.0, 0.0, 0.0]);
        let v2 = SphereEmbedding::new(dim, vec![0.0, 1.0, 0.0, 0.0]);
        let out = CraneWaveModel::wave_attention(&q, &[k1, k2], &[v1.clone(), v2.clone()]);
        assert!(out.cosine_similarity(&v1) > out.cosine_similarity(&v2));
    }

    #[test]
    fn test_crane_to_complexwave() {
        let dim = 8;
        let emb = SphereEmbedding::random(dim, 99);
        let wt = emb.to_wave_tensor();
        let emb2 = SphereEmbedding::from_wave_tensor(&wt);
        assert_eq!(emb2.dim, dim);
        for i in 0..dim {
            assert!((emb.data[i].signum() - emb2.data[i].signum()).abs() < 1e-5);
        }
    }
}
