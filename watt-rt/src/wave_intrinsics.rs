const WAVE_SIZE: usize = 32;

pub struct Wave32 {
    pub lane_data: Vec<f32>,
    pub active_mask: u32,
}

impl Wave32 {
    pub fn new(values: &[f32]) -> Self {
        let mut lane_data = vec![0.0; WAVE_SIZE];
        let copy_len = values.len().min(WAVE_SIZE);
        lane_data[..copy_len].copy_from_slice(&values[..copy_len]);
        Wave32 {
            lane_data,
            active_mask: 0xFFFF_FFFF,
        }
    }

    pub fn new_with_mask(values: &[f32], mask: u32) -> Self {
        let mut lane_data = vec![0.0; WAVE_SIZE];
        let copy_len = values.len().min(WAVE_SIZE);
        lane_data[..copy_len].copy_from_slice(&values[..copy_len]);
        Wave32 {
            lane_data,
            active_mask: mask,
        }
    }

    fn is_active(&self, lane_idx: usize) -> bool {
        (self.active_mask & (1u32 << lane_idx)) != 0
    }

    pub fn active_sum(&self) -> f32 {
        let mut sum = 0.0;
        for i in 0..WAVE_SIZE {
            if self.is_active(i) {
                sum += self.lane_data[i];
            }
        }
        sum
    }

    pub fn active_product(&self) -> f32 {
        let mut product = 1.0;
        let mut has_active = false;
        for i in 0..WAVE_SIZE {
            if self.is_active(i) {
                product *= self.lane_data[i];
                has_active = true;
            }
        }
        if has_active { product } else { 0.0 }
    }

    pub fn active_min(&self) -> f32 {
        let mut min_val = f32::INFINITY;
        for i in 0..WAVE_SIZE {
            if self.is_active(i) {
                if self.lane_data[i] < min_val {
                    min_val = self.lane_data[i];
                }
            }
        }
        min_val
    }

    pub fn active_max(&self) -> f32 {
        let mut max_val = f32::NEG_INFINITY;
        for i in 0..WAVE_SIZE {
            if self.is_active(i) {
                if self.lane_data[i] > max_val {
                    max_val = self.lane_data[i];
                }
            }
        }
        max_val
    }

    pub fn active_all(&self) -> bool {
        for i in 0..WAVE_SIZE {
            if self.is_active(i) && self.lane_data[i] == 0.0 {
                return false;
            }
        }
        true
    }

    pub fn active_any(&self) -> bool {
        for i in 0..WAVE_SIZE {
            if self.is_active(i) && self.lane_data[i] != 0.0 {
                return true;
            }
        }
        false
    }

    pub fn active_count(&self) -> u32 {
        self.active_mask.count_ones()
    }

    pub fn active_bit_count(&self) -> u32 {
        self.active_mask.count_ones()
    }

    pub fn prefix_sum(&self) -> Vec<f32> {
        let mut result = vec![0.0; WAVE_SIZE];
        let mut sum = 0.0;
        for i in 0..WAVE_SIZE {
            result[i] = sum;
            if self.is_active(i) {
                sum += self.lane_data[i];
            }
        }
        result
    }

    pub fn inclusive_prefix_sum(&self) -> Vec<f32> {
        let mut result = vec![0.0; WAVE_SIZE];
        let mut sum = 0.0;
        for i in 0..WAVE_SIZE {
            if self.is_active(i) {
                sum += self.lane_data[i];
            }
            result[i] = sum;
        }
        result
    }

    pub fn prefix_product(&self) -> Vec<f32> {
        let mut result = vec![0.0; WAVE_SIZE];
        let mut product = 1.0;
        for i in 0..WAVE_SIZE {
            result[i] = product;
            if self.is_active(i) {
                product *= self.lane_data[i];
            }
        }
        result
    }

    pub fn prefix_min(&self) -> Vec<f32> {
        let mut result = vec![0.0; WAVE_SIZE];
        let mut min_val = f32::INFINITY;
        for i in 0..WAVE_SIZE {
            result[i] = min_val;
            if self.is_active(i) {
                if self.lane_data[i] < min_val {
                    min_val = self.lane_data[i];
                }
            }
        }
        result
    }

    pub fn prefix_max(&self) -> Vec<f32> {
        let mut result = vec![0.0; WAVE_SIZE];
        let mut max_val = f32::NEG_INFINITY;
        for i in 0..WAVE_SIZE {
            result[i] = max_val;
            if self.is_active(i) {
                if self.lane_data[i] > max_val {
                    max_val = self.lane_data[i];
                }
            }
        }
        result
    }

    pub fn read_lane_at(&self, lane_idx: u32) -> f32 {
        let idx = (lane_idx as usize) % WAVE_SIZE;
        self.lane_data[idx]
    }

    pub fn shuffle(&self, index: u32) -> f32 {
        self.read_lane_at(index)
    }

    pub fn shuffle_up(&self, delta: u32) -> Vec<f32> {
        let mut result = vec![0.0; WAVE_SIZE];
        let d = delta as usize;
        for i in 0..WAVE_SIZE {
            if i >= d {
                result[i] = self.lane_data[i - d];
            } else {
                result[i] = self.lane_data[i];
            }
        }
        result
    }

    pub fn shuffle_down(&self, delta: u32) -> Vec<f32> {
        let mut result = vec![0.0; WAVE_SIZE];
        let d = delta as usize;
        for i in 0..WAVE_SIZE {
            if i + d < WAVE_SIZE {
                result[i] = self.lane_data[i + d];
            } else {
                result[i] = self.lane_data[i];
            }
        }
        result
    }

    pub fn shuffle_xor(&self, lane_mask: u32) -> Vec<f32> {
        let mut result = vec![0.0; WAVE_SIZE];
        for i in 0..WAVE_SIZE {
            let src_idx = (i as u32) ^ lane_mask;
            result[i] = self.lane_data[(src_idx as usize) % WAVE_SIZE];
        }
        result
    }

    pub fn ballot(&self, predicate: &[bool]) -> u32 {
        let mut result: u32 = 0;
        let len = predicate.len().min(WAVE_SIZE);
        for i in 0..len {
            if self.is_active(i) && predicate[i] {
                result |= 1u32 << i;
            }
        }
        result
    }

    pub fn active_mask(&self) -> u32 {
        self.active_mask
    }

    pub fn first_lane_id(&self) -> u32 {
        self.active_mask.trailing_zeros()
    }

    pub fn is_first_lane(&self, lane_idx: u32) -> bool {
        lane_idx == self.first_lane_id()
    }

    pub fn permute(&self, indices: &[u32]) -> Vec<f32> {
        let mut result = vec![0.0; WAVE_SIZE];
        let len = indices.len().min(WAVE_SIZE);
        for i in 0..len {
            result[i] = self.lane_data[(indices[i] as usize) % WAVE_SIZE];
        }
        result
    }

    pub fn reverse(&self) -> Vec<f32> {
        let mut result = vec![0.0; WAVE_SIZE];
        for i in 0..WAVE_SIZE {
            result[i] = self.lane_data[WAVE_SIZE - 1 - i];
        }
        result
    }

    pub fn rotate_left(&self, n: u32) -> Vec<f32> {
        let mut result = vec![0.0; WAVE_SIZE];
        let n = (n as usize) % WAVE_SIZE;
        for i in 0..WAVE_SIZE {
            result[i] = self.lane_data[(i + n) % WAVE_SIZE];
        }
        result
    }

    pub fn rotate_right(&self, n: u32) -> Vec<f32> {
        let mut result = vec![0.0; WAVE_SIZE];
        let n = (n as usize) % WAVE_SIZE;
        for i in 0..WAVE_SIZE {
            let src = (i + WAVE_SIZE - n) % WAVE_SIZE;
            result[i] = self.lane_data[src];
        }
        result
    }

    pub fn wave_get_lane_index(&self) -> Vec<u32> {
        (0..WAVE_SIZE as u32).collect()
    }
}

pub fn wave_reduce_sum(data: &[f32], wave_size: u32) -> Vec<f32> {
    let ws = wave_size as usize;
    let num_waves = (data.len() + ws - 1) / ws;
    let mut result = Vec::with_capacity(num_waves);
    for w in 0..num_waves {
        let start = w * ws;
        let end = (start + ws).min(data.len());
        let mut sum = 0.0;
        for i in start..end {
            sum += data[i];
        }
        result.push(sum);
    }
    result
}

pub fn wave_reduce_max(data: &[f32], wave_size: u32) -> Vec<f32> {
    let ws = wave_size as usize;
    let num_waves = (data.len() + ws - 1) / ws;
    let mut result = Vec::with_capacity(num_waves);
    for w in 0..num_waves {
        let start = w * ws;
        let end = (start + ws).min(data.len());
        let mut max_val = f32::NEG_INFINITY;
        for i in start..end {
            if data[i] > max_val {
                max_val = data[i];
            }
        }
        result.push(max_val);
    }
    result
}

pub fn wave_scan_sum(data: &[f32], wave_size: u32) -> Vec<f32> {
    let ws = wave_size as usize;
    let num_waves = (data.len() + ws - 1) / ws;
    let mut result = vec![0.0; data.len()];
    for w in 0..num_waves {
        let start = w * ws;
        let end = (start + ws).min(data.len());
        let mut sum = 0.0;
        for i in start..end {
            result[i] = sum;
            sum += data[i];
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wave32_new() {
        let values: Vec<f32> = (0..32).map(|x| x as f32).collect();
        let wave = Wave32::new(&values);
        assert_eq!(wave.lane_data.len(), 32);
        assert_eq!(wave.active_mask, 0xFFFF_FFFF);
        assert_eq!(wave.lane_data[0], 0.0);
        assert_eq!(wave.lane_data[31], 31.0);
    }

    #[test]
    fn test_active_sum() {
        let values: Vec<f32> = (0..32).map(|x| x as f32).collect();
        let wave = Wave32::new(&values);
        let sum = wave.active_sum();
        assert_eq!(sum, (0..32).sum::<i32>() as f32);

        let wave_masked = Wave32::new_with_mask(&values, 0x0000_000F);
        assert_eq!(wave_masked.active_sum(), 0.0 + 1.0 + 2.0 + 3.0);
    }

    #[test]
    fn test_active_min_max() {
        let values = vec![5.0, 2.0, 8.0, 1.0, 9.0, 3.0];
        let mask = 0b0011_1111;
        let wave = Wave32::new_with_mask(&values, mask);
        assert_eq!(wave.active_min(), 1.0);
        assert_eq!(wave.active_max(), 9.0);
    }

    #[test]
    fn test_active_all_any() {
        let all_nonzero = vec![1.0, 2.0, 3.0, 4.0];
        let wave_all = Wave32::new_with_mask(&all_nonzero, 0x0F);
        assert!(wave_all.active_all());
        assert!(wave_all.active_any());

        let has_zero = vec![1.0, 0.0, 3.0];
        let wave_zero = Wave32::new_with_mask(&has_zero, 0x07);
        assert!(!wave_zero.active_all());
        assert!(wave_zero.active_any());

        let all_zero = vec![0.0, 0.0, 0.0];
        let wave_allzero = Wave32::new_with_mask(&all_zero, 0x07);
        assert!(!wave_allzero.active_any());
    }

    #[test]
    fn test_prefix_sum() {
        let values: Vec<f32> = (1..=5).map(|x| x as f32).collect();
        let wave = Wave32::new(&values);
        let prefix = wave.prefix_sum();
        assert_eq!(prefix[0], 0.0);
        assert_eq!(prefix[1], 1.0);
        assert_eq!(prefix[2], 3.0);
        assert_eq!(prefix[3], 6.0);
        assert_eq!(prefix[4], 10.0);

        let inclusive = wave.inclusive_prefix_sum();
        assert_eq!(inclusive[0], 1.0);
        assert_eq!(inclusive[1], 3.0);
        assert_eq!(inclusive[2], 6.0);
    }

    #[test]
    fn test_shuffle_up_down() {
        let values: Vec<f32> = (0..32).map(|x| x as f32).collect();
        let wave = Wave32::new(&values);

        let up = wave.shuffle_up(1);
        assert_eq!(up[0], 0.0);
        assert_eq!(up[1], 0.0);
        assert_eq!(up[2], 1.0);
        assert_eq!(up[31], 30.0);

        let down = wave.shuffle_down(1);
        assert_eq!(down[0], 1.0);
        assert_eq!(down[1], 2.0);
        assert_eq!(down[30], 31.0);
        assert_eq!(down[31], 31.0);
    }

    #[test]
    fn test_shuffle_xor() {
        let values: Vec<f32> = (0..32).map(|x| x as f32).collect();
        let wave = Wave32::new(&values);

        let xor1 = wave.shuffle_xor(1);
        assert_eq!(xor1[0], 1.0);
        assert_eq!(xor1[1], 0.0);
        assert_eq!(xor1[2], 3.0);
        assert_eq!(xor1[3], 2.0);
    }

    #[test]
    fn test_ballot() {
        let values: Vec<f32> = (0..32).map(|x| x as f32).collect();
        let wave = Wave32::new(&values);
        let predicate: Vec<bool> = (0..32).map(|x| x % 2 == 0).collect();
        let result = wave.ballot(&predicate);
        assert_eq!(result, 0x5555_5555);
        assert_eq!(wave.active_count(), 32);
        assert_eq!(wave.first_lane_id(), 0);
        assert!(wave.is_first_lane(0));
        assert!(!wave.is_first_lane(1));
    }

    #[test]
    fn test_reverse_rotate() {
        let values: Vec<f32> = (0..32).map(|x| x as f32).collect();
        let wave = Wave32::new(&values);

        let rev = wave.reverse();
        assert_eq!(rev[0], 31.0);
        assert_eq!(rev[31], 0.0);

        let rot_left = wave.rotate_left(1);
        assert_eq!(rot_left[0], 1.0);
        assert_eq!(rot_left[31], 0.0);

        let rot_right = wave.rotate_right(1);
        assert_eq!(rot_right[0], 31.0);
        assert_eq!(rot_right[1], 0.0);
    }

    #[test]
    fn test_wave_reduce_sum() {
        let data: Vec<f32> = (0..64).map(|x| x as f32).collect();
        let result = wave_reduce_sum(&data, 32);
        assert_eq!(result.len(), 2);
        assert_eq!(result[0], (0..32).sum::<i32>() as f32);
        assert_eq!(result[1], (32..64).sum::<i32>() as f32);
    }

    #[test]
    fn test_large_data() {
        let data: Vec<f32> = (0..1024).map(|x| x as f32).collect();
        let result = wave_reduce_sum(&data, 32);
        assert_eq!(result.len(), 32);
        let total: f32 = result.iter().sum();
        assert_eq!(total, (0..1024).sum::<i32>() as f32);

        let scan = wave_scan_sum(&data, 32);
        assert_eq!(scan.len(), 1024);
        assert_eq!(scan[0], 0.0);
        assert_eq!(scan[32], 0.0);
        assert_eq!(scan[33], 32.0);
    }
}
