pub fn reduce_sum(data: &[f32]) -> f32 {
    if data.is_empty() {
        return 0.0;
    }
    let n = data.len();
    let mut buf: Vec<f32> = data.to_vec();
    let mut stride = 1;
    while stride < n {
        let mut i = 0;
        while i + stride < n {
            buf[i] += buf[i + stride];
            i += stride * 2;
        }
        stride *= 2;
    }
    buf[0]
}

pub fn reduce_max(data: &[f32]) -> f32 {
    if data.is_empty() {
        return f32::NEG_INFINITY;
    }
    let n = data.len();
    let mut buf: Vec<f32> = data.to_vec();
    let mut stride = 1;
    while stride < n {
        let mut i = 0;
        while i + stride < n {
            if buf[i + stride] > buf[i] {
                buf[i] = buf[i + stride];
            }
            i += stride * 2;
        }
        stride *= 2;
    }
    buf[0]
}

pub fn exclusive_scan(data: &[f32]) -> Vec<f32> {
    let n = data.len();
    let mut output = vec![0.0; n];
    let mut sum = 0.0;
    for i in 0..n {
        output[i] = sum;
        sum += data[i];
    }
    output
}

pub fn inclusive_scan(data: &[f32]) -> Vec<f32> {
    let n = data.len();
    let mut output = vec![0.0; n];
    let mut sum = 0.0;
    for i in 0..n {
        sum += data[i];
        output[i] = sum;
    }
    output
}

fn histogram_u8(data: &[u32], shift: u32, hist: &mut [u32; 256]) {
    for h in hist.iter_mut() {
        *h = 0;
    }
    for &x in data {
        let bin = ((x >> shift) & 0xFF) as usize;
        hist[bin] += 1;
    }
}

fn scan_histogram(hist: &[u32; 256]) -> [u32; 256] {
    let mut scan = [0u32; 256];
    let mut sum = 0u32;
    for i in 0..256 {
        scan[i] = sum;
        sum += hist[i];
    }
    scan
}

pub fn radix_sort_u32(data: &mut [u32]) {
    let n = data.len();
    if n <= 1 {
        return;
    }
    let mut tmp = vec![0u32; n];
    let mut hist = [0u32; 256];
    let source = data as *mut [u32];
    let dest = tmp.as_mut_slice() as *mut [u32];
    for pass in 0..4 {
        let shift = pass * 8;
        let src = unsafe { &*source };
        histogram_u8(src, shift, &mut hist);
        let scan = scan_histogram(&hist);
        let mut offsets = scan;
        let dst = unsafe { &mut *dest };
        for &x in src {
            let bin = ((x >> shift) & 0xFF) as usize;
            let idx = offsets[bin] as usize;
            dst[idx] = x;
            offsets[bin] += 1;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(dst.as_ptr(), source as *mut u32, n);
        }
    }
}

pub fn histogram_f32(data: &[f32], num_bins: usize, min_val: f32, max_val: f32) -> Vec<u32> {
    let mut bins = vec![0u32; num_bins];
    if num_bins == 0 || max_val <= min_val {
        return bins;
    }
    let range = max_val - min_val;
    for &x in data {
        if x >= min_val && x < max_val {
            let idx = ((x - min_val) / range * num_bins as f32) as usize;
            let idx = idx.min(num_bins - 1);
            bins[idx] += 1;
        } else if x == max_val {
            bins[num_bins - 1] += 1;
        }
    }
    bins
}

pub fn binary_search_sorted(sorted: &[f32], target: f32) -> Option<usize> {
    if sorted.is_empty() {
        return None;
    }
    let mut lo = 0usize;
    let mut hi = sorted.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if sorted[mid] < target {
            lo = mid + 1;
        } else if sorted[mid] > target {
            hi = mid;
        } else {
            return Some(mid);
        }
    }
    None
}

fn wave_reduce_sum(wave: &[f32]) -> f32 {
    let n = wave.len();
    if n == 0 {
        return 0.0;
    }
    let mut buf = wave.to_vec();
    let mut stride = 1;
    while stride < n {
        let mut i = 0;
        while i + stride < n {
            buf[i] += buf[i + stride];
            i += stride * 2;
        }
        stride *= 2;
    }
    buf[0]
}

pub fn reduce_sum_wave_simd(data: &[f32], wave_size: u32) -> (f32, u64) {
    let wave_size = wave_size as usize;
    if wave_size == 0 || data.is_empty() {
        return (0.0, 0);
    }
    let num_waves = (data.len() + wave_size - 1) / wave_size;
    let mut wave_sums = Vec::with_capacity(num_waves);
    let mut wave_ops: u64 = 0;
    for w in 0..num_waves {
        let start = w * wave_size;
        let end = (start + wave_size).min(data.len());
        let wave = &data[start..end];
        let sum = wave_reduce_sum(wave);
        wave_sums.push(sum);
        let m = wave.len();
        let mut s = 1;
        while s < m {
            wave_ops += (((m - s) + 2 * s - 1) / (2 * s)) as u64;
            s *= 2;
        }
    }
    wave_ops += num_waves.saturating_sub(1) as u64;
    let total = wave_sums.iter().sum::<f32>();
    (total, wave_ops)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reduce_sum_small() {
        let data = [1.0, 2.0, 3.0, 4.0];
        assert!((reduce_sum(&data) - 10.0).abs() < 1e-6);
        let data2 = [5.0];
        assert!((reduce_sum(&data2) - 5.0).abs() < 1e-6);
        let empty: [f32; 0] = [];
        assert!((reduce_sum(&empty) - 0.0).abs() < 1e-6);
        let data3 = [1.0, 2.0, 3.0];
        assert!((reduce_sum(&data3) - 6.0).abs() < 1e-6);
    }

    #[test]
    fn test_reduce_max_small() {
        let data = [3.0, 1.0, 4.0, 2.0];
        assert!((reduce_max(&data) - 4.0).abs() < 1e-6);
        let data2 = [-5.0];
        assert!((reduce_max(&data2) - (-5.0)).abs() < 1e-6);
        let empty: [f32; 0] = [];
        assert!(reduce_max(&empty).is_infinite() && reduce_max(&empty).is_sign_negative());
        let data3 = [1.0, 3.0, 2.0];
        assert!((reduce_max(&data3) - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_exclusive_scan() {
        let data = [1.0, 2.0, 3.0, 4.0];
        let result = exclusive_scan(&data);
        let expected = [0.0, 1.0, 3.0, 6.0];
        for i in 0..data.len() {
            assert!((result[i] - expected[i]).abs() < 1e-6);
        }
        let empty: [f32; 0] = [];
        assert!(exclusive_scan(&empty).is_empty());
        let single = [5.0];
        let single_res = exclusive_scan(&single);
        assert_eq!(single_res.len(), 1);
        assert!((single_res[0] - 0.0).abs() < 1e-6);
        let three = [1.0, 2.0, 3.0];
        let three_res = exclusive_scan(&three);
        assert_eq!(three_res.len(), 3);
        let expected_three = [0.0, 1.0, 3.0];
        for i in 0..3 {
            assert!((three_res[i] - expected_three[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_inclusive_scan() {
        let data = [1.0, 2.0, 3.0, 4.0];
        let result = inclusive_scan(&data);
        let expected = [1.0, 3.0, 6.0, 10.0];
        for i in 0..data.len() {
            assert!((result[i] - expected[i]).abs() < 1e-6);
        }
        let empty: [f32; 0] = [];
        assert!(inclusive_scan(&empty).is_empty());
        let single = [5.0];
        let single_res = inclusive_scan(&single);
        assert_eq!(single_res.len(), 1);
        assert!((single_res[0] - 5.0).abs() < 1e-6);
        let three = [1.0, 2.0, 3.0];
        let three_res = inclusive_scan(&three);
        assert_eq!(three_res.len(), 3);
        let expected_three = [1.0, 3.0, 6.0];
        for i in 0..3 {
            assert!((three_res[i] - expected_three[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_radix_sort() {
        let mut rng_state: u64 = 12345;
        let mut next_rand = || -> u32 {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng_state >> 32) as u32
        };
        let n = 1000;
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(next_rand());
        }
        let mut reference = data.clone();
        reference.sort();
        radix_sort_u32(&mut data);
        assert_eq!(data, reference);
        let mut empty: Vec<u32> = vec![];
        radix_sort_u32(&mut empty);
        assert!(empty.is_empty());
        let mut single = vec![42u32];
        radix_sort_u32(&mut single);
        assert_eq!(single, vec![42u32]);
        let mut two = vec![10u32, 5u32];
        radix_sort_u32(&mut two);
        assert_eq!(two, vec![5u32, 10u32]);
    }

    #[test]
    fn test_histogram() {
        let data = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let bins = histogram_f32(&data, 5, 0.0, 10.0);
        assert_eq!(bins.len(), 5);
        for &b in &bins {
            assert_eq!(b, 2);
        }
        let data2 = [0.5, 0.5, 0.5, 1.5, 1.5, 2.5];
        let bins2 = histogram_f32(&data2, 3, 0.0, 3.0);
        assert_eq!(bins2[0], 3);
        assert_eq!(bins2[1], 2);
        assert_eq!(bins2[2], 1);
        let empty: [f32; 0] = [];
        let bins_empty = histogram_f32(&empty, 10, 0.0, 1.0);
        assert_eq!(bins_empty.len(), 10);
        for &b in &bins_empty {
            assert_eq!(b, 0);
        }
        let data3 = [1.0];
        let bins3 = histogram_f32(&data3, 1, 0.0, 1.0);
        assert_eq!(bins3[0], 1);
    }

    #[test]
    fn test_binary_search() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(binary_search_sorted(&data, 3.0), Some(2));
        assert_eq!(binary_search_sorted(&data, 1.0), Some(0));
        assert_eq!(binary_search_sorted(&data, 5.0), Some(4));
        assert_eq!(binary_search_sorted(&data, 0.0), None);
        assert_eq!(binary_search_sorted(&data, 6.0), None);
        assert_eq!(binary_search_sorted(&data, 2.5), None);
        let empty: [f32; 0] = [];
        assert_eq!(binary_search_sorted(&empty, 1.0), None);
        let single = [42.0];
        assert_eq!(binary_search_sorted(&single, 42.0), Some(0));
        assert_eq!(binary_search_sorted(&single, 43.0), None);
        let two = [1.0, 3.0];
        assert_eq!(binary_search_sorted(&two, 1.0), Some(0));
        assert_eq!(binary_search_sorted(&two, 3.0), Some(1));
        assert_eq!(binary_search_sorted(&two, 2.0), None);
    }

    #[test]
    fn test_reduce_sum_wave_simd() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let (result, ops) = reduce_sum_wave_simd(&data, 4);
        let reference = reduce_sum(&data);
        assert!((result - reference).abs() < 1e-6);
        assert!(ops > 0);
        let (result32, ops32) = reduce_sum_wave_simd(&data, 32);
        assert!((result32 - reference).abs() < 1e-6);
        assert!(ops32 > 0);
        let empty: [f32; 0] = [];
        let (empty_res, empty_ops) = reduce_sum_wave_simd(&empty, 32);
        assert!((empty_res - 0.0).abs() < 1e-6);
        assert_eq!(empty_ops, 0);
        let single = [42.0];
        let (single_res, _) = reduce_sum_wave_simd(&single, 32);
        assert!((single_res - 42.0).abs() < 1e-6);
        let mut big_data = Vec::with_capacity(100);
        for i in 0..100 {
            big_data.push(i as f32);
        }
        let (big_result, _) = reduce_sum_wave_simd(&big_data, 8);
        let big_ref = reduce_sum(&big_data);
        assert!((big_result - big_ref).abs() < 1e-3);
    }

    #[test]
    fn test_large_bench() {
        let mut rng_state: u64 = 98765;
        let mut next_rand = || -> f32 {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng_state >> 32) as u32 as f32) / (u32::MAX as f32)
        };
        let n = 1_000_000;
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(next_rand());
        }
        let sum_ref: f32 = data.iter().sum();
        let sum_reduce = reduce_sum(&data);
        assert!((sum_reduce - sum_ref).abs() < sum_ref.abs() * 1e-3 + 1e-3);
        let max_ref = data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let max_reduce = reduce_max(&data);
        assert!((max_reduce - max_ref).abs() < 1e-6);
        let scan_inc = inclusive_scan(&data);
        assert_eq!(scan_inc.len(), n);
        assert!((scan_inc[n - 1] - sum_ref).abs() < sum_ref.abs() * 1e-3 + 1e-3);
        let scan_exc = exclusive_scan(&data);
        assert_eq!(scan_exc.len(), n);
        assert!((scan_exc[0] - 0.0).abs() < 1e-6);
        let data_u32: Vec<u32> = data.iter().map(|x| (x * 1_000_000.0) as u32).collect();
        let mut sort_data = data_u32.clone();
        radix_sort_u32(&mut sort_data);
        let mut ref_sorted = data_u32.clone();
        ref_sorted.sort();
        assert_eq!(sort_data, ref_sorted);
        let hist = histogram_f32(&data, 1000, 0.0, 1.0);
        assert_eq!(hist.len(), 1000);
        let total_count: u32 = hist.iter().sum();
        assert_eq!(total_count, n as u32);
        let (wave_sum, wave_ops) = reduce_sum_wave_simd(&data, 32);
        assert!((wave_sum - sum_ref).abs() < sum_ref.abs() * 1e-3 + 1e-3);
        assert!(wave_ops > 0);
        let mut sorted_f32: Vec<f32> = data.clone();
        sorted_f32.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        assert!(binary_search_sorted(&sorted_f32, sorted_f32[500_000]).is_some());
        assert!(binary_search_sorted(&sorted_f32, 2.0).is_none());
    }
}
