use crate::crane_wave::BayesianConfidenceMap;
use crate::tensor::ComplexWaveTensor;
use crate::Result;
use std::ops::Range;

#[derive(Debug, Clone)]
pub struct AdaptiveRenderConfig {
    pub base_samples_per_pixel: u32,
    pub max_samples: u32,
    pub confidence_threshold: f32,
    pub kernel_sigma: f32,
    pub temporal_accumulation: bool,
}

impl Default for AdaptiveRenderConfig {
    fn default() -> Self {
        Self {
            base_samples_per_pixel: 4,
            max_samples: 64,
            confidence_threshold: 0.85,
            kernel_sigma: 2.0,
            temporal_accumulation: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SampleDistribution {
    pub samples_per_pixel: Vec<u32>,
    pub total_samples: u32,
    pub pcu_allocation: Vec<Range<u32>>,
}

#[derive(Debug, Clone)]
pub struct AdaptiveRegion {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
    pub confidence: f32,
}

#[derive(Debug, Clone)]
pub struct AdaptiveRenderer {
    pub config: AdaptiveRenderConfig,
    pub bayesian_map: BayesianConfidenceMap,
    pub temporal_history: Vec<BayesianConfidenceMap>,
    pub current_frame: u32,
}

impl AdaptiveRenderer {
    pub fn new(config: AdaptiveRenderConfig, width: usize, height: usize) -> Self {
        Self {
            config,
            bayesian_map: BayesianConfidenceMap::new(width, height),
            temporal_history: Vec::new(),
            current_frame: 0,
        }
    }

    pub fn compute_sample_distribution(
        &self,
        _frame_index: u32,
        motion_magnitude: &[f32],
    ) -> SampleDistribution {
        let n = self.bayesian_map.width * self.bayesian_map.height;
        let mut samples = vec![self.config.base_samples_per_pixel; n];
        let mut total = 0u32;

        for i in 0..n {
            let conf = self.bayesian_map.confidence[i];
            let motion = if i < motion_magnitude.len() {
                motion_magnitude[i]
            } else {
                0.5
            };
            let uncertainty = 1.0 - conf;
            let motion_factor = motion.min(1.0);
            let extra_samples = (self.config.max_samples - self.config.base_samples_per_pixel) as f32
                * uncertainty
                * (0.5 + motion_factor * 0.5);
            samples[i] = self.config.base_samples_per_pixel + extra_samples as u32;
            samples[i] = samples[i].min(self.config.max_samples);
            total += samples[i];
        }

        let mut pcu_allocation = Vec::new();
        let mut offset = 0u32;
        let chunk_size = ((total as f32) / 8.0).ceil() as u32;
        for _ in 0..8 {
            let end = (offset + chunk_size).min(total);
            pcu_allocation.push(offset..end);
            offset = end;
            if offset >= total {
                break;
            }
        }

        SampleDistribution {
            samples_per_pixel: samples,
            total_samples: total,
            pcu_allocation,
        }
    }

    pub fn update_with_samples(&mut self, pixel_x: usize, pixel_y: usize, samples: &[f32], variance: f32) {
        if samples.is_empty() {
            return;
        }
        let mean_val: f32 = samples.iter().sum::<f32>() / samples.len() as f32;
        let mut sample_var = 0.0f32;
        for &s in samples {
            sample_var += (s - mean_val) * (s - mean_val);
        }
        sample_var = sample_var / samples.len() as f32;
        let noise = (variance + sample_var).max(0.01);
        self.bayesian_map.observe(pixel_x, pixel_y, mean_val, noise);
        self.bayesian_map.update_kernel(pixel_x, pixel_y, self.config.kernel_sigma);
    }

    pub fn get_upscale_regions(&self) -> Vec<AdaptiveRegion> {
        let mut regions = Vec::new();
        let w = self.bayesian_map.width;
        let h = self.bayesian_map.height;
        let thresh = self.config.confidence_threshold;
        let tile_size = 8;
        for y0 in (0..h).step_by(tile_size) {
            for x0 in (0..w).step_by(tile_size) {
                let y1 = (y0 + tile_size).min(h);
                let x1 = (x0 + tile_size).min(w);
                let mut avg_conf = 0.0f32;
                let mut count = 0u32;
                for y in y0..y1 {
                    for x in x0..x1 {
                        avg_conf += self.bayesian_map.get_confidence(x, y);
                        count += 1;
                    }
                }
                avg_conf /= count as f32;
                if avg_conf >= thresh {
                    regions.push(AdaptiveRegion {
                        x0, y0, x1, y1,
                        confidence: avg_conf,
                    });
                }
            }
        }
        regions
    }

    pub fn get_raytrace_regions(&self) -> Vec<AdaptiveRegion> {
        let mut regions = Vec::new();
        let w = self.bayesian_map.width;
        let h = self.bayesian_map.height;
        let thresh = self.config.confidence_threshold;
        let tile_size = 8;
        for y0 in (0..h).step_by(tile_size) {
            for x0 in (0..w).step_by(tile_size) {
                let y1 = (y0 + tile_size).min(h);
                let x1 = (x0 + tile_size).min(w);
                let mut avg_conf = 0.0f32;
                let mut count = 0u32;
                for y in y0..y1 {
                    for x in x0..x1 {
                        avg_conf += self.bayesian_map.get_confidence(x, y);
                        count += 1;
                    }
                }
                avg_conf /= count as f32;
                if avg_conf < thresh {
                    regions.push(AdaptiveRegion {
                        x0, y0, x1, y1,
                        confidence: avg_conf,
                    });
                }
            }
        }
        regions
    }

    pub fn blend_neural_raytraced(
        &self,
        neural: &ComplexWaveTensor,
        raytraced: &ComplexWaveTensor,
    ) -> Result<ComplexWaveTensor> {
        let n = neural.len().min(raytraced.len());
        let w = self.bayesian_map.width;
        let h = self.bayesian_map.height;
        let channels = if neural.dims.len() >= 3 { neural.dims[2] } else { 1 };
        let mut out_dims = neural.dims.clone();
        if out_dims.iter().product::<usize>() != n {
            out_dims = vec![n];
        }
        let (nr, ni) = neural.to_complex();
        let (rr, ri) = raytraced.to_complex();
        let mut out_r = vec![0.0f32; n];
        let mut out_i = vec![0.0f32; n];

        for idx in 0..n {
            let y = (idx / channels) / w;
            let x = (idx / channels) % w;
            let conf = if y < h && x < w {
                self.bayesian_map.get_confidence(x, y)
            } else {
                0.5
            };
            let neural_w = conf;
            let ray_w = 1.0 - conf;
            out_r[idx] = nr[idx] * neural_w + rr[idx] * ray_w;
            out_i[idx] = ni[idx] * neural_w + ri[idx] * ray_w;
        }

        ComplexWaveTensor::from_complex(&out_r, &out_i, &out_dims)
    }

    pub fn next_frame(&mut self) {
        if self.config.temporal_accumulation {
            if self.temporal_history.len() >= 4 {
                self.temporal_history.remove(0);
            }
            self.temporal_history.push(self.bayesian_map.clone());
        }
        self.current_frame += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bayesian_confidence_observe_predict() {
        let mut map = BayesianConfidenceMap::new(8, 8);
        map.observe(4, 4, 1.0, 0.01);
        let (mean, var) = map.predict(4, 4);
        assert!((mean - 1.0).abs() < 0.1);
        assert!(var < 0.5);
    }

    #[test]
    fn test_bayesian_kernel_update() {
        let mut map = BayesianConfidenceMap::new(8, 8);
        map.observe(4, 4, 1.0, 0.01);
        map.update_kernel(4, 4, 2.0);
        let conf_center = map.get_confidence(4, 4);
        let conf_near = map.get_confidence(5, 4);
        let conf_far = map.get_confidence(0, 0);
        assert!(conf_center > conf_far);
        assert!(conf_near > conf_far);
    }

    #[test]
    fn test_adaptive_sample_distribution() {
        let config = AdaptiveRenderConfig::default();
        let renderer = AdaptiveRenderer::new(config, 8, 8);
        let mut motion = vec![0.0f32; 64];
        for i in 0..64 {
            motion[i] = if i < 32 { 0.0 } else { 1.0 };
        }
        let dist = renderer.compute_sample_distribution(0, &motion);
        assert!(dist.total_samples > 0);
        assert_eq!(dist.samples_per_pixel.len(), 64);
        let high_motion_avg: f32 = dist.samples_per_pixel[32..64].iter().sum::<u32>() as f32 / 32.0;
        let low_motion_avg: f32 = dist.samples_per_pixel[0..32].iter().sum::<u32>() as f32 / 32.0;
        assert!(high_motion_avg >= low_motion_avg);
    }

    #[test]
    fn test_adaptive_regions() {
        let config = AdaptiveRenderConfig::default();
        let mut renderer = AdaptiveRenderer::new(config, 16, 16);
        for y in 0..8 {
            for x in 0..16 {
                renderer.update_with_samples(x, y, &[0.5; 16], 0.001);
            }
        }
        let upscale_regions = renderer.get_upscale_regions();
        let ray_regions = renderer.get_raytrace_regions();
        assert!(!upscale_regions.is_empty() || !ray_regions.is_empty());
    }

    #[test]
    fn test_blend_neural_raytraced() {
        let config = AdaptiveRenderConfig::default();
        let mut renderer = AdaptiveRenderer::new(config, 4, 4);
        for y in 0..4 {
            for x in 0..4 {
                if x < 2 {
                    renderer.update_with_samples(x, y, &[1.0; 8], 0.001);
                }
            }
        }
        let neural = ComplexWaveTensor::ones(&[4, 4, 1]).unwrap();
        let raytraced = ComplexWaveTensor::zeros(&[4, 4, 1]).unwrap();
        let blended = renderer.blend_neural_raytraced(&neural, &raytraced).unwrap();
        assert_eq!(blended.len(), 16);
    }
}
