#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QualityLevel {
    Performance,
    Balanced,
    Quality,
    UltraQuality,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpscaleRatio {
    Native,
    R2x,
    R3x,
    R4x,
    R8x,
}

impl UpscaleRatio {
    pub fn factor(&self) -> u32 {
        match self {
            UpscaleRatio::Native => 1,
            UpscaleRatio::R2x => 2,
            UpscaleRatio::R3x => 3,
            UpscaleRatio::R4x => 4,
            UpscaleRatio::R8x => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct QualityProfile {
    pub upscale_ratio: UpscaleRatio,
    pub frame_gen_enabled: bool,
    pub denoise_strength: f32,
    pub ray_reconstruction: bool,
    pub dlss_fg_equivalent: bool,
    pub target_fps: u32,
}

impl QualityProfile {
    pub fn performance() -> Self {
        Self {
            upscale_ratio: UpscaleRatio::R4x,
            frame_gen_enabled: true,
            denoise_strength: 0.3,
            ray_reconstruction: false,
            dlss_fg_equivalent: true,
            target_fps: 120,
        }
    }

    pub fn balanced() -> Self {
        Self {
            upscale_ratio: UpscaleRatio::R4x,
            frame_gen_enabled: true,
            denoise_strength: 0.5,
            ray_reconstruction: false,
            dlss_fg_equivalent: true,
            target_fps: 60,
        }
    }

    pub fn quality() -> Self {
        Self {
            upscale_ratio: UpscaleRatio::R2x,
            frame_gen_enabled: true,
            denoise_strength: 0.7,
            ray_reconstruction: true,
            dlss_fg_equivalent: true,
            target_fps: 60,
        }
    }

    pub fn ultra_quality() -> Self {
        Self {
            upscale_ratio: UpscaleRatio::Native,
            frame_gen_enabled: true,
            denoise_strength: 0.9,
            ray_reconstruction: true,
            dlss_fg_equivalent: true,
            target_fps: 30,
        }
    }

    pub fn from_preset(level: QualityLevel) -> Self {
        match level {
            QualityLevel::Performance => Self::performance(),
            QualityLevel::Balanced => Self::balanced(),
            QualityLevel::Quality => Self::quality(),
            QualityLevel::UltraQuality => Self::ultra_quality(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_performance_profile() {
        let p = QualityProfile::performance();
        assert_eq!(p.upscale_ratio, UpscaleRatio::R4x);
        assert!(p.frame_gen_enabled);
        assert_eq!(p.target_fps, 120);
        assert!((p.denoise_strength - 0.3).abs() < f32::EPSILON);
    }

    #[test]
    fn test_balanced_profile() {
        let p = QualityProfile::balanced();
        assert_eq!(p.upscale_ratio, UpscaleRatio::R4x);
        assert!(p.frame_gen_enabled);
        assert_eq!(p.target_fps, 60);
    }

    #[test]
    fn test_quality_profile() {
        let p = QualityProfile::quality();
        assert_eq!(p.upscale_ratio, UpscaleRatio::R2x);
        assert!(p.ray_reconstruction);
        assert!((p.denoise_strength - 0.7).abs() < f32::EPSILON);
    }

    #[test]
    fn test_ultra_quality_profile() {
        let p = QualityProfile::ultra_quality();
        assert_eq!(p.upscale_ratio, UpscaleRatio::Native);
        assert!(p.ray_reconstruction);
        assert!((p.denoise_strength - 0.9).abs() < f32::EPSILON);
    }

    #[test]
    fn test_from_preset() {
        for level in [
            QualityLevel::Performance,
            QualityLevel::Balanced,
            QualityLevel::Quality,
            QualityLevel::UltraQuality,
        ] {
            let p = QualityProfile::from_preset(level);
            assert!(p.target_fps > 0);
        }
    }

    #[test]
    fn test_upscale_ratio_factor() {
        assert_eq!(UpscaleRatio::Native.factor(), 1);
        assert_eq!(UpscaleRatio::R2x.factor(), 2);
        assert_eq!(UpscaleRatio::R3x.factor(), 3);
        assert_eq!(UpscaleRatio::R4x.factor(), 4);
        assert_eq!(UpscaleRatio::R8x.factor(), 8);
    }
}
