pub mod bayesian_render;
pub mod compute_queue;
pub mod conv_fft;
pub mod crane_wave;
pub mod denoiser;
pub mod framegen;
pub mod fusion_render;
pub mod gpgpu_demos;
pub mod model;
pub mod parallel_algos;
pub mod pipeline;
pub mod profiler;
pub mod quality;
pub mod scheduler;
pub mod sgemm;
pub mod string_world_ffi;
pub mod tensor;
pub mod upscale;
pub mod wave_gemm;
pub mod wave_intrinsics;
pub mod wave_mlp;
pub mod wave_nn;
pub mod wave_tensor;
pub mod wrop;
pub mod wtex;
pub mod wrt;
pub mod wgeo;
pub mod wgfx_pipeline;
pub mod wshader;
pub mod shader_executor;
pub mod scene_demo;
pub mod p9c_integration_test;
pub mod qsl_front;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WattError {
    ModelNotFound(String),
    InvalidDimensions(String),
    DimensionMismatch(String),
    InvalidConfig(String),
    Other(String),
}

impl std::fmt::Display for WattError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WattError::ModelNotFound(name) => write!(f, "Model not found: {}", name),
            WattError::InvalidDimensions(msg) => write!(f, "Invalid dimensions: {}", msg),
            WattError::DimensionMismatch(msg) => write!(f, "Dimension mismatch: {}", msg),
            WattError::InvalidConfig(msg) => write!(f, "Invalid config: {}", msg),
            WattError::Other(msg) => write!(f, "{}", msg),
        }
    }
}

impl std::error::Error for WattError {}

pub type Result<T> = std::result::Result<T, WattError>;

pub use bayesian_render::*;
pub use compute_queue::*;
pub use crane_wave::*;
pub use pipeline::*;
pub use profiler::*;
pub use quality::*;
pub use tensor::*;
pub use wgfx_pipeline::*;
pub use wshader::*;
pub use shader_executor::*;
