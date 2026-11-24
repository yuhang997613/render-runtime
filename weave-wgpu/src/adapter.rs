use bitflags::bitflags;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceType {
    Other,
    IntegratedGpu,
    DiscreteGpu,
    VirtualGpu,
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Empty,
    Vulkan,
    Metal,
    Dx12,
    Dx11,
    Gl,
    BrowserWebGpu,
    WeaveNative,
}

#[derive(Debug, Clone)]
pub struct AdapterInfo {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub device_type: DeviceType,
    pub backend: Backend,
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Features: u64 {
        const texture_compression_bc = 1 << 0;
        const ray_tracing = 1 << 1;
        const mesh_shaders = 1 << 2;
        const wave_ops = 1 << 3;
        const neural_upscaling = 1 << 4;
        const float64 = 1 << 5;
        const shader_wave_native = 1 << 6;
    }
}

impl Default for Features {
    fn default() -> Self {
        Features::all()
    }
}

#[derive(Debug, Clone)]
pub struct WeaveAdapter {
    pub info: AdapterInfo,
    pub features: Features,
}

impl WeaveAdapter {
    pub fn new(requested_features: Features) -> Self {
        WeaveAdapter {
            info: AdapterInfo {
                name: "Weave ZEUS PC".to_string(),
                vendor: 0x1EAF,
                device: 0x0001,
                device_type: DeviceType::DiscreteGpu,
                backend: Backend::WeaveNative,
            },
            features: requested_features,
        }
    }

    pub fn enumerate_adapters() -> Vec<WeaveAdapter> {
        vec![WeaveAdapter::new(Features::default())]
    }
}
