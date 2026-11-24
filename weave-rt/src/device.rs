use crate::context::{DeviceConfig, WeaveDevice};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceType {
    DiscreteGpu,
    IntegratedGpu,
    Accelerator,
}

#[derive(Debug, Clone)]
pub struct DeviceCaps {
    pub device_type: DeviceType,
    pub ray_tracing_supported: bool,
    pub mesh_shader_supported: bool,
    pub variable_rate_shading: bool,
    pub max_texture_size: u32,
    pub max_compute_workgroups: [u32; 3],
}

impl Default for DeviceCaps {
    fn default() -> Self {
        Self {
            device_type: DeviceType::Accelerator,
            ray_tracing_supported: true,
            mesh_shader_supported: true,
            variable_rate_shading: true,
            max_texture_size: 16384,
            max_compute_workgroups: [65535, 65535, 65535],
        }
    }
}

pub fn create_default_device() -> WeaveDevice {
    WeaveDevice::new(DeviceConfig::default())
}

pub fn create_device(config: DeviceConfig) -> WeaveDevice {
    WeaveDevice::new(config)
}

pub fn get_caps() -> DeviceCaps {
    DeviceCaps::default()
}

pub fn vendor_name(vendor_id: u32) -> &'static str {
    match vendor_id {
        0x5756 => "Weave Computing",
        0x10DE => "NVIDIA",
        0x1002 => "AMD",
        0x8086 => "Intel",
        _ => "Unknown",
    }
}
