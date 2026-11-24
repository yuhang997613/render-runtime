pub mod adapter;
pub mod command_encoder;
pub mod device;
pub mod pipeline;
pub mod render_bundle;

pub use adapter::*;
pub use command_encoder::*;
pub use device::*;
pub use pipeline::*;
pub use render_bundle::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adapter_enumeration() {
        let adapters = WeaveAdapter::enumerate_adapters();
        assert!(!adapters.is_empty());
        let adapter = &adapters[0];
        assert_eq!(adapter.info.name, "Weave ZEUS PC");
        assert_eq!(adapter.info.vendor, 0x1EAF);
    }

    #[test]
    fn test_device_creation() {
        let adapters = WeaveAdapter::enumerate_adapters();
        let _adapter = &adapters[0];
        let desc = DeviceDesc {
            label: Some("test device".to_string()),
            required_features: Features::default(),
            required_limits: Limits::default(),
        };
        let device = WeaveGpuDevice::new(desc);
        assert!(device.is_ok());
    }

    #[test]
    fn test_buffer_creation() {
        let adapters = WeaveAdapter::enumerate_adapters();
        let _adapter = &adapters[0];
        let desc = DeviceDesc {
            label: Some("test device".to_string()),
            required_features: Features::default(),
            required_limits: Limits::default(),
        };
        let device = WeaveGpuDevice::new(desc).unwrap();
        let buffer_desc = BufferDesc {
            label: Some("test buffer".to_string()),
            size: 1024,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            mapped_at_creation: false,
        };
        let buffer = device.create_buffer(buffer_desc);
        assert!(buffer.is_ok());
    }

    #[test]
    fn test_texture_creation() {
        let adapters = WeaveAdapter::enumerate_adapters();
        let _adapter = &adapters[0];
        let desc = DeviceDesc {
            label: Some("test device".to_string()),
            required_features: Features::default(),
            required_limits: Limits::default(),
        };
        let device = WeaveGpuDevice::new(desc).unwrap();
        let texture_desc = TextureDesc {
            label: Some("test texture".to_string()),
            size: Extent3d {
                width: 1024,
                height: 1024,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::TEXTURE_BINDING | TextureUsage::RENDER_ATTACHMENT,
        };
        let texture = device.create_texture(texture_desc);
        assert!(texture.is_ok());
    }

    #[test]
    fn test_command_encoder() {
        let adapters = WeaveAdapter::enumerate_adapters();
        let _adapter = &adapters[0];
        let desc = DeviceDesc {
            label: Some("test device".to_string()),
            required_features: Features::default(),
            required_limits: Limits::default(),
        };
        let device = WeaveGpuDevice::new(desc).unwrap();
        let encoder = device.create_command_encoder(None);
        assert!(encoder.is_ok());
        let mut encoder = encoder.unwrap();
        let buffer_desc = BufferDesc {
            label: Some("src buffer".to_string()),
            size: 1024,
            usage: BufferUsage::COPY_SRC,
            mapped_at_creation: false,
        };
        let src_buffer = device.create_buffer(buffer_desc).unwrap();
        let buffer_desc2 = BufferDesc {
            label: Some("dst buffer".to_string()),
            size: 1024,
            usage: BufferUsage::COPY_DST,
            mapped_at_creation: false,
        };
        let dst_buffer = device.create_buffer(buffer_desc2).unwrap();
        encoder.copy_buffer_to_buffer(&src_buffer, 0, &dst_buffer, 0, 1024);
        let cmd_buffer = encoder.finish();
        assert!(cmd_buffer.is_ok());
    }

    #[test]
    fn test_pipeline_creation() {
        let adapters = WeaveAdapter::enumerate_adapters();
        let _adapter = &adapters[0];
        let desc = DeviceDesc {
            label: Some("test device".to_string()),
            required_features: Features::default(),
            required_limits: Limits::default(),
        };
        let device = WeaveGpuDevice::new(desc).unwrap();
        let shader_desc = ShaderModuleDesc {
            label: Some("test shader".to_string()),
            source: ShaderSource::Wgsl("@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }".to_string()),
            stage: ShaderStage::Vertex,
        };
        let shader_module = device.create_shader_module(shader_desc);
        assert!(shader_module.is_ok());
        let _shader_id = shader_module.unwrap();
    }
}
