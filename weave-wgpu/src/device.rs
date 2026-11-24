use std::sync::atomic::{AtomicU64, Ordering};
use bitflags::bitflags;
use crate::adapter::Features;
use crate::command_encoder::WeaveCommandEncoder;
use crate::pipeline::*;

static NEXT_BUFFER_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_TEXTURE_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_BIND_GROUP_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_TEXTURE_VIEW_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_PIPELINE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_texture_dimension_2d: u32,
    pub max_bind_groups: u32,
    pub max_uniform_buffers: u32,
    pub max_storage_buffers: u32,
    pub max_textures: u32,
    pub max_compute_workgroups: [u32; 3],
    pub max_push_constant_size: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            max_texture_dimension_2d: 16384,
            max_bind_groups: 8,
            max_uniform_buffers: 16,
            max_storage_buffers: 16,
            max_textures: 32,
            max_compute_workgroups: [65535, 65535, 65535],
            max_push_constant_size: 256,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DeviceDesc {
    pub label: Option<String>,
    pub required_features: Features,
    pub required_limits: Limits,
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct BufferUsage: u32 {
        const MAP_READ = 1 << 0;
        const MAP_WRITE = 1 << 1;
        const COPY_SRC = 1 << 2;
        const COPY_DST = 1 << 3;
        const UNIFORM = 1 << 4;
        const STORAGE = 1 << 5;
        const VERTEX = 1 << 6;
        const INDEX = 1 << 7;
        const INDIRECT = 1 << 8;
    }
}

#[derive(Debug, Clone)]
pub struct BufferDesc {
    pub label: Option<String>,
    pub size: u64,
    pub usage: BufferUsage,
    pub mapped_at_creation: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferId(pub u64);

#[derive(Debug, Clone)]
pub struct WeaveBuffer {
    pub id: BufferId,
    pub desc: BufferDesc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureDimension {
    D1,
    D2,
    D3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureFormat {
    Rgba8Unorm,
    Bgra8Unorm,
    Rgba16Float,
    Rgba32Float,
    Depth32Float,
    Depth24PlusStencil8,
    Bc1Unorm,
    Bc7Unorm,
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct TextureUsage: u32 {
        const COPY_SRC = 1 << 0;
        const COPY_DST = 1 << 1;
        const TEXTURE_BINDING = 1 << 2;
        const RENDER_ATTACHMENT = 1 << 3;
        const STORAGE_BINDING = 1 << 4;
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Extent3d {
    pub width: u32,
    pub height: u32,
    pub depth_or_array_layers: u32,
}

#[derive(Debug, Clone)]
pub struct TextureDesc {
    pub label: Option<String>,
    pub size: Extent3d,
    pub mip_level_count: u32,
    pub sample_count: u32,
    pub dimension: TextureDimension,
    pub format: TextureFormat,
    pub usage: TextureUsage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureId(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureViewId(pub u64);

#[derive(Debug, Clone)]
pub struct WeaveTexture {
    pub id: TextureId,
    pub view_id: TextureViewId,
    pub desc: TextureDesc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BindGroupId(pub u64);

#[derive(Debug, Clone)]
pub struct BindGroupDesc {
    pub label: Option<String>,
}

#[derive(Debug, Clone)]
pub struct WeaveBindGroup {
    pub id: BindGroupId,
}

#[derive(Debug, Clone)]
pub struct WeaveGpuDevice {
    pub(crate) features: Features,
    pub(crate) limits: Limits,
}

impl WeaveGpuDevice {
    pub fn new(desc: DeviceDesc) -> Result<Self, &'static str> {
        Ok(WeaveGpuDevice {
            features: desc.required_features,
            limits: desc.required_limits,
        })
    }

    pub fn features(&self) -> Features {
        self.features
    }

    pub fn limits(&self) -> &Limits {
        &self.limits
    }

    pub fn create_buffer(&self, desc: BufferDesc) -> Result<WeaveBuffer, &'static str> {
        let id = BufferId(NEXT_BUFFER_ID.fetch_add(1, Ordering::SeqCst));
        Ok(WeaveBuffer { id, desc })
    }

    pub fn create_texture(&self, desc: TextureDesc) -> Result<WeaveTexture, &'static str> {
        let id = TextureId(NEXT_TEXTURE_ID.fetch_add(1, Ordering::SeqCst));
        let view_id = TextureViewId(NEXT_TEXTURE_VIEW_ID.fetch_add(1, Ordering::SeqCst));
        Ok(WeaveTexture { id, view_id, desc })
    }

    pub fn create_bind_group(&self, desc: BindGroupDesc) -> Result<WeaveBindGroup, &'static str> {
        let id = BindGroupId(NEXT_BIND_GROUP_ID.fetch_add(1, Ordering::SeqCst));
        let _ = desc;
        Ok(WeaveBindGroup { id })
    }

    pub fn create_shader_module(&self, desc: ShaderModuleDesc) -> Result<ShaderModuleId, &'static str> {
        let mut cache = PipelineCache::new();
        Ok(cache.get_or_create(desc))
    }

    pub fn create_render_pipeline(&self, desc: RenderPipelineDesc) -> Result<WeaveRenderPipeline, &'static str> {
        let id = NEXT_PIPELINE_ID.fetch_add(1, Ordering::SeqCst);
        Ok(WeaveRenderPipeline { id, desc })
    }

    pub fn create_compute_pipeline(&self, desc: ComputePipelineDesc) -> Result<WeaveComputePipeline, &'static str> {
        let id = NEXT_PIPELINE_ID.fetch_add(1, Ordering::SeqCst);
        Ok(WeaveComputePipeline { id, desc })
    }

    pub fn create_command_encoder(&self, label: Option<&str>) -> Result<WeaveCommandEncoder, &'static str> {
        let _ = label;
        Ok(WeaveCommandEncoder::new())
    }

    pub fn poll(&self, maintain: bool) {
        let _ = maintain;
    }
}
