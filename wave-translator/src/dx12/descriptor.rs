#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DescriptorType {
    Cbv,
    Srv,
    Uav,
    Sampler,
    Rtv,
    Dsv,
}

#[derive(Debug, Clone, Copy)]
pub struct CbvDescriptor {
    pub gpu_address: u64,
    pub size_in_bytes: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct SrvDescriptor {
    pub resource: u64,
    pub format: u32,
    pub mip_levels: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct UavDescriptor {
    pub resource: u64,
    pub format: u32,
    pub mip_slice: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct SamplerDescriptor {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub min_lod: f32,
    pub max_lod: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct RtvDescriptor {
    pub resource: u64,
    pub mip_slice: u16,
}

#[derive(Debug, Clone, Copy)]
pub struct DsvDescriptor {
    pub resource: u64,
    pub mip_slice: u16,
    pub depth_read_only: bool,
    pub stencil_read_only: bool,
}

#[derive(Debug, Clone)]
pub enum DescriptorData {
    Cbv(CbvDescriptor),
    Srv(SrvDescriptor),
    Uav(UavDescriptor),
    Sampler(SamplerDescriptor),
    Rtv(RtvDescriptor),
    Dsv(DsvDescriptor),
}

#[derive(Debug, Clone, Default)]
pub struct DescriptorTable {
    pub descriptors: Vec<DescriptorData>,
}
