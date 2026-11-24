use crate::{Format, TextureLayout};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceDimension {
    Buffer,
    Texture1D,
    Texture2D,
    Texture3D,
}

#[derive(Debug, Clone)]
pub struct WaveResource {
    pub dimension: ResourceDimension,
    pub width: u64,
    pub height: u32,
    pub depth: u16,
    pub mip_levels: u16,
    pub format: Format,
    pub layout: TextureLayout,
    pub footprint_bytes: u64,
    pub gpu_address: u64,
    pub emram_resident: bool,
}

impl WaveResource {
    pub fn new_buffer(size: u64) -> Self {
        Self {
            dimension: ResourceDimension::Buffer,
            width: size,
            height: 1,
            depth: 1,
            mip_levels: 1,
            format: Format::UNKNOWN,
            layout: TextureLayout::RowMajor,
            footprint_bytes: size,
            gpu_address: 0,
            emram_resident: false,
        }
    }

    pub fn new_texture2d(width: u64, height: u32, format: Format, mips: u16) -> Self {
        let bits_per_pixel = match format {
            Format::R8G8B8A8_UNORM | Format::B8G8R8A8_UNORM => 32,
            Format::R32G32B32A32_FLOAT => 128,
            Format::R16G16B16A16_FLOAT => 64,
            Format::D32_FLOAT | Format::R32_FLOAT | Format::R32_UINT => 32,
            Format::D24_UNORM_S8_UINT => 32,
            Format::BC1_UNORM => 4,
            Format::BC3_UNORM | Format::BC7_UNORM => 8,
            _ => 32,
        };
        let pitch = ((width as u64 * bits_per_pixel as u64 + 7) / 8) as u32;
        let footprint = pitch as u64 * height as u64;
        Self {
            dimension: ResourceDimension::Texture2D,
            width,
            height,
            depth: 1,
            mip_levels: mips.max(1),
            format,
            layout: TextureLayout::Optimal,
            footprint_bytes: footprint,
            gpu_address: 0,
            emram_resident: true,
        }
    }

    pub fn get_required_size(&self) -> u64 {
        self.footprint_bytes
    }

    pub fn get_pitch(&self) -> u32 {
        match self.dimension {
            ResourceDimension::Buffer => self.width as u32,
            _ => {
                let bits_per_pixel = match self.format {
                    Format::R8G8B8A8_UNORM | Format::B8G8R8A8_UNORM => 32,
                    Format::R32G32B32A32_FLOAT => 128,
                    Format::R16G16B16A16_FLOAT => 64,
                    _ => 32,
                };
                ((self.width as u64 * bits_per_pixel as u64 + 7) / 8) as u32
            }
        }
    }
}
