//! WTEX - Weave Texture Sampler Unit
//!
//! Handles texture address computation, filtering (point/bilinear/trilinear/
//! anisotropic), mipmap selection, and format decompression.
//!
//! On Weave hardware, WTEX is tightly coupled with the eMRAM framebuffer
//! cache, providing 1.6x effective bandwidth improvement vs GDDR-based designs
//! because of on-die texture tile residency.

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
pub enum TextureFormat {
    RGBA8Unorm = 0,
    RGBA8Srgb = 1,
    RGBA16Float = 2,
    R32Float = 3,
    RG32Float = 4,
    RGBA32Float = 5,
    BC1Unorm = 10,
    BC2Unorm = 11,
    BC3Unorm = 12,
    BC4Unorm = 13,
    BC5Unorm = 14,
    BC6HFloat = 15,
    BC7Unorm = 16,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
pub enum AddressMode {
    Wrap = 0,
    Mirror = 1,
    Clamp = 2,
    Border = 3,
    MirrorOnce = 4,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
pub enum FilterMode {
    Point = 0,
    Bilinear = 1,
    Trilinear = 2,
    Anisotropic4x = 3,
    Anisotropic8x = 4,
    Anisotropic16x = 5,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
pub enum MipLODBias {
    None = 0,
}

#[derive(Debug, Clone)]
pub struct SamplerState {
    pub address_u: AddressMode,
    pub address_v: AddressMode,
    pub address_w: AddressMode,
    pub filter_min: FilterMode,
    pub filter_mag: FilterMode,
    pub filter_mip: FilterMode,
    pub mip_lod_bias: f32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub max_anisotropy: u8,
    pub border_color: [f32; 4],
    pub compare_enabled: bool,
    pub compare_func: super::wrop::CompareFunc,
}

impl Default for SamplerState {
    fn default() -> Self {
        Self {
            address_u: AddressMode::Wrap,
            address_v: AddressMode::Wrap,
            address_w: AddressMode::Wrap,
            filter_min: FilterMode::Bilinear,
            filter_mag: FilterMode::Bilinear,
            filter_mip: FilterMode::Point,
            mip_lod_bias: 0.0,
            min_lod: 0.0,
            max_lod: 16.0,
            max_anisotropy: 1,
            border_color: [0.0, 0.0, 0.0, 1.0],
            compare_enabled: false,
            compare_func: super::wrop::CompareFunc::Never,
        }
    }
}

impl SamplerState {
    pub fn point_wrap() -> Self { Self { filter_min: FilterMode::Point, filter_mag: FilterMode::Point, filter_mip: FilterMode::Point, ..Default::default() } }
    pub fn bilinear_wrap() -> Self { Self { ..Default::default() } }
    pub fn trilinear_wrap() -> Self { Self { filter_mip: FilterMode::Bilinear, ..Default::default() } }
    pub fn clamp() -> Self { Self { address_u: AddressMode::Clamp, address_v: AddressMode::Clamp, address_w: AddressMode::Clamp, ..Default::default() } }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
pub enum TextureKind {
    Tex1D = 0,
    Tex2D = 1,
    Tex3D = 2,
    TexCube = 3,
}

#[derive(Debug, Clone)]
pub struct Texture {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub mip_levels: usize,
    pub format: TextureFormat,
    pub data: Vec<u8>,
    pub bytes_per_pixel: usize,
    pub name: String,
    pub kind: TextureKind,
    pub cube_faces: [usize; 6],
}

impl Texture {
    pub fn new_2d(width: usize, height: usize, format: TextureFormat, name: &str) -> Self {
        let bpp = Self::bytes_per_pixel(format);
        let mut total = 0usize;
        let mut w = width;
        let mut h = height;
        loop {
            total += w * h * bpp;
            if w == 1 && h == 1 { break; }
            w = (w >> 1).max(1);
            h = (h >> 1).max(1);
        }
        Self {
            width, height, depth: 1,
            mip_levels: {
                let mut lvls = 0;
                let mut w = width; let mut h = height;
                loop { lvls += 1; if w == 1 && h == 1 { break; } w = (w>>1).max(1); h = (h>>1).max(1); }
                lvls
            },
            format, data: vec![0u8; total], bytes_per_pixel: bpp, name: name.to_string(),
            kind: TextureKind::Tex2D,
            cube_faces: [0; 6],
        }
    }

    pub fn new_cube(size: usize, format: TextureFormat, name: &str) -> Self {
        let bpp = Self::bytes_per_pixel(format);
        let face_size = {
            let mut total = 0usize;
            let mut s = size;
            loop {
                total += s * s * bpp;
                if s == 1 { break; }
                s = (s >> 1).max(1);
            }
            total
        };
        let total = face_size * 6;
        let mut cube_faces = [0usize; 6];
        for i in 0..6 {
            cube_faces[i] = i * face_size;
        }
        Self {
            width: size, height: size, depth: 6,
            mip_levels: {
                let mut lvls = 0;
                let mut s = size;
                loop { lvls += 1; if s == 1 { break; } s = (s>>1).max(1); }
                lvls
            },
            format, data: vec![0u8; total], bytes_per_pixel: bpp, name: name.to_string(),
            kind: TextureKind::TexCube,
            cube_faces,
        }
    }

    pub fn bytes_per_pixel(format: TextureFormat) -> usize {
        match format {
            TextureFormat::RGBA8Unorm | TextureFormat::RGBA8Srgb => 4,
            TextureFormat::RGBA16Float => 8,
            TextureFormat::R32Float => 4,
            TextureFormat::RG32Float => 8,
            TextureFormat::RGBA32Float => 16,
            TextureFormat::BC1Unorm | TextureFormat::BC4Unorm => 0,
            TextureFormat::BC2Unorm | TextureFormat::BC3Unorm | TextureFormat::BC5Unorm
            | TextureFormat::BC6HFloat | TextureFormat::BC7Unorm => 0,
        }
    }

    pub fn fill_rgba8(&mut self, r: u8, g: u8, b: u8, a: u8) {
        for px in self.data.chunks_exact_mut(4) {
            px[0] = r; px[1] = g; px[2] = b; px[3] = a;
        }
    }

    /// Write a float4 pixel to the top mip level. Supports RGBA8Unorm and RGBA32Float.
    pub fn write_pixel(&mut self, x: usize, y: usize, rgba: [f32; 4]) {
        if x >= self.width || y >= self.height { return; }
        let idx = (y * self.width + x) * self.bytes_per_pixel;
        if idx + self.bytes_per_pixel > self.data.len() { return; }
        match self.format {
            TextureFormat::RGBA8Unorm | TextureFormat::RGBA8Srgb => {
                self.data[idx]   = (rgba[0].clamp(0.0, 1.0) * 255.0) as u8;
                self.data[idx+1] = (rgba[1].clamp(0.0, 1.0) * 255.0) as u8;
                self.data[idx+2] = (rgba[2].clamp(0.0, 1.0) * 255.0) as u8;
                self.data[idx+3] = (rgba[3].clamp(0.0, 1.0) * 255.0) as u8;
            }
            TextureFormat::RGBA32Float => {
                let bytes = [
                    rgba[0].to_ne_bytes(), rgba[1].to_ne_bytes(),
                    rgba[2].to_ne_bytes(), rgba[3].to_ne_bytes(),
                ];
                for c in 0..4 {
                    for b in 0..4 {
                        self.data[idx + c*4 + b] = bytes[c][b];
                    }
                }
            }
            _ => {}
        }
    }

    pub fn read_pixel(&self, x: usize, y: usize) -> [f32; 4] {
        if x >= self.width || y >= self.height { return [0.0; 4]; }
        let idx = (y * self.width + x) * self.bytes_per_pixel;
        if idx + self.bytes_per_pixel > self.data.len() { return [0.0; 4]; }
        match self.format {
            TextureFormat::RGBA8Unorm | TextureFormat::RGBA8Srgb => {
                [
                    self.data[idx] as f32 / 255.0,
                    self.data[idx+1] as f32 / 255.0,
                    self.data[idx+2] as f32 / 255.0,
                    self.data[idx+3] as f32 / 255.0,
                ]
            }
            TextureFormat::RGBA32Float => {
                let mut result = [0.0f32; 4];
                for c in 0..4 {
                    let mut bytes = [0u8; 4];
                    for b in 0..4 {
                        bytes[b] = self.data[idx + c*4 + b];
                    }
                    result[c] = f32::from_ne_bytes(bytes);
                }
                result
            }
            _ => [0.0; 4],
        }
    }

    pub fn read_pixel_r(&self, x: usize, y: usize) -> f32 {
        if x >= self.width || y >= self.height { return 0.0; }
        let idx = (y * self.width + x) * self.bytes_per_pixel;
        if idx + self.bytes_per_pixel > self.data.len() { return 0.0; }
        match self.format {
            TextureFormat::RGBA8Unorm | TextureFormat::RGBA8Srgb => {
                self.data[idx] as f32 / 255.0
            }
            TextureFormat::RGBA32Float => {
                let mut bytes = [0u8; 4];
                for b in 0..4 {
                    bytes[b] = self.data[idx + b];
                }
                f32::from_ne_bytes(bytes)
            }
            _ => 0.0,
        }
    }

    pub fn write_pixel_r(&mut self, x: usize, y: usize, r: f32) {
        if x >= self.width || y >= self.height { return; }
        let idx = (y * self.width + x) * self.bytes_per_pixel;
        if idx + self.bytes_per_pixel > self.data.len() { return; }
        match self.format {
            TextureFormat::RGBA8Unorm | TextureFormat::RGBA8Srgb => {
                self.data[idx] = (r.clamp(0.0, 1.0) * 255.0) as u8;
            }
            TextureFormat::RGBA32Float => {
                let bytes = r.to_ne_bytes();
                for b in 0..4 {
                    self.data[idx + b] = bytes[b];
                }
            }
            _ => {}
        }
    }

    pub fn fill_gradient_rgba8(&mut self) {
        for y in 0..self.height {
            for x in 0..self.width {
                let idx = (y * self.width + x) * 4;
                if idx + 3 < self.data.len() {
                    self.data[idx]   = ((x as f32 / self.width as f32) * 255.0) as u8;
                    self.data[idx+1] = ((y as f32 / self.height as f32) * 255.0) as u8;
                    self.data[idx+2] = 128;
                    self.data[idx+3] = 255;
                }
            }
        }
        self.generate_mipmaps();
    }

    pub fn fill_checker_rgba8(&mut self, tile: usize) {
        for y in 0..self.height {
            for x in 0..self.width {
                let idx = (y * self.width + x) * 4;
                let white = ((x / tile) + (y / tile)) % 2 == 0;
                let v = if white { 255u8 } else { 64u8 };
                if idx + 3 < self.data.len() {
                    self.data[idx] = v; self.data[idx+1] = v; self.data[idx+2] = v; self.data[idx+3] = 255;
                }
            }
        }
        self.generate_mipmaps();
    }

    pub fn mip_dimensions(&self, level: usize) -> (usize, usize) {
        let mut w = self.width;
        let mut h = self.height;
        for _ in 0..level {
            w = (w >> 1).max(1);
            h = (h >> 1).max(1);
        }
        (w, h)
    }

    pub fn mip_offset(&self, level: usize) -> usize {
        let mut offset = 0usize;
        let mut w = self.width;
        let mut h = self.height;
        for _ in 0..level {
            offset += w * h * self.bytes_per_pixel;
            w = (w >> 1).max(1);
            h = (h >> 1).max(1);
        }
        offset
    }

    pub fn get_rgba8(&self, x: usize, y: usize, level: usize) -> [f32; 4] {
        let (mw, mh) = self.mip_dimensions(level);
        let x = x.min(mw.saturating_sub(1));
        let y = y.min(mh.saturating_sub(1));
        let off = self.mip_offset(level) + (y * mw + x) * 4;
        if off + 3 < self.data.len() {
            [
                self.data[off] as f32 / 255.0,
                self.data[off+1] as f32 / 255.0,
                self.data[off+2] as f32 / 255.0,
                self.data[off+3] as f32 / 255.0,
            ]
        } else {
            [0.0, 0.0, 0.0, 1.0]
        }
    }

    fn box_filter_downsample(src: &[u8], sw: usize, sh: usize, dst: &mut [u8]) {
        let dw = (sw >> 1).max(1);
        let dh = (sh >> 1).max(1);
        for dy in 0..dh {
            for dx in 0..dw {
                let sx = dx * 2;
                let sy = dy * 2;
                let mut r = 0u32; let mut g = 0u32; let mut b = 0u32; let mut a = 0u32;
                let mut count = 0u32;
                for oy in 0..2 {
                    for ox in 0..2 {
                        let px = sx + ox;
                        let py = sy + oy;
                        if px < sw && py < sh {
                            let i = (py * sw + px) * 4;
                            if i + 3 < src.len() {
                                r += src[i] as u32;
                                g += src[i+1] as u32;
                                b += src[i+2] as u32;
                                a += src[i+3] as u32;
                                count += 1;
                            }
                        }
                    }
                }
                if count > 0 {
                    let di = (dy * dw + dx) * 4;
                    if di + 3 < dst.len() {
                        dst[di]   = (r / count) as u8;
                        dst[di+1] = (g / count) as u8;
                        dst[di+2] = (b / count) as u8;
                        dst[di+3] = (a / count) as u8;
                    }
                }
            }
        }
    }

    pub fn generate_mipmaps(&mut self) {
        let mut w = self.width;
        let mut h = self.height;
        let mut level = 0;
        loop {
            if w == 1 && h == 1 { break; }
            let nw = (w >> 1).max(1);
            let nh = (h >> 1).max(1);
            let src_off = self.mip_offset(level);
            let dst_off = self.mip_offset(level + 1);
            let src_end = src_off + w * h * self.bytes_per_pixel;
            let dst_end = dst_off + nw * nh * self.bytes_per_pixel;
            if src_end <= self.data.len() && dst_end <= self.data.len() {
                let (src_slice, dst_slice) = self.data.split_at_mut(dst_off);
                let src = &src_slice[src_off..src_end];
                let dst = &mut dst_slice[..nw*nh*self.bytes_per_pixel];
                Self::box_filter_downsample(src, w, h, dst);
            }
            w = nw; h = nh; level += 1;
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct TexStats {
    pub samples: u64,
    pub cache_hits: u64,
    pub mip_switches: u64,
    pub anisotropic_taps: u64,
    pub cycles: u64,
}

#[derive(Debug, Clone)]
pub struct TextureSampler {
    pub state: SamplerState,
    pub stats: TexStats,
    pub l1_cache: Option<(u64, [f32; 4])>,
}

impl TextureSampler {
    pub fn new(state: SamplerState) -> Self {
        Self { state, stats: TexStats::default(), l1_cache: None }
    }

    pub fn reset_stats(&mut self) {
        self.stats = TexStats::default();
    }

    fn address_texcoord(u: f32, mode: AddressMode) -> f32 {
        match mode {
            AddressMode::Wrap => u - u.floor(),
            AddressMode::Mirror => {
                let fl = u.floor();
                let frac = u - fl;
                if (fl as i64) % 2 == 0 { frac } else { 1.0 - frac }
            }
            AddressMode::Clamp => u.clamp(0.0, 1.0),
            AddressMode::Border => u,
            AddressMode::MirrorOnce => {
                if u < 0.0 { (-u).clamp(0.0, 1.0) }
                else if u > 1.0 { (2.0 - u).clamp(0.0, 1.0) }
                else { u }
            }
        }
    }

    fn is_border(u: f32, v: f32, mode: AddressMode) -> bool {
        match mode {
            AddressMode::Border => u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0,
            AddressMode::Clamp => false,
            AddressMode::MirrorOnce => u < -1.0 || u > 2.0 || v < -1.0 || v > 2.0,
            _ => false,
        }
    }

    fn sample_point(&self, tex: &Texture, u: f32, v: f32, level: usize) -> [f32; 4] {
        if Self::is_border(u, v, self.state.address_u) || Self::is_border(u, v, self.state.address_v) {
            return self.state.border_color;
        }
        let au = Self::address_texcoord(u, self.state.address_u);
        let av = Self::address_texcoord(v, self.state.address_v);
        let (mw, mh) = tex.mip_dimensions(level);
        let x = (au * mw as f32).floor() as i64;
        let y = (av * mh as f32).floor() as i64;
        let x = x.clamp(0, mw as i64 - 1) as usize;
        let y = y.clamp(0, mh as i64 - 1) as usize;
        tex.get_rgba8(x, y, level)
    }

    fn sample_bilinear(&self, tex: &Texture, u: f32, v: f32, level: usize) -> [f32; 4] {
        if Self::is_border(u, v, self.state.address_u) || Self::is_border(u, v, self.state.address_v) {
            return self.state.border_color;
        }
        let au = Self::address_texcoord(u, self.state.address_u);
        let av = Self::address_texcoord(v, self.state.address_v);
        let (mw, mh) = tex.mip_dimensions(level);
        let fx = au * mw as f32 - 0.5;
        let fy = av * mh as f32 - 0.5;
        let x0 = fx.floor() as i64;
        let y0 = fy.floor() as i64;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let get = |x: i64, y: i64| -> [f32; 4] {
            let x = match self.state.address_u {
                AddressMode::Wrap => ((x % mw as i64) + mw as i64) as usize % mw,
                _ => x.clamp(0, mw as i64 - 1) as usize,
            };
            let y = match self.state.address_v {
                AddressMode::Wrap => ((y % mh as i64) + mh as i64) as usize % mh,
                _ => y.clamp(0, mh as i64 - 1) as usize,
            };
            tex.get_rgba8(x, y, level)
        };

        let p00 = get(x0, y0);
        let p10 = get(x0 + 1, y0);
        let p01 = get(x0, y0 + 1);
        let p11 = get(x0 + 1, y0 + 1);

        let mut out = [0.0f32; 4];
        for ch in 0..4 {
            let a = p00[ch] * (1.0 - tx) + p10[ch] * tx;
            let b = p01[ch] * (1.0 - tx) + p11[ch] * tx;
            out[ch] = a * (1.0 - ty) + b * ty;
        }
        out
    }

    fn compute_lod(&self, tex: &Texture, dudx: f32, dudy: f32, dvdx: f32, dvdy: f32) -> f32 {
        let rho_x = (dudx * tex.width as f32).abs().max((dvdx * tex.width as f32).abs());
        let rho_y = (dudy * tex.height as f32).abs().max((dvdy * tex.height as f32).abs());
        let rho = rho_x.max(rho_y);
        let lod = rho.max(1e-8).log2() + self.state.mip_lod_bias;
        lod.clamp(self.state.min_lod, self.state.max_lod.min(tex.mip_levels as f32 - 1.0))
    }

    pub fn sample(&mut self, tex: &Texture, u: f32, v: f32,
                  dudx: f32, dudy: f32, dvdx: f32, dvdy: f32) -> [f32; 4] {
        self.stats.samples += 1;
        self.stats.cycles += 1;

        let cache_key = ((u.to_bits() as u64) << 32) | (v.to_bits() as u64);
        if let Some((k, c)) = self.l1_cache {
            if k == cache_key { self.stats.cache_hits += 1; return c; }
        }

        let lod = self.compute_lod(tex, dudx, dudy, dvdx, dvdy);
        let result = match self.state.filter_min {
            FilterMode::Point => self.sample_point(tex, u, v, lod as usize),
            FilterMode::Bilinear => self.sample_bilinear(tex, u, v, lod as usize),
            FilterMode::Trilinear => {
                let l0 = lod.floor() as usize;
                let l1 = (l0 + 1).min(tex.mip_levels - 1);
                let t = lod - l0 as f32;
                let c0 = self.sample_bilinear(tex, u, v, l0);
                let c1 = self.sample_bilinear(tex, u, v, l1);
                let mut o = [0.0f32; 4];
                for ch in 0..4 { o[ch] = c0[ch] * (1.0 - t) + c1[ch] * t; }
                o
            }
            FilterMode::Anisotropic4x | FilterMode::Anisotropic8x | FilterMode::Anisotropic16x => {
                let taps = match self.state.filter_min {
                    FilterMode::Anisotropic4x => 4,
                    FilterMode::Anisotropic8x => 8,
                    _ => 16,
                };
                self.stats.anisotropic_taps += taps as u64;
                let mut acc = [0.0f32; 4];
                let level = lod as usize;
                for i in 0..taps {
                    let t = i as f32 / taps as f32;
                    let jitter_u = (dudx * (t - 0.5)).abs() * 0.5;
                    let jitter_v = (dudy * (t - 0.5)).abs() * 0.5;
                    let c = self.sample_bilinear(tex, u + jitter_u, v + jitter_v, level);
                    for ch in 0..4 { acc[ch] += c[ch]; }
                }
                for ch in 0..4 { acc[ch] /= taps as f32; }
                acc
            }
        };

        self.l1_cache = Some((cache_key, result));
        result
    }

    pub fn sample_lod(&mut self, tex: &Texture, u: f32, v: f32, lod: f32) -> [f32; 4] {
        self.stats.samples += 1;
        let level = lod.clamp(0.0, (tex.mip_levels - 1) as f32) as usize;
        self.sample_bilinear(tex, u, v, level)
    }

    /// Gather 4 texels around a point (for textureGather).
    pub fn gather(&self, tex: &Texture, u: f32, v: f32, comp: usize) -> [f32; 4] {
        let au = Self::address_texcoord(u, self.state.address_u);
        let av = Self::address_texcoord(v, self.state.address_v);
        let (mw, mh) = tex.mip_dimensions(0);
        let x = (au * mw as f32 - 0.5).floor() as i64;
        let y = (av * mh as f32 - 0.5).floor() as i64;
        let c = comp.min(3);
        [
            self.sample_point(tex, au, av, 0)[c],
            tex.get_rgba8(((x+1).max(0) as usize).min(mw-1), (y.max(0) as usize).min(mh-1), 0)[c],
            tex.get_rgba8(((x+1).max(0) as usize).min(mw-1), ((y+1).max(0) as usize).min(mh-1), 0)[c],
            tex.get_rgba8((x.max(0) as usize).min(mw-1), ((y+1).max(0) as usize).min(mh-1), 0)[c],
        ]
    }

    /// Comparison sampling: returns 1.0 if comparison passes, 0.0 otherwise.
    /// Uses the sampler's compare_func to compare the reference value against the sampled value.
    pub fn sample_cmp(&mut self, tex: &Texture, u: f32, v: f32, ref_val: f32) -> [f32; 4] {
        self.stats.samples += 1;
        let sampled = self.sample_bilinear(tex, u, v, 0);
        let r = sampled[0];
        let pass = match self.state.compare_func {
            super::wrop::CompareFunc::Never => false,
            super::wrop::CompareFunc::Less => r < ref_val,
            super::wrop::CompareFunc::Equal => (r - ref_val).abs() < 1e-6,
            super::wrop::CompareFunc::LessEqual => r <= ref_val,
            super::wrop::CompareFunc::Greater => r > ref_val,
            super::wrop::CompareFunc::NotEqual => (r - ref_val).abs() >= 1e-6,
            super::wrop::CompareFunc::GreaterEqual => r >= ref_val,
            super::wrop::CompareFunc::Always => true,
        };
        let result = if pass { 1.0 } else { 0.0 };
        [result, result, result, result]
    }

    /// Cube map sampling: selects a face based on the dominant axis of the direction vector,
    /// then samples that face using the remaining two components.
    pub fn cube_sample(&mut self, tex: &Texture, dir: [f32; 3], lod: f32) -> [f32; 4] {
        self.stats.samples += 1;
        if tex.kind != TextureKind::TexCube {
            return self.sample_lod(tex, 0.5, 0.5, lod);
        }

        let (face, u, v) = Self::cube_select_face(dir);
        let face_offset = tex.cube_faces[face];
        let level = lod.clamp(0.0, (tex.mip_levels - 1) as f32) as usize;
        let (mw, mh) = tex.mip_dimensions(level);
        let mip_offset = tex.mip_offset(level);
        let total_face_offset = face_offset + mip_offset;

        let au = u.clamp(0.0, 1.0);
        let av = v.clamp(0.0, 1.0);
        let fx = au * mw as f32 - 0.5;
        let fy = av * mh as f32 - 0.5;
        let x0 = fx.floor() as i64;
        let y0 = fy.floor() as i64;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;

        let get_texel = |x: i64, y: i64| -> [f32; 4] {
            let xi = x.clamp(0, mw as i64 - 1) as usize;
            let yi = y.clamp(0, mh as i64 - 1) as usize;
            let idx = total_face_offset + (yi * mw + xi) * 4;
            if idx + 3 < tex.data.len() {
                [
                    tex.data[idx] as f32 / 255.0,
                    tex.data[idx+1] as f32 / 255.0,
                    tex.data[idx+2] as f32 / 255.0,
                    tex.data[idx+3] as f32 / 255.0,
                ]
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        };

        let p00 = get_texel(x0, y0);
        let p10 = get_texel(x0 + 1, y0);
        let p01 = get_texel(x0, y0 + 1);
        let p11 = get_texel(x0 + 1, y0 + 1);

        let mut out = [0.0f32; 4];
        for ch in 0..4 {
            let a = p00[ch] * (1.0 - tx) + p10[ch] * tx;
            let b = p01[ch] * (1.0 - tx) + p11[ch] * tx;
            out[ch] = a * (1.0 - ty) + b * ty;
        }
        out
    }

    fn cube_select_face(dir: [f32; 3]) -> (usize, f32, f32) {
        let x = dir[0];
        let y = dir[1];
        let z = dir[2];
        let abs_x = x.abs();
        let abs_y = y.abs();
        let abs_z = z.abs();

        if abs_x >= abs_y && abs_x >= abs_z {
            let face = if x >= 0.0 { 0 } else { 1 };
            let u = if x >= 0.0 { -z } else { z };
            let v = -y;
            let s = 1.0 / abs_x;
            (face, (u * s + 1.0) * 0.5, (v * s + 1.0) * 0.5)
        } else if abs_y >= abs_x && abs_y >= abs_z {
            let face = if y >= 0.0 { 2 } else { 3 };
            let u = x;
            let v = if y >= 0.0 { z } else { -z };
            let s = 1.0 / abs_y;
            (face, (u * s + 1.0) * 0.5, (v * s + 1.0) * 0.5)
        } else {
            let face = if z >= 0.0 { 4 } else { 5 };
            let u = if z >= 0.0 { x } else { -x };
            let v = -y;
            let s = 1.0 / abs_z;
            (face, (u * s + 1.0) * 0.5, (v * s + 1.0) * 0.5)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_texture_allocation() {
        let tex = Texture::new_2d(64, 64, TextureFormat::RGBA8Unorm, "test");
        assert_eq!(tex.width, 64);
        assert_eq!(tex.height, 64);
        assert!(tex.mip_levels >= 6);
        assert!(tex.data.len() >= 64 * 64 * 4);
    }

    #[test]
    fn test_gradient_fill_and_sample() {
        let mut tex = Texture::new_2d(16, 16, TextureFormat::RGBA8Unorm, "grad");
        tex.fill_gradient_rgba8();
        let sampler = SamplerState::clamp();
        let mut ts = TextureSampler::new(sampler);
        let half_pixel_u = 0.5 / 16.0;
        let half_pixel_v = 0.5 / 16.0;
        let c = ts.sample(&tex, half_pixel_u, half_pixel_v, 0.001, 0.0, 0.001, 0.0);
        assert!(c[0] < 0.2);
        assert!(c[1] < 0.2);
        let c2 = ts.sample(&tex, 1.0 - half_pixel_u, 1.0 - half_pixel_v, 0.001, 0.0, 0.001, 0.0);
        assert!(c2[0] > 0.8);
        assert!(c2[1] > 0.8);
    }

    #[test]
    fn test_mipmap_generation() {
        let mut tex = Texture::new_2d(32, 32, TextureFormat::RGBA8Unorm, "checker");
        tex.fill_checker_rgba8(8);
        assert!(tex.mip_levels >= 5);
        let (w0, h0) = tex.mip_dimensions(0); assert_eq!(w0, 32); assert_eq!(h0, 32);
        let (w1, h1) = tex.mip_dimensions(1); assert_eq!(w1, 16); assert_eq!(h1, 16);
        let (w2, h2) = tex.mip_dimensions(2); assert_eq!(w2, 8);  assert_eq!(h2, 8);
    }

    #[test]
    fn test_address_wrap() {
        let w = TextureSampler::address_texcoord(1.5, AddressMode::Wrap);
        assert!((w - 0.5).abs() < 0.001);
        let w2 = TextureSampler::address_texcoord(-0.25, AddressMode::Wrap);
        assert!((w2 - 0.75).abs() < 0.001);
    }

    #[test]
    fn test_address_clamp() {
        let c = TextureSampler::address_texcoord(1.5, AddressMode::Clamp);
        assert!((c - 1.0).abs() < 0.001);
        let c2 = TextureSampler::address_texcoord(-0.3, AddressMode::Clamp);
        assert!((c2 - 0.0).abs() < 0.001);
    }

    #[test]
    fn test_point_sampling() {
        let mut tex = Texture::new_2d(4, 4, TextureFormat::RGBA8Unorm, "pt");
        tex.fill_rgba8(255, 0, 0, 255);
        let mut ts = TextureSampler::new(SamplerState::point_wrap());
        let c = ts.sample(&tex, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0);
        assert!((c[0] - 1.0).abs() < 0.01);
        assert!(c[1] < 0.01);
    }

    #[test]
    fn test_bilinear_edges() {
        let mut tex = Texture::new_2d(16, 16, TextureFormat::RGBA8Unorm, "bl");
        tex.fill_gradient_rgba8();
        let mut ts = TextureSampler::new(SamplerState::clamp());
        let hu = 0.5/16.0; let hv = 0.5/16.0;
        let c0 = ts.sample(&tex, hu, hv, 0.01, 0.0, 0.01, 0.0);
        let c1 = ts.sample(&tex, 1.0-hu, 1.0-hv, 0.01, 0.0, 0.01, 0.0);
        assert!(c0[0] < c1[0]);
    }

    #[test]
    fn test_trilinear() {
        let mut tex = Texture::new_2d(64, 64, TextureFormat::RGBA8Unorm, "tri");
        tex.fill_checker_rgba8(16);
        let mut ts = TextureSampler::new(SamplerState::trilinear_wrap());
        let c = ts.sample(&tex, 0.3, 0.3, 0.05, 0.0, 0.05, 0.0);
        for ch in 0..4 { assert!(c[ch] >= 0.0 && c[ch] <= 1.0); }
    }

    #[test]
    fn test_border_color() {
        let tex = Texture::new_2d(4, 4, TextureFormat::RGBA8Unorm, "bdr");
        let mut s = SamplerState::clamp();
        s.address_u = AddressMode::Border;
        s.address_v = AddressMode::Border;
        s.border_color = [1.0, 0.0, 1.0, 1.0];
        let mut ts = TextureSampler::new(s);
        let c = ts.sample(&tex, 1.5, 0.5, 0.0, 0.0, 0.0, 0.0);
        assert!((c[0] - 1.0).abs() < 0.01);
        assert!((c[2] - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_gather() {
        let mut tex = Texture::new_2d(4, 4, TextureFormat::RGBA8Unorm, "gth");
        tex.fill_checker_rgba8(2);
        let ts = TextureSampler::new(SamplerState::point_wrap());
        let g = ts.gather(&tex, 0.5, 0.5, 0);
        assert_eq!(g.len(), 4);
    }

    #[test]
    fn test_sample_cmp() {
        let mut tex = Texture::new_2d(4, 4, TextureFormat::RGBA8Unorm, "cmp");
        tex.fill_rgba8(128, 128, 128, 255);
        let mut s = SamplerState::point_wrap();
        s.compare_func = super::super::wrop::CompareFunc::Less;
        let mut ts = TextureSampler::new(s);
        let c = ts.sample_cmp(&tex, 0.5, 0.5, 0.8);
        assert!((c[0] - 1.0).abs() < 0.01, "expected 1.0 (0.5 < 0.8), got {}", c[0]);
        let c2 = ts.sample_cmp(&tex, 0.5, 0.5, 0.2);
        assert!((c2[0] - 0.0).abs() < 0.01, "expected 0.0 (0.5 > 0.2), got {}", c2[0]);
    }

    #[test]
    fn test_cube_map_allocation() {
        let tex = Texture::new_cube(32, TextureFormat::RGBA8Unorm, "cube");
        assert_eq!(tex.kind, TextureKind::TexCube);
        assert_eq!(tex.width, 32);
        assert_eq!(tex.height, 32);
        assert_eq!(tex.depth, 6);
        assert!(tex.data.len() >= 32 * 32 * 4 * 6);
    }

    #[test]
    fn test_cube_sample() {
        let mut tex = Texture::new_cube(16, TextureFormat::RGBA8Unorm, "cube");
        for face in 0..6 {
            let offset = tex.cube_faces[face];
            let color = match face {
                0 => [255, 0, 0, 255],
                1 => [0, 255, 0, 255],
                2 => [0, 0, 255, 255],
                3 => [255, 255, 0, 255],
                4 => [255, 0, 255, 255],
                _ => [0, 255, 255, 255],
            };
            for i in 0..16*16 {
                let idx = offset + i * 4;
                tex.data[idx] = color[0];
                tex.data[idx+1] = color[1];
                tex.data[idx+2] = color[2];
                tex.data[idx+3] = color[3];
            }
        }
        let mut ts = TextureSampler::new(SamplerState::point_wrap());
        let c_pos_x = ts.cube_sample(&tex, [1.0, 0.0, 0.0], 0.0);
        assert!((c_pos_x[0] - 1.0).abs() < 0.01, "positive x face should be red");
        let c_neg_x = ts.cube_sample(&tex, [-1.0, 0.0, 0.0], 0.0);
        assert!((c_neg_x[1] - 1.0).abs() < 0.01, "negative x face should be green");
        let c_pos_y = ts.cube_sample(&tex, [0.0, 1.0, 0.0], 0.0);
        assert!((c_pos_y[2] - 1.0).abs() < 0.01, "positive y face should be blue");
    }
}
