//! WROP - Weave Raster Operations Pipeline
//!
//! Handles the final per-pixel stage of the graphics pipeline:
//! - Depth/stencil testing
//! - Alpha blending (configurable blend factors/ops)
//! - Color write masking
//! - sRGB gamma correction
//! - Logic ops
//!
//! On Weave hardware, WROP maps to dedicated ROP units near the eMRAM
//! framebuffer, consuming ~12% of total GPU power budget.

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
pub enum BlendFactor {
    Zero = 0,
    One = 1,
    SrcColor = 2,
    InvSrcColor = 3,
    SrcAlpha = 4,
    InvSrcAlpha = 5,
    DstAlpha = 6,
    InvDstAlpha = 7,
    DstColor = 8,
    InvDstColor = 9,
    SrcAlphaSaturate = 10,
    BlendFactor = 11,
    InvBlendFactor = 12,
    Src1Color = 13,
    InvSrc1Color = 14,
    Src1Alpha = 15,
    InvSrc1Alpha = 16,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
pub enum BlendOp {
    Add = 0,
    Subtract = 1,
    RevSubtract = 2,
    Min = 3,
    Max = 4,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
pub enum CompareFunc {
    Never = 0,
    Less = 1,
    Equal = 2,
    LessEqual = 3,
    Greater = 4,
    NotEqual = 5,
    GreaterEqual = 6,
    Always = 7,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
pub enum LogicOp {
    Clear = 0,
    And = 1,
    AndReverse = 2,
    Copy = 3,
    AndInverted = 4,
    Noop = 5,
    Xor = 6,
    Or = 7,
    Nor = 8,
    Equiv = 9,
    Invert = 10,
    OrReverse = 11,
    CopyInverted = 12,
    OrInverted = 13,
    Nand = 14,
    Set = 15,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
pub enum StencilOp {
    Keep = 0,
    Zero = 1,
    Replace = 2,
    IncrSat = 3,
    DecrSat = 4,
    Invert = 5,
    Incr = 6,
    Decr = 7,
}

#[derive(Debug, Clone)]
pub struct BlendState {
    pub enabled: bool,
    pub src_color: BlendFactor,
    pub dst_color: BlendFactor,
    pub op_color: BlendOp,
    pub src_alpha: BlendFactor,
    pub dst_alpha: BlendFactor,
    pub op_alpha: BlendOp,
    pub write_r: bool,
    pub write_g: bool,
    pub write_b: bool,
    pub write_a: bool,
    pub blend_factor_r: f32,
    pub blend_factor_g: f32,
    pub blend_factor_b: f32,
    pub blend_factor_a: f32,
}

impl Default for BlendState {
    fn default() -> Self {
        Self {
            enabled: false,
            src_color: BlendFactor::One,
            dst_color: BlendFactor::Zero,
            op_color: BlendOp::Add,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::Zero,
            op_alpha: BlendOp::Add,
            write_r: true,
            write_g: true,
            write_b: true,
            write_a: true,
            blend_factor_r: 1.0,
            blend_factor_g: 1.0,
            blend_factor_b: 1.0,
            blend_factor_a: 1.0,
        }
    }
}

impl BlendState {
    pub fn opaque() -> Self {
        Self::default()
    }

    pub fn alpha_blend() -> Self {
        Self {
            enabled: true,
            src_color: BlendFactor::SrcAlpha,
            dst_color: BlendFactor::InvSrcAlpha,
            op_color: BlendOp::Add,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::InvSrcAlpha,
            op_alpha: BlendOp::Add,
            ..Default::default()
        }
    }

    pub fn additive() -> Self {
        Self {
            enabled: true,
            src_color: BlendFactor::SrcAlpha,
            dst_color: BlendFactor::One,
            op_color: BlendOp::Add,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::One,
            op_alpha: BlendOp::Add,
            ..Default::default()
        }
    }

    pub fn premultiplied() -> Self {
        Self {
            enabled: true,
            src_color: BlendFactor::One,
            dst_color: BlendFactor::InvSrcAlpha,
            op_color: BlendOp::Add,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::InvSrcAlpha,
            op_alpha: BlendOp::Add,
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone)]
pub struct DepthStencilState {
    pub depth_enabled: bool,
    pub depth_write: bool,
    pub depth_func: CompareFunc,
    pub stencil_enabled: bool,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub stencil_ref: u8,
    pub front_fail: StencilOp,
    pub front_depth_fail: StencilOp,
    pub front_pass: StencilOp,
    pub front_func: CompareFunc,
    pub back_fail: StencilOp,
    pub back_depth_fail: StencilOp,
    pub back_pass: StencilOp,
    pub back_func: CompareFunc,
    pub depth_bias: f32,
    pub depth_bias_clamp: f32,
    pub slope_scaled_depth_bias: f32,
}

impl Default for DepthStencilState {
    fn default() -> Self {
        Self {
            depth_enabled: true,
            depth_write: true,
            depth_func: CompareFunc::Less,
            stencil_enabled: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            stencil_ref: 0,
            front_fail: StencilOp::Keep,
            front_depth_fail: StencilOp::Keep,
            front_pass: StencilOp::Keep,
            front_func: CompareFunc::Always,
            back_fail: StencilOp::Keep,
            back_depth_fail: StencilOp::Keep,
            back_pass: StencilOp::Keep,
            back_func: CompareFunc::Always,
            depth_bias: 0.0,
            depth_bias_clamp: 0.0,
            slope_scaled_depth_bias: 0.0,
        }
    }
}

impl DepthStencilState {
    pub fn disabled() -> Self {
        Self {
            depth_enabled: false,
            depth_write: false,
            depth_func: CompareFunc::Always,
            ..Default::default()
        }
    }

    pub fn depth_read_only() -> Self {
        Self {
            depth_enabled: true,
            depth_write: false,
            depth_func: CompareFunc::Less,
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone)]
pub struct RopState {
    pub blend: BlendState,
    pub depth_stencil: DepthStencilState,
    pub logic_op_enabled: bool,
    pub logic_op: LogicOp,
    pub srgb_write: bool,
}

impl Default for RopState {
    fn default() -> Self {
        Self {
            blend: BlendState::default(),
            depth_stencil: DepthStencilState::default(),
            logic_op_enabled: false,
            logic_op: LogicOp::Copy,
            srgb_write: true,
        }
    }
}

#[inline]
fn apply_blend_factor(factor: BlendFactor, src: [f32; 4], dst: [f32; 4], bf: [f32; 4], is_alpha: bool) -> f32 {
    match factor {
        BlendFactor::Zero => 0.0,
        BlendFactor::One => 1.0,
        BlendFactor::SrcColor => src[0],
        BlendFactor::InvSrcColor => 1.0 - src[0],
        BlendFactor::SrcAlpha => src[3],
        BlendFactor::InvSrcAlpha => 1.0 - src[3],
        BlendFactor::DstAlpha => dst[3],
        BlendFactor::InvDstAlpha => 1.0 - dst[3],
        BlendFactor::DstColor => dst[0],
        BlendFactor::InvDstColor => 1.0 - dst[0],
        BlendFactor::SrcAlphaSaturate => {
            if is_alpha { 1.0 } else { src[3].min(1.0 - dst[3]) }
        }
        BlendFactor::BlendFactor => bf[if is_alpha { 3 } else { 0 }],
        BlendFactor::InvBlendFactor => 1.0 - bf[if is_alpha { 3 } else { 0 }],
        _ => 1.0,
    }
}

#[inline]
fn apply_blend_op(op: BlendOp, src: f32, dst: f32) -> f32 {
    match op {
        BlendOp::Add => src + dst,
        BlendOp::Subtract => src - dst,
        BlendOp::RevSubtract => dst - src,
        BlendOp::Min => src.min(dst),
        BlendOp::Max => src.max(dst),
    }
}

#[inline]
fn compare(func: CompareFunc, a: f32, b: f32) -> bool {
    match func {
        CompareFunc::Never => false,
        CompareFunc::Less => a < b,
        CompareFunc::Equal => a == b,
        CompareFunc::LessEqual => a <= b,
        CompareFunc::Greater => a > b,
        CompareFunc::NotEqual => a != b,
        CompareFunc::GreaterEqual => a >= b,
        CompareFunc::Always => true,
    }
}

#[inline]
fn apply_stencil_op(op: StencilOp, current: u8, ref_val: u8) -> u8 {
    match op {
        StencilOp::Keep => current,
        StencilOp::Zero => 0,
        StencilOp::Replace => ref_val,
        StencilOp::IncrSat => current.saturating_add(1),
        StencilOp::DecrSat => current.saturating_sub(1),
        StencilOp::Invert => !current,
        StencilOp::Incr => current.wrapping_add(1),
        StencilOp::Decr => current.wrapping_sub(1),
    }
}

#[inline]
fn apply_logic_op(op: LogicOp, s: u8, d: u8) -> u8 {
    match op {
        LogicOp::Clear => 0,
        LogicOp::And => s & d,
        LogicOp::AndReverse => s & !d,
        LogicOp::Copy => s,
        LogicOp::AndInverted => !s & d,
        LogicOp::Noop => d,
        LogicOp::Xor => s ^ d,
        LogicOp::Or => s | d,
        LogicOp::Nor => !(s | d),
        LogicOp::Equiv => !(s ^ d),
        LogicOp::Invert => !d,
        LogicOp::OrReverse => s | !d,
        LogicOp::CopyInverted => !s,
        LogicOp::OrInverted => !s | d,
        LogicOp::Nand => !(s & d),
        LogicOp::Set => 0xFF,
    }
}

#[inline]
fn linear_to_srgb(linear: f32) -> f32 {
    if linear <= 0.0031308 {
        linear * 12.92
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
#[allow(dead_code)]
fn srgb_to_linear(srgb: f32) -> f32 {
    if srgb <= 0.04045 {
        srgb / 12.92
    } else {
        ((srgb + 0.055) / 1.055).powf(2.4)
    }
}

#[derive(Debug, Clone)]
pub struct FrameBuffer {
    pub width: usize,
    pub height: usize,
    pub color: Vec<[f32; 4]>,
    pub depth: Vec<f32>,
    pub stencil: Vec<u8>,
    pub sample_count: u8,
    pub clear_color: [f32; 4],
    pub clear_depth: f32,
    pub clear_stencil: u8,
}

impl FrameBuffer {
    pub fn new(width: usize, height: usize) -> Self {
        let n = width * height;
        Self {
            width,
            height,
            color: vec![[0.0, 0.0, 0.0, 1.0]; n],
            depth: vec![1.0; n],
            stencil: vec![0; n],
            sample_count: 1,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            clear_depth: 1.0,
            clear_stencil: 0,
        }
    }

    pub fn clear(&mut self) {
        for c in &mut self.color { *c = self.clear_color; }
        for d in &mut self.depth { *d = self.clear_depth; }
        for s in &mut self.stencil { *s = self.clear_stencil; }
    }

    pub fn clear_color_only(&mut self) {
        for c in &mut self.color { *c = self.clear_color; }
    }

    pub fn clear_depth_stencil(&mut self) {
        for d in &mut self.depth { *d = self.clear_depth; }
        for s in &mut self.stencil { *s = self.clear_stencil; }
    }

    #[inline]
    pub fn pixel_index(&self, x: usize, y: usize) -> Option<usize> {
        if x < self.width && y < self.height {
            Some(y * self.width + x)
        } else {
            None
        }
    }

    pub fn to_rgba8(&self, srgb: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.width * self.height * 4);
        for px in &self.color {
            for (_i, c) in px.iter().enumerate().take(3) {
                let v = if srgb { linear_to_srgb(*c) } else { *c };
                out.push((v.clamp(0.0, 1.0) * 255.0) as u8);
            }
            out.push((px[3].clamp(0.0, 1.0) * 255.0) as u8);
        }
        out
    }
}

#[derive(Debug, Clone, Default)]
pub struct RopStats {
    pub pixels_processed: u64,
    pub depth_pass: u64,
    pub depth_fail: u64,
    pub stencil_pass: u64,
    pub stencil_fail: u64,
    pub blend_ops: u64,
}

#[derive(Debug, Clone)]
pub struct RopUnit {
    pub state: RopState,
    pub stats: RopStats,
    pub cycle_count: u64,
}

impl RopUnit {
    pub fn new() -> Self {
        Self {
            state: RopState::default(),
            stats: RopStats::default(),
            cycle_count: 0,
        }
    }

    pub fn reset_stats(&mut self) {
        self.stats = RopStats::default();
        self.cycle_count = 0;
    }

    /// Process a single pixel fragment through the ROP pipeline.
    /// Returns true if the pixel was written (passed all tests).
    pub fn process_pixel(
        &mut self,
        fb: &mut FrameBuffer,
        x: usize,
        y: usize,
        src_color: [f32; 4],
        src_depth: f32,
        front_facing: bool,
    ) -> bool {
        let idx = match fb.pixel_index(x, y) {
            Some(i) => i,
            None => return false,
        };

        self.stats.pixels_processed += 1;
        self.cycle_count += 1;

        let ds = &self.state.depth_stencil;

        let (stencil_fail_op, stencil_depth_fail_op, stencil_pass_op, stencil_func) = if front_facing {
            (ds.front_fail, ds.front_depth_fail, ds.front_pass, ds.front_func)
        } else {
            (ds.back_fail, ds.back_depth_fail, ds.back_pass, ds.back_func)
        };

        if ds.stencil_enabled {
            let cur_stencil = fb.stencil[idx] & ds.stencil_read_mask;
            let ref_masked = ds.stencil_ref & ds.stencil_read_mask;
            let stencil_pass = compare(stencil_func, cur_stencil as f32, ref_masked as f32);
            if !stencil_pass {
                self.stats.stencil_fail += 1;
                fb.stencil[idx] = apply_stencil_op(stencil_fail_op, fb.stencil[idx], ds.stencil_ref) & ds.stencil_write_mask;
                return false;
            }
        }

        if ds.depth_enabled {
            if !compare(ds.depth_func, src_depth, fb.depth[idx]) {
                self.stats.depth_fail += 1;
                if ds.stencil_enabled {
                    fb.stencil[idx] = apply_stencil_op(stencil_depth_fail_op, fb.stencil[idx], ds.stencil_ref) & ds.stencil_write_mask;
                }
                return false;
            }
            self.stats.depth_pass += 1;
        }

        if ds.depth_enabled && ds.depth_write {
            fb.depth[idx] = src_depth;
        }

        if ds.stencil_enabled {
            self.stats.stencil_pass += 1;
            fb.stencil[idx] = apply_stencil_op(stencil_pass_op, fb.stencil[idx], ds.stencil_ref) & ds.stencil_write_mask;
        }

        let dst = fb.color[idx];
        let bf = [self.state.blend.blend_factor_r, self.state.blend.blend_factor_g,
                  self.state.blend.blend_factor_b, self.state.blend.blend_factor_a];

        let mut out_color: [f32; 4] = [0.0; 4];

        if self.state.blend.enabled {
            self.stats.blend_ops += 1;
            self.cycle_count += 2;

            for ch in 0..3 {
                let src = [src_color[ch], src_color[ch], src_color[ch], src_color[3]];
                let dch = [dst[ch], dst[ch], dst[ch], dst[3]];
                let sf = apply_blend_factor(self.state.blend.src_color, src, dch, bf, false);
                let df = apply_blend_factor(self.state.blend.dst_color, src, dch, bf, false);
                out_color[ch] = apply_blend_op(self.state.blend.op_color,
                                               src_color[ch] * sf, dst[ch] * df);
            }
            let sf_a = apply_blend_factor(self.state.blend.src_alpha, src_color, dst, bf, true);
            let df_a = apply_blend_factor(self.state.blend.dst_alpha, src_color, dst, bf, true);
            out_color[3] = apply_blend_op(self.state.blend.op_alpha,
                                          src_color[3] * sf_a, dst[3] * df_a);
        } else {
            out_color = src_color;
        }

        let b = &self.state.blend;
        if b.write_r { fb.color[idx][0] = out_color[0].clamp(0.0, 1.0); }
        if b.write_g { fb.color[idx][1] = out_color[1].clamp(0.0, 1.0); }
        if b.write_b { fb.color[idx][2] = out_color[2].clamp(0.0, 1.0); }
        if b.write_a { fb.color[idx][3] = out_color[3].clamp(0.0, 1.0); }

        if self.state.logic_op_enabled {
            let mut out = fb.color[idx];
            for ch in 0..4 {
                let s = (out[ch].clamp(0.0, 1.0) * 255.0) as u8;
                let d = (dst[ch].clamp(0.0, 1.0) * 255.0) as u8;
                out[ch] = apply_logic_op(self.state.logic_op, s, d) as f32 / 255.0;
            }
            fb.color[idx] = out;
        }

        true
    }

    /// Process a full tile (8x8 pixel block) at once.
    pub fn process_tile(
        &mut self,
        fb: &mut FrameBuffer,
        start_x: usize,
        start_y: usize,
        tile_w: usize,
        tile_h: usize,
        src_colors: &[[f32; 4]],
        src_depths: &[f32],
        front_facing: bool,
    ) -> usize {
        let mut written = 0;
        let mut si = 0;
        for dy in 0..tile_h {
            for dx in 0..tile_w {
                let x = start_x + dx;
                let y = start_y + dy;
                if si < src_colors.len() && si < src_depths.len() {
                    if self.process_pixel(fb, x, y, src_colors[si], src_depths[si], front_facing) {
                        written += 1;
                    }
                    si += 1;
                }
            }
        }
        written
    }

    /// Resolve MSAA - for now just takes sample 0 (placeholder).
    pub fn resolve_msaa(&self, fb: &FrameBuffer) -> Vec<[f32; 4]> {
        fb.color.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_depth_test_less_passes() {
        let mut fb = FrameBuffer::new(4, 4);
        fb.depth[5] = 0.8;
        let mut rop = RopUnit::new();
        let written = rop.process_pixel(&mut fb, 1, 1, [1.0, 0.0, 0.0, 1.0], 0.5, true);
        assert!(written);
        assert!((fb.depth[5] - 0.5).abs() < 0.001);
        assert_eq!(fb.color[5][0], 1.0);
    }

    #[test]
    fn test_depth_test_less_fails() {
        let mut fb = FrameBuffer::new(4, 4);
        fb.depth[5] = 0.3;
        let mut rop = RopUnit::new();
        let written = rop.process_pixel(&mut fb, 1, 1, [1.0, 0.0, 0.0, 1.0], 0.5, true);
        assert!(!written);
        assert_eq!(fb.color[5][0], 0.0);
    }

    #[test]
    fn test_depth_disabled() {
        let mut fb = FrameBuffer::new(4, 4);
        fb.depth[0] = 0.1;
        let mut rop = RopUnit::new();
        rop.state.depth_stencil.depth_enabled = false;
        let written = rop.process_pixel(&mut fb, 0, 0, [0.0, 1.0, 0.0, 1.0], 0.9, true);
        assert!(written);
        assert!((fb.depth[0] - 0.1).abs() < 0.001);
    }

    #[test]
    fn test_alpha_blend() {
        let mut fb = FrameBuffer::new(4, 4);
        fb.color[0] = [0.0, 0.0, 1.0, 1.0];
        let mut rop = RopUnit::new();
        rop.state.blend = BlendState::alpha_blend();
        rop.state.depth_stencil.depth_enabled = false;
        let written = rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 0.5], 0.5, true);
        assert!(written);
        assert!((fb.color[0][0] - 0.5).abs() < 0.01);
        assert!((fb.color[0][2] - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_additive_blend() {
        let mut fb = FrameBuffer::new(4, 4);
        fb.color[0] = [0.2, 0.3, 0.4, 1.0];
        let mut rop = RopUnit::new();
        rop.state.blend = BlendState::additive();
        rop.state.depth_stencil.depth_enabled = false;
        rop.process_pixel(&mut fb, 0, 0, [0.1, 0.2, 0.3, 0.5], 0.5, true);
        assert!(fb.color[0][0] > 0.2);
    }

    #[test]
    fn test_color_write_mask() {
        let mut fb = FrameBuffer::new(4, 4);
        let mut rop = RopUnit::new();
        rop.state.depth_stencil.depth_enabled = false;
        rop.state.blend.write_g = false;
        rop.state.blend.write_b = false;
        rop.state.blend.write_a = false;
        let orig_g = fb.color[0][1];
        let orig_b = fb.color[0][2];
        let orig_a = fb.color[0][3];
        rop.process_pixel(&mut fb, 0, 0, [1.0, 1.0, 1.0, 0.5], 0.5, true);
        assert!((fb.color[0][0] - 1.0).abs() < 0.001);
        assert!((fb.color[0][1] - orig_g).abs() < 0.001);
        assert!((fb.color[0][2] - orig_b).abs() < 0.001);
        assert!((fb.color[0][3] - orig_a).abs() < 0.001);
    }

    #[test]
    fn test_srgb_conversion() {
        let linear = 0.5;
        let srgb = linear_to_srgb(linear);
        let back = srgb_to_linear(srgb);
        assert!((back - linear).abs() < 0.01);
    }

    #[test]
    fn test_framebuffer_clear() {
        let mut fb = FrameBuffer::new(8, 8);
        fb.clear_color = [1.0, 0.0, 0.0, 1.0];
        fb.clear();
        assert!((fb.color[0][0] - 1.0).abs() < 0.001);
        assert!((fb.depth[0] - 1.0).abs() < 0.001);
        assert_eq!(fb.stencil[0], 0);
    }

    #[test]
    fn test_depth_read_only() {
        let mut fb = FrameBuffer::new(4, 4);
        fb.depth[0] = 0.3;
        let mut rop = RopUnit::new();
        rop.state.depth_stencil = DepthStencilState::depth_read_only();
        let written = rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.5, true);
        assert!(!written);
        assert!((fb.depth[0] - 0.3).abs() < 0.001);
    }

    #[test]
    fn test_tile_processing() {
        let mut fb = FrameBuffer::new(16, 16);
        let mut rop = RopUnit::new();
        rop.state.depth_stencil.depth_enabled = false;
        let tile_size = 8;
        let n = tile_size * tile_size;
        let colors = vec![[0.5, 0.5, 0.5, 1.0]; n];
        let depths = vec![0.5; n];
        let written = rop.process_tile(&mut fb, 0, 0, tile_size, tile_size, &colors, &depths, true);
        assert_eq!(written, n);
    }

    #[test]
    fn depth_stencil_test() {
        let mut fb = FrameBuffer::new(4, 4);
        fb.depth[0] = 0.5;
        fb.stencil[0] = 0;

        let mut rop = RopUnit::new();
        rop.state.depth_stencil.depth_enabled = true;
        rop.state.depth_stencil.depth_write = true;
        rop.state.depth_stencil.depth_func = CompareFunc::Less;
        rop.state.depth_stencil.stencil_enabled = true;
        rop.state.depth_stencil.stencil_ref = 1;
        rop.state.depth_stencil.stencil_read_mask = 0xFF;
        rop.state.depth_stencil.stencil_write_mask = 0xFF;
        rop.state.depth_stencil.front_func = CompareFunc::Always;
        rop.state.depth_stencil.front_pass = StencilOp::Replace;
        rop.state.depth_stencil.front_fail = StencilOp::Keep;
        rop.state.depth_stencil.front_depth_fail = StencilOp::Keep;

        let written = rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.3, true);
        assert!(written);
        assert!((fb.depth[0] - 0.3).abs() < 0.001);
        assert_eq!(fb.stencil[0], 1);
    }

    #[test]
    fn stencil_op_test() {
        let mut fb = FrameBuffer::new(4, 4);
        fb.stencil[0] = 5;

        let mut rop = RopUnit::new();
        rop.state.depth_stencil.depth_enabled = false;
        rop.state.depth_stencil.stencil_enabled = true;
        rop.state.depth_stencil.stencil_ref = 3;
        rop.state.depth_stencil.stencil_read_mask = 0xFF;
        rop.state.depth_stencil.stencil_write_mask = 0xFF;
        rop.state.depth_stencil.front_func = CompareFunc::Always;
        rop.state.depth_stencil.front_pass = StencilOp::Incr;
        rop.state.depth_stencil.front_fail = StencilOp::Keep;
        rop.state.depth_stencil.front_depth_fail = StencilOp::Keep;

        let _ = rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.5, true);
        assert_eq!(fb.stencil[0], 6);

        rop.state.depth_stencil.front_pass = StencilOp::Decr;
        let _ = rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.5, true);
        assert_eq!(fb.stencil[0], 5);

        rop.state.depth_stencil.front_pass = StencilOp::Zero;
        let _ = rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.5, true);
        assert_eq!(fb.stencil[0], 0);

        rop.state.depth_stencil.front_pass = StencilOp::Replace;
        rop.state.depth_stencil.stencil_ref = 7;
        let _ = rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.5, true);
        assert_eq!(fb.stencil[0], 7);

        rop.state.depth_stencil.front_pass = StencilOp::Invert;
        let _ = rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.5, true);
        assert_eq!(fb.stencil[0], !7);

        rop.state.depth_stencil.stencil_ref = 10;
        rop.state.depth_stencil.front_pass = StencilOp::IncrSat;
        fb.stencil[0] = 254;
        let _ = rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.5, true);
        assert_eq!(fb.stencil[0], 255);
        let _ = rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.5, true);
        assert_eq!(fb.stencil[0], 255);

        rop.state.depth_stencil.front_pass = StencilOp::DecrSat;
        fb.stencil[0] = 1;
        let _ = rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.5, true);
        assert_eq!(fb.stencil[0], 0);
        let _ = rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.5, true);
        assert_eq!(fb.stencil[0], 0);
    }

    #[test]
    fn test_stencil_back_face() {
        let mut fb = FrameBuffer::new(4, 4);
        fb.stencil[0] = 0;

        let mut rop = RopUnit::new();
        rop.state.depth_stencil.depth_enabled = false;
        rop.state.depth_stencil.stencil_enabled = true;
        rop.state.depth_stencil.stencil_ref = 0;
        rop.state.depth_stencil.stencil_read_mask = 0xFF;
        rop.state.depth_stencil.stencil_write_mask = 0xFF;
        rop.state.depth_stencil.front_func = CompareFunc::Always;
        rop.state.depth_stencil.front_pass = StencilOp::Incr;
        rop.state.depth_stencil.back_func = CompareFunc::Always;
        rop.state.depth_stencil.back_pass = StencilOp::Decr;

        let _ = rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.5, true);
        assert_eq!(fb.stencil[0], 1);

        let _ = rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.5, false);
        assert_eq!(fb.stencil[0], 0);
    }

    #[test]
    fn test_depth_compare_funcs() {
        let mut fb = FrameBuffer::new(4, 4);
        fb.depth[0] = 0.5;

        let mut rop = RopUnit::new();
        rop.state.depth_stencil.depth_enabled = true;
        rop.state.depth_stencil.stencil_enabled = false;

        rop.state.depth_stencil.depth_func = CompareFunc::Never;
        assert!(!rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.3, true));

        rop.state.depth_stencil.depth_func = CompareFunc::Always;
        fb.depth[0] = 0.5;
        assert!(rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.9, true));

        rop.state.depth_stencil.depth_func = CompareFunc::Equal;
        fb.depth[0] = 0.5;
        assert!(rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.5, true));

        rop.state.depth_stencil.depth_func = CompareFunc::NotEqual;
        fb.depth[0] = 0.5;
        assert!(rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.3, true));

        rop.state.depth_stencil.depth_func = CompareFunc::GreaterEqual;
        fb.depth[0] = 0.5;
        assert!(rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.5, true));
        fb.depth[0] = 0.5;
        assert!(rop.process_pixel(&mut fb, 0, 0, [1.0, 0.0, 0.0, 1.0], 0.7, true));
    }
}
