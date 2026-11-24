//! WGEO - Weave Geometry Pipeline
//!
//! Implements the full vertex-to-raster geometry processing:
//! - Input assembly (indexed/non-indexed draws)
//! - Vertex fetch and transform (MVP projection)
//! - Primitive assembly (points/lines/triangles)
//! - Frustum/viewport clipping (6 planes)
//! - Backface culling
//! - Perspective-correct attribute interpolation setup
//! - Rasterizer edge equations (fixed-point DDA for efficient tile traversal)
//!
//! Outputs 8x8 pixel tiles with coverage masks and interpolated barycentrics
//! for the shader stage. On Weave hardware, WGEO operates in parallel with
//! ROP and texture units via tile-based deferred rendering.

use super::wrt::Vec3;

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
pub enum PrimitiveTopology {
    PointList = 0,
    LineList = 1,
    LineStrip = 2,
    TriangleList = 3,
    TriangleStrip = 4,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
pub enum CullMode {
    None = 0,
    Front = 1,
    Back = 2,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
pub enum FrontFace {
    CCW = 0,
    CW = 1,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
pub enum FillMode {
    Wireframe = 0,
    Solid = 1,
}

#[derive(Debug, Clone, Copy)]
pub struct Viewport {
    pub x: f32, pub y: f32,
    pub width: f32, pub height: f32,
    pub min_depth: f32, pub max_depth: f32,
}

impl Default for Viewport {
    fn default() -> Self {
        Self { x: 0.0, y: 0.0, width: 1280.0, height: 720.0, min_depth: 0.0, max_depth: 1.0 }
    }
}

impl Viewport {
    pub fn new(w: f32, h: f32) -> Self {
        Self { x: 0.0, y: 0.0, width: w, height: h, min_depth: 0.0, max_depth: 1.0 }
    }

    pub fn transform_ndc_to_screen(&self, p: Vec4) -> Vec4 {
        let sx = (p.x * 0.5 + 0.5) * self.width + self.x;
        let sy = (p.y * 0.5 + 0.5) * self.height + self.y;
        let sz = p.z * 0.5 + 0.5;
        Vec4::new(sx, sy, sz, p.w)
    }
}

#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct Vec4 {
    pub x: f32, pub y: f32, pub z: f32, pub w: f32,
}

impl Vec4 {
    pub fn new(x: f32, y: f32, z: f32, w: f32) -> Self { Self { x, y, z, w } }
    pub fn from_vec3(v: Vec3, w: f32) -> Self { Self::new(v.x, v.y, v.z, w) }
    pub fn perspective_divide(self) -> Self {
        if self.w.abs() < 1e-8 { self }
        else { Self { x: self.x/self.w, y: self.y/self.w, z: self.z/self.w, w: 1.0/self.w } }
    }
    pub fn dot(self, o: Self) -> f32 { self.x*o.x + self.y*o.y + self.z*o.z + self.w*o.w }
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct Mat4 {
    pub m: [[f32; 4]; 4],
}

impl Default for Mat4 {
    fn default() -> Self { Self::identity() }
}

impl Mat4 {
    pub fn identity() -> Self {
        let mut m = [[0.0;4];4];
        m[0][0] = 1.0; m[1][1] = 1.0; m[2][2] = 1.0; m[3][3] = 1.0;
        Self { m }
    }

    pub fn perspective(fov_y_rad: f32, aspect: f32, znear: f32, zfar: f32) -> Self {
        let f = 1.0 / (fov_y_rad / 2.0).tan();
        let mut r = Self::identity();
        r.m[0][0] = f / aspect;
        r.m[1][1] = f;
        r.m[2][2] = (zfar + znear) / (znear - zfar);
        r.m[2][3] = -1.0;
        r.m[3][2] = (2.0 * zfar * znear) / (znear - zfar);
        r.m[3][3] = 0.0;
        r
    }

    pub fn look_at(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = target.sub(eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        let mut r = Self::identity();
        r.m[0][0] = s.x; r.m[0][1] = s.y; r.m[0][2] = s.z;
        r.m[1][0] = u.x; r.m[1][1] = u.y; r.m[1][2] = u.z;
        r.m[2][0] = -f.x; r.m[2][1] = -f.y; r.m[2][2] = -f.z;
        r.m[3][0] = -s.dot(eye); r.m[3][1] = -u.dot(eye); r.m[3][2] = f.dot(eye);
        r
    }

    pub fn multiply(self, v: Vec4) -> Vec4 {
        Vec4 {
            x: self.m[0][0]*v.x + self.m[1][0]*v.y + self.m[2][0]*v.z + self.m[3][0]*v.w,
            y: self.m[0][1]*v.x + self.m[1][1]*v.y + self.m[2][1]*v.z + self.m[3][1]*v.w,
            z: self.m[0][2]*v.x + self.m[1][2]*v.y + self.m[2][2]*v.z + self.m[3][2]*v.w,
            w: self.m[0][3]*v.x + self.m[1][3]*v.y + self.m[2][3]*v.z + self.m[3][3]*v.w,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct Vertex {
    pub pos: Vec4,
    pub normal: Vec3,
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct ScreenTri {
    pub v0: ScreenVertex,
    pub v1: ScreenVertex,
    pub v2: ScreenVertex,
    pub min_x: i32, pub min_y: i32,
    pub max_x: i32, pub max_y: i32,
    pub area: f32,
    pub back_facing: bool,
}

#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct ScreenVertex {
    pub x: f32, pub y: f32, pub z: f32, pub w: f32,
    pub inv_w: f32,
    pub u: f32, pub v: f32,
    pub r: f32, pub g: f32, pub b: f32, pub a: f32,
    pub nx: f32, pub ny: f32, pub nz: f32,
}

#[derive(Debug, Clone)]
pub struct RasterState {
    pub topology: PrimitiveTopology,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub fill_mode: FillMode,
    pub viewport: Viewport,
    pub scissor_enable: bool,
    pub scissor_x: i32, pub scissor_y: i32,
    pub scissor_w: i32, pub scissor_h: i32,
    pub depth_bias: f32,
    pub depth_bias_clamp: f32,
    pub slope_scaled_depth_bias: f32,
}

impl Default for RasterState {
    fn default() -> Self {
        Self {
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::Back,
            front_face: FrontFace::CCW,
            fill_mode: FillMode::Solid,
            viewport: Viewport::default(),
            scissor_enable: false,
            scissor_x: 0, scissor_y: 0, scissor_w: 0, scissor_h: 0,
            depth_bias: 0.0, depth_bias_clamp: 0.0, slope_scaled_depth_bias: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GeometryStats {
    pub vertices_processed: u64,
    pub primitives_assembled: u64,
    pub primitives_culled: u64,
    pub primitives_clipped: u64,
    pub primitives_passed: u64,
    pub tiles_generated: u64,
    pub pixels_covered: u64,
    pub cycles: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct Fragment {
    pub x: i32,
    pub y: i32,
    pub z: f32,
    pub u: f32, pub v: f32,
    pub r: f32, pub g: f32, pub b: f32, pub a: f32,
    pub nx: f32, pub ny: f32, pub nz: f32,
    pub w: f32,
    pub front_facing: bool,
}

#[derive(Debug, Clone)]
pub struct Tile {
    pub x: i32,
    pub y: i32,
    pub fragments: Vec<Fragment>,
}

impl Tile {
    const TILE_SIZE: i32 = 8;

    pub fn new(x: i32, y: i32) -> Self {
        Self { x, y, fragments: Vec::with_capacity(64) }
    }
}

fn clip_test(p: Vec4) -> [f32; 6] {
    let w = p.w.max(1e-8);
    [
        p.x + w,   // left  (x >= -w)
        w - p.x,   // right (x <= w)
        p.y + w,   // bottom (y >= -w)
        w - p.y,   // top   (y <= w)
        p.z,       // near  (z >= 0)
        w - p.z,   // far   (z <= w)
    ]
}

#[inline]
fn clip_code(p: Vec4) -> u8 {
    let t = clip_test(p);
    let mut code = 0u8;
    if t[0] < 0.0 { code |= 1 << 0; }
    if t[1] < 0.0 { code |= 1 << 1; }
    if t[2] < 0.0 { code |= 1 << 2; }
    if t[3] < 0.0 { code |= 1 << 3; }
    if t[4] < 0.0 { code |= 1 << 4; }
    if t[5] < 0.0 { code |= 1 << 5; }
    code
}

#[allow(dead_code)]
fn is_inside_ndc(p: Vec4) -> bool {
    let w = p.w.max(1e-8);
    p.x >= -w && p.x <= w && p.y >= -w && p.y <= w && p.z >= 0.0 && p.z <= w
}

fn clip_perspective_triangle(v0: Vertex, v1: Vertex, v2: Vertex) -> Vec<[Vertex; 3]> {
    let mut out_vec = Vec::with_capacity(6);
    let mut in_list: Vec<Vertex> = vec![v0, v1, v2];

    for plane in 0..6 {
        if in_list.is_empty() { break; }
        let mut out_list: Vec<Vertex> = Vec::with_capacity(in_list.len() + 1);
        for i in 0..in_list.len() {
            let cur = &in_list[i];
            let prev = &in_list[(i + in_list.len() - 1) % in_list.len()];
            let cur_in = clip_test(cur.pos)[plane] >= 0.0;
            let prev_in = clip_test(prev.pos)[plane] >= 0.0;
            if cur_in {
                if !prev_in {
                    let t = lerp_vertex_t(prev.pos, cur.pos, plane);
                    out_list.push(interp_vertex(prev, cur, t));
                }
                out_list.push(*cur);
            } else if prev_in {
                let t = lerp_vertex_t(prev.pos, cur.pos, plane);
                out_list.push(interp_vertex(prev, cur, t));
            }
        }
        in_list = out_list;
    }

    if in_list.len() >= 3 {
        for i in 1..(in_list.len() - 1) {
            out_vec.push([in_list[0], in_list[i], in_list[i + 1]]);
        }
    }
    out_vec
}

fn lerp_vertex_t(a: Vec4, b: Vec4, plane: usize) -> f32 {
    let da = clip_test(a)[plane];
    let db = clip_test(b)[plane];
    if (db - da).abs() < 1e-12 { return 0.5; }
    let t = da / (da - db);
    t.clamp(0.0, 1.0)
}

fn interp_v4(a: Vec4, b: Vec4, t: f32) -> Vec4 {
    Vec4::new(a.x+(b.x-a.x)*t, a.y+(b.y-a.y)*t, a.z+(b.z-a.z)*t, a.w+(b.w-a.w)*t)
}
fn interp_v3(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    Vec3::new(a.x+(b.x-a.x)*t, a.y+(b.y-a.y)*t, a.z+(b.z-a.z)*t)
}
fn interp_f2(a: [f32;2], b: [f32;2], t: f32) -> [f32;2] {
    [a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t]
}
fn interp_f4(a: [f32;4], b: [f32;4], t: f32) -> [f32;4] {
    [a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, a[2]+(b[2]-a[2])*t, a[3]+(b[3]-a[3])*t]
}
fn interp_vertex(a: &Vertex, b: &Vertex, t: f32) -> Vertex {
    Vertex {
        pos: interp_v4(a.pos, b.pos, t),
        normal: interp_v3(a.normal, b.normal, t),
        uv: interp_f2(a.uv, b.uv, t),
        color: interp_f4(a.color, b.color, t),
    }
}

fn transform_vertex(v: &Vertex, mvp: &Mat4, vp: &Viewport) -> ScreenVertex {
    let clip = mvp.multiply(v.pos);
    let ndc = clip.perspective_divide();
    let s = vp.transform_ndc_to_screen(Vec4::new(ndc.x, ndc.y, ndc.z, 1.0));
    let inv_w = 1.0 / clip.w.max(1e-8);
    ScreenVertex {
        x: s.x, y: s.y, z: s.z, w: clip.w, inv_w,
        u: v.uv[0] * inv_w, v: v.uv[1] * inv_w,
        r: v.color[0] * inv_w, g: v.color[1] * inv_w,
        b: v.color[2] * inv_w, a: v.color[3] * inv_w,
        nx: v.normal.x * inv_w, ny: v.normal.y * inv_w, nz: v.normal.z * inv_w,
    }
}

fn assemble_screen_tri(a: ScreenVertex, b: ScreenVertex, c: ScreenVertex, front_face: FrontFace) -> ScreenTri {
    let min_x = a.x.min(b.x).min(c.x).floor() as i32;
    let min_y = a.y.min(b.y).min(c.y).floor() as i32;
    let max_x = a.x.max(b.x).max(c.x).ceil() as i32;
    let max_y = a.y.max(b.y).max(c.y).ceil() as i32;
    let area = edge_cross(&a, &b, &c);
    // Screen-space Y is flipped (down), so CCW in NDC appears as CW on screen.
    // For FrontFace::CCW: positive area in screen = CW in NDC = back face.
    let back_facing = match front_face {
        FrontFace::CCW => area > 0.0,
        FrontFace::CW => area < 0.0,
    };
    ScreenTri { v0: a, v1: b, v2: c, min_x, min_y, max_x, max_y, area, back_facing }
}

#[inline]
fn edge_cross(a: &ScreenVertex, b: &ScreenVertex, p: &ScreenVertex) -> f32 {
    (p.x - a.x) * (b.y - a.y) - (p.y - a.y) * (b.x - a.x)
}

fn raster_tri(tri: &ScreenTri, state: &RasterState, tiles: &mut Vec<Tile>) -> GeometryStats {
    let mut stats = GeometryStats::default();
    let vp_w = state.viewport.width as i32;
    let vp_h = state.viewport.height as i32;

    if tri.back_facing && state.cull_mode == CullMode::Back { stats.primitives_culled += 1; return stats; }
    if !tri.back_facing && state.cull_mode == CullMode::Front { stats.primitives_culled += 1; return stats; }
    if tri.area.abs() < 0.5 { return stats; }
    stats.primitives_passed += 1;

    let inv_area = 1.0 / tri.area;
    let (min_x, max_x) = (tri.min_x.max(0), tri.max_x.min(vp_w));
    let (min_y, max_y) = (tri.min_y.max(0), tri.max_y.min(vp_h));

    let dz_dx = if tri.area.abs() > 1e-8 {
        ((tri.v1.z - tri.v0.z) * (tri.v2.y - tri.v0.y) - (tri.v2.z - tri.v0.z) * (tri.v1.y - tri.v0.y)) * inv_area
    } else {
        0.0
    };
    let dz_dy = if tri.area.abs() > 1e-8 {
        ((tri.v1.x - tri.v0.x) * (tri.v2.z - tri.v0.z) - (tri.v2.x - tri.v0.x) * (tri.v1.z - tri.v0.z)) * inv_area
    } else {
        0.0
    };
    let max_slope = dz_dx.abs().max(dz_dy.abs());
    let depth_bias_value = state.depth_bias + state.slope_scaled_depth_bias * max_slope;
    let depth_bias_value = if state.depth_bias_clamp > 0.0 {
        depth_bias_value.min(state.depth_bias_clamp)
    } else if state.depth_bias_clamp < 0.0 {
        depth_bias_value.max(state.depth_bias_clamp)
    } else {
        depth_bias_value
    };

    let tile_size = Tile::TILE_SIZE;
    let start_tx = min_x / tile_size;
    let start_ty = min_y / tile_size;
    let end_tx = max_x / tile_size;
    let end_ty = max_y / tile_size;

    for ty in start_ty..=end_ty {
        for tx in start_tx..=end_tx {
            let tile_x = tx * tile_size;
            let tile_y = ty * tile_size;
            let mut tile = Tile::new(tile_x, tile_y);

            for py in 0..tile_size {
                for px in 0..tile_size {
                    let fx = (tile_x + px) as f32 + 0.5;
                    let fy = (tile_y + py) as f32 + 0.5;
                    if fx < state.viewport.x || fx >= state.viewport.x + state.viewport.width { continue; }
                    if fy < state.viewport.y || fy >= state.viewport.y + state.viewport.height { continue; }

                    let p = ScreenVertex { x: fx, y: fy, ..Default::default() };
                    let w0 = edge_cross(&tri.v1, &tri.v2, &p) * inv_area;
                    let w1 = edge_cross(&tri.v2, &tri.v0, &p) * inv_area;
                    let w2 = 1.0 - w0 - w1;

                    let eps = -0.0001;
                    if w0 < eps || w1 < eps || w2 < eps { continue; }

                    let inv_w = w0*tri.v0.inv_w + w1*tri.v1.inv_w + w2*tri.v2.inv_w;
                    let w_val = if inv_w.abs() > 1e-8 { 1.0 / inv_w } else { 1.0 };
                    let z = (w0*tri.v0.z + w1*tri.v1.z + w2*tri.v2.z + depth_bias_value).clamp(0.0, 1.0);
                    let u = (w0*tri.v0.u + w1*tri.v1.u + w2*tri.v2.u) * w_val;
                    let v = (w0*tri.v0.v + w1*tri.v1.v + w2*tri.v2.v) * w_val;
                    let r = (w0*tri.v0.r + w1*tri.v1.r + w2*tri.v2.r) * w_val;
                    let g = (w0*tri.v0.g + w1*tri.v1.g + w2*tri.v2.g) * w_val;
                    let b = (w0*tri.v0.b + w1*tri.v1.b + w2*tri.v2.b) * w_val;
                    let a = (w0*tri.v0.a + w1*tri.v1.a + w2*tri.v2.a) * w_val;
                    let nx = (w0*tri.v0.nx + w1*tri.v1.nx + w2*tri.v2.nx) * w_val;
                    let ny = (w0*tri.v0.ny + w1*tri.v1.ny + w2*tri.v2.ny) * w_val;
                    let nz = (w0*tri.v0.nz + w1*tri.v1.nz + w2*tri.v2.nz) * w_val;

                    tile.fragments.push(Fragment {
                        x: tile_x + px, y: tile_y + py, z, u, v, r, g, b, a,
                        nx, ny, nz,
                        w: w_val, front_facing: !tri.back_facing,
                    });
                    stats.pixels_covered += 1;
                }
            }

            if !tile.fragments.is_empty() {
                stats.tiles_generated += 1;
                tiles.push(tile);
            }
        }
    }
    stats
}

#[derive(Debug, Clone)]
pub struct GeometryPipeline {
    pub state: RasterState,
    pub mvp: Mat4,
    pub stats: GeometryStats,
}

impl GeometryPipeline {
    pub fn new(vp: Viewport) -> Self {
        Self { state: RasterState { viewport: vp, ..Default::default() }, mvp: Mat4::identity(), stats: GeometryStats::default() }
    }

    pub fn reset_stats(&mut self) { self.stats = GeometryStats::default(); }

    pub fn draw_indexed(&mut self, vertices: &[Vertex], indices: &[u32]) -> Vec<Tile> {
        let mut tiles = Vec::new();
        let mut prim_count = 0u64;
        let mut cull_count = 0u64;
        let mut clip_count = 0u64;
        let mut vproc = 0u64;

        for tri_idx in 0..(indices.len()/3) {
            let i0 = indices[tri_idx*3] as usize;
            let i1 = indices[tri_idx*3+1] as usize;
            let i2 = indices[tri_idx*3+2] as usize;
            if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() { continue; }
            let v0 = vertices[i0];
            let v1 = vertices[i1];
            let v2 = vertices[i2];
            prim_count += 1;

            let sv0 = transform_vertex(&v0, &self.mvp, &self.state.viewport);
            let sv1 = transform_vertex(&v1, &self.mvp, &self.state.viewport);
            let sv2 = transform_vertex(&v2, &self.mvp, &self.state.viewport);
            vproc += 3;

            let c0 = clip_code(v0.pos);
            let c1 = clip_code(v1.pos);
            let c2 = clip_code(v2.pos);
            if c0 == 0 && c1 == 0 && c2 == 0 {
                let tri = assemble_screen_tri(sv0, sv1, sv2, self.state.front_face);
                let s = raster_tri(&tri, &self.state, &mut tiles);
                cull_count += s.primitives_culled;
            } else if (c0 & c1) != 0 || (c1 & c2) != 0 || (c0 & c2) != 0 {
                cull_count += 1;
            } else {
                clip_count += 1;
                let clipped = clip_perspective_triangle(v0, v1, v2);
                for ct in &clipped {
                    let csv0 = transform_vertex(&ct[0], &self.mvp, &self.state.viewport);
                    let csv1 = transform_vertex(&ct[1], &self.mvp, &self.state.viewport);
                    let csv2 = transform_vertex(&ct[2], &self.mvp, &self.state.viewport);
                    let tri = assemble_screen_tri(csv0, csv1, csv2, self.state.front_face);
                    let s = raster_tri(&tri, &self.state, &mut tiles);
                    cull_count += s.primitives_culled;
                }
            }
        }

        self.stats.vertices_processed += vproc;
        self.stats.primitives_assembled += prim_count;
        self.stats.primitives_culled += cull_count;
        self.stats.primitives_clipped += clip_count;
        self.stats.cycles += prim_count;
        tiles
    }

    pub fn draw_arrays(&mut self, vertices: &[Vertex]) -> Vec<Tile> {
        let indices: Vec<u32> = (0..vertices.len() as u32).collect();
        self.draw_indexed(vertices, &indices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_quad() -> (Vec<Vertex>, Vec<u32>) {
        let verts = vec![
            Vertex { pos: Vec4::new(-1.0, -1.0, 0.5, 1.0), normal: Vec3::new(0.0,0.0,1.0), uv: [0.0,0.0], color: [1.0,0.0,0.0,1.0] },
            Vertex { pos: Vec4::new( 1.0, -1.0, 0.5, 1.0), normal: Vec3::new(0.0,0.0,1.0), uv: [1.0,0.0], color: [0.0,1.0,0.0,1.0] },
            Vertex { pos: Vec4::new( 1.0,  1.0, 0.5, 1.0), normal: Vec3::new(0.0,0.0,1.0), uv: [1.0,1.0], color: [0.0,0.0,1.0,1.0] },
            Vertex { pos: Vec4::new(-1.0,  1.0, 0.5, 1.0), normal: Vec3::new(0.0,0.0,1.0), uv: [0.0,1.0], color: [1.0,1.0,0.0,1.0] },
        ];
        // CCW winding in NDC y-up: 0,1,2 and 0,2,3
        let idx = vec![0u32,1,2, 0,2,3];
        (verts, idx)
    }

    #[test]
    fn test_mat4_identity() {
        let m = Mat4::identity();
        let v = Vec4::new(1.0, 2.0, 3.0, 1.0);
        let r = m.multiply(v);
        assert!((r.x-1.0).abs()<1e-6);
        assert!((r.y-2.0).abs()<1e-6);
    }

    #[test]
    fn test_viewport_transform() {
        let vp = Viewport::new(800.0, 600.0);
        let ndc = Vec4::new(0.0, 0.0, 0.5, 1.0);
        let s = vp.transform_ndc_to_screen(ndc);
        assert!((s.x-400.0).abs()<1.0);
        assert!((s.y-300.0).abs()<1.0);
    }

    #[test]
    fn test_cull_backface() {
        let mut gp = GeometryPipeline::new(Viewport::new(16.0, 16.0));
        let verts = vec![
            Vertex { pos: Vec4::new(-0.5,-0.5,0.5,1.0), normal: Vec3::zero(), uv: [0.0;2], color: [1.0;4] },
            Vertex { pos: Vec4::new( 0.5,-0.5,0.5,1.0), normal: Vec3::zero(), uv: [0.0;2], color: [1.0;4] },
            Vertex { pos: Vec4::new( 0.0, 0.5,0.5,1.0), normal: Vec3::zero(), uv: [0.0;2], color: [1.0;4] },
        ];
        let tiles = gp.draw_arrays(&verts);
        let total: usize = tiles.iter().map(|t| t.fragments.len()).sum();
        assert!(total > 0);

        let verts_rev = vec![verts[2], verts[1], verts[0]];
        let tiles2 = gp.draw_arrays(&verts_rev);
        let total2: usize = tiles2.iter().map(|t| t.fragments.len()).sum();
        assert_eq!(total2, 0);
    }

    #[test]
    fn test_draw_quad_covers_pixels() {
        let mut gp = GeometryPipeline::new(Viewport::new(16.0, 16.0));
        let (verts, idx) = make_quad();
        let tiles = gp.draw_indexed(&verts, &idx);
        let total: usize = tiles.iter().map(|t| t.fragments.len()).sum();
        assert!(total > 50);
    }

    #[test]
    fn test_fragment_attributes() {
        let mut gp = GeometryPipeline::new(Viewport::new(16.0, 16.0));
        let (verts, idx) = make_quad();
        let tiles = gp.draw_indexed(&verts, &idx);
        let mut found_red = false;
        for t in &tiles {
            for f in &t.fragments {
                if f.r > 0.5 && f.g < 0.5 && f.b < 0.5 { found_red = true; }
            }
        }
        assert!(found_red);
    }

    #[test]
    fn test_offscreen_culling() {
        let mut gp = GeometryPipeline::new(Viewport::new(16.0, 16.0));
        let verts = vec![
            Vertex { pos: Vec4::new(10.0,10.0,0.5,1.0), normal: Vec3::zero(), uv: [0.0;2], color: [1.0;4] },
            Vertex { pos: Vec4::new(11.0,10.0,0.5,1.0), normal: Vec3::zero(), uv: [0.0;2], color: [1.0;4] },
            Vertex { pos: Vec4::new(10.5,11.0,0.5,1.0), normal: Vec3::zero(), uv: [0.0;2], color: [1.0;4] },
        ];
        let tiles = gp.draw_arrays(&verts);
        let total: usize = tiles.iter().map(|t| t.fragments.len()).sum();
        assert_eq!(total, 0);
    }

    #[test]
    fn test_nocull_mode() {
        let mut gp = GeometryPipeline::new(Viewport::new(16.0, 16.0));
        gp.state.cull_mode = CullMode::None;
        let verts = vec![
            Vertex { pos: Vec4::new(-0.5,-0.5,0.5,1.0), normal: Vec3::zero(), uv: [0.0;2], color: [1.0;4] },
            Vertex { pos: Vec4::new( 0.0, 0.5,0.5,1.0), normal: Vec3::zero(), uv: [0.0;2], color: [1.0;4] },
            Vertex { pos: Vec4::new( 0.5,-0.5,0.5,1.0), normal: Vec3::zero(), uv: [0.0;2], color: [1.0;4] },
        ];
        let tiles = gp.draw_arrays(&verts);
        let total: usize = tiles.iter().map(|t| t.fragments.len()).sum();
        assert!(total > 0);
    }

    #[test]
    fn test_tile_generation() {
        let mut gp = GeometryPipeline::new(Viewport::new(64.0, 64.0));
        let (verts, idx) = make_quad();
        let tiles = gp.draw_indexed(&verts, &idx);
        assert!(!tiles.is_empty());
        for t in &tiles { assert!(t.fragments.len() <= 64); }
    }
}
