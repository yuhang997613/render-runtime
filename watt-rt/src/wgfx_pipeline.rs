//! WGfxPipeline - End-to-end graphics pipeline integration.
//!
//! Ties together WGEO (geometry/raster) -> WTEX (texture) -> WROP (blend/depth)
//! and optionally WRT (ray tracing) into a complete rendering pipeline.
//! Outputs rendered frames as RGBA8 pixel buffers.

use super::wgeo::*;
use super::wrop::*;
use super::wrt::*;
use super::wtex::*;
use super::compute_queue::{CommandList, ComputeQueue};
use super::wshader::{CompiledFragmentShader, CompiledVertexShader, CompiledGeometryShader, CompiledRayGenShader, CompiledClosestHitShader, CompiledMissShader, CompiledHullShader, CompiledDomainShader, CompiledComputeShader, ShaderExecContext, VertexShaderExecContext, Cbuf0, UniformBuffer, ShaderCache, QslVal, RaytracingAccelerationStructure, parse_qsl_fragment, parse_qsl_vertex, parse_qsl_geometry, parse_qsl_raygen, parse_qsl_closesthit, parse_qsl_miss, parse_qsl_hull, parse_qsl_domain, parse_qsl_compute, exec_vertex, exec_geometry, exec_raygen, exec_hull, exec_domain, dispatch_compute, VertexOut};
use crate::Result;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u8)]
pub enum RenderMode {
    Wireframe = 0,
    Flat = 1,
    Textured = 2,
    Lit = 3,
    PathTraced = 4,
    HybridRT = 5,
    Custom = 6,
    CompiledShader = 7,
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct FragmentIn {
    pub u: f32, pub v: f32,
    pub r: f32, pub g: f32, pub b: f32, pub a: f32,
    pub nx: f32, pub ny: f32, pub nz: f32,
    pub x: f32, pub y: f32, pub z: f32, pub w: f32,
    pub frag_x: u32, pub frag_y: u32,
}

pub type FragmentShader = fn(&FragmentIn, &ShaderResources) -> [f32; 4];

#[derive(Default, Clone)]
pub struct ShaderResources {
    pub textures: Vec<Texture>,
    pub light_dir: [f32; 3],
    pub light_color: [f32; 3],
    pub ambient: f32,
    pub time: f32,
}

#[derive(Debug, Clone)]
pub enum RenderCommand {
    DrawObject {
        object_idx: usize,
        mvp: [[f32; 4]; 4],
    },
    ClearColor([f32; 4]),
    DispatchCompute {
        x: u32,
        y: u32,
        z: u32,
    },
    CopyTexture {
        src_slot: usize,
        dst_slot: usize,
    },
    Barrier,
}

pub mod builtin_shaders {
    use super::*;

    pub fn flat_shader(fi: &FragmentIn, _res: &ShaderResources) -> [f32; 4] {
        [fi.r, fi.g, fi.b, fi.a]
    }

    pub fn textured_shader(fi: &FragmentIn, res: &ShaderResources) -> [f32; 4] {
        if res.textures.is_empty() { return [fi.r, fi.g, fi.b, fi.a]; }
        // In fixed-function path this is called with pre-sampled color already interpolated;
        // Here we multiply by vertex color.
        [fi.r, fi.g, fi.b, fi.a]
    }

    pub fn textured_lit_shader(fi: &FragmentIn, res: &ShaderResources) -> [f32; 4] {
        let n = Vec3::new(fi.nx, fi.ny, fi.nz);
        let l = Vec3::new(res.light_dir[0], res.light_dir[1], res.light_dir[2]).normalize();
        let ndl = n.dot(l).max(0.0);
        let diff = ndl;
        let ambient = res.ambient;
        let shade = ambient + (1.0 - ambient) * diff;
        [fi.r * shade, fi.g * shade, fi.b * shade, fi.a]
    }

    pub fn wireframe_shader(_fi: &FragmentIn, _res: &ShaderResources) -> [f32; 4] {
        [0.0, 1.0, 0.0, 1.0]
    }

    pub fn checkerboard_shader(fi: &FragmentIn, _res: &ShaderResources) -> [f32; 4] {
        let cx = (fi.frag_x / 8) % 2;
        let cy = (fi.frag_y / 8) % 2;
        let c = if (cx ^ cy) == 0 { 0.9 } else { 0.1 };
        [c, c, c, 1.0]
    }

    pub fn uv_debug_shader(fi: &FragmentIn, _res: &ShaderResources) -> [f32; 4] {
        [fi.u, fi.v, 0.5, 1.0]
    }

    pub fn normal_debug_shader(fi: &FragmentIn, _res: &ShaderResources) -> [f32; 4] {
        [fi.nx.abs(), fi.ny.abs(), fi.nz.abs(), 1.0]
    }

    pub fn wave_shader(fi: &FragmentIn, res: &ShaderResources) -> [f32; 4] {
        let t = res.time;
        let w = ((fi.u * 10.0 + t).sin() * 0.5 + 0.5) * 0.3 + 0.7;
        [fi.r * w, fi.g * w, fi.b * (1.0 - w * 0.3), fi.a]
    }
}

pub fn get_builtin_shader(mode: RenderMode) -> FragmentShader {
    match mode {
        RenderMode::Wireframe => builtin_shaders::wireframe_shader,
        RenderMode::Flat => builtin_shaders::flat_shader,
        RenderMode::Textured => builtin_shaders::textured_shader,
        RenderMode::Lit | RenderMode::HybridRT | RenderMode::PathTraced => builtin_shaders::textured_lit_shader,
        RenderMode::Custom | RenderMode::CompiledShader => builtin_shaders::flat_shader,
    }
}

#[derive(Debug, Clone)]
pub struct SceneObject {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub texture_id: Option<usize>,
    pub albedo: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub transform: Mat4,
}

impl SceneObject {
    pub fn new_triangle_color(v0: Vec3, v1: Vec3, v2: Vec3, color: [f32; 3]) -> Self {
        let verts = vec![
            Vertex { pos: Vec4::from_vec3(v0, 1.0), normal: Vec3::zero(), uv: [0.0;2], color: [color[0],color[1],color[2],1.0] },
            Vertex { pos: Vec4::from_vec3(v1, 1.0), normal: Vec3::zero(), uv: [1.0,0.0], color: [color[0],color[1],color[2],1.0] },
            Vertex { pos: Vec4::from_vec3(v2, 1.0), normal: Vec3::zero(), uv: [0.0,1.0], color: [color[0],color[1],color[2],1.0] },
        ];
        let n = (v1.sub(v0)).cross(v2.sub(v0)).normalize();
        let mut verts = verts;
        for v in &mut verts { v.normal = n; }
        Self {
            vertices: verts, indices: vec![0,1,2],
            texture_id: None, albedo: color, metallic: 0.0, roughness: 0.8,
            transform: Mat4::identity(),
        }
    }

    pub fn new_quad_textured(w: f32, h: f32, tex_id: usize) -> Self {
        let hw = w/2.0; let hh = h/2.0;
        let n = Vec3::new(0.0,0.0,1.0);
        let verts = vec![
            Vertex { pos: Vec4::new(-hw,-hh,0.0,1.0), normal: n, uv: [0.0,0.0], color: [1.0;4] },
            Vertex { pos: Vec4::new( hw,-hh,0.0,1.0), normal: n, uv: [1.0,0.0], color: [1.0;4] },
            Vertex { pos: Vec4::new( hw, hh,0.0,1.0), normal: n, uv: [1.0,1.0], color: [1.0;4] },
            Vertex { pos: Vec4::new(-hw, hh,0.0,1.0), normal: n, uv: [0.0,1.0], color: [1.0;4] },
        ];
        Self {
            vertices: verts, indices: vec![0,1,2, 0,2,3],
            texture_id: Some(tex_id), albedo: [1.0,1.0,1.0], metallic: 0.0, roughness: 0.5,
            transform: Mat4::identity(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RenderStats {
    pub pass_time_us: f64,
    pub vertices: u64,
    pub primitives: u64,
    pub tiles: u64,
    pub fragments: u64,
    pub tex_samples: u64,
    pub rt_rays: u64,
    pub pixels_written: u64,
    pub wave_ops: u64,
    pub waves: u64,
}

impl Default for RenderStats {
    fn default() -> Self {
        Self { pass_time_us: 0.0, vertices: 0, primitives: 0, tiles: 0, fragments: 0,
               tex_samples: 0, rt_rays: 0, pixels_written: 0, wave_ops: 0, waves: 0 }
    }
}

#[derive(Clone)]
pub struct GraphicsPipeline {
    pub width: usize,
    pub height: usize,
    pub viewport: Viewport,
    pub raster_state: RasterState,
    pub rop: RopUnit,
    pub fb: FrameBuffer,
    pub geo: GeometryPipeline,
    pub samplers: Vec<TextureSampler>,
    pub resources: ShaderResources,
    pub rt: WrtRuntime,
    pub camera_view: Mat4,
    pub camera_proj: Mat4,
    pub mode: RenderMode,
    pub compiled_vertex_shader: Option<CompiledVertexShader>,
    pub compiled_geometry_shader: Option<CompiledGeometryShader>,
    pub compiled_raygen_shader: Option<CompiledRayGenShader>,
    pub compiled_closesthit_shader: Option<CompiledClosestHitShader>,
    pub compiled_miss_shader: Option<CompiledMissShader>,
    pub compiled_hull_shader: Option<CompiledHullShader>,
    pub compiled_domain_shader: Option<CompiledDomainShader>,
    pub compiled_compute_shader: Option<CompiledComputeShader>,
    pub fragment_shader: Option<FragmentShader>,
    pub compiled_shader: Option<CompiledFragmentShader>,
    pub rt_acceleration_structure: RaytracingAccelerationStructure,
    pub stats: RenderStats,
    pub clear_color: [f32; 4],
    pub time: f32,
    pub cbuf0: Cbuf0,
    pub uniforms: HashMap<String, UniformBuffer>,
    pub shader_cache: ShaderCache,
    pub compute_queue: ComputeQueue,
}

impl GraphicsPipeline {
    pub fn new(width: usize, height: usize) -> Self {
        let vp = Viewport::new(width as f32, height as f32);
        let mut fb = FrameBuffer::new(width, height);
        fb.clear_color = [0.1, 0.15, 0.25, 1.0];
        let mut rs = RasterState::default();
        rs.viewport = vp;
        rs.cull_mode = CullMode::Back;
        let mut resources = ShaderResources::default();
        resources.light_dir = [-0.3, 0.7, 0.5];
        resources.light_color = [1.0, 0.95, 0.9];
        resources.ambient = 0.15;
        Self {
            width, height, viewport: vp,
            raster_state: rs,
            rop: RopUnit::new(),
            fb,
            geo: GeometryPipeline::new(vp),
            samplers: vec![TextureSampler::new(SamplerState::bilinear_wrap())],
            resources,
            rt: WrtRuntime::new(),
            camera_view: Mat4::identity(),
            camera_proj: Mat4::perspective(60.0f32.to_radians(), width as f32/height as f32, 0.1, 100.0),
            mode: RenderMode::Lit,
            compiled_vertex_shader: None,
            compiled_geometry_shader: None,
            compiled_raygen_shader: None,
            compiled_closesthit_shader: None,
            compiled_miss_shader: None,
            compiled_hull_shader: None,
            compiled_domain_shader: None,
            compiled_compute_shader: None,
            fragment_shader: None,
            compiled_shader: None,
            rt_acceleration_structure: RaytracingAccelerationStructure::new(),
            stats: RenderStats::default(),
            clear_color: [0.1, 0.15, 0.25, 1.0],
            time: 0.0,
            cbuf0: Cbuf0 {
                light_dir: [-0.3, 0.7, 0.5], light_color: [1.0, 0.95, 0.9], ambient: 0.15, time: 0.0,
                mvp: [
                    [1.0,0.0,0.0,0.0],
                    [0.0,1.0,0.0,0.0],
                    [0.0,0.0,1.0,0.0],
                    [0.0,0.0,0.0,1.0],
                ],
            },
            uniforms: HashMap::new(),
            shader_cache: ShaderCache::new(),
            compute_queue: ComputeQueue::new(),
        }
    }

    pub fn set_fragment_shader(&mut self, s: FragmentShader) {
        self.fragment_shader = Some(s);
        self.compiled_shader = None;
        self.mode = RenderMode::Custom;
    }

    pub fn set_compiled_shader_qsl(&mut self, qsl: &str) {
        self.compiled_shader = Some(parse_qsl_fragment(qsl));
        self.fragment_shader = None;
        self.mode = RenderMode::CompiledShader;
    }

    pub fn set_compiled_shader(&mut self, cs: CompiledFragmentShader) {
        self.compiled_shader = Some(cs);
        self.fragment_shader = None;
        self.mode = RenderMode::CompiledShader;
    }

    pub fn set_compiled_shader_hlsl(&mut self, hlsl: &str, entry: &str) -> crate::Result<()> {
        let key = format!("{}:{}", entry, hlsl);
        if let Some(cached) = self.shader_cache.get_fragment(&key) {
            self.compiled_shader = Some(cached);
            self.fragment_shader = None;
            self.mode = RenderMode::CompiledShader;
            return Ok(());
        }
        let compiler = weave_shader::WeaveShaderCompiler::new();
        match compiler.compile_hlsl_to_qsl(hlsl, weave_shader::ShaderStage::Fragment, Some(entry)) {
            Ok(cs) => {
                let parsed = parse_qsl_fragment(&cs.qsl_source);
                self.shader_cache.insert_fragment(&key, &cs.qsl_source);
                self.compiled_shader = Some(parsed);
                self.fragment_shader = None;
                self.mode = RenderMode::CompiledShader;
                Ok(())
            }
            Err(e) => Err(crate::WattError::Other(format!("shader compile: {:?}", e))),
        }
    }

    pub fn set_compiled_vertex_shader_qsl(&mut self, qsl: &str) {
        self.compiled_vertex_shader = Some(parse_qsl_vertex(qsl));
    }

    pub fn set_compiled_vertex_shader_hlsl(&mut self, hlsl: &str, entry: &str) -> crate::Result<()> {
        let key = format!("{}:{}", entry, hlsl);
        if let Some(cached) = self.shader_cache.get_vertex(&key) {
            self.compiled_vertex_shader = Some(cached);
            return Ok(());
        }
        let compiler = weave_shader::WeaveShaderCompiler::new();
        match compiler.compile_hlsl_to_qsl(hlsl, weave_shader::ShaderStage::Vertex, Some(entry)) {
            Ok(cs) => {
                self.shader_cache.insert_vertex(&key, &cs.qsl_source);
                self.compiled_vertex_shader = Some(parse_qsl_vertex(&cs.qsl_source));
                Ok(())
            }
            Err(e) => Err(crate::WattError::Other(format!("shader compile: {:?}", e))),
        }
    }

    pub fn set_compiled_geometry_shader_qsl(&mut self, qsl: &str) {
        self.compiled_geometry_shader = Some(parse_qsl_geometry(qsl));
    }

    pub fn set_compiled_geometry_shader_hlsl(&mut self, hlsl: &str, entry: &str) -> crate::Result<()> {
        let key = format!("{}:{}", entry, hlsl);
        if let Some(cached) = self.shader_cache.get_geometry(&key) {
            self.compiled_geometry_shader = Some(cached);
            return Ok(());
        }
        let compiler = weave_shader::WeaveShaderCompiler::new();
        match compiler.compile_hlsl_to_qsl(hlsl, weave_shader::ShaderStage::Geometry, Some(entry)) {
            Ok(cs) => {
                self.shader_cache.insert_geometry(&key, &cs.qsl_source);
                self.compiled_geometry_shader = Some(parse_qsl_geometry(&cs.qsl_source));
                Ok(())
            }
            Err(e) => Err(crate::WattError::Other(format!("shader compile: {:?}", e))),
        }
    }

    pub fn set_compiled_raygen_shader_qsl(&mut self, qsl: &str) {
        self.compiled_raygen_shader = Some(parse_qsl_raygen(qsl));
    }

    pub fn set_compiled_raygen_shader_hlsl(&mut self, hlsl: &str, entry: &str) -> crate::Result<()> {
        let key = format!("{}:{}", entry, hlsl);
        if let Some(cached) = self.shader_cache.get_raygen(&key) {
            self.compiled_raygen_shader = Some(cached);
            return Ok(());
        }
        let compiler = weave_shader::WeaveShaderCompiler::new();
        match compiler.compile_hlsl_to_qsl(hlsl, weave_shader::ShaderStage::RayGen, Some(entry)) {
            Ok(cs) => {
                self.shader_cache.insert_raygen(&key, &cs.qsl_source);
                self.compiled_raygen_shader = Some(parse_qsl_raygen(&cs.qsl_source));
                Ok(())
            }
            Err(e) => Err(crate::WattError::Other(format!("shader compile: {:?}", e))),
        }
    }

    pub fn set_compiled_closesthit_shader_qsl(&mut self, qsl: &str) {
        self.compiled_closesthit_shader = Some(parse_qsl_closesthit(qsl));
    }

    pub fn set_compiled_closesthit_shader_hlsl(&mut self, hlsl: &str, entry: &str) -> crate::Result<()> {
        let key = format!("{}:{}", entry, hlsl);
        if let Some(cached) = self.shader_cache.get_closesthit(&key) {
            self.compiled_closesthit_shader = Some(cached);
            return Ok(());
        }
        let compiler = weave_shader::WeaveShaderCompiler::new();
        match compiler.compile_hlsl_to_qsl(hlsl, weave_shader::ShaderStage::ClosestHit, Some(entry)) {
            Ok(cs) => {
                self.shader_cache.insert_closesthit(&key, &cs.qsl_source);
                self.compiled_closesthit_shader = Some(parse_qsl_closesthit(&cs.qsl_source));
                Ok(())
            }
            Err(e) => Err(crate::WattError::Other(format!("shader compile: {:?}", e))),
        }
    }

    pub fn set_compiled_miss_shader_qsl(&mut self, qsl: &str) {
        self.compiled_miss_shader = Some(parse_qsl_miss(qsl));
    }

    pub fn set_compiled_miss_shader_hlsl(&mut self, hlsl: &str, entry: &str) -> crate::Result<()> {
        let key = format!("{}:{}", entry, hlsl);
        if let Some(cached) = self.shader_cache.get_miss(&key) {
            self.compiled_miss_shader = Some(cached);
            return Ok(());
        }
        let compiler = weave_shader::WeaveShaderCompiler::new();
        match compiler.compile_hlsl_to_qsl(hlsl, weave_shader::ShaderStage::Miss, Some(entry)) {
            Ok(cs) => {
                self.shader_cache.insert_miss(&key, &cs.qsl_source);
                self.compiled_miss_shader = Some(parse_qsl_miss(&cs.qsl_source));
                Ok(())
            }
            Err(e) => Err(crate::WattError::Other(format!("shader compile: {:?}", e))),
        }
    }

    pub fn set_compiled_hull_shader_qsl(&mut self, qsl: &str) {
        self.compiled_hull_shader = Some(parse_qsl_hull(qsl));
    }

    pub fn set_compiled_hull_shader_hlsl(&mut self, hlsl: &str, entry: &str) -> crate::Result<()> {
        let key = format!("{}:{}", entry, hlsl);
        if let Some(cached) = self.shader_cache.get_hull(&key) {
            self.compiled_hull_shader = Some(cached);
            return Ok(());
        }
        let compiler = weave_shader::WeaveShaderCompiler::new();
        match compiler.compile_hlsl_to_qsl(hlsl, weave_shader::ShaderStage::Hull, Some(entry)) {
            Ok(cs) => {
                self.shader_cache.insert_hull(&key, &cs.qsl_source);
                self.compiled_hull_shader = Some(parse_qsl_hull(&cs.qsl_source));
                Ok(())
            }
            Err(e) => Err(crate::WattError::Other(format!("shader compile: {:?}", e))),
        }
    }

    pub fn set_compiled_domain_shader_qsl(&mut self, qsl: &str) {
        self.compiled_domain_shader = Some(parse_qsl_domain(qsl));
    }

    pub fn set_compiled_domain_shader_hlsl(&mut self, hlsl: &str, entry: &str) -> crate::Result<()> {
        let key = format!("{}:{}", entry, hlsl);
        if let Some(cached) = self.shader_cache.get_domain(&key) {
            self.compiled_domain_shader = Some(cached);
            return Ok(());
        }
        let compiler = weave_shader::WeaveShaderCompiler::new();
        match compiler.compile_hlsl_to_qsl(hlsl, weave_shader::ShaderStage::Domain, Some(entry)) {
            Ok(cs) => {
                self.shader_cache.insert_domain(&key, &cs.qsl_source);
                self.compiled_domain_shader = Some(parse_qsl_domain(&cs.qsl_source));
                Ok(())
            }
            Err(e) => Err(crate::WattError::Other(format!("shader compile: {:?}", e))),
        }
    }

    pub fn set_uniform_buffer(&mut self, name: &str, ub: UniformBuffer) {
        self.uniforms.insert(name.to_string(), ub);
    }

    pub fn set_compiled_compute_shader_qsl(&mut self, qsl: &str) {
        self.compiled_compute_shader = Some(parse_qsl_compute(qsl));
    }

    pub fn set_compiled_compute_shader_hlsl(&mut self, hlsl: &str, entry: &str) -> crate::Result<()> {
        let key = format!("{}:{}", entry, hlsl);
        if let Some(cached) = self.shader_cache.get_compute(&key) {
            self.compiled_compute_shader = Some(cached);
            return Ok(());
        }
        let compiler = weave_shader::WeaveShaderCompiler::new();
        match compiler.compile_hlsl_to_qsl(hlsl, weave_shader::ShaderStage::Compute, Some(entry)) {
            Ok(cs) => {
                self.shader_cache.insert_compute(&key, &cs.qsl_source);
                self.compiled_compute_shader = Some(parse_qsl_compute(&cs.qsl_source));
                Ok(())
            }
            Err(e) => Err(crate::WattError::Other(format!("compute shader compile: {:?}", e))),
        }
    }

    pub fn save_shader_cache(&self, path: &str) -> std::io::Result<()> {
        self.shader_cache.save_to_file(path)
    }

    pub fn load_shader_cache(&mut self, path: &str) -> std::io::Result<()> {
        self.shader_cache = ShaderCache::load_from_file(path)?;
        Ok(())
    }

    fn sync_cbuf0(&mut self) {
        self.cbuf0.light_dir = self.resources.light_dir;
        self.cbuf0.light_color = self.resources.light_color;
        self.cbuf0.ambient = self.resources.ambient;
        self.cbuf0.time = self.time;
    }

    pub fn set_camera(&mut self, eye: Vec3, target: Vec3, up: Vec3) {
        self.camera_view = Mat4::look_at(eye, target, up);
    }

    pub fn add_texture(&mut self, tex: Texture, sampler: SamplerState) -> usize {
        let id = self.samplers.len();
        self.samplers.push(TextureSampler::new(sampler));
        self.resources.textures.push(tex);
        id
    }

    pub fn add_rt_mesh(&mut self, tris: Vec<Triangle>) -> Result<u32> {
        self.rt.add_blas(tris)
    }

    /// Add a triangle to the ray-tracing acceleration structure used by compiled RT shaders.
    pub fn add_rt_acceleration_triangle(&mut self, v0: Vec3, v1: Vec3, v2: Vec3, instance_id: u32) {
        self.rt_acceleration_structure.add_triangle(
            [v0.x, v0.y, v0.z],
            [v1.x, v1.y, v1.z],
            [v2.x, v2.y, v2.z],
            instance_id,
        );
    }

    /// Dispatch a compiled ray-tracing shader group. The raygen shader writes to UAV slot 0,
    /// which is then copied into the framebuffer.
    pub fn dispatch_rays(&mut self, dispatch_size: [u32; 3]) -> crate::Result<()> {
        let rg = self.compiled_raygen_shader.as_ref()
            .ok_or_else(|| crate::WattError::Other("no raygen shader bound".to_string()))?;
        let ch = self.compiled_closesthit_shader.as_ref();
        let miss = self.compiled_miss_shader.as_ref();
        let uav = Texture::new_2d(dispatch_size[0] as usize, dispatch_size[1] as usize, TextureFormat::RGBA32Float, "rt_uav");
        let mut uavs = [uav];
        let _wave_ops = exec_raygen(
            rg, dispatch_size,
            &self.cbuf0, &self.uniforms,
            &self.resources.textures, &mut self.samplers,
            &mut uavs,
            &self.rt_acceleration_structure,
            ch, miss,
        );
        // Copy UAV float pixels to framebuffer color buffer.
        let tex = &uavs[0];
        if tex.width == self.fb.width && tex.height == self.fb.height {
            for y in 0..tex.height {
                for x in 0..tex.width {
                    let idx = (y * tex.width + x) * tex.bytes_per_pixel;
                    if idx + 16 <= tex.data.len() {
                        let r = f32::from_ne_bytes([tex.data[idx], tex.data[idx+1], tex.data[idx+2], tex.data[idx+3]]);
                        let g = f32::from_ne_bytes([tex.data[idx+4], tex.data[idx+5], tex.data[idx+6], tex.data[idx+7]]);
                        let b = f32::from_ne_bytes([tex.data[idx+8], tex.data[idx+9], tex.data[idx+10], tex.data[idx+11]]);
                        let a = f32::from_ne_bytes([tex.data[idx+12], tex.data[idx+13], tex.data[idx+14], tex.data[idx+15]]);
                        if let Some(pi) = self.fb.pixel_index(x, y) {
                            self.fb.color[pi] = [r, g, b, a];
                        }
                    }
                }
            }
        }
        self.stats.rt_rays += (dispatch_size[0] as u64) * (dispatch_size[1] as u64) * (dispatch_size[2] as u64);
        Ok(())
    }

    pub fn begin_frame(&mut self) {
        self.fb.clear_color = self.clear_color;
        self.fb.clear();
        self.rop.reset_stats();
        self.geo.reset_stats();
        for s in &mut self.samplers { s.reset_stats(); }
        self.rt.reset_stats();
        self.stats = RenderStats::default();
    }

    /// Transform all vertices by camera view+proj, submit to geometry pipeline,
    /// run fragment shader for each covered pixel, write through ROP.
    pub fn draw_objects(&mut self, objects: &[SceneObject], textures: &[Texture]) {
        let t0 = std::time::Instant::now();
        
        let mut cmd_list = CommandList::new("RenderCmdList");
        cmd_list.begin();
        
        for (idx, _obj) in objects.iter().enumerate() {
            cmd_list.set_marker(&format!("DrawObject_{}", idx));
        }
        
        if self.compiled_compute_shader.is_some() {
            cmd_list.set_marker("PostProcess");
            cmd_list.dispatch(self.width as u32, self.height as u32, 1, "post_process");
        }
        
        cmd_list.end();
        
        self.compute_queue.submit(&cmd_list);
        
        let fence_id = self.compute_queue.create_fence(0);
        self.compute_queue.signal_fence(fence_id, 1);
        self.compute_queue.wait_fence(fence_id, 1);
        
        self.execute_draw_objects_internal(objects, textures);
        
        self.stats.pass_time_us = t0.elapsed().as_secs_f64() * 1e6;
        self.stats.rt_rays = self.rt.stats.rays_cast;
        
        self.stats.wave_ops += self.compute_queue.get_stats().total_wave_ops;
    }

    fn execute_draw_objects_internal(&mut self, objects: &[SceneObject], textures: &[Texture]) {
        let vp = multiply_m4(self.camera_proj, self.camera_view);
        let use_compiled_vs = self.compiled_vertex_shader.is_some();

        for obj in objects {
            let mvp = multiply_m4(obj.transform, vp);
            self.cbuf0.mvp = mvp.m;

            let mut xform_verts = Vec::with_capacity(obj.vertices.len());
            if use_compiled_vs {
                let vs = self.compiled_vertex_shader.as_ref().unwrap();
                self.geo.mvp = Mat4::identity();
                for v in &obj.vertices {
                    let mut vctx = VertexShaderExecContext {
                        px: v.pos.x, py: v.pos.y, pz: v.pos.z,
                        u: v.uv[0], v: v.uv[1],
                        r: v.color[0], g: v.color[1], b: v.color[2], a: v.color[3],
                        nx: v.normal.x, ny: v.normal.y, nz: v.normal.z,
                        cbuf0: &self.cbuf0, uniforms: &self.uniforms, wave_ops: 0,
                    };
                    let vout = exec_vertex(vs, &mut vctx);
                    self.stats.wave_ops += vctx.wave_ops as u64;
                    let mut xv = *v;
                    xv.pos = Vec4::new(vout.sv_position[0], vout.sv_position[1], vout.sv_position[2], vout.sv_position[3]);
                    xv.uv = vout.uv;
                    xv.color = vout.color;
                    xv.normal = Vec3::new(vout.normal[0], vout.normal[1], vout.normal[2]);
                    xform_verts.push(xv);
                }
            } else {
                self.geo.mvp = vp;
                for v in &obj.vertices {
                    let mv = obj.transform.multiply(v.pos);
                    let mut xv = *v;
                    xv.pos = mv;
                    xform_verts.push(xv);
                }
            }
            
            let (draw_verts, draw_indices) = if self.compiled_hull_shader.is_some() && self.compiled_domain_shader.is_some() {
                let hs = self.compiled_hull_shader.as_ref().unwrap().clone();
                let ds = self.compiled_domain_shader.as_ref().unwrap().clone();
                let cbuf0 = &self.cbuf0;
                let uniforms = &self.uniforms;
                let samplers = &mut self.samplers;
                let mut tess_verts = Vec::new();
                let mut tess_indices = Vec::new();
                for tri in obj.indices.chunks(3) {
                    if tri.len() < 3 { continue; }
                    let patch: Vec<VertexOut> = tri.iter().map(|&i| {
                        let v = &xform_verts[i as usize];
                        VertexOut {
                            sv_position: [v.pos.x, v.pos.y, v.pos.z, v.pos.w],
                            uv: v.uv,
                            color: v.color,
                            normal: [v.normal.x, v.normal.y, v.normal.z],
                        }
                    }).collect();
                    let hull_out = exec_hull(&hs, &patch, cbuf0, uniforms, textures, samplers);
                    self.stats.wave_ops += hs.instruction_count as u64;
                    let n = hull_out.inside_tess.max(1.0).round() as u32;
                    let base = tess_verts.len() as u32;
                    for r in 0..=n {
                        for p in 0..=r {
                            let u = (n - r) as f32 / n as f32;
                            let v = p as f32 / n as f32;
                            let w = (r - p) as f32 / n as f32;
                            let domain_out = exec_domain(&ds, &hull_out.output_patch, [u, v, w], cbuf0, uniforms, textures, samplers);
                            self.stats.wave_ops += ds.instruction_count as u64;
                            tess_verts.push(Vertex {
                                pos: Vec4::new(domain_out.sv_position[0], domain_out.sv_position[1], domain_out.sv_position[2], domain_out.sv_position[3]),
                                normal: Vec3::new(domain_out.normal[0], domain_out.normal[1], domain_out.normal[2]),
                                uv: domain_out.uv,
                                color: domain_out.color,
                            });
                        }
                    }
                    let mut row_start: u32 = 0;
                    for r in 0..n {
                        let next_row_start = row_start + (r + 1);
                        for p in 0..=r {
                            tess_indices.push(base + row_start + p);
                            tess_indices.push(base + next_row_start + p + 1);
                            tess_indices.push(base + next_row_start + p);
                            if p < r {
                                tess_indices.push(base + row_start + p);
                                tess_indices.push(base + row_start + p + 1);
                                tess_indices.push(base + next_row_start + p + 1);
                            }
                        }
                        row_start = next_row_start;
                    }
                }
                (tess_verts, tess_indices)
            } else if self.compiled_geometry_shader.is_some() {
                let gs = self.compiled_geometry_shader.as_ref().unwrap().clone();
                let cbuf0 = &self.cbuf0;
                let uniforms = &self.uniforms;
                let samplers = &mut self.samplers;
                let mut gs_verts = Vec::new();
                let mut gs_indices = Vec::new();
                for _i in (0..xform_verts.len()).step_by(3) {
                    let mut stream_out = Vec::new();
                    let wave_ops = exec_geometry(&gs, cbuf0, uniforms, textures, samplers, &mut stream_out);
                    self.stats.wave_ops += wave_ops as u64;
                    let base = gs_verts.len();
                    for val in stream_out {
                        if let QslVal::V4(p) = val {
                            gs_verts.push(Vertex {
                                pos: Vec4::new(p[0], p[1], p[2], p[3]),
                                normal: Vec3::new(0.0, 0.0, 1.0),
                                uv: [0.5, 0.5],
                                color: [1.0, 1.0, 1.0, 1.0],
                            });
                        }
                    }
                    let count = gs_verts.len() - base;
                    for j in (0..count).step_by(3) {
                        if j + 2 < count {
                            gs_indices.push((base + j) as u32);
                            gs_indices.push((base + j + 1) as u32);
                            gs_indices.push((base + j + 2) as u32);
                        }
                    }
                }
                (gs_verts, gs_indices)
            } else {
                (xform_verts.clone(), obj.indices.clone())
            };
            
            let tiles = self.geo.draw_indexed(&draw_verts, &draw_indices);
            self.stats.tiles += tiles.len() as u64;
            self.stats.primitives += (obj.indices.len()/3) as u64;
            self.stats.vertices += obj.vertices.len() as u64;

            let light_dir = Vec3::new(self.resources.light_dir[0],
                                     self.resources.light_dir[1],
                                     self.resources.light_dir[2]).normalize();
            self.resources.time = self.time;
            self.sync_cbuf0();
            let use_compiled = self.compiled_shader.is_some();

            for tile in &tiles {
                for frag in &tile.fragments {
                    self.stats.fragments += 1;
                    let mut color = [frag.r, frag.g, frag.b, frag.a];

                    if use_compiled {
                        let cs = self.compiled_shader.as_ref().unwrap();
                        let mut sctx = ShaderExecContext {
                            u: frag.u, v: frag.v,
                            r: frag.r, g: frag.g, b: frag.b, a: frag.a,
                            nx: frag.nx, ny: frag.ny, nz: frag.nz,
                            px: frag.x as f32, py: frag.y as f32,
                            textures,
                            samplers: &mut self.samplers,
                            cbuf0: &self.cbuf0,
                            uniforms: &self.uniforms,
                            discard: false, wave_ops: 0,
                            depth_bias: 0.0,
                            out_depth: None,
                            thread_id: [0; 3], group_thread_id: [0; 3], group_id: [0; 3],
                            uav_textures: &mut [], group_shared: &mut std::collections::HashMap::new(),
                            stream_out: None,
                            wave_lane_regs: None, wave_lane_index: 0, wave_size: 0,
                            input_patch: None, output_patch: None, edge_tess: None, inside_tess: None, domain_location: None,
                        };
                        let out = super::wshader::exec_fragment(cs, &mut sctx);
                        self.stats.wave_ops += sctx.wave_ops as u64;
                        self.stats.tex_samples += sctx.wave_ops.saturating_sub(cs.instruction_count) as u64;
                        if !sctx.discard {
                            color = out;
                        } else {
                            continue;
                        }
                    } else {
                        let use_builtin_tex = (self.mode == RenderMode::Textured
                                            || self.mode == RenderMode::Lit
                                            || self.mode == RenderMode::HybridRT)
                                            && self.fragment_shader.is_none();
                        if use_builtin_tex {
                            if let Some(tex_id) = obj.texture_id {
                                if tex_id < textures.len() && !self.samplers.is_empty() {
                                    let duvdx = 1.0 / self.width as f32;
                                    let duvdy = 1.0 / self.height as f32;
                                    let tcolor = self.samplers[0].sample(
                                        &textures[tex_id], frag.u, frag.v,
                                        duvdx, 0.0, 0.0, duvdy);
                                    self.stats.tex_samples += 1;
                                    color = [
                                        color[0] * tcolor[0],
                                        color[1] * tcolor[1],
                                        color[2] * tcolor[2],
                                        color[3] * tcolor[3],
                                    ];
                                }
                            }
                        }

                        if (self.mode == RenderMode::Lit || self.mode == RenderMode::HybridRT)
                           && self.fragment_shader.is_none() {
                            let n = Vec3::new(0.0, 0.0, 1.0);
                            let ndl = n.dot(light_dir).max(0.0);
                            let ambient = self.resources.ambient;
                            let diff = ndl * (1.0 - ambient);
                            for ch in 0..3 { color[ch] *= (ambient + diff) * obj.albedo[ch].max(0.01); }
                            color[0] = color[0].min(1.0);
                            color[1] = color[1].min(1.0);
                            color[2] = color[2].min(1.0);
                        }

                        if self.mode == RenderMode::Wireframe {
                            color = [0.0, 1.0, 0.0, 1.0];
                        }

                        if let Some(fs) = self.fragment_shader {
                            let fi = FragmentIn {
                                u: frag.u, v: frag.v,
                                r: frag.r, g: frag.g, b: frag.b, a: frag.a,
                                nx: frag.nx, ny: frag.ny, nz: frag.nz,
                                x: frag.x as f32, y: frag.y as f32, z: frag.z, w: 1.0,
                                frag_x: frag.x as u32, frag_y: frag.y as u32,
                            };
                            color = fs(&fi, &self.resources);
                        }
                    }

                    self.rop.process_pixel(
                        &mut self.fb, frag.x as usize, frag.y as usize, color, frag.z, frag.front_facing);
                    self.stats.pixels_written += 1;
                }
            }
        }

        self.stats.waves = self.stats.fragments / 32;
        if self.stats.fragments % 32 != 0 { self.stats.waves += 1; }

        if self.mode == RenderMode::PathTraced || self.mode == RenderMode::HybridRT {
            self.ray_trace_pass(objects);
        }
    }

    fn ray_trace_pass(&mut self, _objects: &[SceneObject]) {
        // Simple camera-ray pathtracing overlay
        for y in 0..self.height {
            for x in 0..self.width {
                let u = (x as f32) / self.width as f32;
                let v = (y as f32) / self.height as f32;
                let aspect = self.width as f32 / self.height as f32;
                let dx = (2.0*u - 1.0) * aspect;
                let dy = 1.0 - 2.0*v;
                let dir = Vec3::new(dx, dy, -1.5).normalize();
                let ray = Ray::new(Vec3::new(0.0, 0.5, 2.0), dir);
                let hit = self.rt.trace_ray(&ray);
                if hit.hit {
                    let idx = y * self.width + x;
                    self.stats.rt_rays += 1;
                    if self.mode == RenderMode::PathTraced {
                        let c = self.rt.trace_path(&ray, 2);
                        self.fb.color[idx] = [c.x, c.y, c.z, 1.0];
                    } else {
                        // Hybrid: blend RT reflection with raster
                        let existing = self.fb.color[idx];
                        let shade = 0.3 + 0.7 * hit.normal.y.abs();
                        let rt_c = [shade*0.4, shade*0.5, shade*0.7, 1.0];
                        self.fb.color[idx] = [
                            existing[0]*0.6 + rt_c[0]*0.4,
                            existing[1]*0.6 + rt_c[1]*0.4,
                            existing[2]*0.6 + rt_c[2]*0.4,
                            1.0,
                        ];
                    }
                }
            }
        }
    }

    pub fn run_post_process(&mut self) {
        if self.compiled_compute_shader.is_none() {
            return;
        }
        let cs = self.compiled_compute_shader.as_ref().unwrap();
        
        let input_tex = self.fb_to_texture();
        let mut uav_textures = vec![Texture::new_2d(self.width, self.height, TextureFormat::RGBA32Float, "postprocess_out")];
        
        let wave_ops = dispatch_compute(
            cs,
            [self.width as u32, self.height as u32, 1],
            &[input_tex],
            &mut self.samplers,
            &mut uav_textures,
            &self.cbuf0,
            &self.uniforms,
        );
        
        self.stats.wave_ops += wave_ops as u64;
        if !uav_textures.is_empty() {
            self.texture_to_fb(&uav_textures[0]);
        }
    }

    fn fb_to_texture(&self) -> Texture {
        let mut tex = Texture::new_2d(self.width, self.height, TextureFormat::RGBA32Float, "fb_snapshot");
        for y in 0..self.height {
            for x in 0..self.width {
                if let Some(idx) = self.fb.pixel_index(x, y) {
                    let color = self.fb.color[idx];
                    let tex_idx = (y * self.width + x) * 4;
                    if tex_idx + 16 <= tex.data.len() {
                        tex.data[tex_idx..tex_idx+4].copy_from_slice(&color[0].to_ne_bytes());
                        tex.data[tex_idx+4..tex_idx+8].copy_from_slice(&color[1].to_ne_bytes());
                        tex.data[tex_idx+8..tex_idx+12].copy_from_slice(&color[2].to_ne_bytes());
                        tex.data[tex_idx+12..tex_idx+16].copy_from_slice(&color[3].to_ne_bytes());
                    }
                }
            }
        }
        tex
    }

    fn texture_to_fb(&mut self, tex: &Texture) {
        if tex.width != self.fb.width || tex.height != self.fb.height {
            return;
        }
        for y in 0..tex.height {
            for x in 0..tex.width {
                let idx = (y * tex.width + x) * tex.bytes_per_pixel;
                if idx + 16 <= tex.data.len() {
                    let r = f32::from_ne_bytes([tex.data[idx], tex.data[idx+1], tex.data[idx+2], tex.data[idx+3]]);
                    let g = f32::from_ne_bytes([tex.data[idx+4], tex.data[idx+5], tex.data[idx+6], tex.data[idx+7]]);
                    let b = f32::from_ne_bytes([tex.data[idx+8], tex.data[idx+9], tex.data[idx+10], tex.data[idx+11]]);
                    let a = f32::from_ne_bytes([tex.data[idx+12], tex.data[idx+13], tex.data[idx+14], tex.data[idx+15]]);
                    if let Some(pi) = self.fb.pixel_index(x, y) {
                        self.fb.color[pi] = [r, g, b, a];
                    }
                }
            }
        }
    }

    pub fn end_frame(&mut self) -> Vec<u8> {
        self.fb.to_rgba8(self.rop.state.srgb_write)
    }

    pub fn save_ppm(&self, path: &str) -> std::io::Result<()> {
        use std::io::Write;
        let pixels = self.fb.to_rgba8(self.rop.state.srgb_write);
        let mut file = std::fs::File::create(path)?;
        write!(file, "P6\n{} {}\n255\n", self.width, self.height)?;
        for i in 0..pixels.len()/4 {
            file.write_all(&[pixels[i*4], pixels[i*4+1], pixels[i*4+2]])?;
        }
        Ok(())
    }
}

fn multiply_m4(a: Mat4, b: Mat4) -> Mat4 {
    let mut r = Mat4::identity();
    for i in 0..4 {
        for j in 0..4 {
            r.m[j][i] = a.m[0][i]*b.m[j][0] + a.m[1][i]*b.m[j][1]
                       + a.m[2][i]*b.m[j][2] + a.m[3][i]*b.m[j][3];
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pipeline_creation() {
        let pipe = GraphicsPipeline::new(64, 64);
        assert_eq!(pipe.width, 64);
        assert_eq!(pipe.height, 64);
    }

    #[test]
    fn test_flat_triangle_render() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        pipe.mode = RenderMode::Flat;
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let tri = SceneObject::new_triangle_color(
            Vec3::new(-0.8,-0.8,0.0), Vec3::new(0.8,-0.8,0.0), Vec3::new(0.0,0.8,0.0),
            [1.0,0.0,0.0]);
        let textures: Vec<Texture> = Vec::new();
        pipe.begin_frame();
        pipe.draw_objects(&[tri], &textures);
        let pixels = pipe.end_frame();
        let mut red_pixels = 0;
        for i in 0..pixels.len()/4 {
            if pixels[i*4] > 200 && pixels[i*4+1] < 50 && pixels[i*4+2] < 50 {
                red_pixels += 1;
            }
        }
        assert!(red_pixels > 20);
    }

    #[test]
    fn test_textured_quad_render() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        pipe.mode = RenderMode::Textured;
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let mut tex = Texture::new_2d(32, 32, TextureFormat::RGBA8Unorm, "test");
        tex.fill_checker_rgba8(8);
        let textures = vec![tex];
        let quad = SceneObject::new_quad_textured(1.8, 1.8, 0);
        pipe.begin_frame();
        pipe.draw_objects(&[quad], &textures);
        assert!(pipe.stats.tex_samples > 0);
        assert!(pipe.stats.fragments > 0);
    }

    #[test]
    fn test_save_ppm() {
        let mut pipe = GraphicsPipeline::new(16, 16);
        pipe.mode = RenderMode::Flat;
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let tri = SceneObject::new_triangle_color(
            Vec3::new(-0.8,-0.8,0.0), Vec3::new(0.8,-0.8,0.0), Vec3::new(0.0,0.8,0.0),
            [0.0,1.0,0.0]);
        pipe.begin_frame();
        pipe.draw_objects(&[tri], &[]);
        let tmp = std::env::temp_dir().join("wgeo_test.ppm");
        pipe.save_ppm(tmp.to_str().unwrap()).unwrap();
        assert!(tmp.exists());
        std::fs::remove_file(&tmp).ok();
    }

    #[test]
    fn test_hybrid_rt() {
        let mut pipe = GraphicsPipeline::new(16, 16);
        pipe.mode = RenderMode::HybridRT;
        pipe.rop.state.depth_stencil.depth_enabled = false;
        // Build a simple ground plane triangle for RT
        let tris = vec![
            Triangle::new(
                Vec3::new(-5.0,-1.0,-5.0),
                Vec3::new( 5.0,-1.0,-5.0),
                Vec3::new( 0.0,-1.0, 5.0),
            ),
        ];
        pipe.add_rt_mesh(tris).unwrap();
        let tri = SceneObject::new_triangle_color(
            Vec3::new(-0.8,-0.8,0.0), Vec3::new(0.8,-0.8,0.0), Vec3::new(0.0,0.8,0.0),
            [1.0,1.0,1.0]);
        pipe.begin_frame();
        pipe.draw_objects(&[tri], &[]);
        assert!(pipe.stats.rt_rays > 0);
    }

    #[test]
    fn test_custom_fragment_shader() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        pipe.set_fragment_shader(|fi, _res| {
            // Rainbow based on position
            let r = fi.frag_x as f32 / 32.0;
            let g = fi.frag_y as f32 / 32.0;
            [r, g, 0.5, 1.0]
        });
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let tri = SceneObject::new_triangle_color(
            Vec3::new(-0.8,-0.8,0.0), Vec3::new(0.8,-0.8,0.0), Vec3::new(0.0,0.8,0.0),
            [1.0,1.0,1.0]);
        pipe.begin_frame();
        pipe.draw_objects(&[tri], &[]);
        assert!(pipe.stats.fragments > 0);
        assert_eq!(pipe.mode, RenderMode::Custom);
    }

    #[test]
    fn test_builtin_checkerboard_shader() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        pipe.set_fragment_shader(builtin_shaders::checkerboard_shader);
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let tri = SceneObject::new_triangle_color(
            Vec3::new(-0.8,-0.8,0.0), Vec3::new(0.8,-0.8,0.0), Vec3::new(0.0,0.8,0.0),
            [1.0,1.0,1.0]);
        pipe.begin_frame();
        pipe.draw_objects(&[tri], &[]);
        let pixels = pipe.end_frame();
        let mut dark = 0; let mut bright = 0;
        for i in 0..pixels.len()/4 {
            let v = pixels[i*4];
            if v < 100 { dark += 1; } else if v > 200 { bright += 1; }
        }
        assert!(dark > 5 && bright > 5, "checkerboard should produce both dark and bright pixels (dark={}, bright={})", dark, bright);
    }

    #[test]
    fn test_normal_interpolation() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        pipe.set_fragment_shader(|fi, _res| {
            // normal debug: map nx,ny,nz to RGB (abs)
            [fi.nx.abs(), fi.ny.abs(), fi.nz.abs(), 1.0]
        });
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let tri = SceneObject::new_triangle_color(
            Vec3::new(-0.8,-0.8,0.0), Vec3::new(0.8,-0.8,0.0), Vec3::new(0.0,0.8,0.0),
            [1.0,1.0,1.0]);
        pipe.begin_frame();
        pipe.draw_objects(&[tri], &[]);
        // triangle normal is (0,0,1), so B channel should be high
        let pixels = pipe.end_frame();
        let mut blue_high = 0;
        for i in 0..pixels.len()/4 {
            if pixels[i*4+2] > 200 { blue_high += 1; }
        }
        assert!(blue_high > 20, "expected many blue pixels from +Z normal, got {}", blue_high);
    }

    #[test]
    fn test_compiled_shader_uv_debug() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        // UV debug shader: return vec4(uv.x, uv.y, 0.5, 1.0)
        let qsl = r#"
// weave-shader qslc-core | stage=fragment entry=FS
let c: vec4 = vec4(uv.x, uv.y, 0.5, 1.0);
return c;
"#;
        pipe.set_compiled_shader_qsl(qsl);
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let tri = SceneObject::new_triangle_color(
            Vec3::new(-0.8,-0.8,0.0), Vec3::new(0.8,-0.8,0.0), Vec3::new(0.0,0.8,0.0),
            [1.0,1.0,1.0]);
        pipe.begin_frame();
        pipe.draw_objects(&[tri], &[]);
        assert!(pipe.stats.fragments > 0);
        assert!(pipe.stats.wave_ops > 0);
        assert!(pipe.stats.waves > 0);
        assert_eq!(pipe.mode, RenderMode::CompiledShader);
    }

    #[test]
    fn test_compiled_shader_textured() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        let qsl = r#"
// weave-shader qslc-core | stage=fragment entry=FS
let tex: wave = wtex(0, 0); // decl srv tex: tex2d slot=0
let s: scalar = 0; // decl sampler s: smp slot=0
let uv: wave = wtex(0, 0); // decl input uv: vec2 sem=TEXCOORD
let c: vec4 = wtex(tex, uv, vec2(0.001,0.0), vec2(0.0,0.001));
return c;
"#;
        pipe.set_compiled_shader_qsl(qsl);
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let mut tex = Texture::new_2d(32, 32, TextureFormat::RGBA8Unorm, "white");
        tex.fill_rgba8(255, 255, 255, 255);
        tex.generate_mipmaps();
        let textures = vec![tex];
        let quad = SceneObject::new_quad_textured(1.8, 1.8, 0);
        pipe.begin_frame();
        pipe.draw_objects(&[quad], &textures);
        assert!(pipe.stats.fragments > 0);
        assert!(pipe.stats.wave_ops > 0);
    }

    #[test]
    fn test_compiled_shader_lit() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        let qsl = r#"
// weave-shader qslc-core | stage=fragment entry=FS
let lightDir: scalar = 0; // decl cbuffer CB.lightDir: vec3 slot=0
let ambient: scalar = 0; // decl cbuffer CB.ambient: scalar slot=0
let n: wave = wgeo(0, 0); // decl input n: vec3 sem=NORMAL
let ndl: scalar = wvdot(n, lightDir);
let shade: scalar = (ambient + ((1 - ambient) * max(ndl, 0)));
let c: vec4 = vec4((color.x * shade), (color.y * shade), (color.z * shade), color.w);
return c;
"#;
        pipe.set_compiled_shader_qsl(qsl);
        pipe.resources.light_dir = [0.0, 1.0, 0.0];
        pipe.resources.ambient = 0.2;
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let tri = SceneObject::new_triangle_color(
            Vec3::new(-0.8,-0.8,0.0), Vec3::new(0.8,-0.8,0.0), Vec3::new(0.0,0.8,0.0),
            [1.0,0.0,0.0]);
        pipe.begin_frame();
        pipe.draw_objects(&[tri], &[]);
        assert!(pipe.stats.fragments > 0);
        assert!(pipe.stats.wave_ops > 0);
    }

    #[test]
    fn test_compiled_vertex_shader_identity() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        let vs_qsl = r#"
// weave-shader qslc-core | stage=vertex entry=VSMain
let mvp: scalar = 0; // decl cbuffer CB.mvp: mat4 slot=0
let position: wave = wgeo(0, 0); // decl input position: vec3 sem=POSITION
let uv: wave = wtex(0, 0); // decl input uv: vec2 sem=TEXCOORD
let color: wave = wgeo(0, 1); // decl input color: vec4 sem=COLOR
let normal: wave = wgeo(0, 2); // decl input normal: vec3 sem=NORMAL
let p: vec4 = mul(mvp, vec4(position, 1.0));
let out_uv: vec2 = uv;
let out_color: vec4 = color;
let out_normal: vec3 = normal;
return p;
"#;
        pipe.set_compiled_vertex_shader_qsl(vs_qsl);
        pipe.rop.state.depth_stencil.depth_enabled = false;
        // Use small z = -0.5 and small x/y so perspective projection keeps the triangle in NDC.
        let tri = SceneObject::new_triangle_color(
            Vec3::new(-0.2,-0.2,-0.5), Vec3::new(0.2,-0.2,-0.5), Vec3::new(0.0,0.2,-0.5),
            [0.0,1.0,0.0]);
        pipe.begin_frame();
        pipe.draw_objects(&[tri], &[]);
        assert!(pipe.stats.fragments > 0);
        assert!(pipe.stats.vertices > 0);
    }

    #[test]
    fn test_compiled_shader_textured_with_vs() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        // Identity projection keeps the default z=0 quad inside NDC when VS is used.
        pipe.camera_proj = Mat4::identity();
        pipe.camera_view = Mat4::identity();

        let vs_qsl = r#"
// weave-shader qslc-core | stage=vertex entry=VSMain
let mvp: scalar = 0; // decl cbuffer CB.mvp: mat4 slot=0
let position: wave = wgeo(0, 0); // decl input position: vec3 sem=POSITION
let uv: wave = wtex(0, 0); // decl input uv: vec2 sem=TEXCOORD
let color: wave = wgeo(0, 1); // decl input color: vec4 sem=COLOR
let normal: wave = wgeo(0, 2); // decl input normal: vec3 sem=NORMAL
let p: vec4 = mul(mvp, vec4(position, 1.0));
let out_uv: vec2 = uv;
let out_color: vec4 = color;
let out_normal: vec3 = normal;
return p;
"#;
        let fs_qsl = r#"
// weave-shader qslc-core | stage=fragment entry=FS
let tex: wave = wtex(0, 0); // decl srv tex: tex2d slot=0
let s: scalar = 0; // decl sampler s: smp slot=0
let uv: wave = wtex(0, 0); // decl input uv: vec2 sem=TEXCOORD
let c: vec4 = wtex(tex, uv, vec2(0.001,0.0), vec2(0.0,0.001));
return c;
"#;
        pipe.set_compiled_vertex_shader_qsl(vs_qsl);
        pipe.set_compiled_shader_qsl(fs_qsl);
        pipe.rop.state.depth_stencil.depth_enabled = false;

        let mut tex = Texture::new_2d(32, 32, TextureFormat::RGBA8Unorm, "white");
        tex.fill_rgba8(255, 255, 255, 255);
        tex.generate_mipmaps();
        let quad = SceneObject::new_quad_textured(1.8, 1.8, 0);
        pipe.begin_frame();
        pipe.draw_objects(&[quad], &[tex]);
        assert!(pipe.stats.fragments > 0);
        assert!(pipe.stats.wave_ops > 0);
        assert!(pipe.stats.tex_samples > 0);
    }

    #[test]
    fn test_hlsl_shader_textured() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        let hlsl = r#"
            Texture2D tex : register(t0);
            SamplerState samp : register(s0);
            cbuffer CB : register(b0) { float3 lightDir; float ambient; float time; };
            float4 PSMain(float2 uv : TEXCOORD, float4 color : COLOR, float3 n : NORMAL) : SV_Target {
                return tex2D(tex, uv);
            }
        "#;
        pipe.set_compiled_shader_hlsl(hlsl, "PSMain").unwrap();
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let mut tex = Texture::new_2d(32, 32, TextureFormat::RGBA8Unorm, "white");
        tex.fill_rgba8(255, 255, 255, 255);
        tex.generate_mipmaps();
        let quad = SceneObject::new_quad_textured(1.8, 1.8, 0);
        pipe.begin_frame();
        pipe.draw_objects(&[quad], &[tex]);
        assert!(pipe.stats.fragments > 0);
        assert!(pipe.stats.wave_ops > 0);
        assert!(pipe.stats.tex_samples > 0);
    }

    #[test]
    fn test_uniform_buffer_binding() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        let qsl = r#"
// weave-shader qslc-core | stage=fragment entry=FS
let tint: scalar = 0; // decl cbuffer Params.tint: vec3 slot=0
let bias: scalar = 0; // decl cbuffer Params.bias: scalar slot=0
let shaded: vec3 = vec3((color.x * tint.x) + bias, (color.y * tint.y) + bias, (color.z * tint.z) + bias);
let c: vec4 = vec4(shaded.x, shaded.y, shaded.z, color.w);
return c;
"#;
        pipe.set_compiled_shader_qsl(qsl);
        let mut ub = UniformBuffer::new();
        ub.set_vec3("tint", [0.0, 0.0, 1.0]);
        ub.set_scalar("bias", 0.0);
        pipe.set_uniform_buffer("Params", ub);
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let tri = SceneObject::new_triangle_color(
            Vec3::new(-0.8,-0.8,0.0), Vec3::new(0.8,-0.8,0.0), Vec3::new(0.0,0.8,0.0),
            [1.0,1.0,1.0]);
        pipe.begin_frame();
        pipe.draw_objects(&[tri], &[]);
        assert!(pipe.stats.fragments > 0);
        let pixels = pipe.end_frame();
        let mut blue_high = 0;
        for i in 0..pixels.len()/4 {
            if pixels[i*4+2] > 200 && pixels[i*4] < 50 && pixels[i*4+1] < 50 {
                blue_high += 1;
            }
        }
        assert!(blue_high > 20, "expected many blue pixels from uniform buffer tint, got {}", blue_high);
    }

    #[test]
    fn test_hlsl_pbr_shader() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        pipe.resources.light_dir = [0.0, 0.0, 1.0];
        pipe.resources.ambient = 0.1;
        let hlsl = r#"
            Texture2D albedo : register(t0);
            SamplerState samp : register(s0);
            cbuffer Material : register(b0) { float metallic; float roughness; };
            cbuffer CB : register(b1) { float3 lightDir; float ambient; float time; };
            float4 PSMain(float2 uv : TEXCOORD, float4 color : COLOR, float3 n : NORMAL) : SV_Target {
                float3 N = normalize(n);
                float3 L = normalize(lightDir);
                float ndl = max(dot(N, L), 0.0);
                float4 base = tex2D(albedo, uv);
                float3 viewDir = float3(0.0, 0.0, 1.0);
                float3 H = normalize(L + viewDir);
                float spec = pow(max(dot(N, H), 0.0), 1.0 / max(roughness, 0.001)) * metallic;
                float3 lit = ambient * base.rgb + base.rgb * ndl + float3(spec, spec, spec);
                return float4(lit, base.a);
            }
        "#;
        pipe.set_compiled_shader_hlsl(hlsl, "PSMain").unwrap();
        let mut mat = UniformBuffer::new();
        mat.set_scalar("metallic", 0.5);
        mat.set_scalar("roughness", 0.5);
        pipe.set_uniform_buffer("Material", mat);
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let mut tex = Texture::new_2d(32, 32, TextureFormat::RGBA8Unorm, "white");
        tex.fill_rgba8(255, 255, 255, 255);
        tex.generate_mipmaps();
        let quad = SceneObject::new_quad_textured(1.8, 1.8, 0);
        pipe.begin_frame();
        pipe.draw_objects(&[quad], &[tex]);
        assert!(pipe.stats.fragments > 0);
        assert!(pipe.stats.wave_ops > 0);
        let pixels = pipe.end_frame();
        let mut lit = 0;
        for i in 0..pixels.len()/4 {
            if pixels[i*4] > 50 { lit += 1; }
        }
        assert!(lit > 50, "expected many lit pixels, got {}", lit);
    }

    #[test]
    fn test_hlsl_shader_flat_color() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        let hlsl = r#"
            cbuffer CB : register(b0) { float3 lightDir; float ambient; float time; };
            float4 PSMain(float2 uv : TEXCOORD, float4 color : COLOR, float3 n : NORMAL) : SV_Target {
                return color * 0.5 + float4(0.1, 0.1, 0.1, 0.0);
            }
        "#;
        pipe.set_compiled_shader_hlsl(hlsl, "PSMain").unwrap();
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let tri = SceneObject::new_triangle_color(
            Vec3::new(-0.8,-0.8,0.0), Vec3::new(0.8,-0.8,0.0), Vec3::new(0.0,0.8,0.0),
            [0.0,1.0,0.0]);
        pipe.begin_frame();
        pipe.draw_objects(&[tri], &[]);
        assert!(pipe.stats.fragments > 0);
        assert!(pipe.stats.wave_ops > 0);
        assert_eq!(pipe.mode, RenderMode::CompiledShader);
    }

    #[test]
    fn test_hlsl_shader_uv_debug() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        let hlsl = r#"
            cbuffer CB : register(b0) { float3 lightDir; float ambient; float time; };
            float4 PSMain(float2 uv : TEXCOORD, float4 color : COLOR, float3 n : NORMAL) : SV_Target {
                return float4(uv.x, uv.y, 0.5, 1.0);
            }
        "#;
        pipe.set_compiled_shader_hlsl(hlsl, "PSMain").unwrap();
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let tri = SceneObject::new_triangle_color(
            Vec3::new(-0.8,-0.8,0.0), Vec3::new(0.8,-0.8,0.0), Vec3::new(0.0,0.8,0.0),
            [1.0,1.0,1.0]);
        pipe.begin_frame();
        pipe.draw_objects(&[tri], &[]);
        assert!(pipe.stats.fragments > 0);
        assert!(pipe.stats.wave_ops > 0);
    }

    #[test]
    fn test_hlsl_shader_lit() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        let hlsl = r#"
            cbuffer CB : register(b0) { float3 lightDir; float ambient; float time; };
            float4 PSMain(float2 uv : TEXCOORD, float4 color : COLOR, float3 n : NORMAL) : SV_Target {
                float ndl = max(dot(n, lightDir), 0.0);
                float shade = ambient + (1.0 - ambient) * ndl;
                return float4(color.x*shade, color.y*shade, color.z*shade, color.w);
            }
        "#;
        pipe.set_compiled_shader_hlsl(hlsl, "PSMain").unwrap();
        pipe.resources.light_dir = [0.0, 1.0, 0.0];
        pipe.resources.ambient = 0.2;
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let tri = SceneObject::new_triangle_color(
            Vec3::new(-0.8,-0.8,0.0), Vec3::new(0.8,-0.8,0.0), Vec3::new(0.0,0.8,0.0),
            [1.0,0.0,0.0]);
        pipe.begin_frame();
        pipe.draw_objects(&[tri], &[]);
        assert!(pipe.stats.fragments > 0);
        assert!(pipe.stats.wave_ops > 0);
    }

    #[test]
    fn test_compiled_geometry_shader_end_to_end() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        pipe.camera_proj = Mat4::identity();
        pipe.camera_view = Mat4::identity();

        let gs_qsl = r#"
// weave-shader qslc-core | stage=geometry entry=GSMain max_vertex_count=3
stream_append(output, vec4((0.0 - 0.5), (0.0 - 0.5), 0.0, 1.0));
stream_append(output, vec4( 0.5, (0.0 - 0.5), 0.0, 1.0));
stream_append(output, vec4( 0.0,  0.5, 0.0, 1.0));
"#;
        let fs_qsl = r#"
// weave-shader qslc-core | stage=fragment entry=FS
let c: vec4 = vec4(0.0, 1.0, 0.0, 1.0);
return c;
"#;
        pipe.set_compiled_geometry_shader_qsl(gs_qsl);
        pipe.set_compiled_shader_qsl(fs_qsl);
        pipe.rop.state.depth_stencil.depth_enabled = false;

        // Input triangle is ignored by the GS; GS emits its own NDC triangle.
        let tri = SceneObject::new_triangle_color(
            Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 0.0),
            [1.0, 0.0, 0.0]);
        pipe.begin_frame();
        pipe.draw_objects(&[tri], &[]);
        assert!(pipe.stats.fragments > 0, "expected fragments from GS-generated triangle");
        assert!(pipe.stats.wave_ops > 0, "expected wave_ops from GS execution");
    }

    #[test]
    fn test_compiled_hull_domain_tessellation_end_to_end() {
        let mut pipe = GraphicsPipeline::new(32, 32);
        pipe.camera_proj = Mat4::identity();
        pipe.camera_view = Mat4::identity();

        let hs_qsl = r#"
// weave-shader qslc-core | stage=hull entry=HSMain output_control_points=3
set_edge_tess(0, 2.0);
set_edge_tess(1, 2.0);
set_edge_tess(2, 2.0);
set_inside_tess(2.0);
"#;
        let ds_qsl = r#"
// weave-shader qslc-core | stage=domain entry=DSMain
let uvw: vec3 = domain_location();
let p0: vec4 = patch_load(0, position);
let p1: vec4 = patch_load(1, position);
let p2: vec4 = patch_load(2, position);
let pos: vec4 = p0 * uvw.x + p1 * uvw.y + p2 * uvw.z;
let out_uv: vec2 = vec2(0.0, 0.0);
let out_color: vec4 = vec4(1.0, 0.0, 0.0, 1.0);
let out_normal: vec3 = vec3(0.0, 0.0, 1.0);
let sv_position: vec4 = pos;
"#;
        let fs_qsl = r#"
// weave-shader qslc-core | stage=fragment entry=FS
let c: vec4 = vec4(1.0, 0.0, 0.0, 1.0);
return c;
"#;
        pipe.set_compiled_hull_shader_qsl(hs_qsl);
        pipe.set_compiled_domain_shader_qsl(ds_qsl);
        pipe.set_compiled_shader_qsl(fs_qsl);
        pipe.rop.state.depth_stencil.depth_enabled = false;

        // Input triangle in NDC; hull/domain should subdivide it into 4 triangles.
        let tri = SceneObject::new_triangle_color(
            Vec3::new(-0.5, -0.5, 0.0), Vec3::new(0.5, -0.5, 0.0), Vec3::new(0.0, 0.5, 0.0),
            [1.0, 0.0, 0.0]);
        pipe.begin_frame();
        pipe.draw_objects(&[tri], &[]);
        assert!(pipe.stats.fragments > 0, "expected fragments from tessellated triangle");
        assert!(pipe.stats.wave_ops > 0, "expected wave_ops from hull/domain execution");
    }

    #[test]
    fn test_compiled_raytracing_dispatch_rays_end_to_end() {
        let mut pipe = GraphicsPipeline::new(16, 16);

        // Ground plane triangle facing the camera.
        pipe.add_rt_acceleration_triangle(
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new( 1.0, -1.0, 0.0),
            Vec3::new( 0.0,  1.0, 0.0),
            0,
        );

        let rg_qsl = r#"
// weave-shader qslc-core | stage=raygen entry=RGMain
let output: wave = wtex(0, 0); // decl uav output: rwtexture2d slot=0
let uv: V2 = vec2(dispatch_rays_index.x / dispatch_rays_dimensions.x, dispatch_rays_index.y / dispatch_rays_dimensions.y);
let x: scalar = (uv.x - 0.5) * 2.0;
let y: scalar = (uv.y - 0.5) * 2.0;
let origin: V3 = vec3(0.0, 0.0, (0.0 - 2.0));
let dir: V3 = vec3(x, y, 1.0);
let payload: V4 = wrttrace(1, 0, 255, origin, dir, 0.001, 100.0, vec4(0.0, 0.0, 0.0, 0.0));
rwstore(output, dispatch_rays_index.xy, payload);
"#;
        let ch_qsl = r#"
// weave-shader qslc-core | stage=closesthit entry=CHMain
let n: V3 = hit_normal;
let c: V4 = vec4(abs(n.x), abs(n.y), abs(n.z), 1.0);
let payload: V4 = c;
"#;
        let miss_qsl = r#"
// weave-shader qslc-core | stage=miss entry=MissMain
let payload: V4 = vec4(0.1, 0.1, 0.2, 1.0);
"#;

        pipe.set_compiled_raygen_shader_qsl(rg_qsl);
        pipe.set_compiled_closesthit_shader_qsl(ch_qsl);
        pipe.set_compiled_miss_shader_qsl(miss_qsl);

        pipe.begin_frame();
        pipe.dispatch_rays([16, 16, 1]).unwrap();
        assert!(pipe.stats.rt_rays > 0, "expected rt_rays from dispatch_rays");

        let pixels = pipe.end_frame();
        // The ground plane is hit by center rays; expect non-background colors there.
        let mut lit_pixels = 0;
        for i in 0..pixels.len() / 4 {
            if pixels[i * 4] > 30 || pixels[i * 4 + 1] > 30 || pixels[i * 4 + 2] > 30 {
                lit_pixels += 1;
            }
        }
        assert!(lit_pixels > 0, "expected at least one lit pixel from closest-hit shader");
    }
}
