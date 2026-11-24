//! WShader - Wave-SIMD fragment shader executor.
//!
//! Interprets Weave-QSL SSA form produced by `weave_shader::qsl_gen`, running on
//! a 32-lane wavefront model. Each QSL instruction is counted as one wave-op
//! for cycle-accurate performance modeling.
//!
//! The executor connects to the fixed-function units WTEX (texture sampler),
//! WROP (blend/write), and provides WVDISCARD/WVOUT semantics.

use super::wtex::{Texture, TextureSampler};

/// Scalar f32 value per-lane (single lane in this reference interpreter).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum QslVal {
    S(f32),
    V2([f32; 2]),
    V3([f32; 3]),
    V4([f32; 4]),
    M4([[f32; 4]; 4]),
    Undef,
}

impl QslVal {
    pub fn as_scalar(&self) -> f32 {
        match self { QslVal::S(x) => *x, QslVal::V2(v) => v[0], QslVal::V3(v) => v[0], QslVal::V4(v) => v[0], QslVal::M4(_) => 0.0, QslVal::Undef => 0.0 }
    }
    pub fn as_v4(&self) -> [f32; 4] {
        match *self {
            QslVal::V4(v) => v,
            QslVal::V3(v) => [v[0], v[1], v[2], 1.0],
            QslVal::V2(v) => [v[0], v[1], 0.0, 1.0],
            QslVal::S(x) => [x; 4],
            QslVal::M4(_) => [0.0; 4],
            QslVal::Undef => [0.0; 4],
        }
    }
    pub fn as_v2(&self) -> [f32; 2] {
        match *self {
            QslVal::V2(v) => v,
            QslVal::V3(v) => [v[0], v[1]],
            QslVal::V4(v) => [v[0], v[1]],
            QslVal::S(x) => [x; 2],
            QslVal::M4(_) => [0.0; 2],
            QslVal::Undef => [0.0; 2],
        }
    }
    pub fn as_v3(&self) -> [f32; 3] {
        match *self {
            QslVal::V3(v) => v,
            QslVal::V2(v) => [v[0], v[1], 0.0],
            QslVal::V4(v) => [v[0], v[1], v[2]],
            QslVal::S(x) => [x; 3],
            QslVal::M4(_) => [0.0; 3],
            QslVal::Undef => [0.0; 3],
        }
    }
    pub fn as_m4(&self) -> [[f32; 4]; 4] {
        match *self {
            QslVal::M4(m) => m,
            _ => [[0.0;4];4],
        }
    }
    pub fn swizzle(&self, sw: &[char]) -> QslVal {
        let v = self.as_v4();
        let map = |c: char| -> f32 { match c {
            'x'|'r' => v[0], 'y'|'g' => v[1], 'z'|'b' => v[2], 'w'|'a' => v[3],
            _ => 0.0,
        }};
        match sw.len() {
            1 => QslVal::S(map(sw[0])),
            2 => QslVal::V2([map(sw[0]), map(sw[1])]),
            3 => QslVal::V3([map(sw[0]), map(sw[1]), map(sw[2])]),
            4 => QslVal::V4([map(sw[0]), map(sw[1]), map(sw[2]), map(sw[3])]),
            _ => QslVal::Undef,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Ty { Scalar, V2, V3, V4, Mat4 }

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Num(f32),
    /// String literal. `qslc`'s grammar admits them; the wave-lane IR has no
    /// string registers, so they evaluate to `QslVal::Undef`.
    Str(String),
    Var(String),
    Swizzle(Box<Expr>, String),
    BinOp(Box<Expr>, BinOp, Box<Expr>),
    UnaryNeg(Box<Expr>),
    /// `base[index]`. Unreachable from `qslc`'s parser today (its `parse_postfix`
    /// has no `[` production) but present in `qslc::ast::Expr`, so lowered for
    /// completeness.
    Index(Box<Expr>, Box<Expr>),
    /// `lhs = rhs` used as an expression. A statement-level assignment lowers to
    /// [`Stmt::Assign`] instead.
    Assign(Box<Expr>, Box<Expr>),
    Construct(String, Vec<Expr>),
    Call(String, Vec<Expr>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    Pow,
    Mod,
    And,
    Or,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Neq,
    Lt,
    Gt,
    Leq,
    Geq,
}

#[derive(Debug, Clone)]
pub struct LetInstr { pub var: String, pub ty: Ty, pub expr: Expr }

#[derive(Debug, Clone)]
pub enum Stmt {
    Let(LetInstr),
    /// Register write. `op` is the compound-assignment operator (`+=` ->`Some(Add)`).
    Assign { target: String, rhs: Expr, op: Option<BinOp> },
    Return(String),
    Discard,
    Expr(Expr),
    If { cond: Expr, then_body: Vec<Stmt>, else_body: Vec<Stmt> },
    While { cond: Expr, body: Vec<Stmt> },
    Loop { body: Vec<Stmt>, count: Option<Expr> },
    Break,
    Continue,
}

#[derive(Debug, Clone)]
pub struct CompiledFragmentShader {
    pub stmts: Vec<Stmt>,
    pub ret_var: String,
    pub inputs: Vec<(String, Ty)>,
    pub cbuf_slots: Vec<(String, Vec<(String, Ty)>)>,
    pub srv_slots: Vec<(String, usize)>,
    pub smp_slots: Vec<(String, usize)>,
    pub instruction_count: u32,
}

#[derive(Debug, Clone)]
pub struct CompiledVertexShader {
    pub stmts: Vec<Stmt>,
    pub ret_var: String,
    pub inputs: Vec<(String, Ty)>,
    pub outputs: Vec<(String, Ty)>,
    pub cbuf_slots: Vec<(String, Vec<(String, Ty)>)>,
    pub srv_slots: Vec<(String, usize)>,
    pub smp_slots: Vec<(String, usize)>,
    pub instruction_count: u32,
}

impl CompiledVertexShader {
    pub fn output_index(&self, name: &str) -> Option<usize> {
        self.outputs.iter().position(|(n, _)| n == name)
    }
}

#[derive(Debug, Clone)]
pub struct CompiledComputeShader {
    pub stmts: Vec<Stmt>,
    pub thread_group_size: [u32; 3],
    pub cbuf_slots: Vec<(String, Vec<(String, Ty)>)>,
    pub srv_slots: Vec<(String, usize)>,
    pub uav_slots: Vec<(String, usize)>,
    pub smp_slots: Vec<(String, usize)>,
    pub group_shared: Vec<(String, Ty, usize)>, // name, type, element count
    pub instruction_count: u32,
}

#[derive(Debug, Clone)]
pub struct CompiledGeometryShader {
    pub stmts: Vec<Stmt>,
    pub max_vertex_count: u32,
    pub cbuf_slots: Vec<(String, Vec<(String, Ty)>)>,
    pub srv_slots: Vec<(String, usize)>,
    pub smp_slots: Vec<(String, usize)>,
    pub instruction_count: u32,
}

#[derive(Debug, Clone)]
pub struct CompiledRayGenShader {
    pub stmts: Vec<Stmt>,
    pub cbuf_slots: Vec<(String, Vec<(String, Ty)>)>,
    pub srv_slots: Vec<(String, usize)>,
    pub uav_slots: Vec<(String, usize)>,
    pub smp_slots: Vec<(String, usize)>,
    pub instruction_count: u32,
}

#[derive(Debug, Clone)]
pub struct CompiledClosestHitShader {
    pub stmts: Vec<Stmt>,
    pub cbuf_slots: Vec<(String, Vec<(String, Ty)>)>,
    pub srv_slots: Vec<(String, usize)>,
    pub smp_slots: Vec<(String, usize)>,
    pub instruction_count: u32,
}

#[derive(Debug, Clone)]
pub struct CompiledMissShader {
    pub stmts: Vec<Stmt>,
    pub cbuf_slots: Vec<(String, Vec<(String, Ty)>)>,
    pub srv_slots: Vec<(String, usize)>,
    pub smp_slots: Vec<(String, usize)>,
    pub instruction_count: u32,
}

/// Hull (tessellation control) shader.
#[derive(Debug, Clone)]
pub struct CompiledHullShader {
    pub stmts: Vec<Stmt>,
    pub output_control_points: u32,
    pub cbuf_slots: Vec<(String, Vec<(String, Ty)>)>,
    pub srv_slots: Vec<(String, usize)>,
    pub smp_slots: Vec<(String, usize)>,
    pub instruction_count: u32,
}

/// Domain (tessellation evaluation) shader.
#[derive(Debug, Clone)]
pub struct CompiledDomainShader {
    pub stmts: Vec<Stmt>,
    pub cbuf_slots: Vec<(String, Vec<(String, Ty)>)>,
    pub srv_slots: Vec<(String, usize)>,
    pub smp_slots: Vec<(String, usize)>,
    pub instruction_count: u32,
}

/// Ray descriptor (origin, direction, tmin, tmax).
#[derive(Debug, Clone, Copy)]
pub struct RayDesc {
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub tmin: f32,
    pub tmax: f32,
}

/// Hit attributes returned by intersection.
#[derive(Debug, Clone, Copy, Default)]
pub struct HitAttributes {
    pub t: f32,
    pub bary: [f32; 2],
    pub tri_index: u32,
    pub instance_id: u32,
}

/// Per-ray payload passed between RayGen / ClosestHit / Miss.
#[derive(Debug, Clone, Copy)]
pub struct RayPayload {
    pub data: [f32; 4],
}

impl Default for RayPayload {
    fn default() -> Self { RayPayload { data: [0.0; 4] } }
}

/// Axis-aligned bounding box.
#[derive(Debug, Clone, Copy)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// Triangle geometry in world space.
#[derive(Debug, Clone, Copy)]
pub struct RtTriangle {
    pub v0: [f32; 3],
    pub v1: [f32; 3],
    pub v2: [f32; 3],
    pub instance_id: u32,
}

/// Minimal ray-tracing acceleration structure: flat list of triangles + optional AABBs.
#[derive(Debug, Clone, Default)]
pub struct RaytracingAccelerationStructure {
    pub triangles: Vec<RtTriangle>,
    pub aabbs: Vec<Aabb>,
}

impl RaytracingAccelerationStructure {
    pub fn new() -> Self { Self::default() }

    pub fn add_triangle(&mut self, v0: [f32; 3], v1: [f32; 3], v2: [f32; 3], instance_id: u32) {
        self.triangles.push(RtTriangle { v0, v1, v2, instance_id });
        let min = [
            v0[0].min(v1[0]).min(v2[0]),
            v0[1].min(v1[1]).min(v2[1]),
            v0[2].min(v1[2]).min(v2[2]),
        ];
        let max = [
            v0[0].max(v1[0]).max(v2[0]),
            v0[1].max(v1[1]).max(v2[1]),
            v0[2].max(v1[2]).max(v2[2]),
        ];
        self.aabbs.push(Aabb { min, max });
    }

    /// Moller-Trumbore ray-triangle intersection. Returns hit attributes if any.
    pub fn trace(&self, ray: &RayDesc) -> Option<HitAttributes> {
        let mut closest: Option<HitAttributes> = None;
        let mut closest_t = ray.tmax;
        for (i, tri) in self.triangles.iter().enumerate() {
            if let Some((t, u, v)) = Self::intersect_triangle(ray, tri) {
                if t >= ray.tmin && t <= closest_t {
                    closest_t = t;
                    closest = Some(HitAttributes {
                        t,
                        bary: [u, v],
                        tri_index: i as u32,
                        instance_id: tri.instance_id,
                    });
                }
            }
        }
        closest
    }

    fn intersect_triangle(ray: &RayDesc, tri: &RtTriangle) -> Option<(f32, f32, f32)> {
        let edge1 = [tri.v1[0]-tri.v0[0], tri.v1[1]-tri.v0[1], tri.v1[2]-tri.v0[2]];
        let edge2 = [tri.v2[0]-tri.v0[0], tri.v2[1]-tri.v0[1], tri.v2[2]-tri.v0[2]];
        let h = cross(ray.direction, edge2);
        let a = dot(edge1, h);
        if a.abs() < 1e-6 { return None; }
        let f = 1.0 / a;
        let s = [ray.origin[0]-tri.v0[0], ray.origin[1]-tri.v0[1], ray.origin[2]-tri.v0[2]];
        let u = f * dot(s, h);
        if u < 0.0 || u > 1.0 { return None; }
        let q = cross(s, edge1);
        let v = f * dot(ray.direction, q);
        if v < 0.0 || u + v > 1.0 { return None; }
        let t = f * dot(edge2, q);
        if t > ray.tmin && t < ray.tmax { Some((t, u, v)) } else { None }
    }
}

fn dot(a: [f32;3], b: [f32;3]) -> f32 { a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }
fn cross(a: [f32;3], b: [f32;3]) -> [f32;3] {
    [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
}

// ── qslc-core QSL front-end ──────────────────────────────────────────
//
// Every entry point below reads the **qslc-core QSL dialect** through
// `crate::qsl_front`, which drives `qslc`'s own lexer and parser
// (`qslc::token::Lexer` / `qslc::ast::Parser`). watt-rt keeps no shader
// grammar of its own: `qsl_front` documents the dialect's declaration-comment
// convention and the two adaptations applied between qslc's AST and this IR.
//
// A program is a bare statement list (optionally preceded by the
// `// weave-shader qslc-core | stage=… entry=…` header comment). Declarations
// travel in trailing `// decl …` comments and become the binding tables below;
// they contribute no executable statements.

/// Read a qslc-core program for `stage`, asserting the header agrees.
///
/// Malformed source panics with the qslc diagnostics, which is the contract the
/// previous dialect's parser had (it asserted on the same conditions).
fn read_qsl(source: &str, stage: &str, what: &str) -> crate::qsl_front::CompiledQsl {
    match crate::qsl_front::compile_module(source) {
        Ok(compiled) => {
            if let Some(declared) = compiled.meta.stage.as_deref() {
                if declared != stage {
                    panic!(
                        "{}: qslc-core header declares stage={}, but this entry point reads stage={}",
                        what, declared, stage
                    );
                }
            }
            compiled
        }
        Err(errors) => panic!(
            "{}: cannot read the qslc-core QSL program:\n  {}",
            what,
            errors.join("\n  ")
        ),
    }
}

/// Stage-parameter list seen by a fragment shader, plus whatever the program
/// declared on top of it.
fn fragment_inputs(declared: &[(String, Ty)]) -> Vec<(String, Ty)> {
    let mut inputs = vec![
        ("uv".to_string(), Ty::V2),
        ("color".to_string(), Ty::V4),
        ("n".to_string(), Ty::V3),
        ("pos".to_string(), Ty::V4),
        ("frag_coord".to_string(), Ty::V2),
    ];
    for (name, ty) in declared {
        if !inputs.iter().any(|(n, _)| n == name) {
            inputs.push((name.clone(), ty.clone()));
        }
    }
    inputs
}

fn vertex_inputs(declared: &[(String, Ty)]) -> Vec<(String, Ty)> {
    let mut inputs = vec![
        ("position".to_string(), Ty::V3),
        ("uv".to_string(), Ty::V2),
        ("color".to_string(), Ty::V4),
        ("normal".to_string(), Ty::V3),
    ];
    for (name, ty) in declared {
        if !inputs.iter().any(|(n, _)| n == name) {
            inputs.push((name.clone(), ty.clone()));
        }
    }
    inputs
}

/// `sv_position` is always an output; the `out_*` interpolants count as outputs
/// when the program writes them.
fn vertex_outputs(stmts: &[Stmt]) -> Vec<(String, Ty)> {
    let mut outputs = vec![("sv_position".to_string(), Ty::V4)];
    for stmt in stmts {
        if let Stmt::Let(l) = stmt {
            match l.var.as_str() {
                "out_uv" => outputs.push(("out_uv".to_string(), Ty::V2)),
                "out_color" => outputs.push(("out_color".to_string(), Ty::V4)),
                "out_normal" => outputs.push(("out_normal".to_string(), Ty::V3)),
                _ => {}
            }
        }
    }
    outputs
}

/// Parse a qslc-core fragment (pixel) QSL program.
pub fn parse_qsl_fragment(qsl: &str) -> CompiledFragmentShader {
    let compiled = read_qsl(qsl, "fragment", "parse_qsl_fragment");
    let instruction_count = compiled.stmts.len() as u32;
    CompiledFragmentShader {
        stmts: compiled.stmts,
        ret_var: compiled.ret_var,
        inputs: fragment_inputs(&compiled.meta.inputs),
        cbuf_slots: compiled.meta.cbuffers,
        srv_slots: compiled.meta.srvs,
        smp_slots: compiled.meta.samplers,
        instruction_count,
    }
}

/// Parse a qslc-core vertex QSL program.
///
/// Stage inputs are `position` (vec3), `uv` (vec2), `color` (vec4) and `normal`
/// (vec3); outputs are `sv_position` plus the `out_uv` / `out_color` /
/// `out_normal` registers the program writes.
pub fn parse_qsl_vertex(qsl: &str) -> CompiledVertexShader {
    let compiled = read_qsl(qsl, "vertex", "parse_qsl_vertex");
    let instruction_count = compiled.stmts.len() as u32;
    CompiledVertexShader {
        outputs: vertex_outputs(&compiled.stmts),
        stmts: compiled.stmts,
        ret_var: compiled.ret_var,
        inputs: vertex_inputs(&compiled.meta.inputs),
        cbuf_slots: compiled.meta.cbuffers,
        srv_slots: compiled.meta.srvs,
        smp_slots: compiled.meta.samplers,
        instruction_count,
    }
}

/// Parse a qslc-core compute QSL program.
///
/// The dispatch shape comes from the header's `wave_size=x,y,z`; declarations
/// supply `decl srv` / `decl uav` / `decl sampler` / `decl cbuffer` /
/// `decl groupshared` bindings.
pub fn parse_qsl_compute(qsl: &str) -> CompiledComputeShader {
    let compiled = read_qsl(qsl, "compute", "parse_qsl_compute");
    let instruction_count = compiled.stmts.len() as u32;
    CompiledComputeShader {
        stmts: compiled.stmts,
        thread_group_size: compiled.meta.wave_size.unwrap_or([1, 1, 1]),
        cbuf_slots: compiled.meta.cbuffers,
        srv_slots: compiled.meta.srvs,
        uav_slots: compiled.meta.uavs,
        smp_slots: compiled.meta.samplers,
        group_shared: compiled.meta.group_shared,
        instruction_count,
    }
}

/// Parse a qslc-core geometry QSL program.
///
/// The output vertex limit comes from the header's `max_vertex_count=n`.
pub fn parse_qsl_geometry(qsl: &str) -> CompiledGeometryShader {
    let compiled = read_qsl(qsl, "geometry", "parse_qsl_geometry");
    let instruction_count = compiled.stmts.len() as u32;
    CompiledGeometryShader {
        stmts: compiled.stmts,
        max_vertex_count: compiled.meta.max_vertex_count.unwrap_or(64),
        cbuf_slots: compiled.meta.cbuffers,
        srv_slots: compiled.meta.srvs,
        smp_slots: compiled.meta.samplers,
        instruction_count,
    }
}

/// Parse a qslc-core ray-generation QSL program.
pub fn parse_qsl_raygen(qsl: &str) -> CompiledRayGenShader {
    let compiled = read_qsl(qsl, "raygen", "parse_qsl_raygen");
    let instruction_count = compiled.stmts.len() as u32;
    CompiledRayGenShader {
        stmts: compiled.stmts,
        cbuf_slots: compiled.meta.cbuffers,
        srv_slots: compiled.meta.srvs,
        uav_slots: compiled.meta.uavs,
        smp_slots: compiled.meta.samplers,
        instruction_count,
    }
}

/// Parse a qslc-core closest-hit QSL program.
pub fn parse_qsl_closesthit(qsl: &str) -> CompiledClosestHitShader {
    let compiled = read_qsl(qsl, "closesthit", "parse_qsl_closesthit");
    let instruction_count = compiled.stmts.len() as u32;
    CompiledClosestHitShader {
        stmts: compiled.stmts,
        cbuf_slots: compiled.meta.cbuffers,
        srv_slots: compiled.meta.srvs,
        smp_slots: compiled.meta.samplers,
        instruction_count,
    }
}

/// Parse a qslc-core miss QSL program.
pub fn parse_qsl_miss(qsl: &str) -> CompiledMissShader {
    let compiled = read_qsl(qsl, "miss", "parse_qsl_miss");
    let instruction_count = compiled.stmts.len() as u32;
    CompiledMissShader {
        stmts: compiled.stmts,
        cbuf_slots: compiled.meta.cbuffers,
        srv_slots: compiled.meta.srvs,
        smp_slots: compiled.meta.samplers,
        instruction_count,
    }
}

/// Parse a qslc-core hull (tessellation control) QSL program.
///
/// The output control point count comes from the header's
/// `output_control_points=n`.
pub fn parse_qsl_hull(qsl: &str) -> CompiledHullShader {
    let compiled = read_qsl(qsl, "hull", "parse_qsl_hull");
    let instruction_count = compiled.stmts.len() as u32;
    CompiledHullShader {
        stmts: compiled.stmts,
        output_control_points: compiled.meta.output_control_points.unwrap_or(3),
        cbuf_slots: compiled.meta.cbuffers,
        srv_slots: compiled.meta.srvs,
        smp_slots: compiled.meta.samplers,
        instruction_count,
    }
}

/// Parse a qslc-core domain (tessellation evaluation) QSL program.
pub fn parse_qsl_domain(qsl: &str) -> CompiledDomainShader {
    let compiled = read_qsl(qsl, "domain", "parse_qsl_domain");
    let instruction_count = compiled.stmts.len() as u32;
    CompiledDomainShader {
        stmts: compiled.stmts,
        cbuf_slots: compiled.meta.cbuffers,
        srv_slots: compiled.meta.srvs,
        smp_slots: compiled.meta.samplers,
        instruction_count,
    }
}

/// Read a qslc-core program without binding it to a stage, returning the raw
/// statement list and its declared metadata.
///
/// This is the escape hatch for callers that want to inspect a program (or feed
/// it to `shader_executor`) without going through a stage-specific wrapper.
pub fn compile_qsl_program(qsl: &str) -> crate::qsl_front::CompiledQsl {
    match crate::qsl_front::compile_module(qsl) {
        Ok(compiled) => compiled,
        Err(errors) => panic!(
            "cannot read the qslc-core QSL program:\n  {}",
            errors.join("\n  ")
        ),
    }
}

// ── Execution context ────────────────────────────────────────────────

/// Generic uniform buffer that can be bound to a named cbuffer.
#[derive(Debug, Clone, Default)]
pub struct UniformBuffer {
    pub values: std::collections::HashMap<String, QslVal>,
}

impl UniformBuffer {
    pub fn new() -> Self { Self::default() }
    pub fn set_scalar(&mut self, name: &str, v: f32) { self.values.insert(name.into(), QslVal::S(v)); }
    pub fn set_vec2(&mut self, name: &str, v: [f32; 2]) { self.values.insert(name.into(), QslVal::V2(v)); }
    pub fn set_vec3(&mut self, name: &str, v: [f32; 3]) { self.values.insert(name.into(), QslVal::V3(v)); }
    pub fn set_vec4(&mut self, name: &str, v: [f32; 4]) { self.values.insert(name.into(), QslVal::V4(v)); }
    pub fn set_mat4(&mut self, name: &str, v: [[f32; 4]; 4]) { self.values.insert(name.into(), QslVal::M4(v)); }
    pub fn get(&self, name: &str) -> Option<QslVal> { self.values.get(name).copied() }
}

/// Simple in-memory + disk cache for compiled shaders. Stores source-keyed QSL
/// source so shaders can be re-parsed on load without re-running the HLSL compiler.
#[derive(Debug, Clone, Default)]
pub struct ShaderCache {
    fragment_qsl: std::collections::HashMap<String, String>,
    vertex_qsl: std::collections::HashMap<String, String>,
    geometry_qsl: std::collections::HashMap<String, String>,
    raygen_qsl: std::collections::HashMap<String, String>,
    closesthit_qsl: std::collections::HashMap<String, String>,
    miss_qsl: std::collections::HashMap<String, String>,
    hull_qsl: std::collections::HashMap<String, String>,
    domain_qsl: std::collections::HashMap<String, String>,
    compute_qsl: std::collections::HashMap<String, String>,
}

impl ShaderCache {
    pub fn new() -> Self { Self::default() }

    pub fn get_fragment(&self, key: &str) -> Option<CompiledFragmentShader> {
        self.fragment_qsl.get(key).map(|qsl| parse_qsl_fragment(qsl))
    }
    pub fn insert_fragment(&mut self, key: &str, qsl: &str) { self.fragment_qsl.insert(key.to_string(), qsl.to_string()); }

    pub fn get_vertex(&self, key: &str) -> Option<CompiledVertexShader> {
        self.vertex_qsl.get(key).map(|qsl| parse_qsl_vertex(qsl))
    }
    pub fn insert_vertex(&mut self, key: &str, qsl: &str) { self.vertex_qsl.insert(key.to_string(), qsl.to_string()); }

    pub fn get_geometry(&self, key: &str) -> Option<CompiledGeometryShader> {
        self.geometry_qsl.get(key).map(|qsl| parse_qsl_geometry(qsl))
    }
    pub fn insert_geometry(&mut self, key: &str, qsl: &str) { self.geometry_qsl.insert(key.to_string(), qsl.to_string()); }

    pub fn get_raygen(&self, key: &str) -> Option<CompiledRayGenShader> {
        self.raygen_qsl.get(key).map(|qsl| parse_qsl_raygen(qsl))
    }
    pub fn insert_raygen(&mut self, key: &str, qsl: &str) { self.raygen_qsl.insert(key.to_string(), qsl.to_string()); }

    pub fn get_closesthit(&self, key: &str) -> Option<CompiledClosestHitShader> {
        self.closesthit_qsl.get(key).map(|qsl| parse_qsl_closesthit(qsl))
    }
    pub fn insert_closesthit(&mut self, key: &str, qsl: &str) { self.closesthit_qsl.insert(key.to_string(), qsl.to_string()); }

    pub fn get_miss(&self, key: &str) -> Option<CompiledMissShader> {
        self.miss_qsl.get(key).map(|qsl| parse_qsl_miss(qsl))
    }
    pub fn insert_miss(&mut self, key: &str, qsl: &str) { self.miss_qsl.insert(key.to_string(), qsl.to_string()); }

    pub fn get_hull(&self, key: &str) -> Option<CompiledHullShader> {
        self.hull_qsl.get(key).map(|qsl| parse_qsl_hull(qsl))
    }
    pub fn insert_hull(&mut self, key: &str, qsl: &str) { self.hull_qsl.insert(key.to_string(), qsl.to_string()); }

    pub fn get_domain(&self, key: &str) -> Option<CompiledDomainShader> {
        self.domain_qsl.get(key).map(|qsl| parse_qsl_domain(qsl))
    }
    pub fn insert_domain(&mut self, key: &str, qsl: &str) { self.domain_qsl.insert(key.to_string(), qsl.to_string()); }

    pub fn get_compute(&self, key: &str) -> Option<CompiledComputeShader> {
        self.compute_qsl.get(key).map(|qsl| parse_qsl_compute(qsl))
    }
    pub fn insert_compute(&mut self, key: &str, qsl: &str) { self.compute_qsl.insert(key.to_string(), qsl.to_string()); }

    /// Save cache to disk as a simple binary format: header, count, then for each
    /// entry: key_len (u32), key bytes, stage (u8), qsl_len (u32), qsl bytes.
    pub fn save_to_file(&self, path: &str) -> std::io::Result<()> {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"WSCA");
        let total = self.fragment_qsl.len() + self.vertex_qsl.len() + self.geometry_qsl.len()
            + self.raygen_qsl.len() + self.closesthit_qsl.len() + self.miss_qsl.len()
            + self.hull_qsl.len() + self.domain_qsl.len() + self.compute_qsl.len();
        buf.extend_from_slice(&(total as u32).to_le_bytes());
        for (k, qsl) in &self.fragment_qsl {
            Self::write_entry(&mut buf, k, 0, qsl);
        }
        for (k, qsl) in &self.vertex_qsl {
            Self::write_entry(&mut buf, k, 1, qsl);
        }
        for (k, qsl) in &self.geometry_qsl {
            Self::write_entry(&mut buf, k, 2, qsl);
        }
        for (k, qsl) in &self.raygen_qsl {
            Self::write_entry(&mut buf, k, 3, qsl);
        }
        for (k, qsl) in &self.closesthit_qsl {
            Self::write_entry(&mut buf, k, 4, qsl);
        }
        for (k, qsl) in &self.miss_qsl {
            Self::write_entry(&mut buf, k, 5, qsl);
        }
        for (k, qsl) in &self.hull_qsl {
            Self::write_entry(&mut buf, k, 6, qsl);
        }
        for (k, qsl) in &self.domain_qsl {
            Self::write_entry(&mut buf, k, 7, qsl);
        }
        for (k, qsl) in &self.compute_qsl {
            Self::write_entry(&mut buf, k, 8, qsl);
        }
        std::fs::write(path, buf)
    }

    /// Load cache from disk. Existing entries are overwritten by loaded ones.
    pub fn load_from_file(path: &str) -> std::io::Result<Self> {
        use std::io::Read;
        let mut file = std::fs::File::open(path)?;
        let mut data = Vec::new();
        file.read_to_end(&mut data)?;
        if data.len() < 8 || &data[0..4] != b"WSCA" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad shader cache header"));
        }
        let count = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        let mut cache = ShaderCache::new();
        let mut pos = 8usize;
        for _ in 0..count {
            if pos + 4 > data.len() { break; }
            let key_len = u32::from_le_bytes([data[pos], data[pos+1], data[pos+2], data[pos+3]]) as usize;
            pos += 4;
            let key = String::from_utf8_lossy(&data[pos..pos+key_len]).to_string();
            pos += key_len;
            if pos >= data.len() { break; }
            let stage = data[pos];
            pos += 1;
            if pos + 4 > data.len() { break; }
            let qsl_len = u32::from_le_bytes([data[pos], data[pos+1], data[pos+2], data[pos+3]]) as usize;
            pos += 4;
            let qsl = String::from_utf8_lossy(&data[pos..pos+qsl_len]).to_string();
            pos += qsl_len;
            match stage {
                0 => cache.fragment_qsl.insert(key, qsl),
                1 => cache.vertex_qsl.insert(key, qsl),
                2 => cache.geometry_qsl.insert(key, qsl),
                3 => cache.raygen_qsl.insert(key, qsl),
                4 => cache.closesthit_qsl.insert(key, qsl),
                5 => cache.miss_qsl.insert(key, qsl),
                6 => cache.hull_qsl.insert(key, qsl),
                7 => cache.domain_qsl.insert(key, qsl),
                8 => cache.compute_qsl.insert(key, qsl),
                _ => None,
            };
        }
        Ok(cache)
    }

    fn write_entry(buf: &mut Vec<u8>, key: &str, stage: u8, qsl: &str) {
        let key_bytes = key.as_bytes();
        buf.extend_from_slice(&(key_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(key_bytes);
        buf.push(stage);
        let qsl_bytes = qsl.as_bytes();
        buf.extend_from_slice(&(qsl_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(qsl_bytes);
    }
}

/// Runtime state shared between RayGen / ClosestHit / Miss / TraceRay.
/// Payload is owned so it can be passed by raw pointer without nested borrow conflicts.
pub struct RayExecState<'a> {
    pub ray_desc: Option<RayDesc>,
    pub payload: RayPayload,
    pub hit_attrs: Option<HitAttributes>,
    pub acceleration_structure: &'a RaytracingAccelerationStructure,
    pub closesthit_shader: Option<&'a CompiledClosestHitShader>,
    pub miss_shader: Option<&'a CompiledMissShader>,
    pub cbuf0: &'a Cbuf0,
    pub uniforms: &'a std::collections::HashMap<String, UniformBuffer>,
    pub srv_textures: &'a [Texture],
}

pub struct ShaderExecContext<'a, 'b> {
    pub u: f32, pub v: f32,
    pub r: f32, pub g: f32, pub b: f32, pub a: f32,
    pub nx: f32, pub ny: f32, pub nz: f32,
    pub px: f32, pub py: f32,
    pub textures: &'a [Texture],
    pub samplers: &'b mut [TextureSampler],
    pub cbuf0: &'a Cbuf0,
    pub uniforms: &'a std::collections::HashMap<String, UniformBuffer>,
    pub discard: bool,
    pub wave_ops: u32,
    pub depth_bias: f32,
    pub out_depth: Option<f32>,
    // Compute-only state (unused by fragment/vertex paths)
    pub thread_id: [u32; 3],
    pub group_thread_id: [u32; 3],
    pub group_id: [u32; 3],
    pub uav_textures: &'b mut [Texture],
    pub group_shared: &'b mut std::collections::HashMap<String, Vec<QslVal>>,
    pub stream_out: Option<&'b mut Vec<QslVal>>,
    // Wave intrinsics state (for compute shaders)
    pub wave_lane_regs: Option<&'b Vec<std::collections::HashMap<String, QslVal>>>,
    pub wave_lane_index: u32,
    pub wave_size: u32,
    // Hull/Domain tessellation state
    pub input_patch: Option<&'b [VertexOut]>,
    pub output_patch: Option<&'b mut [VertexOut]>,
    pub edge_tess: Option<&'b mut [f32; 3]>,
    pub inside_tess: Option<&'b mut f32>,
    pub domain_location: Option<[f32; 3]>,
}

#[derive(Debug, Clone)]
pub struct Cbuf0 {
    pub light_dir: [f32; 3],
    pub light_color: [f32; 3],
    pub ambient: f32,
    pub time: f32,
    pub mvp: [[f32; 4]; 4],
}

impl Default for Cbuf0 {
    fn default() -> Self {
        Cbuf0 {
            light_dir: [-0.3, 0.7, 0.5],
            light_color: [1.0, 0.95, 0.9],
            ambient: 0.15,
            time: 0.0,
            mvp: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }
}

pub fn exec_fragment(cs: &CompiledFragmentShader, ctx: &mut ShaderExecContext) -> [f32; 4] {
    use std::collections::HashMap;
    let mut regs: HashMap<String, QslVal> = HashMap::new();
    regs.insert("uv".into(), QslVal::V2([ctx.u, ctx.v]));
    regs.insert("color".into(), QslVal::V4([ctx.r, ctx.g, ctx.b, ctx.a]));
    regs.insert("n".into(), QslVal::V3([ctx.nx, ctx.ny, ctx.nz]));
    regs.insert("pos".into(), QslVal::V4([ctx.px, ctx.py, 0.0, 1.0]));
    regs.insert("frag_coord".into(), QslVal::V2([ctx.px, ctx.py]));
    // cbuf0 fields
    regs.insert("lightDir".into(), QslVal::V3(ctx.cbuf0.light_dir));
    regs.insert("lightColor".into(), QslVal::V3(ctx.cbuf0.light_color));
    regs.insert("ambient".into(), QslVal::S(ctx.cbuf0.ambient));
    regs.insert("time".into(), QslVal::S(ctx.cbuf0.time));
    regs.insert("mvp".into(), QslVal::M4(ctx.cbuf0.mvp));
    // Sampler resources bound by name
    for (name, slot) in &cs.srv_slots {
        regs.insert(name.clone(), QslVal::S(*slot as f32));
    }
    for (name, _slot) in &cs.smp_slots {
        regs.insert(name.clone(), QslVal::S(0.0));
    }

    // Bind generic uniform buffers by cbuffer name, overriding cbuf0 defaults.
    for (cb_name, _fields) in &cs.cbuf_slots {
        if let Some(ub) = ctx.uniforms.get(cb_name) {
            for (field_name, _ty) in _fields {
                if let Some(v) = ub.get(field_name) {
                    regs.insert(field_name.clone(), v);
                }
            }
        }
    }

    let mut uav_textures: Vec<Texture> = Vec::new();
    let mut group_shared: HashMap<String, Vec<QslVal>> = HashMap::new();
    let mut stream_out: Vec<QslVal> = Vec::new();
    let mut local_ctx = ShaderExecContext {
        u: ctx.u, v: ctx.v,
        r: ctx.r, g: ctx.g, b: ctx.b, a: ctx.a,
        nx: ctx.nx, ny: ctx.ny, nz: ctx.nz,
        px: ctx.px, py: ctx.py,
        textures: ctx.textures,
        samplers: ctx.samplers,
        cbuf0: ctx.cbuf0,
        uniforms: ctx.uniforms,
        discard: false,
        wave_ops: 0,
        depth_bias: ctx.depth_bias,
        out_depth: None,
        thread_id: [0; 3], group_thread_id: [0; 3], group_id: [0; 3],
        uav_textures: &mut uav_textures,
        group_shared: &mut group_shared,
        stream_out: Some(&mut stream_out),
            wave_lane_regs: None, wave_lane_index: 0, wave_size: 0,
            input_patch: None, output_patch: None, edge_tess: None, inside_tess: None, domain_location: None,
        };

    let mut result = [ctx.r, ctx.g, ctx.b, ctx.a];

    let (flow, returned) = exec_block(&cs.stmts, &mut regs, &mut local_ctx, &mut None, &mut |_, _| {});
    if flow == Flow::Returned {
        if let Some(val) = returned { result = val.as_v4(); }
    }

    ctx.wave_ops += local_ctx.wave_ops;
    ctx.discard = local_ctx.discard;
    if let Some(val) = regs.get(&cs.ret_var) { result = val.as_v4(); }

    if let Some(sv_depth_val) = regs.get("sv_depth") {
        ctx.out_depth = Some(sv_depth_val.as_scalar());
    }

    result
}

pub struct VertexShaderExecContext<'a> {
    pub px: f32, pub py: f32, pub pz: f32,
    pub u: f32, pub v: f32,
    pub r: f32, pub g: f32, pub b: f32, pub a: f32,
    pub nx: f32, pub ny: f32, pub nz: f32,
    pub cbuf0: &'a Cbuf0,
    pub uniforms: &'a std::collections::HashMap<String, UniformBuffer>,
    pub wave_ops: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct VertexOut {
    pub sv_position: [f32; 4],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub normal: [f32; 3],
}

impl Default for VertexOut {
    fn default() -> Self {
        VertexOut {
            sv_position: [0.0, 0.0, 0.0, 1.0],
            uv: [0.0; 2], color: [1.0; 4], normal: [0.0, 0.0, 1.0],
        }
    }
}

pub fn exec_vertex(cs: &CompiledVertexShader, ctx: &mut VertexShaderExecContext) -> VertexOut {
    use std::collections::HashMap;
    let mut regs: HashMap<String, QslVal> = HashMap::new();
    regs.insert("position".into(), QslVal::V3([ctx.px, ctx.py, ctx.pz]));
    regs.insert("uv".into(), QslVal::V2([ctx.u, ctx.v]));
    regs.insert("color".into(), QslVal::V4([ctx.r, ctx.g, ctx.b, ctx.a]));
    regs.insert("normal".into(), QslVal::V3([ctx.nx, ctx.ny, ctx.nz]));
    regs.insert("lightDir".into(), QslVal::V3(ctx.cbuf0.light_dir));
    regs.insert("lightColor".into(), QslVal::V3(ctx.cbuf0.light_color));
    regs.insert("ambient".into(), QslVal::S(ctx.cbuf0.ambient));
    regs.insert("time".into(), QslVal::S(ctx.cbuf0.time));
    regs.insert("mvp".into(), QslVal::M4(ctx.cbuf0.mvp));
    for (name, slot) in &cs.srv_slots {
        regs.insert(name.clone(), QslVal::S(*slot as f32));
    }
    for (name, _slot) in &cs.smp_slots {
        regs.insert(name.clone(), QslVal::S(0.0));
    }

    // Bind generic uniform buffers by cbuffer name.
    for (cb_name, _fields) in &cs.cbuf_slots {
        if let Some(ub) = ctx.uniforms.get(cb_name) {
            for (field_name, _ty) in _fields {
                if let Some(v) = ub.get(field_name) {
                    regs.insert(field_name.clone(), v);
                }
            }
        }
    }

    let mut out = VertexOut::default();

    // Create a temporary fragment-like context for evaluating builtins that don't need fragment-only state.
    let mut uav_textures: Vec<Texture> = Vec::new();
    let mut group_shared: std::collections::HashMap<String, Vec<QslVal>> = std::collections::HashMap::new();
    let mut stream_out: Vec<QslVal> = Vec::new();
    let mut fctx = ShaderExecContext {
        u: ctx.u, v: ctx.v,
        r: ctx.r, g: ctx.g, b: ctx.b, a: ctx.a,
        nx: ctx.nx, ny: ctx.ny, nz: ctx.nz,
        px: ctx.px, py: ctx.py,
        textures: &[], samplers: &mut [], cbuf0: ctx.cbuf0,
        uniforms: ctx.uniforms,
        discard: false, wave_ops: 0, depth_bias: 0.0, out_depth: None,
        thread_id: [0; 3], group_thread_id: [0; 3], group_id: [0; 3],
        uav_textures: &mut uav_textures, group_shared: &mut group_shared,
        stream_out: Some(&mut stream_out),
            wave_lane_regs: None, wave_lane_index: 0, wave_size: 0,
            input_patch: None, output_patch: None, edge_tess: None, inside_tess: None, domain_location: None,
        };

    let (flow, returned) = exec_block(&cs.stmts, &mut regs, &mut fctx, &mut None, &mut |_, _| {});
    if flow == Flow::Returned {
        if let Some(val) = returned { out.sv_position = val.as_v4(); }
    }

    if let Some(val) = regs.get(&cs.ret_var) { out.sv_position = val.as_v4(); }
    if let Some(val) = regs.get("out_uv") { out.uv = val.as_v2(); }
    if let Some(val) = regs.get("out_color") { out.color = val.as_v4(); }
    if let Some(val) = regs.get("out_normal") { out.normal = val.as_v3(); }
    out
}

/// Execute one geometry shader invocation. Stream outputs are appended to `stream_out`.
pub fn exec_geometry(gs: &CompiledGeometryShader,
    cbuf0: &Cbuf0, uniforms: &std::collections::HashMap<String, UniformBuffer>,
    srv_textures: &[Texture], samplers: &mut [TextureSampler],
    stream_out: &mut Vec<QslVal>) -> u32 {
    use std::collections::HashMap;
    let mut regs: HashMap<String, QslVal> = HashMap::new();

    regs.insert("lightDir".into(), QslVal::V3(cbuf0.light_dir));
    regs.insert("lightColor".into(), QslVal::V3(cbuf0.light_color));
    regs.insert("ambient".into(), QslVal::S(cbuf0.ambient));
    regs.insert("time".into(), QslVal::S(cbuf0.time));
    regs.insert("mvp".into(), QslVal::M4(cbuf0.mvp));

    for (name, slot) in &gs.srv_slots {
        regs.insert(name.clone(), QslVal::S(*slot as f32));
    }
    for (name, _slot) in &gs.smp_slots {
        regs.insert(name.clone(), QslVal::S(0.0));
    }

    for (cb_name, _fields) in &gs.cbuf_slots {
        if let Some(ub) = uniforms.get(cb_name) {
            for (field_name, _ty) in _fields {
                if let Some(v) = ub.get(field_name) {
                    regs.insert(field_name.clone(), v);
                }
            }
        }
    }

    let mut uav_textures: Vec<Texture> = Vec::new();
    let mut group_shared: HashMap<String, Vec<QslVal>> = HashMap::new();
    let mut fctx = ShaderExecContext {
        u: 0.0, v: 0.0,
        r: 0.0, g: 0.0, b: 0.0, a: 1.0,
        nx: 0.0, ny: 0.0, nz: 1.0,
        px: 0.0, py: 0.0,
        textures: srv_textures,
        samplers,
        cbuf0,
        uniforms,
        discard: false,
        wave_ops: 0,
        depth_bias: 0.0,
        out_depth: None,
        thread_id: [0; 3], group_thread_id: [0; 3], group_id: [0; 3],
        uav_textures: &mut uav_textures,
        group_shared: &mut group_shared,
        stream_out: Some(stream_out),
        wave_lane_regs: None, wave_lane_index: 0, wave_size: 0,
        input_patch: None, output_patch: None, edge_tess: None, inside_tess: None, domain_location: None,
    };

    let _ = exec_block(&gs.stmts, &mut regs, &mut fctx, &mut None, &mut |_, _| {});
    fctx.wave_ops
}

/// Execution context for a single compute thread.
pub struct ComputeExecContext<'a> {
    pub thread_id: [u32; 3],
    pub group_thread_id: [u32; 3],
    pub group_id: [u32; 3],
    pub dispatch_size: [u32; 3],
    pub cbuf0: &'a Cbuf0,
    pub uniforms: &'a std::collections::HashMap<String, UniformBuffer>,
    pub srv_textures: &'a [Texture],
    pub samplers: &'a mut [TextureSampler],
    pub uav_textures: &'a mut [Texture],
    pub group_shared: &'a mut std::collections::HashMap<String, Vec<QslVal>>,
    pub wave_ops: u32,
}

/// Dispatch a compute shader over a 3D grid. Threads are executed in wave-locked groups (wave size = 32).
pub fn dispatch_compute(cs: &CompiledComputeShader, dispatch: [u32; 3],
    srv_textures: &[Texture], samplers: &mut [TextureSampler],
    uav_textures: &mut [Texture],
    cbuf0: &Cbuf0, uniforms: &std::collections::HashMap<String, UniformBuffer>) -> u32 {
    use std::collections::HashMap;
    let mut total_wave_ops = 0u32;
    let groups_x = dispatch[0] / cs.thread_group_size[0].max(1);
    let groups_y = dispatch[1] / cs.thread_group_size[1].max(1);
    let groups_z = dispatch[2] / cs.thread_group_size[2].max(1);
    const WAVE_SIZE: u32 = 32;

    for gz in 0..groups_z {
        for gy in 0..groups_y {
            for gx in 0..groups_x {
                let mut group_shared: HashMap<String, Vec<QslVal>> = HashMap::new();

                // Collect all threads in this group
                let group_total = cs.thread_group_size[0] * cs.thread_group_size[1] * cs.thread_group_size[2];
                let mut thread_infos: Vec<([u32; 3], [u32; 3])> = Vec::with_capacity(group_total as usize);
                for lz in 0..cs.thread_group_size[2] {
                    for ly in 0..cs.thread_group_size[1] {
                        for lx in 0..cs.thread_group_size[0] {
                            let thread_id = [
                                gx * cs.thread_group_size[0] + lx,
                                gy * cs.thread_group_size[1] + ly,
                                gz * cs.thread_group_size[2] + lz,
                            ];
                            thread_infos.push((thread_id, [lx, ly, lz]));
                        }
                    }
                }

                // Process threads in waves
                let num_waves = (group_total + WAVE_SIZE - 1) / WAVE_SIZE;
                for wave_idx in 0..num_waves {
                    let wave_start = (wave_idx * WAVE_SIZE) as usize;
                    let wave_end = ((wave_idx + 1) * WAVE_SIZE).min(group_total) as usize;
                    let wave_lane_count = wave_end - wave_start;

                    // Initialize per-lane register files
                    let mut lane_regs: Vec<HashMap<String, QslVal>> = vec![HashMap::new(); wave_lane_count];
                    let mut lane_wave_ops: Vec<u32> = vec![0; wave_lane_count];

                    // Initialize each lane's registers
                    for lane in 0..wave_lane_count {
                        let (thread_id, group_thread_id) = thread_infos[wave_start + lane];
                        let regs = &mut lane_regs[lane];

                        // Initialize groupshared arrays declared by the shader.
                        for (name, ty, count) in &cs.group_shared {
                            if !group_shared.contains_key(name) {
                                let init = match ty {
                                    Ty::Scalar => QslVal::S(0.0),
                                    Ty::V2 => QslVal::V2([0.0; 2]),
                                    Ty::V3 => QslVal::V3([0.0; 3]),
                                    Ty::V4 => QslVal::V4([0.0; 4]),
                                    Ty::Mat4 => QslVal::M4([[0.0; 4]; 4]),
                                };
                                group_shared.insert(name.clone(), vec![init; *count]);
                            }
                        }

                        // Built-in thread IDs and cbuf0/uniforms.
                        regs.insert("dispatch_thread_id".into(), QslVal::V3([thread_id[0] as f32, thread_id[1] as f32, thread_id[2] as f32]));
                        regs.insert("group_thread_id".into(), QslVal::V3([group_thread_id[0] as f32, group_thread_id[1] as f32, group_thread_id[2] as f32]));
                        regs.insert("group_id".into(), QslVal::V3([gx as f32, gy as f32, gz as f32]));
                        regs.insert("lightDir".into(), QslVal::V3(cbuf0.light_dir));
                        regs.insert("lightColor".into(), QslVal::V3(cbuf0.light_color));
                        regs.insert("ambient".into(), QslVal::S(cbuf0.ambient));
                        regs.insert("time".into(), QslVal::S(cbuf0.time));
                        regs.insert("mvp".into(), QslVal::M4(cbuf0.mvp));

                        // Resource slots
                        for (name, slot) in &cs.srv_slots {
                            regs.insert(name.clone(), QslVal::S(*slot as f32));
                        }
                        for (name, _slot) in &cs.smp_slots {
                            regs.insert(name.clone(), QslVal::S(0.0));
                        }
                        for (name, slot) in &cs.uav_slots {
                            regs.insert(name.clone(), QslVal::S(*slot as f32));
                        }

                        // Bind generic uniform buffers by cbuffer name.
                        for (cb_name, _fields) in &cs.cbuf_slots {
                            if let Some(ub) = uniforms.get(cb_name) {
                                for (field_name, _ty) in _fields {
                                    if let Some(v) = ub.get(field_name) {
                                        regs.insert(field_name.clone(), v);
                                    }
                                }
                            }
                        }
                    }

                    // Execute statements in lock-step across all lanes in the wave
                    for stmt in &cs.stmts {
                        // Check if this statement contains a wave intrinsic
                        let is_wave_intrinsic = match stmt {
                            Stmt::Let(l) => {
                                if let Expr::Call(name, _) = &l.expr {
                                    is_wave_intrinsic_name(name)
                                } else {
                                    false
                                }
                            }
                            Stmt::Expr(e) => {
                                if let Expr::Call(name, _) = e {
                                    is_wave_intrinsic_name(name)
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        };

                        if is_wave_intrinsic {
                            // Wave intrinsic: collect argument values from all lanes, compute, then broadcast result
                            if let Stmt::Let(l) = stmt {
                                if let Expr::Call(name, args) = &l.expr {
                                    // First, evaluate the arguments for each lane
                                    let mut lane_arg_vals: Vec<Vec<QslVal>> = Vec::with_capacity(wave_lane_count);
                                    for lane in 0..wave_lane_count {
                                        let (thread_id, group_thread_id) = thread_infos[wave_start + lane];
                                        let mut stream_out: Vec<QslVal> = Vec::new();
                                        let mut fctx = ShaderExecContext {
                                            u: 0.0, v: 0.0,
                                            r: 0.0, g: 0.0, b: 0.0, a: 1.0,
                                            nx: 0.0, ny: 0.0, nz: 1.0,
                                            px: 0.0, py: 0.0,
                                            textures: srv_textures,
                                            samplers,
                                            cbuf0,
                                            uniforms,
                                            discard: false,
                                            wave_ops: lane_wave_ops[lane],
                                            depth_bias: 0.0,
                                            out_depth: None,
                                            thread_id,
                                            group_thread_id,
                                            group_id: [gx, gy, gz],
                                            uav_textures,
                                            group_shared: &mut group_shared,
                                            stream_out: Some(&mut stream_out),
                                            wave_lane_regs: None,
                                            wave_lane_index: lane as u32,
                                            wave_size: wave_lane_count as u32,
                                            input_patch: None, output_patch: None, edge_tess: None, inside_tess: None, domain_location: None,
                                        };
                                        let mut arg_vals = Vec::with_capacity(args.len());
                                        for arg in args {
                                            arg_vals.push(eval_expr(arg, &lane_regs[lane], &mut fctx, &mut None));
                                        }
                                        lane_arg_vals.push(arg_vals);
                                        lane_wave_ops[lane] = fctx.wave_ops;
                                    }

                                    // Compute the wave intrinsic result for each lane
                                    let results = compute_wave_intrinsic(name, &lane_arg_vals, wave_lane_count);

                                    // Write results back to each lane's registers
                                    for lane in 0..wave_lane_count {
                                        lane_regs[lane].insert(l.var.clone(), results[lane]);
                                        lane_wave_ops[lane] += 1;
                                    }
                                }
                            } else if let Stmt::Expr(e) = stmt {
                                if let Expr::Call(_name, args) = e {
                                    // Evaluate arguments for each lane
                                    for lane in 0..wave_lane_count {
                                        let (thread_id, group_thread_id) = thread_infos[wave_start + lane];
                                        let mut stream_out: Vec<QslVal> = Vec::new();
                                        let mut fctx = ShaderExecContext {
                                            u: 0.0, v: 0.0,
                                            r: 0.0, g: 0.0, b: 0.0, a: 1.0,
                                            nx: 0.0, ny: 0.0, nz: 1.0,
                                            px: 0.0, py: 0.0,
                                            textures: srv_textures,
                                            samplers,
                                            cbuf0,
                                            uniforms,
                                            discard: false,
                                            wave_ops: lane_wave_ops[lane],
                                            depth_bias: 0.0,
                                            out_depth: None,
                                            thread_id,
                                            group_thread_id,
                                            group_id: [gx, gy, gz],
                                            uav_textures,
                                            group_shared: &mut group_shared,
                                            stream_out: Some(&mut stream_out),
                                            wave_lane_regs: None,
                                            wave_lane_index: lane as u32,
                                            wave_size: wave_lane_count as u32,
                                            input_patch: None, output_patch: None, edge_tess: None, inside_tess: None, domain_location: None,
                                        };
                                        for arg in args {
                                            let _ = eval_expr(arg, &lane_regs[lane], &mut fctx, &mut None);
                                        }
                                        lane_wave_ops[lane] = fctx.wave_ops + 1;
                                    }
                                }
                            }
                        } else {
                            // Normal statement: execute independently for each lane
                            for lane in 0..wave_lane_count {
                                let (thread_id, group_thread_id) = thread_infos[wave_start + lane];
                                let mut stream_out: Vec<QslVal> = Vec::new();
                                let mut fctx = ShaderExecContext {
                                    u: 0.0, v: 0.0,
                                    r: 0.0, g: 0.0, b: 0.0, a: 1.0,
                                    nx: 0.0, ny: 0.0, nz: 1.0,
                                    px: 0.0, py: 0.0,
                                    textures: srv_textures,
                                    samplers,
                                    cbuf0,
                                    uniforms,
                                    discard: false,
                                    wave_ops: lane_wave_ops[lane],
                                    depth_bias: 0.0,
                                    out_depth: None,
                                    thread_id,
                                    group_thread_id,
                                    group_id: [gx, gy, gz],
                                    uav_textures,
                                    group_shared: &mut group_shared,
                                    stream_out: Some(&mut stream_out),
                                    wave_lane_regs: None,
                                    wave_lane_index: lane as u32,
                                    wave_size: wave_lane_count as u32,
                                    input_patch: None, output_patch: None, edge_tess: None, inside_tess: None, domain_location: None,
                                };
                                fctx.wave_ops += 1;
                                match stmt {
                                    Stmt::Let(l) => {
                                        let val = eval_expr(&l.expr, &lane_regs[lane], &mut fctx, &mut None);
                                        lane_regs[lane].insert(l.var.clone(), val);
                                    }
                                    Stmt::Expr(e) => { let _ = eval_expr(e, &lane_regs[lane], &mut fctx, &mut None); }
                                    Stmt::Return(_) | Stmt::Discard => {}
                                    // Control flow and register assignment run
                                    // lane-locally: the wave-intrinsic lock-step
                                    // path above only covers top-level ops, so a
                                    // branch is evaluated independently per lane
                                    // rather than with wave coherence.
                                    _ => {
                                        let mut lane_regs_lane = std::mem::take(&mut lane_regs[lane]);
                                        let _ = exec_block(
                                            std::slice::from_ref(stmt),
                                            &mut lane_regs_lane,
                                            &mut fctx,
                                            &mut None,
                                            &mut |_, _| {},
                                        );
                                        lane_regs[lane] = lane_regs_lane;
                                    }
                                }
                                lane_wave_ops[lane] = fctx.wave_ops;
                            }
                        }
                    }

                    // Accumulate wave ops
                    for lane in 0..wave_lane_count {
                        total_wave_ops += lane_wave_ops[lane];
                    }
                }
            }
        }
    }
    total_wave_ops
}

fn is_wave_intrinsic_name(name: &str) -> bool {
    matches!(name,
        "wave_active_sum" | "wave_active_min" | "wave_active_max" |
        "wave_active_all_true" | "wave_active_any_true" |
        "wave_active_ballot" | "wave_prefix_sum" |
        "wave_read_lane_at" | "wave_get_lane_index"
    )
}

fn compute_wave_intrinsic(name: &str, lane_args: &[Vec<QslVal>], lane_count: usize) -> Vec<QslVal> {
    let mut results = Vec::with_capacity(lane_count);
    match name {
        "wave_active_sum" => {
            let mut sum = 0.0f32;
            for lane in 0..lane_count {
                let val = lane_args[lane].get(0).map(|v| v.as_scalar()).unwrap_or(0.0);
                sum += val;
            }
            for _ in 0..lane_count {
                results.push(QslVal::S(sum));
            }
        }
        "wave_active_min" => {
            let mut min_val = f32::INFINITY;
            for lane in 0..lane_count {
                let val = lane_args[lane].get(0).map(|v| v.as_scalar()).unwrap_or(0.0);
                min_val = min_val.min(val);
            }
            for _ in 0..lane_count {
                results.push(QslVal::S(min_val));
            }
        }
        "wave_active_max" => {
            let mut max_val = f32::NEG_INFINITY;
            for lane in 0..lane_count {
                let val = lane_args[lane].get(0).map(|v| v.as_scalar()).unwrap_or(0.0);
                max_val = max_val.max(val);
            }
            for _ in 0..lane_count {
                results.push(QslVal::S(max_val));
            }
        }
        "wave_active_all_true" => {
            let mut all_true = true;
            for lane in 0..lane_count {
                let val = lane_args[lane].get(0).map(|v| v.as_scalar()).unwrap_or(0.0);
                if val.abs() < 1e-6 {
                    all_true = false;
                    break;
                }
            }
            let result = if all_true { 1.0 } else { 0.0 };
            for _ in 0..lane_count {
                results.push(QslVal::S(result));
            }
        }
        "wave_active_any_true" => {
            let mut any_true = false;
            for lane in 0..lane_count {
                let val = lane_args[lane].get(0).map(|v| v.as_scalar()).unwrap_or(0.0);
                if val.abs() > 1e-6 {
                    any_true = true;
                    break;
                }
            }
            let result = if any_true { 1.0 } else { 0.0 };
            for _ in 0..lane_count {
                results.push(QslVal::S(result));
            }
        }
        "wave_active_ballot" => {
            let mut bits: u32 = 0;
            for lane in 0..lane_count.min(32) {
                let val = lane_args[lane].get(0).map(|v| v.as_scalar()).unwrap_or(0.0);
                if val.abs() > 1e-6 {
                    bits |= 1u32 << (lane as u32);
                }
            }
            let result = QslVal::V4([bits as f32, 0.0, 0.0, 0.0]);
            for _ in 0..lane_count {
                results.push(result);
            }
        }
        "wave_prefix_sum" => {
            let mut running_sum = 0.0f32;
            for lane in 0..lane_count {
                let val = lane_args[lane].get(0).map(|v| v.as_scalar()).unwrap_or(0.0);
                let result_before_add = running_sum;
                running_sum += val;
                results.push(QslVal::S(result_before_add));
            }
        }
        "wave_read_lane_at" => {
            let lane_idx = if lane_count > 0 {
                lane_args[0].get(1).map(|v| v.as_scalar() as usize).unwrap_or(0).min(lane_count.saturating_sub(1))
            } else { 0 };
            let val = if lane_idx < lane_count {
                lane_args[lane_idx].get(0).copied().unwrap_or(QslVal::S(0.0))
            } else {
                QslVal::S(0.0)
            };
            for _ in 0..lane_count {
                results.push(val);
            }
        }
        "wave_get_lane_index" => {
            for lane in 0..lane_count {
                results.push(QslVal::S(lane as f32));
            }
        }
        _ => {
            for _ in 0..lane_count {
                results.push(QslVal::S(0.0));
            }
        }
    }
    results
}

/// Execute one compute thread. UAV writes are applied directly to the provided textures.
pub fn exec_compute(cs: &CompiledComputeShader, ctx: &mut ComputeExecContext) {
    use std::collections::HashMap;
    let mut regs: HashMap<String, QslVal> = HashMap::new();

    // Initialize groupshared arrays declared by the shader.
    for (name, ty, count) in &cs.group_shared {
        if !ctx.group_shared.contains_key(name) {
            let init = match ty {
                Ty::Scalar => QslVal::S(0.0),
                Ty::V2 => QslVal::V2([0.0; 2]),
                Ty::V3 => QslVal::V3([0.0; 3]),
                Ty::V4 => QslVal::V4([0.0; 4]),
                Ty::Mat4 => QslVal::M4([[0.0; 4]; 4]),
            };
            ctx.group_shared.insert(name.clone(), vec![init; *count]);
        }
    }

    // Built-in thread IDs and cbuf0/uniforms.
    regs.insert("dispatch_thread_id".into(), QslVal::V3([ctx.thread_id[0] as f32, ctx.thread_id[1] as f32, ctx.thread_id[2] as f32]));
    regs.insert("group_thread_id".into(), QslVal::V3([ctx.group_thread_id[0] as f32, ctx.group_thread_id[1] as f32, ctx.group_thread_id[2] as f32]));
    regs.insert("group_id".into(), QslVal::V3([ctx.group_id[0] as f32, ctx.group_id[1] as f32, ctx.group_id[2] as f32]));
    regs.insert("lightDir".into(), QslVal::V3(ctx.cbuf0.light_dir));
    regs.insert("lightColor".into(), QslVal::V3(ctx.cbuf0.light_color));
    regs.insert("ambient".into(), QslVal::S(ctx.cbuf0.ambient));
    regs.insert("time".into(), QslVal::S(ctx.cbuf0.time));
    regs.insert("mvp".into(), QslVal::M4(ctx.cbuf0.mvp));

    // Resource slots (QSL stores the binding slot as a scalar for the runtime).
    for (name, slot) in &cs.srv_slots {
        regs.insert(name.clone(), QslVal::S(*slot as f32));
    }
    for (name, _slot) in &cs.smp_slots {
        regs.insert(name.clone(), QslVal::S(0.0));
    }
    for (name, slot) in &cs.uav_slots {
        regs.insert(name.clone(), QslVal::S(*slot as f32));
    }

    // Bind generic uniform buffers by cbuffer name.
    for (cb_name, _fields) in &cs.cbuf_slots {
        if let Some(ub) = ctx.uniforms.get(cb_name) {
            for (field_name, _ty) in _fields {
                if let Some(v) = ub.get(field_name) {
                    regs.insert(field_name.clone(), v);
                }
            }
        }
    }

    let mut stream_out: Vec<QslVal> = Vec::new();
    let mut fctx = ShaderExecContext {
        u: 0.0, v: 0.0,
        r: 0.0, g: 0.0, b: 0.0, a: 1.0,
        nx: 0.0, ny: 0.0, nz: 1.0,
        px: 0.0, py: 0.0,
        textures: ctx.srv_textures,
        samplers: ctx.samplers,
        cbuf0: ctx.cbuf0,
        uniforms: ctx.uniforms,
        discard: false,
        wave_ops: 0,
        depth_bias: 0.0,
        out_depth: None,
        thread_id: ctx.thread_id,
        group_thread_id: ctx.group_thread_id,
        group_id: ctx.group_id,
        uav_textures: ctx.uav_textures,
        group_shared: ctx.group_shared,
        stream_out: Some(&mut stream_out),
            wave_lane_regs: None, wave_lane_index: 0, wave_size: 0,
            input_patch: None, output_patch: None, edge_tess: None, inside_tess: None, domain_location: None,
        };

    let _ = exec_block(&cs.stmts, &mut regs, &mut fctx, &mut None, &mut |_, _| {});
    ctx.wave_ops = fctx.wave_ops;
}

/// Execute a ray generation shader. Returns total wave ops.
pub fn exec_raygen(rg: &CompiledRayGenShader, dispatch_size: [u32; 3],
    cbuf0: &Cbuf0, uniforms: &std::collections::HashMap<String, UniformBuffer>,
    srv_textures: &[Texture], samplers: &mut [TextureSampler],
    uav_textures: &mut [Texture],
    acceleration_structure: &RaytracingAccelerationStructure,
    closesthit_shader: Option<&CompiledClosestHitShader>,
    miss_shader: Option<&CompiledMissShader>) -> u32 {
    use std::collections::HashMap;
    let mut total_wave_ops = 0u32;
    for z in 0..dispatch_size[2] {
        for y in 0..dispatch_size[1] {
            for x in 0..dispatch_size[0] {
                let mut regs: HashMap<String, QslVal> = HashMap::new();
                regs.insert("dispatch_rays_index".into(), QslVal::V3([x as f32, y as f32, z as f32]));
                regs.insert("dispatch_rays_dimensions".into(), QslVal::V3([dispatch_size[0] as f32, dispatch_size[1] as f32, dispatch_size[2] as f32]));
                regs.insert("lightDir".into(), QslVal::V3(cbuf0.light_dir));
                regs.insert("lightColor".into(), QslVal::V3(cbuf0.light_color));
                regs.insert("ambient".into(), QslVal::S(cbuf0.ambient));
                regs.insert("time".into(), QslVal::S(cbuf0.time));
                regs.insert("mvp".into(), QslVal::M4(cbuf0.mvp));
                for (name, slot) in &rg.srv_slots {
                    regs.insert(name.clone(), QslVal::S(*slot as f32));
                }
                for (name, _slot) in &rg.smp_slots {
                    regs.insert(name.clone(), QslVal::S(0.0));
                }
                for (name, slot) in &rg.uav_slots {
                    regs.insert(name.clone(), QslVal::S(*slot as f32));
                }
                for (cb_name, _fields) in &rg.cbuf_slots {
                    if let Some(ub) = uniforms.get(cb_name) {
                        for (field_name, _ty) in _fields {
                            if let Some(v) = ub.get(field_name) {
                                regs.insert(field_name.clone(), v);
                            }
                        }
                    }
                }
                let mut group_shared: HashMap<String, Vec<QslVal>> = HashMap::new();
                let mut stream_out: Vec<QslVal> = Vec::new();
                let payload = RayPayload::default();
                let mut ray_state = RayExecState {
                    ray_desc: None,
                    payload,
                    hit_attrs: None,
                    acceleration_structure,
                    closesthit_shader,
                    miss_shader,
                    cbuf0,
                    uniforms,
                    srv_textures,
                };
                let mut ray: Option<&mut RayExecState> = Some(&mut ray_state);
                let mut fctx = ShaderExecContext {
                    u: 0.0, v: 0.0,
                    r: 0.0, g: 0.0, b: 0.0, a: 1.0,
                    nx: 0.0, ny: 0.0, nz: 1.0,
                    px: 0.0, py: 0.0,
                    textures: srv_textures,
                    samplers,
                    cbuf0,
                    uniforms,
                    discard: false,
                    wave_ops: 0,
                    depth_bias: 0.0,
                    out_depth: None,
                    thread_id: [x, y, z],
                    group_thread_id: [x, y, z],
                    group_id: [0, 0, 0],
                    uav_textures,
                    group_shared: &mut group_shared,
                    stream_out: Some(&mut stream_out),
                    wave_lane_regs: None, wave_lane_index: 0, wave_size: 0,
                    input_patch: None, output_patch: None, edge_tess: None, inside_tess: None, domain_location: None,
                };
                let _ = exec_block(&rg.stmts, &mut regs, &mut fctx, &mut ray, &mut |_, _| {});
                // The payload register is the ray-tracing stage output: publish
                // it once the invocation's block has finished.
                if let Some(val) = regs.get("payload").copied() {
                    if let Some(ray_state) = ray.as_mut() {
                        ray_state.payload.data = val.as_v4();
                    }
                }
                total_wave_ops += fctx.wave_ops;
            }
        }
    }
    total_wave_ops
}

/// Execute closest-hit shader. Mutates the payload in `ray_state`.
pub fn exec_closesthit<'a, 'b>(ch: &CompiledClosestHitShader, ray_state: &'b mut RayExecState<'a>, samplers: &'b mut [TextureSampler]) -> u32 {
    use std::collections::HashMap;
    let mut regs: HashMap<String, QslVal> = HashMap::new();
    if let Some(ray) = ray_state.ray_desc {
        regs.insert("world_ray_origin".into(), QslVal::V3(ray.origin));
        regs.insert("world_ray_direction".into(), QslVal::V3(ray.direction));
    }
    if let Some(hit) = ray_state.hit_attrs {
        regs.insert("hit_distance".into(), QslVal::S(hit.t));
        regs.insert("primitive_index".into(), QslVal::S(hit.tri_index as f32));
        regs.insert("instance_index".into(), QslVal::S(hit.instance_id as f32));
        regs.insert("barycentrics".into(), QslVal::V2(hit.bary));
        // Approximate hit world position and normal for simple shading.
        let tri = &ray_state.acceleration_structure.triangles[hit.tri_index as usize];
        let w = 1.0 - hit.bary[0] - hit.bary[1];
        let pos = [
            tri.v0[0]*w + tri.v1[0]*hit.bary[0] + tri.v2[0]*hit.bary[1],
            tri.v0[1]*w + tri.v1[1]*hit.bary[0] + tri.v2[1]*hit.bary[1],
            tri.v0[2]*w + tri.v1[2]*hit.bary[0] + tri.v2[2]*hit.bary[1],
        ];
        let e1 = [tri.v1[0]-tri.v0[0], tri.v1[1]-tri.v0[1], tri.v1[2]-tri.v0[2]];
        let e2 = [tri.v2[0]-tri.v0[0], tri.v2[1]-tri.v0[1], tri.v2[2]-tri.v0[2]];
        let n = cross(e1, e2);
        let len = (n[0]*n[0] + n[1]*n[1] + n[2]*n[2]).sqrt().max(1e-8);
        regs.insert("hit_world_position".into(), QslVal::V3(pos));
        regs.insert("hit_normal".into(), QslVal::V3([n[0]/len, n[1]/len, n[2]/len]));
    }
    // Initial payload register.
    regs.insert("payload".into(), QslVal::V4(ray_state.payload.data));
    for (name, slot) in &ch.srv_slots {
        regs.insert(name.clone(), QslVal::S(*slot as f32));
    }
    for (name, _slot) in &ch.smp_slots {
        regs.insert(name.clone(), QslVal::S(0.0));
    }
    for (cb_name, _fields) in &ch.cbuf_slots {
        if let Some(ub) = ray_state.uniforms.get(cb_name) {
            for (field_name, _ty) in _fields {
                if let Some(v) = ub.get(field_name) {
                    regs.insert(field_name.clone(), v);
                }
            }
        }
    }
    let mut uav_textures: Vec<Texture> = Vec::new();
    let mut group_shared: HashMap<String, Vec<QslVal>> = HashMap::new();
    let mut stream_out: Vec<QslVal> = Vec::new();
    let textures = ray_state.srv_textures;
    let cbuf0_ref = ray_state.cbuf0;
    let uniforms_ref = ray_state.uniforms;
    let mut ray: Option<&mut RayExecState<'a>> = Some(ray_state);
    let mut fctx = ShaderExecContext {
        u: 0.0, v: 0.0,
        r: 0.0, g: 0.0, b: 0.0, a: 1.0,
        nx: 0.0, ny: 0.0, nz: 1.0,
        px: 0.0, py: 0.0,
        textures,
        samplers,
        cbuf0: cbuf0_ref,
        uniforms: uniforms_ref,
        discard: false,
        wave_ops: 0,
        depth_bias: 0.0,
        out_depth: None,
        thread_id: [0;3], group_thread_id: [0;3], group_id: [0;3],
        uav_textures: &mut uav_textures,
        group_shared: &mut group_shared,
        stream_out: Some(&mut stream_out),
            wave_lane_regs: None, wave_lane_index: 0, wave_size: 0,
            input_patch: None, output_patch: None, edge_tess: None, inside_tess: None, domain_location: None,
        };
    let mut wave_ops = 0u32;
    let _ = exec_block(&ch.stmts, &mut regs, &mut fctx, &mut ray, &mut |_, _| {});
    wave_ops += fctx.wave_ops;
    if let Some(val) = regs.get("payload").copied() {
        if let Some(ray_state) = ray.as_mut() {
            ray_state.payload.data = val.as_v4();
        }
    }
    wave_ops
}

/// Execute miss shader. Mutates the payload in `ray_state`.
pub fn exec_miss<'a, 'b>(ms: &CompiledMissShader, ray_state: &'b mut RayExecState<'a>, samplers: &'b mut [TextureSampler]) -> u32 {
    use std::collections::HashMap;
    let mut regs: HashMap<String, QslVal> = HashMap::new();
    if let Some(ray) = ray_state.ray_desc {
        regs.insert("world_ray_origin".into(), QslVal::V3(ray.origin));
        regs.insert("world_ray_direction".into(), QslVal::V3(ray.direction));
    }
    regs.insert("payload".into(), QslVal::V4(ray_state.payload.data));
    for (name, slot) in &ms.srv_slots {
        regs.insert(name.clone(), QslVal::S(*slot as f32));
    }
    for (name, _slot) in &ms.smp_slots {
        regs.insert(name.clone(), QslVal::S(0.0));
    }
    for (cb_name, _fields) in &ms.cbuf_slots {
        if let Some(ub) = ray_state.uniforms.get(cb_name) {
            for (field_name, _ty) in _fields {
                if let Some(v) = ub.get(field_name) {
                    regs.insert(field_name.clone(), v);
                }
            }
        }
    }
    let mut uav_textures: Vec<Texture> = Vec::new();
    let mut group_shared: HashMap<String, Vec<QslVal>> = HashMap::new();
    let mut stream_out: Vec<QslVal> = Vec::new();
    let textures = ray_state.srv_textures;
    let cbuf0_ref = ray_state.cbuf0;
    let uniforms_ref = ray_state.uniforms;
    let mut ray: Option<&mut RayExecState<'a>> = Some(ray_state);
    let mut fctx = ShaderExecContext {
        u: 0.0, v: 0.0,
        r: 0.0, g: 0.0, b: 0.0, a: 1.0,
        nx: 0.0, ny: 0.0, nz: 1.0,
        px: 0.0, py: 0.0,
        textures,
        samplers,
        cbuf0: cbuf0_ref,
        uniforms: uniforms_ref,
        discard: false,
        wave_ops: 0,
        depth_bias: 0.0,
        out_depth: None,
        thread_id: [0;3], group_thread_id: [0;3], group_id: [0;3],
        uav_textures: &mut uav_textures,
        group_shared: &mut group_shared,
        stream_out: Some(&mut stream_out),
            wave_lane_regs: None, wave_lane_index: 0, wave_size: 0,
            input_patch: None, output_patch: None, edge_tess: None, inside_tess: None, domain_location: None,
        };
    let mut wave_ops = 0u32;
    let _ = exec_block(&ms.stmts, &mut regs, &mut fctx, &mut ray, &mut |_, _| {});
    wave_ops += fctx.wave_ops;
    if let Some(val) = regs.get("payload").copied() {
        if let Some(ray_state) = ray.as_mut() {
            ray_state.payload.data = val.as_v4();
        }
    }
    wave_ops
}

/// Output of a hull (tessellation control) shader invocation.
#[derive(Debug, Clone)]
pub struct HullOut {
    pub output_patch: Vec<VertexOut>,
    pub edge_tess: [f32; 3],
    pub inside_tess: f32,
}

/// Output of a domain (tessellation evaluation) shader invocation.
#[derive(Debug, Clone, Copy)]
pub struct DomainOut {
    pub sv_position: [f32; 4],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    pub normal: [f32; 3],
}

impl Default for DomainOut {
    fn default() -> Self {
        DomainOut {
            sv_position: [0.0, 0.0, 0.0, 1.0],
            uv: [0.0; 2],
            color: [1.0; 4],
            normal: [0.0, 0.0, 1.0],
        }
    }
}

fn get_patch_field(patch: &[VertexOut], idx: usize, field: &str) -> QslVal {
    if idx >= patch.len() { return QslVal::S(0.0); }
    let v = &patch[idx];
    match field {
        "position" | "sv_position" => QslVal::V4(v.sv_position),
        "uv" | "texcoord" => QslVal::V2(v.uv),
        "color" => QslVal::V4(v.color),
        "normal" => QslVal::V3(v.normal),
        _ => QslVal::S(0.0),
    }
}

fn set_patch_field(patch: &mut [VertexOut], idx: usize, field: &str, val: QslVal) {
    if idx >= patch.len() { return; }
    let v = &mut patch[idx];
    match field {
        "position" | "sv_position" => v.sv_position = val.as_v4(),
        "uv" | "texcoord" => v.uv = val.as_v2(),
        "color" => v.color = val.as_v4(),
        "normal" => v.normal = val.as_v3(),
        _ => {}
    }
}

/// Execute a hull (tessellation control) shader on a single input patch.
/// Returns the output patch and tessellation factors.
pub fn exec_hull(hs: &CompiledHullShader, input_patch: &[VertexOut],
    cbuf0: &Cbuf0, uniforms: &std::collections::HashMap<String, UniformBuffer>,
    srv_textures: &[Texture], samplers: &mut [TextureSampler]) -> HullOut {
    use std::collections::HashMap;
    let mut output_patch: Vec<VertexOut> = input_patch.to_vec();
    let mut edge_tess = [1.0f32; 3];
    let mut inside_tess = 1.0f32;
    let input_patch_vec = input_patch.to_vec();

    let mut regs: HashMap<String, QslVal> = HashMap::new();
    regs.insert("lightDir".into(), QslVal::V3(cbuf0.light_dir));
    regs.insert("lightColor".into(), QslVal::V3(cbuf0.light_color));
    regs.insert("ambient".into(), QslVal::S(cbuf0.ambient));
    regs.insert("time".into(), QslVal::S(cbuf0.time));
    regs.insert("mvp".into(), QslVal::M4(cbuf0.mvp));
    for (name, slot) in &hs.srv_slots {
        regs.insert(name.clone(), QslVal::S(*slot as f32));
    }
    for (name, _slot) in &hs.smp_slots {
        regs.insert(name.clone(), QslVal::S(0.0));
    }
    for (cb_name, _fields) in &hs.cbuf_slots {
        if let Some(ub) = uniforms.get(cb_name) {
            for (field_name, _ty) in _fields {
                if let Some(v) = ub.get(field_name) {
                    regs.insert(field_name.clone(), v);
                }
            }
        }
    }

    let mut uav_textures: Vec<Texture> = Vec::new();
    let mut group_shared: HashMap<String, Vec<QslVal>> = HashMap::new();
    let mut stream_out: Vec<QslVal> = Vec::new();
    let mut fctx = ShaderExecContext {
        u: 0.0, v: 0.0,
        r: 0.0, g: 0.0, b: 0.0, a: 1.0,
        nx: 0.0, ny: 0.0, nz: 1.0,
        px: 0.0, py: 0.0,
        textures: srv_textures,
        samplers,
        cbuf0,
        uniforms,
        discard: false,
        wave_ops: 0,
        depth_bias: 0.0,
        out_depth: None,
        thread_id: [0; 3], group_thread_id: [0; 3], group_id: [0; 3],
        uav_textures: &mut uav_textures,
        group_shared: &mut group_shared,
        stream_out: Some(&mut stream_out),
        wave_lane_regs: None, wave_lane_index: 0, wave_size: 0,
        input_patch: Some(&input_patch_vec),
        output_patch: Some(&mut output_patch),
        edge_tess: Some(&mut edge_tess),
        inside_tess: Some(&mut inside_tess),
        domain_location: None,
    };

    let _ = exec_block(&hs.stmts, &mut regs, &mut fctx, &mut None, &mut |_, _| {});

    HullOut { output_patch, edge_tess, inside_tess }
}

/// Execute a domain (tessellation evaluation) shader for one domain location.
pub fn exec_domain(ds: &CompiledDomainShader, patch: &[VertexOut], domain_location: [f32; 3],
    cbuf0: &Cbuf0, uniforms: &std::collections::HashMap<String, UniformBuffer>,
    srv_textures: &[Texture], samplers: &mut [TextureSampler]) -> DomainOut {
    use std::collections::HashMap;
    let mut out = DomainOut::default();
    let mut regs: HashMap<String, QslVal> = HashMap::new();
    regs.insert("lightDir".into(), QslVal::V3(cbuf0.light_dir));
    regs.insert("lightColor".into(), QslVal::V3(cbuf0.light_color));
    regs.insert("ambient".into(), QslVal::S(cbuf0.ambient));
    regs.insert("time".into(), QslVal::S(cbuf0.time));
    regs.insert("mvp".into(), QslVal::M4(cbuf0.mvp));
    for (name, slot) in &ds.srv_slots {
        regs.insert(name.clone(), QslVal::S(*slot as f32));
    }
    for (name, _slot) in &ds.smp_slots {
        regs.insert(name.clone(), QslVal::S(0.0));
    }
    for (cb_name, _fields) in &ds.cbuf_slots {
        if let Some(ub) = uniforms.get(cb_name) {
            for (field_name, _ty) in _fields {
                if let Some(v) = ub.get(field_name) {
                    regs.insert(field_name.clone(), v);
                }
            }
        }
    }

    let mut uav_textures: Vec<Texture> = Vec::new();
    let mut group_shared: HashMap<String, Vec<QslVal>> = HashMap::new();
    let mut stream_out: Vec<QslVal> = Vec::new();
    let mut output_patch: Vec<VertexOut> = patch.to_vec();
    let mut fctx = ShaderExecContext {
        u: 0.0, v: 0.0,
        r: 0.0, g: 0.0, b: 0.0, a: 1.0,
        nx: 0.0, ny: 0.0, nz: 1.0,
        px: 0.0, py: 0.0,
        textures: srv_textures,
        samplers,
        cbuf0,
        uniforms,
        discard: false,
        wave_ops: 0,
        depth_bias: 0.0,
        out_depth: None,
        thread_id: [0; 3], group_thread_id: [0; 3], group_id: [0; 3],
        uav_textures: &mut uav_textures,
        group_shared: &mut group_shared,
        stream_out: Some(&mut stream_out),
        wave_lane_regs: None, wave_lane_index: 0, wave_size: 0,
        input_patch: None,
        output_patch: Some(&mut output_patch),
        edge_tess: None,
        inside_tess: None,
        domain_location: Some(domain_location),
    };

    let (flow, returned) = exec_block(&ds.stmts, &mut regs, &mut fctx, &mut None, &mut |name, val| {
        match name {
            "sv_position" => out.sv_position = val.as_v4(),
            "out_uv" => out.uv = val.as_v2(),
            "out_color" => out.color = val.as_v4(),
            "out_normal" => out.normal = val.as_v3(),
            _ => {}
        }
    });
    if flow == Flow::Returned {
        if let Some(val) = returned { out.sv_position = val.as_v4(); }
    }

    out
}

fn eval_expr<'a, 'b>(expr: &Expr, regs: &std::collections::HashMap<String, QslVal>, ctx: &mut ShaderExecContext<'a, 'b>, ray: &mut Option<&'b mut RayExecState<'a>>) -> QslVal {
    match expr {
        Expr::Num(n) => QslVal::S(*n),
        // No string registers exist in the wave-lane model.
        Expr::Str(_) => QslVal::Undef,
        Expr::Index(base, index) => {
            // The IR has no indexable register; evaluate both sides for their
            // side effects and report an undefined value rather than a
            // plausible-looking zero.
            let _ = eval_expr(base, regs, ctx, ray);
            let _ = eval_expr(index, regs, ctx, ray);
            ctx.wave_ops += 1;
            QslVal::Undef
        }
        Expr::Assign(_lhs, rhs) => {
            // Only register targets are representable; the value flows through
            // `regs` by way of the surrounding statement.
            let val = eval_expr(rhs, regs, ctx, ray);
            val
        }
        Expr::Var(name) => {
            // Special constants
            match name.as_str() {
                "true" => return QslVal::S(1.0),
                "false" => return QslVal::S(0.0),
                _ => {}
            }
            // Ray payload is mutable state held in `ray`, not in regs.
            if name == "payload" {
                if let Some(ray_state) = ray.as_ref() {
                    return QslVal::V4(ray_state.payload.data);
                }
            }
            regs.get(name).copied().unwrap_or(QslVal::S(0.0))
        }
        Expr::Swizzle(e, sw) => {
            let v = eval_expr(e, regs, ctx, ray);
            let chs: Vec<char> = sw.chars().collect();
            v.swizzle(&chs)
        }
        Expr::BinOp(l, op, r) => {
            let lv = eval_expr(l, regs, ctx, ray);
            let rv = eval_expr(r, regs, ctx, ray);
            apply_binop(lv, *op, rv)
        }
        Expr::UnaryNeg(e) => {
            let v = eval_expr(e, regs, ctx, ray);
            match v {
                QslVal::S(x) => QslVal::S(-x),
                QslVal::V2(x) => QslVal::V2([-x[0], -x[1]]),
                QslVal::V3(x) => QslVal::V3([-x[0], -x[1], -x[2]]),
                QslVal::V4(x) => QslVal::V4([-x[0], -x[1], -x[2], -x[3]]),
                QslVal::M4(m) => QslVal::M4([[-m[0][0],-m[0][1],-m[0][2],-m[0][3]],[-m[1][0],-m[1][1],-m[1][2],-m[1][3]],[-m[2][0],-m[2][1],-m[2][2],-m[2][3]],[-m[3][0],-m[3][1],-m[3][2],-m[3][3]]]),
                QslVal::Undef => QslVal::Undef,
            }
        }
        Expr::Construct(kind, args) => {
            let vals: Vec<QslVal> = args.iter().map(|a| eval_expr(a, regs, ctx, ray)).collect();
            let s = |i: usize| vals.get(i).map(|v| v.as_scalar()).unwrap_or(0.0);
            match kind.as_str() {
                "vec2" | "float2" => QslVal::V2([s(0), s(1)]),
                "vec3" | "float3" => QslVal::V3([s(0), s(1), s(2)]),
                "vec4" | "float4" => {
                    // Support composite constructors: vec4(vec3, scalar), vec4(vec2, scalar, scalar), vec4(vec2, vec2), etc.
                    let mut comps: Vec<f32> = Vec::with_capacity(4);
                    for v in &vals {
                        match v {
                            QslVal::S(x) => comps.push(*x),
                            QslVal::V2(a) => { comps.push(a[0]); comps.push(a[1]); }
                            QslVal::V3(a) => { comps.push(a[0]); comps.push(a[1]); comps.push(a[2]); }
                            QslVal::V4(a) => { comps.push(a[0]); comps.push(a[1]); comps.push(a[2]); comps.push(a[3]); }
                            _ => {}
                        }
                    }
                    while comps.len() < 4 { comps.push(0.0); }
                    QslVal::V4([comps[0], comps[1], comps[2], comps[3]])
                }
                _ => QslVal::S(s(0)),
            }
        }
        Expr::Call(name, args) => {
            // Handle type constructors (also reachable from parser Call nodes)
            if name == "vec2" || name == "float2" || name == "vec3" || name == "float3" || name == "vec4" || name == "float4" {
                let vals: Vec<QslVal> = args.iter().map(|a| eval_expr(a, regs, ctx, ray)).collect();
                let s = |i: usize| vals.get(i).map(|v| v.as_scalar()).unwrap_or(0.0);
                return match name.as_str() {
                    "vec2" | "float2" => QslVal::V2([s(0), s(1)]),
                    "vec3" | "float3" => QslVal::V3([s(0), s(1), s(2)]),
                    "vec4" | "float4" => {
                        let mut comps: Vec<f32> = Vec::with_capacity(4);
                        for v in &vals {
                            match v {
                                QslVal::S(x) => comps.push(*x),
                                QslVal::V2(a) => { comps.push(a[0]); comps.push(a[1]); }
                                QslVal::V3(a) => { comps.push(a[0]); comps.push(a[1]); comps.push(a[2]); }
                                QslVal::V4(a) => { comps.push(a[0]); comps.push(a[1]); comps.push(a[2]); comps.push(a[3]); }
                                _ => {}
                            }
                        }
                        while comps.len() < 4 { comps.push(0.0); }
                        QslVal::V4([comps[0], comps[1], comps[2], comps[3]])
                    }
                    _ => QslVal::S(s(0)),
                };
            }
            ctx.wave_ops += 1;
            match name.as_str() {
                "wtex" | "wtex_load" | "tex2D" | "sample" => {
                    let _tex_slot = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray).as_scalar() as usize } else { 0 };
                    let uv = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray).as_v2() } else { [ctx.u, ctx.v] };
                    let ddx_v = if args.len() > 2 { eval_expr(&args[2], regs, ctx, ray).as_v2() } else { [0.001, 0.0] };
                    let ddy_v = if args.len() > 3 { eval_expr(&args[3], regs, ctx, ray).as_v2() } else { [0.0, 0.001] };
                    let tex_id = _tex_slot.min(ctx.textures.len().saturating_sub(1));
                    let samp_id = 0usize.min(ctx.samplers.len().saturating_sub(1));
                    if !ctx.textures.is_empty() && !ctx.samplers.is_empty() {
                        let c = ctx.samplers[samp_id].sample(&ctx.textures[tex_id], uv[0], uv[1], ddx_v[0], ddx_v[1], ddy_v[0], ddy_v[1]);
                        return QslVal::V4(c);
                    }
                    QslVal::V4([1.0;4])
                }
                "wtex_sample_cmp" | "sample_cmp" => {
                    let _tex_slot = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray).as_scalar() as usize } else { 0 };
                    let uv = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray).as_v2() } else { [ctx.u, ctx.v] };
                    let cmp_val = if args.len() > 2 { eval_expr(&args[2], regs, ctx, ray).as_scalar() } else { 0.0 };
                    let tex_id = _tex_slot.min(ctx.textures.len().saturating_sub(1));
                    let samp_id = 0usize.min(ctx.samplers.len().saturating_sub(1));
                    if !ctx.textures.is_empty() && !ctx.samplers.is_empty() {
                        let c = ctx.samplers[samp_id].sample_cmp(&ctx.textures[tex_id], uv[0], uv[1], cmp_val);
                        return QslVal::V4(c);
                    }
                    QslVal::V4([0.0;4])
                }
                "wtex_gather" | "tex_gather" => {
                    let _tex_slot = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray).as_scalar() as usize } else { 0 };
                    let uv = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray).as_v2() } else { [ctx.u, ctx.v] };
                    let comp = if args.len() > 2 { eval_expr(&args[2], regs, ctx, ray).as_scalar() as usize } else { 0 };
                    let tex_id = _tex_slot.min(ctx.textures.len().saturating_sub(1));
                    let samp_id = 0usize.min(ctx.samplers.len().saturating_sub(1));
                    if !ctx.textures.is_empty() && !ctx.samplers.is_empty() {
                        let c = ctx.samplers[samp_id].gather(&ctx.textures[tex_id], uv[0], uv[1], comp);
                        return QslVal::V4(c);
                    }
                    QslVal::V4([0.0;4])
                }
                "wtex_cube_sample" | "wtex_cube" | "tex_cube" => {
                    let _tex_slot = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray).as_scalar() as usize } else { 0 };
                    let dir = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray).as_v3() } else { [0.0, 0.0, 1.0] };
                    let lod = if args.len() > 2 { eval_expr(&args[2], regs, ctx, ray).as_scalar() } else { 0.0 };
                    let tex_id = _tex_slot.min(ctx.textures.len().saturating_sub(1));
                    let samp_id = 0usize.min(ctx.samplers.len().saturating_sub(1));
                    if !ctx.textures.is_empty() && !ctx.samplers.is_empty() {
                        let c = ctx.samplers[samp_id].cube_sample(&ctx.textures[tex_id], dir, lod);
                        return QslVal::V4(c);
                    }
                    QslVal::V4([1.0;4])
                }
                "mul" | "wpmat" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    let b = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray) } else { QslVal::S(0.0) };
                    match (a, b) {
                        (QslVal::M4(m), QslVal::V4(v)) => {
                            // Row-major matrix * column vector interpreted as v^T * M (DirectX/HLSL convention)
                            let mut r = [0.0f32; 4];
                            for col in 0..4 {
                                r[col] = m[0][col]*v[0] + m[1][col]*v[1] + m[2][col]*v[2] + m[3][col]*v[3];
                            }
                            QslVal::V4(r)
                        }
                        (QslVal::M4(m), QslVal::V3(v)) => {
                            let v4 = [v[0], v[1], v[2], 1.0];
                            let mut r = [0.0f32; 4];
                            for col in 0..4 {
                                r[col] = m[0][col]*v4[0] + m[1][col]*v4[1] + m[2][col]*v4[2] + m[3][col]*v4[3];
                            }
                            QslVal::V4(r)
                        }
                        _ => QslVal::V4([0.0; 4]),
                    }
                }
                "sin" | "wsin" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.sin())
                }
                "cos" | "wcos" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.cos())
                }
                "tan" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.tan())
                }
                "asin" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.asin())
                }
                "acos" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.acos())
                }
                "atan" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.atan())
                }
                "atan2" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray).as_scalar() } else { 0.0 };
                    let b = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray).as_scalar() } else { 0.0 };
                    QslVal::S(a.atan2(b))
                }
                "exp" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.exp())
                }
                "exp2" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.exp2())
                }
                "log" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.ln())
                }
                "log2" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.log2())
                }
                "sqrt" | "wsqrt" | "wvsqrt" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.sqrt())
                }
                "rsqrt" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| if x.abs() > 1e-10 { 1.0 / x.sqrt() } else { 0.0 })
                }
                "abs" | "wvabs" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.abs())
                }
                "sign" | "wvsign" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.signum())
                }
                "floor" | "wvfloor" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.floor())
                }
                "ceil" | "wvceil" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.ceil())
                }
                "round" | "wvround" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.round())
                }
                "trunc" | "wvtrunc" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.trunc())
                }
                "frac" | "wvfrac" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.fract())
                }
                "step" | "wvstep" => {
                    let edge = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray).as_scalar() } else { 0.0 };
                    let x = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(x, |v| if v < edge { 0.0 } else { 1.0 })
                }
                "fma" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray).as_scalar() } else { 0.0 };
                    let b = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray).as_scalar() } else { 0.0 };
                    let c = if args.len() > 2 { eval_expr(&args[2], regs, ctx, ray).as_scalar() } else { 0.0 };
                    QslVal::S(a.mul_add(b, c))
                }
                "mod" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray).as_scalar() } else { 0.0 };
                    let b = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray).as_scalar() } else { 1.0 };
                    QslVal::S(a % b)
                }
                "remainder" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray).as_scalar() } else { 0.0 };
                    let b = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray).as_scalar() } else { 1.0 };
                    QslVal::S(a.rem_euclid(b))
                }
                "smoothstep" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray).as_scalar() } else { 0.0 };
                    let b = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray).as_scalar() } else { 1.0 };
                    let x = if args.len() > 2 { eval_expr(&args[2], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(x, |v| {
                        let t = ((v - a) / (b - a)).clamp(0.0, 1.0);
                        t * t * (3.0 - 2.0 * t)
                    })
                }
                "length" | "wlength" | "wvlength" | "wvlen" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    match a {
                        QslVal::S(x) => QslVal::S(x.abs()),
                        QslVal::V2(v) => QslVal::S((v[0]*v[0] + v[1]*v[1]).sqrt()),
                        QslVal::V3(v) => QslVal::S((v[0]*v[0] + v[1]*v[1] + v[2]*v[2]).sqrt()),
                        QslVal::V4(v) => QslVal::S((v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]).sqrt()),
                        _ => QslVal::S(0.0),
                    }
                }
                "distance" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    let b = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray) } else { QslVal::S(0.0) };
                    let av = a.as_v4();
                    let bv = b.as_v4();
                    let dx = av[0] - bv[0];
                    let dy = av[1] - bv[1];
                    let dz = av[2] - bv[2];
                    let dw = av[3] - bv[3];
                    QslVal::S((dx*dx + dy*dy + dz*dz + dw*dw).sqrt())
                }
                "reflect" => {
                    let i = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray).as_v3() } else { [0.0;3] };
                    let n = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray).as_v3() } else { [0.0;3] };
                    let dot = i[0]*n[0] + i[1]*n[1] + i[2]*n[2];
                    QslVal::V3([i[0] - 2.0*dot*n[0], i[1] - 2.0*dot*n[1], i[2] - 2.0*dot*n[2]])
                }
                "refract" => {
                    let i = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray).as_v3() } else { [0.0;3] };
                    let n = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray).as_v3() } else { [0.0;3] };
                    let eta = if args.len() > 2 { eval_expr(&args[2], regs, ctx, ray).as_scalar() } else { 1.0 };
                    let dot = i[0]*n[0] + i[1]*n[1] + i[2]*n[2];
                    let k = 1.0 - eta*eta * (1.0 - dot*dot);
                    if k < 0.0 {
                        QslVal::V3([0.0; 3])
                    } else {
                        let sqrt_k = k.sqrt();
                        QslVal::V3([
                            eta*i[0] - (eta*dot + sqrt_k)*n[0],
                            eta*i[1] - (eta*dot + sqrt_k)*n[1],
                            eta*i[2] - (eta*dot + sqrt_k)*n[2],
                        ])
                    }
                }
                "wvdot" | "dot" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    let b = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray) } else { QslVal::S(0.0) };
                    let av = a.as_v3();
                    let bv = b.as_v3();
                    QslVal::S(av[0]*bv[0] + av[1]*bv[1] + av[2]*bv[2])
                }
                "max" | "wvmax" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    let b = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_binop(a, BinOp::Max, b)
                }
                "pow" | "wvpow" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    let b = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_binop(a, BinOp::Pow, b)
                }
                "min" | "wvmin" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    let b = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_binop(a, BinOp::Min, b)
                }
                "saturate" | "wvsat" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| x.clamp(0.0, 1.0))
                }
                // Unary logic/bitwise operators. `qslc`'s front-end has no unary
                // productions, so the dialect spells these as calls; the
                // lowered IR normally folds them into BinOp, and these arms keep
                // the spelling executable when a program uses it directly.
                "wvnot" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| if x == 0.0 { 1.0 } else { 0.0 })
                }
                "wvbitnot" | "bitnot" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    apply_unary(a, |x| !(x as i64) as f32)
                }
                "normalize" | "wvnorm" | "wvnormalize" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    match a {
                        QslVal::S(x) => QslVal::S(if x.abs() > 1e-8 { x / x.abs() } else { 0.0 }),
                        QslVal::V2(v) => {
                            let len = (v[0]*v[0] + v[1]*v[1]).sqrt().max(1e-8);
                            QslVal::V2([v[0]/len, v[1]/len])
                        }
                        QslVal::V3(v) => {
                            let len = (v[0]*v[0] + v[1]*v[1] + v[2]*v[2]).sqrt().max(1e-8);
                            QslVal::V3([v[0]/len, v[1]/len, v[2]/len])
                        }
                        QslVal::V4(v) => {
                            let len = (v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]).sqrt().max(1e-8);
                            QslVal::V4([v[0]/len, v[1]/len, v[2]/len, v[3]/len])
                        }
                        _ => QslVal::S(0.0),
                    }
                }
                "clamp" | "wvclamp" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    let lo = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray).as_scalar() } else { 0.0 };
                    let hi = if args.len() > 2 { eval_expr(&args[2], regs, ctx, ray).as_scalar() } else { 1.0 };
                    apply_unary(a, |x| x.clamp(lo, hi))
                }
                "lerp" | "mix" | "wvlerp" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                    let b = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray) } else { QslVal::S(0.0) };
                    let t = if args.len() > 2 { eval_expr(&args[2], regs, ctx, ray).as_scalar() } else { 0.5 };
                    match (a, b) {
                        (QslVal::S(av), QslVal::S(bv)) => QslVal::S(av + (bv - av) * t),
                        (QslVal::V2(av), QslVal::V2(bv)) => QslVal::V2([av[0] + (bv[0]-av[0])*t, av[1] + (bv[1]-av[1])*t]),
                        (QslVal::V3(av), QslVal::V3(bv)) => QslVal::V3([av[0] + (bv[0]-av[0])*t, av[1] + (bv[1]-av[1])*t, av[2] + (bv[2]-av[2])*t]),
                        (QslVal::V4(av), QslVal::V4(bv)) => QslVal::V4([av[0] + (bv[0]-av[0])*t, av[1] + (bv[1]-av[1])*t, av[2] + (bv[2]-av[2])*t, av[3] + (bv[3]-av[3])*t]),
                        _ => {
                            let av = a.as_v4();
                            let bv = b.as_v4();
                            QslVal::V4([av[0]+(bv[0]-av[0])*t, av[1]+(bv[1]-av[1])*t, av[2]+(bv[2]-av[2])*t, av[3]+(bv[3]-av[3])*t])
                        }
                    }
                }
                "ddx" | "wddx" => {
                    let _ = eval_expr(&args[0], regs, ctx, ray);
                    QslVal::V2([0.001, 0.0])
                }
                "ddy" | "wddy" => {
                    let _ = eval_expr(&args[0], regs, ctx, ray);
                    QslVal::V2([0.0, 0.001])
                }
                "fwidth" => {
                    let _ = eval_expr(&args[0], regs, ctx, ray);
                    QslVal::V2([0.001, 0.001])
                }
                "cross" | "wvcross" => {
                    let a = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray).as_v3() } else { [0.0;3] };
                    let b = if args.len() > 1 { eval_expr(&args[1], regs, ctx, ray).as_v3() } else { [0.0;3] };
                    QslVal::V3([
                        a[1]*b[2] - a[2]*b[1],
                        a[2]*b[0] - a[0]*b[2],
                        a[0]*b[1] - a[1]*b[0],
                    ])
                }
                // Compute builtins
                "dispatch_thread_id" => QslVal::V3([ctx.thread_id[0] as f32, ctx.thread_id[1] as f32, ctx.thread_id[2] as f32]),
                "group_thread_id" => QslVal::V3([ctx.group_thread_id[0] as f32, ctx.group_thread_id[1] as f32, ctx.group_thread_id[2] as f32]),
                "group_id" => QslVal::V3([ctx.group_id[0] as f32, ctx.group_id[1] as f32, ctx.group_id[2] as f32]),
                "rwstore" => {
                    if args.len() >= 3 {
                        let slot = eval_expr(&args[0], regs, ctx, ray).as_scalar() as usize;
                        let idx = eval_expr(&args[1], regs, ctx, ray).as_v2();
                        let val = eval_expr(&args[2], regs, ctx, ray).as_v4();
                        let x = idx[0] as usize;
                        let y = idx[1] as usize;
                        if slot < ctx.uav_textures.len() {
                            let tex = &mut ctx.uav_textures[slot];
                            if x < tex.width && y < tex.height {
                                tex.write_pixel(x, y, val);
                            }
                        }
                    }
                    QslVal::S(0.0)
                }
                "srv_struct_load" => {
                    if args.len() >= 2 {
                        let slot = eval_expr(&args[0], regs, ctx, ray).as_scalar() as usize;
                        let index = eval_expr(&args[1], regs, ctx, ray).as_scalar() as usize;
                        if slot < ctx.textures.len() {
                            let tex = &ctx.textures[slot];
                            let x = 0;
                            let y = index;
                            if y < tex.height {
                                return QslVal::V4(tex.read_pixel(x, y));
                            }
                        }
                    }
                    QslVal::V4([0.0; 4])
                }
                "uav_struct_load" => {
                    if args.len() >= 2 {
                        let slot = eval_expr(&args[0], regs, ctx, ray).as_scalar() as usize;
                        let index = eval_expr(&args[1], regs, ctx, ray).as_scalar() as usize;
                        if slot < ctx.uav_textures.len() {
                            let tex = &ctx.uav_textures[slot];
                            let x = 0;
                            let y = index;
                            if y < tex.height {
                                return QslVal::V4(tex.read_pixel(x, y));
                            }
                        }
                    }
                    QslVal::V4([0.0; 4])
                }
                "uav_struct_store" => {
                    if args.len() >= 3 {
                        let slot = eval_expr(&args[0], regs, ctx, ray).as_scalar() as usize;
                        let index = eval_expr(&args[1], regs, ctx, ray).as_scalar() as usize;
                        let val = eval_expr(&args[2], regs, ctx, ray).as_v4();
                        if slot < ctx.uav_textures.len() {
                            let tex = &mut ctx.uav_textures[slot];
                            let x = 0;
                            let y = index;
                            if y < tex.height {
                                tex.write_pixel(x, y, val);
                            }
                        }
                    }
                    QslVal::S(0.0)
                }
                "srv_byte_load" => {
                    if args.len() >= 2 {
                        let slot = eval_expr(&args[0], regs, ctx, ray).as_scalar() as usize;
                        let byte_offset = eval_expr(&args[1], regs, ctx, ray).as_scalar() as usize;
                        let index = byte_offset / 4;
                        if slot < ctx.textures.len() {
                            let tex = &ctx.textures[slot];
                            let x = 0;
                            let y = index;
                            if y < tex.height {
                                let pixel = tex.read_pixel(x, y);
                                return QslVal::S(pixel[0]);
                            }
                        }
                    }
                    QslVal::S(0.0)
                }
                "uav_byte_load" => {
                    if args.len() >= 2 {
                        let slot = eval_expr(&args[0], regs, ctx, ray).as_scalar() as usize;
                        let byte_offset = eval_expr(&args[1], regs, ctx, ray).as_scalar() as usize;
                        let index = byte_offset / 4;
                        if slot < ctx.uav_textures.len() {
                            let tex = &ctx.uav_textures[slot];
                            let x = 0;
                            let y = index;
                            if y < tex.height {
                                let pixel = tex.read_pixel(x, y);
                                return QslVal::S(pixel[0]);
                            }
                        }
                    }
                    QslVal::S(0.0)
                }
                "uav_byte_store" => {
                    if args.len() >= 3 {
                        let slot = eval_expr(&args[0], regs, ctx, ray).as_scalar() as usize;
                        let byte_offset = eval_expr(&args[1], regs, ctx, ray).as_scalar() as usize;
                        let val = eval_expr(&args[2], regs, ctx, ray).as_scalar();
                        let index = byte_offset / 4;
                        if slot < ctx.uav_textures.len() {
                            let tex = &mut ctx.uav_textures[slot];
                            let x = 0;
                            let y = index;
                            if y < tex.height {
                                let mut pixel = tex.read_pixel(x, y);
                                pixel[0] = val;
                                tex.write_pixel(x, y, pixel);
                            }
                        }
                    }
                    QslVal::S(0.0)
                }
                "gsm_store" => {
                    if args.len() >= 3 {
                        let name = match &args[0] { Expr::Var(n) => n.clone(), _ => String::new() };
                        let idx = eval_expr(&args[1], regs, ctx, ray).as_scalar() as usize;
                        let val = eval_expr(&args[2], regs, ctx, ray);
                        if let Some(arr) = ctx.group_shared.get_mut(&name) {
                            if idx < arr.len() { arr[idx] = val; }
                        }
                    }
                    QslVal::S(0.0)
                }
                "gsm_load" => {
                    if args.len() >= 2 {
                        let name = match &args[0] { Expr::Var(n) => n.clone(), _ => String::new() };
                        let idx = eval_expr(&args[1], regs, ctx, ray).as_scalar() as usize;
                        if let Some(arr) = ctx.group_shared.get(&name) {
                            if idx < arr.len() { return arr[idx]; }
                        }
                    }
                    QslVal::S(0.0)
                }
                "uav_atomic_add" | "uav_atomic_min" | "uav_atomic_max" |
                "uav_atomic_and" | "uav_atomic_or" | "uav_atomic_xor" | "uav_atomic_exchange" => {
                    if args.len() >= 3 {
                        let slot = eval_expr(&args[0], regs, ctx, ray).as_scalar() as usize;
                        let idx = eval_expr(&args[1], regs, ctx, ray).as_v2();
                        let val = eval_expr(&args[2], regs, ctx, ray).as_scalar();
                        let x = idx[0] as usize;
                        let y = idx[1] as usize;
                        if slot < ctx.uav_textures.len() {
                            let tex = &mut ctx.uav_textures[slot];
                            if x < tex.width && y < tex.height {
                                let old_val = tex.read_pixel_r(x, y);
                                let old_bits = old_val.to_bits();
                                let val_bits = val.to_bits();
                                let new_bits = match name.as_str() {
                                    "uav_atomic_add" => old_bits.wrapping_add(val_bits),
                                    "uav_atomic_min" => old_bits.min(val_bits),
                                    "uav_atomic_max" => old_bits.max(val_bits),
                                    "uav_atomic_and" => old_bits & val_bits,
                                    "uav_atomic_or" => old_bits | val_bits,
                                    "uav_atomic_xor" => old_bits ^ val_bits,
                                    "uav_atomic_exchange" => val_bits,
                                    _ => old_bits,
                                };
                                let new_val = f32::from_bits(new_bits);
                                tex.write_pixel_r(x, y, new_val);
                                return QslVal::S(old_val);
                            }
                        }
                    }
                    QslVal::S(0.0)
                }
                "gsm_atomic_add" | "gsm_atomic_min" | "gsm_atomic_max" |
                "gsm_atomic_and" | "gsm_atomic_or" | "gsm_atomic_xor" | "gsm_atomic_exchange" => {
                    if args.len() >= 3 {
                        let gs_name = match &args[0] { Expr::Var(n) => n.clone(), _ => String::new() };
                        let idx = eval_expr(&args[1], regs, ctx, ray).as_scalar() as usize;
                        let val = eval_expr(&args[2], regs, ctx, ray).as_scalar();
                        if let Some(arr) = ctx.group_shared.get_mut(&gs_name) {
                            if idx < arr.len() {
                                let old_val = arr[idx].as_scalar();
                                let old_bits = old_val.to_bits();
                                let val_bits = val.to_bits();
                                let new_bits = match name.as_str() {
                                    "gsm_atomic_add" => old_bits.wrapping_add(val_bits),
                                    "gsm_atomic_min" => old_bits.min(val_bits),
                                    "gsm_atomic_max" => old_bits.max(val_bits),
                                    "gsm_atomic_and" => old_bits & val_bits,
                                    "gsm_atomic_or" => old_bits | val_bits,
                                    "gsm_atomic_xor" => old_bits ^ val_bits,
                                    "gsm_atomic_exchange" => val_bits,
                                    _ => old_bits,
                                };
                                let new_val = f32::from_bits(new_bits);
                                arr[idx] = QslVal::S(new_val);
                                return QslVal::S(old_val);
                            }
                        }
                    }
                    QslVal::S(0.0)
                }
                "stream_append" => {
                    if args.len() >= 2 {
                        let val = eval_expr(&args[1], regs, ctx, ray);
                        if let Some(stream) = ctx.stream_out.as_mut() {
                            stream.push(val);
                        }
                    }
                    QslVal::S(0.0)
                }
                "wrttrace" => {
                    if args.len() >= 8 {
                        let as_slot = eval_expr(&args[0], regs, ctx, ray).as_scalar() as usize;
                        let _flags = eval_expr(&args[1], regs, ctx, ray).as_scalar() as u32;
                        let _mask = eval_expr(&args[2], regs, ctx, ray).as_scalar() as u32;
                        let origin = eval_expr(&args[3], regs, ctx, ray).as_v3();
                        let direction = eval_expr(&args[4], regs, ctx, ray).as_v3();
                        let tmin = eval_expr(&args[5], regs, ctx, ray).as_scalar();
                        let tmax = eval_expr(&args[6], regs, ctx, ray).as_scalar();
                        if let Some(ray_state_ref) = ray.as_mut() {
                            let samplers = &mut *ctx.samplers;
                            let ray = RayDesc { origin, direction, tmin, tmax };
                            if as_slot == 0 || ray_state_ref.acceleration_structure.triangles.is_empty() {
                                if let Some(miss) = ray_state_ref.miss_shader {
                                    ray_state_ref.ray_desc = Some(ray);
                                    exec_miss(miss, ray_state_ref, samplers);
                                }
                            } else if let Some(hit) = ray_state_ref.acceleration_structure.trace(&ray) {
                                ray_state_ref.hit_attrs = Some(hit);
                                ray_state_ref.ray_desc = Some(ray);
                                if let Some(ch) = ray_state_ref.closesthit_shader {
                                    exec_closesthit(ch, ray_state_ref, samplers);
                                }
                            } else if let Some(miss) = ray_state_ref.miss_shader {
                                ray_state_ref.ray_desc = Some(ray);
                                exec_miss(miss, ray_state_ref, samplers);
                            }
                            return QslVal::V4(ray_state_ref.payload.data);
                        }
                    }
                    QslVal::V4([0.0; 4])
                }
                "barrier" | "group_memory_barrier" | "device_memory_barrier" | "all_memory_barrier" => {
                    // Reference interpreter is serial; barrier is a no-op but counts as a wave op.
                    QslVal::S(0.0)
                }
                // Wave intrinsics (fallback path - normally handled by wave-locked dispatch)
                "wave_active_sum" | "wave_active_min" | "wave_active_max" |
                "wave_active_all_true" | "wave_active_any_true" |
                "wave_active_ballot" | "wave_prefix_sum" |
                "wave_read_lane_at" | "wave_get_lane_index" => {
                    // If we have wave lane state, use it; otherwise return 0 (single-lane fallback)
                    if let Some(lane_regs) = ctx.wave_lane_regs {
                        let lane_count = lane_regs.len();
                        let current_lane = ctx.wave_lane_index as usize;
                        let arg_val = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) };
                        
                        // Collect values from all lanes by evaluating the first arg in each lane's context
                        let mut lane_vals: Vec<QslVal> = Vec::with_capacity(lane_count);
                        for _i in 0..lane_count {
                            // For simplicity, we just use the current lane's value as fallback
                            // The real wave computation happens in the dispatch_compute lock-step path
                            lane_vals.push(arg_val);
                        }
                        
                        // Wrap into the format compute_wave_intrinsic expects
                        let lane_args: Vec<Vec<QslVal>> = lane_vals.into_iter().map(|v| vec![v]).collect();
                        let results = compute_wave_intrinsic(name, &lane_args, lane_count);
                        results.get(current_lane).copied().unwrap_or(QslVal::S(0.0))
                    } else {
                        // Single-lane fallback
                        match name.as_str() {
                            "wave_get_lane_index" => QslVal::S(0.0),
                            "wave_active_sum" | "wave_active_min" | "wave_active_max" => {
                                if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) }
                            }
                            "wave_active_all_true" | "wave_active_any_true" => {
                                let val = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray).as_scalar() } else { 0.0 };
                                QslVal::S(if val.abs() > 1e-6 { 1.0 } else { 0.0 })
                            }
                            "wave_active_ballot" => {
                                let val = if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray).as_scalar() } else { 0.0 };
                                let bits = if val.abs() > 1e-6 { 1u32 } else { 0u32 };
                                QslVal::V4([bits as f32, 0.0, 0.0, 0.0])
                            }
                            "wave_prefix_sum" => QslVal::S(0.0),
                            "wave_read_lane_at" => {
                                if args.len() > 0 { eval_expr(&args[0], regs, ctx, ray) } else { QslVal::S(0.0) }
                            }
                            _ => QslVal::S(0.0),
                        }
                    }
                }
                // Hull/Domain tessellation builtins
                "patch_load" => {
                    if args.len() >= 2 {
                        let idx = eval_expr(&args[0], regs, ctx, ray).as_scalar() as usize;
                        let field = match &args[1] { Expr::Var(n) => n.as_str(), _ => "" };
                        if let Some(patch) = ctx.input_patch.as_ref() {
                            return get_patch_field(patch, idx, field);
                        }
                        if let Some(patch) = ctx.output_patch.as_ref() {
                            return get_patch_field(patch, idx, field);
                        }
                    }
                    QslVal::S(0.0)
                }
                "patch_store" => {
                    if args.len() >= 3 {
                        let idx = eval_expr(&args[0], regs, ctx, ray).as_scalar() as usize;
                        let field = match &args[1] { Expr::Var(n) => n.as_str(), _ => "" };
                        let val = eval_expr(&args[2], regs, ctx, ray);
                        if let Some(patch) = ctx.output_patch.as_mut() {
                            set_patch_field(patch, idx, field, val);
                        }
                    }
                    QslVal::S(0.0)
                }
                "set_edge_tess" => {
                    if args.len() >= 2 {
                        let idx = eval_expr(&args[0], regs, ctx, ray).as_scalar() as usize;
                        let val = eval_expr(&args[1], regs, ctx, ray).as_scalar();
                        if let Some(edge_tess) = ctx.edge_tess.as_mut() {
                            if idx < 3 { edge_tess[idx] = val; }
                        }
                    }
                    QslVal::S(0.0)
                }
                "set_inside_tess" => {
                    if args.len() >= 1 {
                        let val = eval_expr(&args[0], regs, ctx, ray).as_scalar();
                        if let Some(inside) = ctx.inside_tess.as_mut() {
                            **inside = val;
                        }
                    }
                    QslVal::S(0.0)
                }
                "domain_location" => {
                    if let Some(loc) = ctx.domain_location {
                        QslVal::V3(loc)
                    } else {
                        QslVal::V3([0.0; 3])
                    }
                }
                _ => {
                    // Unknown builtin: evaluate args, return first as scalar
                    for a in args { let _ = eval_expr(a, regs, ctx, ray); }
                    QslVal::S(0.0)
                }
            }
        }
    }
}

fn apply_unary<F: Fn(f32) -> f32>(v: QslVal, f: F) -> QslVal {
    match v {
        QslVal::S(x) => QslVal::S(f(x)),
        QslVal::V2(a) => QslVal::V2([f(a[0]), f(a[1])]),
        QslVal::V3(a) => QslVal::V3([f(a[0]), f(a[1]), f(a[2])]),
        QslVal::V4(a) => QslVal::V4([f(a[0]), f(a[1]), f(a[2]), f(a[3])]),
        QslVal::M4(m) => QslVal::M4([
            [f(m[0][0]), f(m[0][1]), f(m[0][2]), f(m[0][3])],
            [f(m[1][0]), f(m[1][1]), f(m[1][2]), f(m[1][3])],
            [f(m[2][0]), f(m[2][1]), f(m[2][2]), f(m[2][3])],
            [f(m[3][0]), f(m[3][1]), f(m[3][2]), f(m[3][3])],
        ]),
        QslVal::Undef => QslVal::Undef,
    }
}

fn apply_binop(l: QslVal, op: BinOp, r: QslVal) -> QslVal {
    let lv = l.as_v4();
    let rv = r.as_v4();
    let f = |a: f32, b: f32| -> f32 { match op {
        BinOp::Add => a + b, BinOp::Sub => a - b, BinOp::Mul => a * b, BinOp::Div => if b.abs() < 1e-12 { 0.0 } else { a / b },
        BinOp::Min => a.min(b), BinOp::Max => a.max(b), BinOp::Pow => a.powf(b),
        BinOp::Mod => if b.abs() < 1e-12 { 0.0 } else { a - b * (a / b).trunc() },
        BinOp::And => if a != 0.0 && b != 0.0 { 1.0 } else { 0.0 },
        BinOp::Or => if a != 0.0 || b != 0.0 { 1.0 } else { 0.0 },
        BinOp::BitAnd => ((a as i64) & (b as i64)) as f32,
        BinOp::BitOr => ((a as i64) | (b as i64)) as f32,
        BinOp::BitXor => ((a as i64) ^ (b as i64)) as f32,
        BinOp::Shl => ((a as i64) << ((b as i64) & 31).max(0)) as f32,
        BinOp::Shr => ((a as i64) >> ((b as i64) & 31).max(0)) as f32,
        BinOp::Eq => if a == b { 1.0 } else { 0.0 },
        BinOp::Neq => if a != b { 1.0 } else { 0.0 },
        BinOp::Lt => if a < b { 1.0 } else { 0.0 },
        BinOp::Gt => if a > b { 1.0 } else { 0.0 },
        BinOp::Leq => if a <= b { 1.0 } else { 0.0 },
        BinOp::Geq => if a >= b { 1.0 } else { 0.0 },
    }};
    // Comparisons, logic and bitwise ops are lane predicates: they collapse to a
    // scalar so `if (cond)` reads a single truth value.
    if matches!(op, BinOp::And | BinOp::Or | BinOp::Eq | BinOp::Neq | BinOp::Lt
        | BinOp::Gt | BinOp::Leq | BinOp::Geq | BinOp::BitAnd | BinOp::BitOr
        | BinOp::BitXor | BinOp::Shl | BinOp::Shr | BinOp::Mod) {
        return QslVal::S(f(l.as_scalar(), r.as_scalar()));
    }
    // If either is scalar, do scalar broadcast; otherwise component-wise.
    let both_scalar = matches!(l, QslVal::S(_)) && matches!(r, QslVal::S(_));
    if both_scalar {
        return QslVal::S(f(l.as_scalar(), r.as_scalar()));
    }
    let v = [f(lv[0], rv[0]), f(lv[1], rv[1]), f(lv[2], rv[2]), f(lv[3], rv[3])];
    if matches!(l, QslVal::V2(_)) || matches!(r, QslVal::V2(_)) { return QslVal::V2([v[0], v[1]]); }
    if matches!(l, QslVal::V3(_)) || matches!(r, QslVal::V3(_)) { return QslVal::V3([v[0], v[1], v[2]]); }
    QslVal::V4(v)
}

/// Truthiness of a value: non-zero => true. Used by `if`/`while` conditions.
fn truthy(v: QslVal) -> bool {
    match v {
        QslVal::S(x) => x != 0.0,
        QslVal::V2(a) => a.iter().any(|x| *x != 0.0),
        QslVal::V3(a) => a.iter().any(|x| *x != 0.0),
        QslVal::V4(a) => a.iter().any(|x| *x != 0.0),
        QslVal::M4(m) => m.iter().any(|row| row.iter().any(|x| *x != 0.0)),
        QslVal::Undef => false,
    }
}

/// Upper bound on `while`/`loop` iterations and on control-flow nesting.
///
/// The wave-lane interpreter is a cycle model, not a general-purpose VM: an
/// unbounded loop would hang the renderer. QSL loops are bounded in practice
/// (the dialect's corpus unrolls fixed trip counts), so the interpreter caps
/// them and reports the cap rather than diverging.
pub const MAX_LOOP_ITERATIONS: u32 = 4096;
const MAX_FLOW_DEPTH: u32 = 32;

/// How a statement list finished.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Flow {
    Fell,
    Returned,
    Broke,
    Continued,
}

/// Execute a statement list, including `if`/`while`/`loop` control flow.
///
/// `on_let` observes every register write (the stage runners use it to capture
/// stage outputs such as `out_uv` or the ray payload). The returned value is the
/// value of the first `return` encountered, if any.
pub fn exec_block<'a, 'b, F>(
    stmts: &[Stmt],
    regs: &mut std::collections::HashMap<String, QslVal>,
    ctx: &mut ShaderExecContext<'a, 'b>,
    ray: &mut Option<&'b mut RayExecState<'a>>,
    on_let: &mut F,
) -> (Flow, Option<QslVal>)
where
    F: FnMut(&str, QslVal),
{
    exec_block_inner(stmts, regs, ctx, ray, on_let, 0)
}

fn exec_block_inner<'a, 'b, F>(
    stmts: &[Stmt],
    regs: &mut std::collections::HashMap<String, QslVal>,
    ctx: &mut ShaderExecContext<'a, 'b>,
    ray: &mut Option<&'b mut RayExecState<'a>>,
    on_let: &mut F,
    depth: u32,
) -> (Flow, Option<QslVal>)
where
    F: FnMut(&str, QslVal),
{
    if depth > MAX_FLOW_DEPTH {
        return (Flow::Fell, None);
    }
    for stmt in stmts {
        ctx.wave_ops += 1;
        match stmt {
            Stmt::Let(l) => {
                let val = eval_expr(&l.expr, regs, ctx, ray);
                regs.insert(l.var.clone(), val);
                on_let(&l.var, val);
            }
            Stmt::Assign { target, rhs, op } => {
                let val = eval_expr(rhs, regs, ctx, ray);
                let val = match op {
                    Some(op) => {
                        let cur = regs.get(target).copied().unwrap_or(QslVal::S(0.0));
                        apply_binop(cur, *op, val)
                    }
                    None => val,
                };
                regs.insert(target.clone(), val);
                on_let(target, val);
            }
            Stmt::Expr(e) => {
                let _ = eval_expr(e, regs, ctx, ray);
                // A bare assignment expression writes through the IR's
                // expression form; keep registers in sync when the target is a
                // plain register.
                if let Expr::Assign(lhs, _) = e {
                    if let Expr::Var(name) = lhs.as_ref() {
                        if let Some(v) = regs.get(name).copied() {
                            on_let(name, v);
                        }
                    }
                }
            }
            Stmt::Discard => ctx.discard = true,
            Stmt::Return(name) => {
                let val = if name.is_empty() { None } else { regs.get(name).copied() };
                return (Flow::Returned, val);
            }
            Stmt::If { cond, then_body, else_body } => {
                let taken = truthy(eval_expr(cond, regs, ctx, ray));
                let body = if taken { then_body } else { else_body };
                let (flow, val) = exec_block_inner(body, regs, ctx, ray, on_let, depth + 1);
                match flow {
                    Flow::Fell => {}
                    other => return (other, val),
                }
            }
            Stmt::While { cond, body } => {
                let mut iters = 0u32;
                loop {
                    ctx.wave_ops += 1;
                    if !truthy(eval_expr(cond, regs, ctx, ray)) {
                        break;
                    }
                    iters += 1;
                    if iters > MAX_LOOP_ITERATIONS {
                        break;
                    }
                    let (flow, val) = exec_block_inner(body, regs, ctx, ray, on_let, depth + 1);
                    match flow {
                        Flow::Fell | Flow::Continued => {}
                        Flow::Broke => break,
                        Flow::Returned => return (Flow::Returned, val),
                    }
                }
            }
            Stmt::Loop { body, count } => {
                let total = count
                    .as_ref()
                    .map(|c| eval_expr(c, regs, ctx, ray).as_scalar().max(0.0) as u32)
                    .unwrap_or(MAX_LOOP_ITERATIONS)
                    .min(MAX_LOOP_ITERATIONS);
                for _ in 0..total {
                    ctx.wave_ops += 1;
                    let (flow, val) = exec_block_inner(body, regs, ctx, ray, on_let, depth + 1);
                    match flow {
                        Flow::Fell | Flow::Continued => {}
                        Flow::Broke => break,
                        Flow::Returned => return (Flow::Returned, val),
                    }
                }
            }
            Stmt::Break => return (Flow::Broke, None),
            Stmt::Continue => return (Flow::Continued, None),
        }
    }
    (Flow::Fell, None)
}

// ── Tests ────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    const TEX2D_QSL: &str = r#"
// weave-shader qslc-core | stage=fragment entry=PSMain
let tex: wave = wtex(0, 0); // decl srv tex: tex2d slot=0
let s: scalar = 0; // decl sampler s: smp slot=0
let uv: wave = wtex(0, 0); // decl input uv: vec2 sem=TEXCOORD
let t0: vec4 = wtex(tex, uv, vec2(0.001,0.0), vec2(0.0,0.001));
let c: vec4 = t0;
return c;
"#;

    const LIT_QSL: &str = r#"
// weave-shader qslc-core | stage=fragment entry=PSMain
let lightDir: scalar = 0; // decl cbuffer CB.lightDir: vec3 slot=0
let ambient: scalar = 0; // decl cbuffer CB.ambient: scalar slot=0
let tex: wave = wtex(0, 0); // decl srv tex: tex2d slot=0
let s: scalar = 0; // decl sampler s: smp slot=0
let uv: wave = wtex(0, 0); // decl input uv: vec2 sem=TEXCOORD
let n: wave = wgeo(0, 1); // decl input n: vec3 sem=NORMAL
let t0: vec4 = wtex(tex, uv, vec2(0.001,0.0), vec2(0.0,0.001));
let c: vec4 = t0;
let t1: scalar = wvdot(n, lightDir);
let t2: scalar = max(t1, 0);
let ndl: scalar = t2;
let shade: scalar = (ambient + ((1 - ambient) * ndl));
let t3: vec4 = vec4((c.x * shade), (c.y * shade), (c.z * shade), c.w);
return t3;
"#;

    #[test]
    fn test_shader_cache_save_load() {
        let mut cache = ShaderCache::new();
        let qsl = r#"
// weave-shader qslc-core | stage=fragment entry=FS
let c: vec4 = color;
return c;
"#;
        cache.insert_fragment("flat", qsl);
        let tmp = std::env::temp_dir().join("wshader_cache_test.bin");
        cache.save_to_file(tmp.to_str().unwrap()).unwrap();
        let loaded = ShaderCache::load_from_file(tmp.to_str().unwrap()).unwrap();
        let cs = loaded.get_fragment("flat").unwrap();
        assert!(!cs.stmts.is_empty());
        std::fs::remove_file(&tmp).ok();
    }

    #[test]
    fn test_parse_tex2d() {
        let cs = parse_qsl_fragment(TEX2D_QSL);
        assert!(cs.stmts.len() >= 2, "expected at least 2 stmts, got {}", cs.stmts.len());
        assert!(!cs.ret_var.is_empty());
    }

    #[test]
    fn test_parse_lit() {
        let cs = parse_qsl_fragment(LIT_QSL);
        assert!(cs.stmts.len() >= 6, "expected at least 6 stmts, got {}", cs.stmts.len());
        assert_eq!(cs.cbuf_slots.len(), 1);
        assert_eq!(cs.srv_slots.len(), 1);
    }

    #[test]
    fn test_exec_flat_color() {
        let qsl = r#"
// weave-shader qslc-core | stage=fragment entry=FS
let c: vec4 = color;
return c;
"#;
        let cs = parse_qsl_fragment(qsl);
        let cbuf = Cbuf0::default();
        let textures: Vec<crate::wtex::Texture> = Vec::new();
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let mut uav_textures = Vec::new();
        let mut group_shared = std::collections::HashMap::new();
        let mut ctx = ShaderExecContext {
            u: 0.5, v: 0.5,
            r: 0.8, g: 0.6, b: 0.4, a: 1.0,
            nx: 0.0, ny: 1.0, nz: 0.0,
            px: 16.0, py: 16.0,
            textures: &textures, samplers: &mut samplers,
            cbuf0: &cbuf,
            uniforms: &std::collections::HashMap::new(),
            discard: false, wave_ops: 0, depth_bias: 0.0, out_depth: None,
            thread_id: [0;3], group_thread_id: [0;3], group_id: [0;3],
            uav_textures: &mut uav_textures, group_shared: &mut group_shared,
            stream_out: None,
            wave_lane_regs: None, wave_lane_index: 0, wave_size: 0,
            input_patch: None, output_patch: None, edge_tess: None, inside_tess: None, domain_location: None,
        };
        let out = exec_fragment(&cs, &mut ctx);
        assert!((out[0] - 0.8).abs() < 0.01, "expected r=0.8, got {}", out[0]);
    }

    #[test]
    fn test_exec_arith() {
        let qsl = r#"
// weave-shader qslc-core | stage=fragment entry=FS
let v: vec2 = vec2(0.001, 0.0);
let c: vec4 = vec4(v.x, v.y, 0.5, 1.0);
return c;
"#;
        let cs = parse_qsl_fragment(qsl);
        let cbuf = Cbuf0::default();
        let textures: Vec<crate::wtex::Texture> = Vec::new();
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let mut uav_textures = Vec::new();
        let mut group_shared = std::collections::HashMap::new();
        let mut ctx = ShaderExecContext {
            u:0.5,v:0.5,r:1.0,g:1.0,b:1.0,a:1.0,nx:0.0,ny:1.0,nz:0.0,px:0.0,py:0.0,
            textures: &textures, samplers: &mut samplers, cbuf0: &cbuf,
            uniforms: &std::collections::HashMap::new(),
            discard: false, wave_ops: 0, depth_bias: 0.0, out_depth: None,
            thread_id: [0;3], group_thread_id: [0;3], group_id: [0;3],
            uav_textures: &mut uav_textures, group_shared: &mut group_shared,
            stream_out: None,
            wave_lane_regs: None, wave_lane_index: 0, wave_size: 0,
            input_patch: None, output_patch: None, edge_tess: None, inside_tess: None, domain_location: None,
        };
        let out = exec_fragment(&cs, &mut ctx);
        assert!((out[0] - 0.001).abs() < 0.0001, "expected r=0.001, got {}", out[0]);
        assert!((out[2] - 0.5).abs() < 0.0001, "expected b=0.5, got {}", out[2]);
    }

    #[test]
    fn test_exec_uniform_buffer() {
        let qsl = r#"
// weave-shader qslc-core | stage=fragment entry=FS
let tint: scalar = 0; // decl cbuffer Params.tint: vec3 slot=0
let bias: scalar = 0; // decl cbuffer Params.bias: scalar slot=0
let shaded: vec3 = vec3((color.x * tint.x) + bias, (color.y * tint.y) + bias, (color.z * tint.z) + bias);
let c: vec4 = vec4(shaded.x, shaded.y, shaded.z, color.w);
return c;
"#;
        let cs = parse_qsl_fragment(qsl);
        let cbuf = Cbuf0::default();
        let mut uniforms = std::collections::HashMap::new();
        let mut ub = UniformBuffer::new();
        ub.set_vec3("tint", [0.0, 0.0, 1.0]);
        ub.set_scalar("bias", 0.0);
        uniforms.insert("Params".to_string(), ub);
        let textures: Vec<crate::wtex::Texture> = Vec::new();
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let mut uav_textures = Vec::new();
        let mut group_shared = std::collections::HashMap::new();
        let mut ctx = ShaderExecContext {
            u: 0.5, v: 0.5,
            r: 1.0, g: 0.0, b: 0.0, a: 1.0,
            nx: 0.0, ny: 1.0, nz: 0.0,
            px: 16.0, py: 16.0,
            textures: &textures, samplers: &mut samplers,
            cbuf0: &cbuf,
            uniforms: &uniforms,
            discard: false, wave_ops: 0, depth_bias: 0.0, out_depth: None,
            thread_id: [0;3], group_thread_id: [0;3], group_id: [0;3],
            uav_textures: &mut uav_textures, group_shared: &mut group_shared,
            stream_out: None,
            wave_lane_regs: None, wave_lane_index: 0, wave_size: 0,
            input_patch: None, output_patch: None, edge_tess: None, inside_tess: None, domain_location: None,
        };
        let out = exec_fragment(&cs, &mut ctx);
        assert!((out[0]).abs() < 0.01, "expected r=0, got {}", out[0]);
        assert!((out[2] - 0.0).abs() < 0.01, "expected b=0? wait tint z=1 * color z=0 -> 0");
        // Actually color input is red (1,0,0), so output should be (0,0,0) because tint is (0,0,1)
    }

    #[test]
    fn test_exec_lit_flat() {
        let cs = parse_qsl_fragment(LIT_QSL);
        let cbuf = Cbuf0 { light_dir: [0.0, 1.0, 0.0], light_color: [1.0;3], ambient: 0.2, time: 0.0, ..Default::default() };
        let mut tex = crate::wtex::Texture::new_2d(8, 8, crate::wtex::TextureFormat::RGBA8Unorm, "white");
        tex.fill_rgba8(255,255,255,255);
        tex.generate_mipmaps();
        let textures = vec![tex];
        let mut samplers = vec![TextureSampler::new(crate::wtex::SamplerState::bilinear_wrap())];
        let mut uav_textures = Vec::new();
        let mut group_shared = std::collections::HashMap::new();
        let mut ctx = ShaderExecContext {
            u: 0.5, v: 0.5,
            r: 1.0, g: 1.0, b: 1.0, a: 1.0,
            nx: 0.0, ny: 1.0, nz: 0.0,
            px: 16.0, py: 16.0,
            textures: &textures, samplers: &mut samplers,
            cbuf0: &cbuf,
            uniforms: &std::collections::HashMap::new(),
            discard: false, wave_ops: 0, depth_bias: 0.0, out_depth: None,
            thread_id: [0;3], group_thread_id: [0;3], group_id: [0;3],
            uav_textures: &mut uav_textures, group_shared: &mut group_shared,
            stream_out: None,
            wave_lane_regs: None, wave_lane_index: 0, wave_size: 0,
            input_patch: None, output_patch: None, edge_tess: None, inside_tess: None, domain_location: None,
        };
        let out = exec_fragment(&cs, &mut ctx);
        assert!(out[0] > 0.9, "expected r>0.9, got {}", out[0]);
        assert!(ctx.wave_ops > 5, "expected >5 wave_ops, got {}", ctx.wave_ops);
    }

    const PASS_THROUGH_VS: &str = r#"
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

    #[test]
    fn test_parse_vertex() {
        let vs = parse_qsl_vertex(PASS_THROUGH_VS);
        assert_eq!(vs.outputs.len(), 4);
        assert!(vs.outputs.iter().any(|(n,_)| n == "sv_position"));
        assert!(vs.outputs.iter().any(|(n,_)| n == "out_uv"));
        assert!(vs.outputs.iter().any(|(n,_)| n == "out_color"));
        assert!(vs.outputs.iter().any(|(n,_)| n == "out_normal"));
    }

    #[test]
    fn test_exec_vertex_mvp() {
        let vs = parse_qsl_vertex(PASS_THROUGH_VS);
        let mut cbuf = Cbuf0::default();
        // Scale by 2 and translate by (1,2,3)
        cbuf.mvp = [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
            [1.0, 2.0, 3.0, 1.0],
        ];
        let mut ctx = VertexShaderExecContext {
            px: 1.0, py: 2.0, pz: 3.0,
            u: 0.5, v: 0.25,
            r: 0.1, g: 0.2, b: 0.3, a: 0.4,
            nx: 0.0, ny: 1.0, nz: 0.0,
            cbuf0: &cbuf, uniforms: &std::collections::HashMap::new(), wave_ops: 0,
        };
        let out = exec_vertex(&vs, &mut ctx);
        assert!((out.sv_position[0] - 3.0).abs() < 0.001, "expected x=3, got {}", out.sv_position[0]);
        assert!((out.sv_position[1] - 6.0).abs() < 0.001, "expected y=6, got {}", out.sv_position[1]);
        assert!((out.sv_position[2] - 9.0).abs() < 0.001, "expected z=9, got {}", out.sv_position[2]);
        assert!((out.uv[0] - 0.5).abs() < 0.001);
        assert!((out.color[0] - 0.1).abs() < 0.001);
        assert!((out.normal[1] - 1.0).abs() < 0.001);
    }

    const FILL_UAV_CS: &str = r#"
// weave-shader qslc-core | stage=compute entry=CSMain wave_size=4,4,1
let output: wave = wtex(0, 0); // decl uav output: rwtexture2d slot=0
let tid: vec3 = dispatch_thread_id();
let c: vec4 = vec4(tid.x / 16.0, tid.y / 16.0, 0.0, 1.0);
rwstore(output, tid.xy, c);
"#;

    #[test]
    fn test_parse_compute() {
        let cs = parse_qsl_compute(FILL_UAV_CS);
        assert_eq!(cs.thread_group_size, [4, 4, 1]);
        assert_eq!(cs.uav_slots.len(), 1);
        assert_eq!(cs.uav_slots[0].0, "output");
    }

    #[test]
    fn test_dispatch_compute_fill_uav() {
        let cs = parse_qsl_compute(FILL_UAV_CS);
        let mut tex = crate::wtex::Texture::new_2d(16, 16, crate::wtex::TextureFormat::RGBA8Unorm, "out");
        tex.fill_rgba8(0, 0, 0, 0);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        let mut uavs0 = [tex];
        let _wave_ops = dispatch_compute(&cs, [16, 16, 1], &[], &mut samplers, &mut uavs0, &cbuf, &uniforms);
        // Re-run with a fresh texture and inspect it before it is moved.
        let mut tex2 = crate::wtex::Texture::new_2d(16, 16, crate::wtex::TextureFormat::RGBA8Unorm, "out");
        tex2.fill_rgba8(0, 0, 0, 0);
        let mut uavs = [tex2];
        dispatch_compute(&cs, [16, 16, 1], &[], &mut samplers, &mut uavs, &cbuf, &uniforms);
        // top-right pixel should be approximately (15/16, 15/16, 0, 1)
        let idx = (15 * 16 + 15) * 4;
        assert!(uavs[0].data[idx] > 230, "expected r>230, got {}", uavs[0].data[idx]);
        assert!(uavs[0].data[idx+1] > 230, "expected g>230, got {}", uavs[0].data[idx+1]);
    }

    const GS_SUM_CS: &str = r#"
// weave-shader qslc-core | stage=compute entry=CSMain wave_size=4,4,1
let buf: mem = 0; // decl groupshared buf: scalar count=16
let gtid: scalar = group_thread_id().x + group_thread_id().y * 4.0;
gsm_store(buf, gtid, gtid);
barrier;
let v: scalar = gsm_load(buf, gtid);
// result unused in this minimal test; exercise load/store path
"#;

    #[test]
    fn test_compute_group_shared() {
        let cs = parse_qsl_compute(GS_SUM_CS);
        assert_eq!(cs.group_shared.len(), 1);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        let tex = crate::wtex::Texture::new_2d(1, 1, crate::wtex::TextureFormat::RGBA8Unorm, "dummy");
        let mut uavs = [tex];
        let wave_ops = dispatch_compute(&cs, [4, 4, 1], &[], &mut samplers, &mut uavs, &cbuf, &uniforms);
        assert!(wave_ops > 0);
    }

    const FILL_UAV_HLSL: &str = r#"
RWTexture2D<float4> output : register(u0);
[numthreads(4,4,1)]
void CSMain(uint3 tid : SV_DispatchThreadId) {
    output[tid.xy] = float4((float)tid.x / 16.0, (float)tid.y / 16.0, 0.0, 1.0);
}
"#;

    #[test]
    fn test_hlsl_compute_to_dispatch() {
        let compiler = weave_shader::WeaveShaderCompiler::new();
        let compiled = compiler.compile_hlsl_to_qsl(FILL_UAV_HLSL, weave_shader::ShaderStage::Compute, Some("CSMain")).unwrap();
        eprintln!("Generated QSL:\n{}", compiled.qsl_source);
        let cs = parse_qsl_compute(&compiled.qsl_source);
        assert_eq!(cs.thread_group_size, [4, 4, 1]);
        assert_eq!(cs.uav_slots.len(), 1);

        let mut tex = crate::wtex::Texture::new_2d(16, 16, crate::wtex::TextureFormat::RGBA8Unorm, "out");
        tex.fill_rgba8(0, 0, 0, 0);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        let mut uavs = [tex];
        dispatch_compute(&cs, [16, 16, 1], &[], &mut samplers, &mut uavs, &cbuf, &uniforms);
        let idx = (15 * 16 + 15) * 4;
        assert!(uavs[0].data[idx] > 230, "expected r>230, got {}", uavs[0].data[idx]);
        assert!(uavs[0].data[idx+1] > 230, "expected g>230, got {}", uavs[0].data[idx+1]);
    }

    const GS_QSL: &str = r#"
// weave-shader qslc-core | stage=geometry entry=GSMain max_vertex_count=3
stream_append(output, vec4(0.0, 0.0, 0.0, 1.0));
stream_append(output, vec4(1.0, 0.0, 0.0, 1.0));
stream_append(output, vec4(0.0, 1.0, 0.0, 1.0));
"#;

    #[test]
    fn test_parse_qsl_geometry() {
        let gs = parse_qsl_geometry(GS_QSL);
        assert_eq!(gs.max_vertex_count, 3);
        assert_eq!(gs.stmts.len(), 3);
    }

    #[test]
    fn test_exec_geometry_stream_out() {
        let gs = parse_qsl_geometry(GS_QSL);
        let cbuf = Cbuf0::default();
        let textures: Vec<crate::wtex::Texture> = Vec::new();
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let mut stream_out: Vec<QslVal> = Vec::new();
        let wave_ops = exec_geometry(&gs, &cbuf, &std::collections::HashMap::new(), &textures, &mut samplers, &mut stream_out);
        assert!(wave_ops > 0);
        assert_eq!(stream_out.len(), 3);
        assert!((stream_out[1].as_v4()[0] - 1.0).abs() < 0.001);
    }

    const UAV_ATOMIC_CS: &str = r#"
// weave-shader qslc-core | stage=compute entry=CSMain wave_size=4,4,1
let counter: wave = wtex(0, 0); // decl uav counter: rwtexture2d slot=0
let tid: vec3 = dispatch_thread_id();
let old: scalar = uav_atomic_add(counter, tid.xy, 1.0);
let old_min: scalar = uav_atomic_min(counter, tid.xy, 100.0);
let old_max: scalar = uav_atomic_max(counter, tid.xy, 0.0);
"#;

    #[test]
    fn test_uav_atomic_operations() {
        let cs = parse_qsl_compute(UAV_ATOMIC_CS);
        let mut tex = crate::wtex::Texture::new_2d(16, 16, crate::wtex::TextureFormat::RGBA32Float, "counter");
        tex.fill_rgba8(0, 0, 0, 0);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        let mut uavs = [tex];
        dispatch_compute(&cs, [4, 4, 1], &[], &mut samplers, &mut uavs, &cbuf, &uniforms);
        let val = uavs[0].read_pixel_r(0, 0);
        assert!(val > 0.0, "expected counter > 0, got {}", val);
    }

    const GSM_ATOMIC_CS: &str = r#"
// weave-shader qslc-core | stage=compute entry=CSMain wave_size=4,4,1
let sum: mem = 0; // decl groupshared sum: scalar count=16
let output: wave = wtex(0, 0); // decl uav output: rwtexture2d slot=0
let gtid: scalar = group_thread_id().x + group_thread_id().y * 4.0;
gsm_store(sum, gtid, 0.0);
barrier;
let old: scalar = gsm_atomic_add(sum, gtid, 1.0);
let v: scalar = gsm_load(sum, gtid);
rwstore(output, dispatch_thread_id().xy, vec4(v, 0.0, 0.0, 1.0));
"#;

    #[test]
    fn test_group_shared_atomic_operations() {
        let cs = parse_qsl_compute(GSM_ATOMIC_CS);
        assert_eq!(cs.group_shared.len(), 1);
        let mut tex = crate::wtex::Texture::new_2d(16, 16, crate::wtex::TextureFormat::RGBA32Float, "output");
        tex.fill_rgba8(0, 0, 0, 0);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        let mut uavs = [tex];
        dispatch_compute(&cs, [4, 4, 1], &[], &mut samplers, &mut uavs, &cbuf, &uniforms);
        let val = uavs[0].read_pixel_r(0, 0);
        assert!((val - 1.0).abs() < 0.001, "expected 1.0, got {}", val);
    }

    const WAVE_INTRINSICS_CS: &str = r#"
// weave-shader qslc-core | stage=compute entry=CSMain wave_size=8,1,1
let output: wave = wtex(0, 0); // decl uav output: rwtexture2d slot=0
let tid: scalar = dispatch_thread_id().x;
let lane_idx: scalar = wave_get_lane_index();
let sum: scalar = wave_active_sum(tid);
let pfx: scalar = wave_prefix_sum(tid);
let lane0_val: scalar = wave_read_lane_at(tid, 0.0);
rwstore(output, vec2(tid, 0.0), vec4(sum, 0.0, 0.0, 1.0));
rwstore(output, vec2(tid, 1.0), vec4(pfx, 0.0, 0.0, 1.0));
rwstore(output, vec2(tid, 2.0), vec4(lane0_val, 0.0, 0.0, 1.0));
rwstore(output, vec2(tid, 3.0), vec4(lane_idx, 0.0, 0.0, 1.0));
"#;

    #[test]
    fn test_wave_intrinsics() {
        let cs = parse_qsl_compute(WAVE_INTRINSICS_CS);
        let mut tex = crate::wtex::Texture::new_2d(8, 4, crate::wtex::TextureFormat::RGBA32Float, "output");
        tex.fill_rgba8(0, 0, 0, 0);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        let mut uavs = [tex];
        dispatch_compute(&cs, [8, 1, 1], &[], &mut samplers, &mut uavs, &cbuf, &uniforms);

        // Wave size is 8, so all 8 threads are in the same wave
        // tid values: 0, 1, 2, 3, 4, 5, 6, 7
        // sum = 0+1+2+3+4+5+6+7 = 28
        let sum = uavs[0].read_pixel_r(0, 0);
        assert!((sum - 28.0).abs() < 0.001, "expected sum=28, got {}", sum);

        // lane 0 prefix sum = 0 (exclusive scan)
        let pfx0 = uavs[0].read_pixel_r(0, 1);
        assert!((pfx0 - 0.0).abs() < 0.001, "expected pfx[0]=0, got {}", pfx0);

        // lane 3 prefix sum = 0+1+2 = 3 (exclusive scan, does not include current lane)
        let pfx3 = uavs[0].read_pixel_r(3, 1);
        assert!((pfx3 - 3.0).abs() < 0.001, "expected pfx[3]=3, got {}", pfx3);

        // lane 7 prefix sum = 0+1+2+3+4+5+6 = 21
        let pfx7 = uavs[0].read_pixel_r(7, 1);
        assert!((pfx7 - 21.0).abs() < 0.001, "expected pfx[7]=21, got {}", pfx7);

        // lane 0 value read from any lane = 0
        let lane0_val = uavs[0].read_pixel_r(5, 2);
        assert!((lane0_val - 0.0).abs() < 0.001, "expected lane0_val=0, got {}", lane0_val);

        // lane index = thread id (since wave_size=8 and only 1 wave)
        let lane_idx = uavs[0].read_pixel_r(5, 3);
        assert!((lane_idx - 5.0).abs() < 0.001, "expected lane_idx=5, got {}", lane_idx);
    }

    const MATH_FUNCS_QSL: &str = r#"
// weave-shader qslc-core | stage=fragment entry=PSMain
let s: scalar = sin(0.5);
let c: scalar = cos(0.5);
let sq: scalar = sqrt(16.0);
let a: scalar = abs(0.0 - 3.5);
let cl: scalar = clamp(5.0, 0.0, 2.0);
let lp: scalar = lerp(0.0, 10.0, 0.5);
let mn: scalar = min(3.0, 7.0);
let mx: scalar = max(3.0, 7.0);
let fl: scalar = floor(2.7);
let ce: scalar = ceil(2.3);
let rnd: scalar = round(2.5);
let sg: scalar = sign(0.0 - 4.0);
let v2: vec2 = vec2(3.0, 4.0);
let len: scalar = length(v2);
let v3a: vec3 = vec3(1.0, 0.0, 0.0);
let v3b: vec3 = vec3(0.0, 1.0, 0.0);
let d: scalar = dot(v3a, v3b);
let nrm: vec3 = normalize(vec3(0.0, 3.0, 4.0));
let sat: vec4 = saturate(vec4(0.0 - 1.0, 0.5, 1.5, 2.0));
let stp: scalar = step(0.5, 0.3);
let rfl: vec3 = reflect(vec3(1.0, 0.0 - 1.0, 0.0), vec3(0.0, 1.0, 0.0));
let result: vec4 = vec4(s, c, sq, len);
return result;
"#;

    #[test]
    fn test_math_functions() {
        let cs = parse_qsl_fragment(MATH_FUNCS_QSL);
        let cbuf = Cbuf0::default();
        let textures: Vec<crate::wtex::Texture> = Vec::new();
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let mut uav_textures = Vec::new();
        let mut group_shared = std::collections::HashMap::new();
        let mut ctx = ShaderExecContext {
            u: 0.5, v: 0.5,
            r: 0.8, g: 0.6, b: 0.4, a: 1.0,
            nx: 0.0, ny: 1.0, nz: 0.0,
            px: 16.0, py: 16.0,
            textures: &textures, samplers: &mut samplers,
            cbuf0: &cbuf,
            uniforms: &std::collections::HashMap::new(),
            discard: false, wave_ops: 0, depth_bias: 0.0, out_depth: None,
            thread_id: [0;3], group_thread_id: [0;3], group_id: [0;3],
            uav_textures: &mut uav_textures, group_shared: &mut group_shared,
            stream_out: None,
            wave_lane_regs: None,
            wave_lane_index: 0,
            wave_size: 0,
            input_patch: None,
            output_patch: None,
            edge_tess: None,
            inside_tess: None,
            domain_location: None,
        };
        let result = exec_fragment(&cs, &mut ctx);
        assert!(!ctx.discard);
        
        let s = result[0];
        assert!((s - 0.5_f32.sin()).abs() < 0.001, "sin(0.5) = {}, expected {}", s, 0.5_f32.sin());
        
        let c = result[1];
        assert!((c - 0.5_f32.cos()).abs() < 0.001, "cos(0.5) = {}, expected {}", c, 0.5_f32.cos());
        
        let sq = result[2];
        assert!((sq - 4.0).abs() < 0.001, "sqrt(16) = {}, expected 4.0", sq);
        
        let len = result[3];
        assert!((len - 5.0).abs() < 0.001, "length(vec2(3,4)) = {}, expected 5.0", len);
    }

    const STRUCT_BUFFER_CS: &str = r#"
// weave-shader qslc-core | stage=compute entry=CSMain wave_size=4,1,1
let inputBuf: wave = wtex(0, 0); // decl srv inputBuf: sbuf slot=0
let outputBuf: wave = wtex(0, 0); // decl uav outputBuf: rbuf slot=0
let tid: scalar = dispatch_thread_id().x;
let val: vec4 = srv_struct_load(inputBuf, tid);
uav_struct_store(outputBuf, tid, val);
"#;

    #[test]
    fn test_structured_buffer_load_store() {
        let cs = parse_qsl_compute(STRUCT_BUFFER_CS);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        
        let mut input_tex = crate::wtex::Texture::new_2d(1, 16, crate::wtex::TextureFormat::RGBA32Float, "input");
        for i in 0..16 {
            input_tex.write_pixel(0, i, [i as f32, (i*2) as f32, (i*3) as f32, 1.0]);
        }
        let srv_textures = [input_tex];
        
        let output_tex = crate::wtex::Texture::new_2d(1, 16, crate::wtex::TextureFormat::RGBA32Float, "output");
        let mut uavs = [output_tex];
        
        dispatch_compute(&cs, [4, 1, 1], &srv_textures, &mut samplers, &mut uavs, &cbuf, &uniforms);
        
        for i in 0..4 {
            let pixel = uavs[0].read_pixel(0, i);
            assert!((pixel[0] - i as f32).abs() < 0.001, "index {}: expected r={}, got {}", i, i as f32, pixel[0]);
            assert!((pixel[1] - (i*2) as f32).abs() < 0.001, "index {}: expected g={}, got {}", i, (i*2) as f32, pixel[1]);
        }
    }

    const BYTE_ADDRESS_BUFFER_CS: &str = r#"
// weave-shader qslc-core | stage=compute entry=CSMain wave_size=4,1,1
let inputBuf: wave = wtex(0, 0); // decl srv inputBuf: bytebuf slot=0
let outputBuf: wave = wtex(0, 0); // decl uav outputBuf: rbytebuf slot=0
let tid: scalar = dispatch_thread_id().x;
let byte_offset: scalar = tid * 4.0;
let val: scalar = srv_byte_load(inputBuf, byte_offset);
uav_byte_store(outputBuf, byte_offset, val + 1.0);
"#;

    #[test]
    fn test_byte_address_buffer_load_store() {
        let cs = parse_qsl_compute(BYTE_ADDRESS_BUFFER_CS);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        
        let mut input_tex = crate::wtex::Texture::new_2d(1, 16, crate::wtex::TextureFormat::RGBA32Float, "input");
        for i in 0..16 {
            input_tex.write_pixel(0, i, [i as f32, 0.0, 0.0, 0.0]);
        }
        let srv_textures = [input_tex];
        
        let output_tex = crate::wtex::Texture::new_2d(1, 16, crate::wtex::TextureFormat::RGBA32Float, "output");
        let mut uavs = [output_tex];
        
        dispatch_compute(&cs, [4, 1, 1], &srv_textures, &mut samplers, &mut uavs, &cbuf, &uniforms);
        
        for i in 0..4 {
            let pixel = uavs[0].read_pixel(0, i);
            let expected = (i + 1) as f32;
            assert!((pixel[0] - expected).abs() < 0.001, "index {}: expected r={}, got {}", i, expected, pixel[0]);
        }
    }

    const UAV_STRUCT_BUFFER_CS: &str = r#"
// weave-shader qslc-core | stage=compute entry=CSMain wave_size=4,1,1
let buf: wave = wtex(0, 0); // decl uav buf: rbuf slot=0
let tid: scalar = dispatch_thread_id().x;
let val: vec4 = uav_struct_load(buf, tid);
uav_struct_store(buf, tid, vec4(val.x + 1.0, val.y + 1.0, val.z + 1.0, 1.0));
"#;

    #[test]
    fn test_uav_structured_buffer_load_store() {
        let cs = parse_qsl_compute(UAV_STRUCT_BUFFER_CS);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        
        let mut uav_tex = crate::wtex::Texture::new_2d(1, 16, crate::wtex::TextureFormat::RGBA32Float, "uav");
        for i in 0..16 {
            uav_tex.write_pixel(0, i, [i as f32, (i*2) as f32, (i*3) as f32, 1.0]);
        }
        let mut uavs = [uav_tex];
        
        dispatch_compute(&cs, [4, 1, 1], &[], &mut samplers, &mut uavs, &cbuf, &uniforms);
        
        for i in 0..4 {
            let pixel = uavs[0].read_pixel(0, i);
            assert!((pixel[0] - (i + 1) as f32).abs() < 0.001, "index {}: expected r={}, got {}", i, (i+1) as f32, pixel[0]);
            assert!((pixel[1] - (i*2 + 1) as f32).abs() < 0.001, "index {}: expected g={}, got {}", i, (i*2+1) as f32, pixel[1]);
        }
    }
}
