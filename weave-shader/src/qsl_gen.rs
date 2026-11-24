use crate::types::*;
use crate::hlsl_parser::*;
use crate::ShaderError;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub struct QslGenOutput {
    pub qsl_source: String,
    pub reflection: ShaderReflection,
    pub wave_op_count: u32,
    pub instruction_count: u32,
}

pub struct QslGenerator {
    /// struct name -> members (with semantics); used to lower struct-typed locals
    /// and struct returns to per-member wave registers in the qslc-core dialect.
    struct_members: HashMap<String, Vec<StructMember>>,
    resource_bindings: Vec<ResourceBinding>,
    wave_bindings: Vec<ResourceBinding>,
    cbuffers: HashMap<String, Vec<CbufferMember>>,
    wave_buffers_map: HashMap<String, Vec<CbufferMember>>,
    tmp_var_counter: u32,
    indent_level: u8,
    output: String,
    inputs: Vec<InputElement>,
    outputs: Vec<OutputElement>,
    constant_buffers: Vec<ConstantBufferInfo>,
    wave_buffers: Vec<WaveBufferInfo>,
    group_shared: Vec<(TypeRef, String)>, // type, name
    group_shared_names: HashSet<String>,
    /// entry function return struct (Struct(T)) when the HLSL entry returns one;
    /// struct-typed returns lower to that struct's SV_Position member.
    entry_return_struct: Option<String>,
    instruction_count: u32,
    wave_op_count: u32,
    stage: ShaderStage,
    entry_name: String,
    thread_group_size: [u32; 3],
    /// Geometry `[maxvertexcount(N)]`, carried in the header comment of the
    /// emitted qslc-core source (the wrapper-less dialect has no attribute
    /// syntax qslc accepts, so stage geometry rides comments like stage does).
    max_vertex_count: u32,
    /// Hull `[outputcontrolpoints(N)]`, same comment-carried mechanism.
    output_control_points: u32,
}

impl QslGenerator {
    pub fn new() -> Self {
        QslGenerator {
            struct_members: HashMap::new(),
            resource_bindings: Vec::new(),
            wave_bindings: Vec::new(),
            cbuffers: HashMap::new(),
            wave_buffers_map: HashMap::new(),
            tmp_var_counter: 0,
            indent_level: 0,
            output: String::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            constant_buffers: Vec::new(),
            wave_buffers: Vec::new(),
            group_shared: Vec::new(),
            group_shared_names: HashSet::new(),
            entry_return_struct: None,
            instruction_count: 0,
            wave_op_count: 0,
            stage: ShaderStage::Vertex,
            entry_name: String::new(),
            thread_group_size: [1, 1, 1],
            max_vertex_count: 1,
            output_control_points: 1,
        }
    }

    pub fn generate(&mut self, ast: &HlslAST, stage: ShaderStage, entry: &str) -> Result<QslGenOutput, ShaderError> {
        self.stage = stage;
        self.entry_name = entry.to_string();
        self.output.clear();
        self.inputs.clear();
        self.outputs.clear();
        self.constant_buffers.clear();
        self.wave_buffers.clear();
        self.group_shared.clear();
        self.group_shared_names.clear();
        self.resource_bindings.clear();
        self.wave_bindings.clear();
        self.tmp_var_counter = 0;
        self.instruction_count = 0;
        self.wave_op_count = 0;
        self.thread_group_size = [1, 1, 1];
        self.max_vertex_count = 1;
        self.output_control_points = 1;
        self.entry_return_struct = None;

        self.struct_members.clear();
        for s in &ast.structs {
            self.struct_members.insert(s.name.clone(), s.members.clone());
        }

        for cb in &ast.cbuffers {
            self.cbuffers.insert(cb.name.clone(), cb.members.clone());
            let mut vars = Vec::new();
            let mut offset = 0;
            for m in &cb.members {
                let size = self.type_size(&m.ty);
                vars.push(ConstantBufferVar {
                    name: m.name.clone(),
                    offset,
                    size,
                    var_type: self.convert_type(&m.ty),
                });
                offset += size;
            }
            self.constant_buffers.push(ConstantBufferInfo {
                name: cb.name.clone(),
                slot: cb.slot,
                size: offset,
                variables: vars,
            });
        }

        for wb in &ast.wave_buffers {
            self.wave_buffers_map.insert(wb.name.clone(), wb.members.clone());
            let mut vars = Vec::new();
            let mut offset = 0;
            for m in &wb.members {
                let size = self.type_size(&m.ty);
                vars.push(ConstantBufferVar {
                    name: m.name.clone(),
                    offset,
                    size,
                    var_type: self.convert_type(&m.ty),
                });
                offset += size;
            }
            let wbinfo = WaveBufferInfo {
                name: wb.name.clone(),
                slot: wb.slot,
                size: offset,
                variables: vars,
            };
            self.wave_buffers.push(wbinfo);
            self.wave_bindings.push(ResourceBinding {
                slot: wb.slot,
                space: 0,
                name: wb.name.clone(),
                bind_type: BindType::Wave,
                shader_type: ShaderType::WaveTensor,
            });
        }

        for res in &ast.global_resources {
            let bind_type = match &res.ty.raw_type {
                RawType::Texture(_) => BindType::Srv,
                RawType::Sampler | RawType::SamplerCmp => BindType::Sampler,
                RawType::Uav(_) | RawType::StructuredBuf(_, true) | RawType::ByteAddressBuf(true) => BindType::Uav,
                RawType::StructuredBuf(_, false) | RawType::ByteAddressBuf(false) => BindType::Srv,
                RawType::WaveTensor | RawType::WaveSampler => BindType::Wave,
                _ => BindType::Srv,
            };
            let binding = ResourceBinding {
                slot: res.slot,
                space: res.space,
                name: res.name.clone(),
                bind_type,
                shader_type: self.convert_type(&res.ty),
            };
            if bind_type == BindType::Wave {
                self.wave_bindings.push(binding);
            } else {
                self.resource_bindings.push(binding);
            }
        }

        for gs in &ast.groupshared {
            self.group_shared.push((gs.ty.clone(), gs.name.clone()));
            self.group_shared_names.insert(gs.name.clone());
        }

        let entry_func = ast.functions.iter()
            .find(|f| f.name == entry)
            .ok_or_else(|| ShaderError::Gen(format!("Entry point '{}' not found", entry)))?;

        for attr in &entry_func.attributes {
            if attr.name == "numthreads" && attr.args.len() >= 3 {
                self.thread_group_size = [
                    attr.args[0].parse().unwrap_or(1),
                    attr.args[1].parse().unwrap_or(1),
                    attr.args[2].parse().unwrap_or(1),
                ];
            }
            if attr.name == "maxvertexcount" && !attr.args.is_empty() {
                self.max_vertex_count = attr.args[0].parse().unwrap_or(1);
            }
            if attr.name == "outputcontrolpoints" && !attr.args.is_empty() {
                self.output_control_points = attr.args[0].parse().unwrap_or(1);
            }
        }

        self.collect_signatures(entry_func, ast);
        if let RawType::Struct(sn) = &entry_func.return_type.raw_type {
            if self.struct_members.contains_key(sn) {
                self.entry_return_struct = Some(sn.clone());
            }
        }

        // ── QSL core backend (qslc wave-kernel dialect) ────────────────────
        // weave-shader emits the surface grammar qslc parses: bare statements
        // (let / assign / op calls / barrier / return) over the QIS2 ISA.
        // Graphics-dialect ops (wgeo/wtex/wvconstruct/wpmat/...) lower to NOP
        // placeholders inside qslc per its golden-corpus contract, so the
        // generated QSL always compiles to a real (non-empty) QIS2 payload.
        //
        // The wrapper-less dialect has no syntax for binding declarations
        // (qslc hard-rejects unknown `@attr`s), so every declaration the
        // consumer needs is carried in the trailing comment of the `let` that
        // exists for qslc's declare-before-use rule. Grammar:
        //   <!-- decl <kind> <name>[: <shader_type>] [slot=<n>] [sem=<S>] [count=<n>] -->
        self.emit_line(&format!(
            "// weave-shader qslc-core | stage={} entry={}{}{}",
            stage.as_str(),
            entry,
            match stage {
                ShaderStage::Compute =>
                    format!(" wave_size={},{},{}", self.thread_group_size[0], self.thread_group_size[1], self.thread_group_size[2]),
                ShaderStage::Geometry => format!(" max_vertex_count={}", self.max_vertex_count),
                ShaderStage::Hull => format!(" output_control_points={}", self.output_control_points),
                _ => String::new(),
            },
            "",
        ));

        // cbuffer members -> scalar constants (declared before every use)
        let cbuffers = self.constant_buffers.clone();
        let resources = self.resource_bindings.clone();
        for cb in &cbuffers {
            for var in &cb.variables {
                let line = format!("let {}: scalar = 0; // decl cbuffer {}.{}: {} slot={}",
                    var.name, cb.name, var.name, shader_type_tag(&var.var_type), cb.slot);
                self.emit_line(&line);
                self.instruction_count += 1;
            }
        }
        // global resources -> wave handles / scalar handles (declared before use)
        for rb in &resources {
            let is_sampler = matches!(rb.shader_type, ShaderType::Sampler);
            let kind = bind_kind_tag(rb.bind_type);
            let tag = resource_type_tag(rb.bind_type, &rb.shader_type);
            let line = if is_sampler {
                format!("let {}: scalar = 0; // decl sampler {}: {} slot={}", rb.name, rb.name, tag, rb.slot)
            } else {
                self.wave_op_count += 1;
                format!("let {}: wave = wtex({}, 0); // decl {} {}: {} slot={}", rb.name, rb.slot, kind, rb.name, tag, rb.slot)
            };
            self.emit_line(&line);
            self.instruction_count += 1;
        }
        // wave-tensor bindings: no qslc register of their own, but the consumer
        // still needs the declared name/slot.
        for wb in &self.wave_bindings.clone() {
            self.emit_line(&format!("let {}: wave = wtex({}, 0); // decl wave {}: {} slot={}",
                wb.name, wb.slot, wb.name, shader_type_tag(&wb.shader_type), wb.slot));
            self.instruction_count += 1;
        }

        // entry inputs -> wave fetches (POSITION/NORMAL/... -> wgeo, TEXCOORD -> wtex)
        // Thread/group ids are different in kind: their declaration statement is
        // the real op that computes them (`dispatch_thread_id()` and friends),
        // while raster-supplied attributes are placeholders whose values the
        // consumer's rasterizer provides. The `sem=` tag tells the two apart.
        {
            let mut input_idx = 0u32;
            for p in &entry_func.params {
                for sem in &p.semantics {
                    let (func, kind) = match sem.semantic {
                        Semantic::DispatchThreadId => ("dispatch_thread_id", 0u32),
                        Semantic::GroupThreadId => ("group_thread_id", 0u32),
                        Semantic::GroupId => ("group_id", 0u32),
                        _ => match Self::input_fetch(&sem.semantic) {
                            Some(v) => v,
                            None => continue,
                        },
                    };
                    let ty_tag = shader_type_tag(&self.convert_type(&p.ty));
                    let line = match sem.semantic {
                        Semantic::DispatchThreadId | Semantic::GroupThreadId | Semantic::GroupId => {
                            format!("let {}: vec3 = {}(); // decl input {}: {} sem={}",
                                p.name, func, p.name, ty_tag, semantic_tag(&sem.semantic))
                        }
                        _ => format!("let {}: wave = {}({}, {}); // decl input {}: {} sem={}",
                            p.name, func, kind, input_idx, p.name, ty_tag, semantic_tag(&sem.semantic)),
                    };
                    self.emit_line(&line);
                    self.instruction_count += 1;
                    self.wave_op_count += 1;
                    input_idx += 1;
                }
            }
        }

        for stmt in &entry_func.body {
            self.emit_stmt(stmt, ast)?;
        }

        // canonical wave terminator (qslc corpus style: every kernel ends on a barrier)
        if self.instruction_count > 0 {
            self.emit_line("barrier;");
            self.instruction_count += 1;
        }

        let wave_op_intensity = if self.instruction_count > 0 {
            self.wave_op_count as f32 / self.instruction_count as f32
        } else {
            0.0
        };

        let mut all_resources = self.resource_bindings.clone();
        all_resources.extend(self.wave_bindings.clone());

        let reflection = ShaderReflection {
            stage,
            entry_point: entry.to_string(),
            thread_group_size: self.thread_group_size,
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
            resources: all_resources,
            constant_buffers: self.constant_buffers.clone(),
            wave_buffers: self.wave_buffers.clone(),
            instruction_count: self.instruction_count,
            wave_register_count: 16,
            wave_size: 32,
            wave_op_intensity,
        };

        Ok(QslGenOutput {
            qsl_source: self.output.clone(),
            reflection,
            wave_op_count: self.wave_op_count,
            instruction_count: self.instruction_count,
        })
    }

    fn is_uav_resource(&self, name: &str) -> bool {
        self.resource_bindings.iter().any(|rb| rb.name == name && rb.bind_type == BindType::Uav)
    }
    fn get_resource_type(&self, name: &str) -> Option<&ShaderType> {
        self.resource_bindings.iter().find(|rb| rb.name == name).map(|rb| &rb.shader_type)
    }

    fn is_group_shared(&self, name: &str) -> bool {
        self.group_shared_names.contains(name)
    }
    fn collect_signatures(&mut self, func: &FunctionDecl, _ast: &HlslAST) {
        for param in &func.params {
            for sem in &param.semantics {
                let format = self.semantic_to_format(&sem.semantic, &param.ty);
                self.inputs.push(InputElement {
                    semantic: sem.semantic.clone(),
                    index: sem.index,
                    format,
                    slot: 0,
                    offset: 0,
                    instance_step: 0,
                });
            }
        }

        for sem in self.return_semantics(func) {
            let format = self.type_to_format(&func.return_type);
            self.outputs.push(OutputElement {
                semantic: sem,
                index: 0,
                format,
            });
        }
    }

    fn return_semantics(&self, func: &FunctionDecl) -> Vec<Semantic> {
        let mut sems = Vec::new();
        for stmt in &func.body {
            if let Stmt::Return(Some(expr)) = stmt {
                if let Expr::Call(_, name, _) = expr {
                    if name == "float4" || name == "float3" {
                        sems.push(Semantic::Custom("SV_Target".to_string()));
                        break;
                    }
                }
                if let Expr::Ident(n) = expr {
                    if n == "output" || n.contains("pos") {
                        sems.push(Semantic::Position);
                    } else {
                        sems.push(Semantic::Custom("SV_Target".to_string()));
                    }
                    break;
                }
            }
        }
        if sems.is_empty() {
            match self.stage {
                ShaderStage::Vertex => sems.push(Semantic::Position),
                ShaderStage::Fragment => sems.push(Semantic::Custom("SV_Target".to_string())),
                ShaderStage::Wave => sems.push(Semantic::Custom("WAVE_OUTPUT".to_string())),
                _ => {}
            }
        }
        sems
    }

    fn semantic_to_format(&self, sem: &Semantic, ty: &TypeRef) -> ElementFormat {
        match sem {
            Semantic::Position => ElementFormat::R32G32B32A32_FLOAT,
            Semantic::Normal | Semantic::Tangent => ElementFormat::R32G32B32_FLOAT,
            Semantic::TexCoord => ElementFormat::R32G32_FLOAT,
            Semantic::Color => ElementFormat::R32G32B32A32_FLOAT,
            Semantic::VertexId | Semantic::InstanceId | Semantic::PrimitiveId => ElementFormat::R32_UINT,
            _ => self.type_to_format(ty),
        }
    }

    fn type_to_format(&self, ty: &TypeRef) -> ElementFormat {
        match &ty.raw_type {
            RawType::Simple(ScalarType::Float) => ElementFormat::R32_FLOAT,
            RawType::Simple(ScalarType::Int) | RawType::Simple(ScalarType::Uint) => ElementFormat::R32_UINT,
            RawType::Vector(ScalarType::Float, VectorSize::Vec2) => ElementFormat::R32G32_FLOAT,
            RawType::Vector(ScalarType::Float, VectorSize::Vec3) => ElementFormat::R32G32B32_FLOAT,
            RawType::Vector(ScalarType::Float, VectorSize::Vec4) => ElementFormat::R32G32B32A32_FLOAT,
            RawType::WaveTensor | RawType::SphereVec => ElementFormat::WAVE_FORMAT,
            _ => ElementFormat::R32G32B32A32_FLOAT,
        }
    }

    fn convert_type(&self, ty: &TypeRef) -> ShaderType {
        match &ty.raw_type {
            RawType::Simple(s) => ShaderType::Scalar(*s),
            RawType::Vector(s, v) => ShaderType::Vector(*s, *v),
            RawType::Matrix(s, m) => ShaderType::Matrix(*s, *m),
            RawType::Struct(n) => ShaderType::Struct(n.clone()),
            RawType::Texture(d) => ShaderType::Texture(*d),
            RawType::Sampler | RawType::SamplerCmp => ShaderType::Sampler,
            RawType::Uav(d) => ShaderType::Texture(*d),
            RawType::StructuredBuf(n, false) => ShaderType::StructuredBuffer(n.clone()),
            RawType::StructuredBuf(n, true) => ShaderType::RWStructuredBuffer(n.clone()),
            RawType::ByteAddressBuf(false) => ShaderType::ByteAddressBuffer,
            RawType::ByteAddressBuf(true) => ShaderType::RWByteAddressBuffer,
            RawType::WaveTensor => ShaderType::WaveTensor,
            RawType::SphereVec => ShaderType::SphereVec,
            RawType::WaveSampler => ShaderType::WaveSampler,
            RawType::WaveAttentionType => ShaderType::WaveAttention,
            _ => ShaderType::Scalar(ScalarType::Float),
        }
    }

    fn type_size(&self, ty: &TypeRef) -> u32 {
        match &ty.raw_type {
            RawType::Simple(_) => 4,
            RawType::Vector(_, VectorSize::Vec2) => 8,
            RawType::Vector(_, VectorSize::Vec3) => 12,
            RawType::Vector(_, VectorSize::Vec4) => 16,
            RawType::Matrix(_, _) => 64,
            RawType::WaveTensor | RawType::SphereVec => 32,
            _ => 16,
        }
    }

    fn tmp_var(&mut self) -> String {
        let name = format!("t{}", self.tmp_var_counter);
        self.tmp_var_counter += 1;
        name
    }

    fn indent(&self) -> String {
        "    ".repeat(self.indent_level as usize)
    }

    fn emit_line(&mut self, s: &str) {
        self.output.push_str(&format!("{}{}\n", self.indent(), s));
    }

    fn emit_stmt(&mut self, stmt: &Stmt, ast: &HlslAST) -> Result<(), ShaderError> {
        match stmt {
            Stmt::Block(stmts) => {
                self.emit_line("{");
                self.indent_level += 1;
                for s in stmts {
                    self.emit_stmt(s, ast)?;
                }
                self.indent_level -= 1;
                self.emit_line("}");
            }
            Stmt::Return(expr) => {
                if let Some(e) = expr {
                    // struct-valued return: lower to its SV_Position member (or the
                    // first member) so the emitted identifier is always declared.
                    // The local is struct-typed either when its own name is a struct
                    // type, or when the entry function returns a struct (the local
                    // decl itself is dropped by the HLSL parser, so the entry return
                    // type is the reliable signal).
                    let mapped = match &e {
                        Expr::Ident(name) => {
                            let sn = if self.struct_members.contains_key(name) {
                                Some(name.clone())
                            } else if let Some(rn) = &self.entry_return_struct {
                                self.struct_members.contains_key(rn).then(|| rn.clone())
                            } else {
                                None
                            };
                            match sn {
                                Some(sn) => Expr::Member(Box::new(Expr::Ident(name.clone())), self.struct_return_member(&sn)),
                                None => e.clone(),
                            }
                        }
                        _ => e.clone(),
                    };
                    let val = self.emit_expr(&mapped, ast)?;
                    self.emit_line(&format!("return {};", val));
                    self.instruction_count += 1;
                } else {
                    self.emit_line("return;");
                }
            }
            Stmt::VarDecl(vd) => {
                if vd.is_groupshared {
                    // No qslc register exists for a groupshared array; the `mem`
                    // declaration keeps the name declared for qslc while the
                    // trailing comment carries the element count the consumer
                    // needs to size the group-shared pool.
                    let count = vd.ty.array_size.unwrap_or(1).max(1);
                    let ty_tag = shader_type_tag(&self.convert_type(&vd.ty));
                    self.emit_line(&format!("let {}: mem = 0; // decl groupshared {}: {} count={}",
                        vd.name, vd.name, ty_tag, count));
                    self.instruction_count += 1;
                    self.group_shared.push((vd.ty.clone(), vd.name.clone()));
                    self.group_shared_names.insert(vd.name.clone());
                    return Ok(());
                }
                if matches!(&vd.ty.raw_type, RawType::Struct(_)) {
                    // struct-typed locals have no qslc register: their members are
                    // declared implicitly by the assignments that write them.
                    return Ok(());
                }
                let ty_str = match &vd.ty.raw_type {
                    RawType::Simple(ScalarType::Float) => "scalar",
                    RawType::Simple(ScalarType::Int) | RawType::Simple(ScalarType::Uint) => "scalar",
                    RawType::Vector(ScalarType::Float, VectorSize::Vec2) => "vec2",
                    RawType::Vector(ScalarType::Float, VectorSize::Vec3) => "vec3",
                    RawType::Vector(ScalarType::Float, VectorSize::Vec4) => "vec4",
                    RawType::WaveTensor | RawType::SphereVec => "wave",
                    _ => "scalar",
                };
                if let Some(init) = &vd.init {
                    let val = self.emit_expr(init, ast)?;
                    self.emit_line(&format!("let {}: {} = {};", vd.name, ty_str, val));
                } else {
                    self.emit_line(&format!("let {}: {};", vd.name, ty_str));
                }
            }
            Stmt::Assign(lhs, op, rhs) => {
                // Detect UAV store: output[idx] = value -> rwstore(output, idx, value)
                // Detect groupshared store: gs[idx] = value -> gsm_store(gs, idx, value)
                if *op == AssignOp::Eq {
                    if let Expr::Index(obj, idx) = lhs {
                        if let Expr::Ident(name) = obj.as_ref() {
                            if self.is_uav_resource(name) {
                                let obj_str = self.emit_expr(obj, ast)?;
                                let idx_str = self.emit_expr(idx, ast)?;
                                let rhs_str = self.emit_expr(rhs, ast)?;
                                self.emit_line(&format!("rwstore({}, {}, {});", obj_str, idx_str, rhs_str));
                                self.instruction_count += 1;
                                self.wave_op_count += 1;
                                return Ok(());
                            }
                            if self.is_group_shared(name) {
                                let obj_str = self.emit_expr(obj, ast)?;
                                let idx_str = self.emit_expr(idx, ast)?;
                                let rhs_str = self.emit_expr(rhs, ast)?;
                                self.emit_line(&format!("gsm_store({}, {}, {});", obj_str, idx_str, rhs_str));
                                self.instruction_count += 1;
                                self.wave_op_count += 1;
                                return Ok(());
                            }
                        }
                    }
                }
                let lhs_str = self.emit_expr(lhs, ast)?;
                let rhs_str = self.emit_expr(rhs, ast)?;
                let op_str = match op {
                    AssignOp::Eq => "=",
                    AssignOp::AddEq => "+=",
                    AssignOp::SubEq => "-=",
                    AssignOp::MulEq => "*=",
                    AssignOp::DivEq => "/=",
                };
                self.emit_line(&format!("{} {} {};", lhs_str, op_str, rhs_str));
                self.instruction_count += 1;
            }
            Stmt::ExprStmt(expr) => {
                let _ = self.emit_expr(expr, ast)?;
            }
            Stmt::Discard => {
                self.emit_line("wvdiscard;");
                self.instruction_count += 1;
            }
            Stmt::If(cond, then, else_) => {
                let cond_str = self.emit_expr(cond, ast)?;
                self.emit_line(&format!("if ({}) {{", cond_str));
                self.indent_level += 1;
                self.emit_stmt(then, ast)?;
                self.indent_level -= 1;
                if let Some(e) = else_ {
                    self.emit_line("} else {");
                    self.indent_level += 1;
                    self.emit_stmt(e, ast)?;
                    self.indent_level -= 1;
                }
                self.emit_line("}");
                self.instruction_count += 1;
            }
            Stmt::Break => self.emit_line("break;"),
            Stmt::Continue => self.emit_line("continue;"),
            _ => {}
        }
        Ok(())
    }

    fn emit_expr(&mut self, expr: &Expr, _ast: &HlslAST) -> Result<String, ShaderError> {
        match expr {
            Expr::IntLit(n) => Ok(format!("{}", n)),
            Expr::FloatLit(f) => Ok(format!("{}", f)),
            Expr::BoolLit(b) => Ok(if *b { "1" } else { "0" }.to_string()),
            Expr::Ident(name) => Ok(name.clone()),
            Expr::Member(obj, field) => {
                let obj_str = self.emit_expr(obj, _ast)?;
                Ok(format!("{}.{}", obj_str, field))
            }
            Expr::Swizzle(obj, swiz) => {
                let obj_str = self.emit_expr(obj, _ast)?;
                Ok(format!("{}.{}", obj_str, swiz))
            }
            Expr::Index(obj, idx) => {
                let obj_str = self.emit_expr(obj, _ast)?;
                let idx_str = self.emit_expr(idx, _ast)?;
                // groupshared read: gs[idx] -> gsm_load(gs, idx)
                if let Expr::Ident(name) = obj.as_ref() {
                    if self.is_group_shared(name) {
                        return Ok(format!("gsm_load({}, {})", obj_str, idx_str));
                    }
                }
                Ok(format!("{}[{}]", obj_str, idx_str))
            }
            Expr::WaveMul(a, b) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let a_str = self.emit_expr(a, _ast)?;
                let b_str = self.emit_expr(b, _ast)?;
                let tmp = self.tmp_var();
                self.emit_line(&format!("let {}: wave = wvmul({}, {});", tmp, a_str, b_str));
                Ok(tmp)
            }
            Expr::WaveAdd(a, b) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let a_str = self.emit_expr(a, _ast)?;
                let b_str = self.emit_expr(b, _ast)?;
                let tmp = self.tmp_var();
                self.emit_line(&format!("let {}: wave = wvadd({}, {});", tmp, a_str, b_str));
                Ok(tmp)
            }
            Expr::WaveAttn(q, k, v) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let q_str = self.emit_expr(q, _ast)?;
                let k_str = self.emit_expr(k, _ast)?;
                let v_str = self.emit_expr(v, _ast)?;
                let tmp = self.tmp_var();
                self.emit_line(&format!("let {}: wave = watt({}, {}, {});", tmp, q_str, k_str, v_str));
                Ok(tmp)
            }
            Expr::WaveConv(input, kernel, size) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let i_str = self.emit_expr(input, _ast)?;
                let k_str = self.emit_expr(kernel, _ast)?;
                let s_str = self.emit_expr(size, _ast)?;
                let tmp = self.tmp_var();
                self.emit_line(&format!("let {}: wave = wconv({}, {}, {});", tmp, i_str, k_str, s_str));
                Ok(tmp)
            }
            Expr::WaveNorm(x) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let x_str = self.emit_expr(x, _ast)?;
                let tmp = self.tmp_var();
                self.emit_line(&format!("let {}: wave = wvnorm({});", tmp, x_str));
                Ok(tmp)
            }
            Expr::WaveSample(tex, uv) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let t_str = self.emit_expr(tex, _ast)?;
                let u_str = self.emit_expr(uv, _ast)?;
                let tmp = self.tmp_var();
                self.emit_line(&format!("let {}: wave = wtex({}, {});", tmp, t_str, u_str));
                Ok(tmp)
            }
            Expr::WaveLerp(a, b, t) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let a_str = self.emit_expr(a, _ast)?;
                let b_str = self.emit_expr(b, _ast)?;
                let t_str = self.emit_expr(t, _ast)?;
                let tmp = self.tmp_var();
                self.emit_line(&format!("let {}: wave = wvlerp({}, {}, {});", tmp, a_str, b_str, t_str));
                Ok(tmp)
            }
            Expr::SphereEmbed(x) => {
                self.instruction_count += 2;
                self.wave_op_count += 2;
                let x_str = self.emit_expr(x, _ast)?;
                let tmp1 = self.tmp_var();
                self.emit_line(&format!("let {}: wave = wconv({}, {}, 3);", tmp1, x_str, x_str));
                let tmp2 = self.tmp_var();
                self.emit_line(&format!("let {}: wave = wvnorm({});", tmp2, tmp1));
                Ok(tmp2)
            }
            Expr::BayesianConfidence(x, mean, var) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let x_str = self.emit_expr(x, _ast)?;
                let m_str = self.emit_expr(mean, _ast)?;
                let v_str = self.emit_expr(var, _ast)?;
                let tmp = self.tmp_var();
                self.emit_line(&format!("let {}: wave = wvclamp({}, {}, {});", tmp, x_str, m_str, v_str));
                Ok(tmp)
            }
            Expr::WaveRead(buf, idx) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let b_str = self.emit_expr(buf, _ast)?;
                let i_str = self.emit_expr(idx, _ast)?;
                let tmp = self.tmp_var();
                self.emit_line(&format!("let {}: wave = wvload({}, {});", tmp, b_str, i_str));
                Ok(tmp)
            }
            Expr::WaveWrite(buf, idx, val) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let b_str = self.emit_expr(buf, _ast)?;
                let i_str = self.emit_expr(idx, _ast)?;
                let v_str = self.emit_expr(val, _ast)?;
                self.emit_line(&format!("wvstore({}, {}, {});", b_str, i_str, v_str));
                Ok(String::new())
            }
            // Graphics fixed-function intrinsics
            Expr::Tex2DCall(tex, uv, ddx, ddy) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let t = self.emit_expr(tex, _ast)?;
                let u = self.emit_expr(uv, _ast)?;
                let tmp = self.tmp_var();
                match (ddx, ddy) {
                    (Some(dx), Some(dy)) => {
                        let dx_s = self.emit_expr(dx, _ast)?;
                        let dy_s = self.emit_expr(dy, _ast)?;
                        self.emit_line(&format!("let {}: vec4 = wtex_grad({}, {}, {}, {});", tmp, t, u, dx_s, dy_s));
                    }
                    _ => {
                        // Emit qslc's two-argument `wtex(tex, uv)`: the literal
                        // gradients this used to pass inline were exactly the
                        // defaults the consumer applies for the omitted
                        // arguments, and `qslc`'s HIR fixes `wtex` at two
                        // arguments, so the longer form did not compile.
                        self.emit_line(&format!("let {}: vec4 = wtex({}, {});", tmp, t, u));
                    }
                }
                Ok(tmp)
            }
            Expr::TexCubeCall(tex, dir) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let t = self.emit_expr(tex, _ast)?;
                let d = self.emit_expr(dir, _ast)?;
                let tmp = self.tmp_var();
                self.emit_line(&format!("let {}: vec4 = wtex_cube({}, {});", tmp, t, d));
                Ok(tmp)
            }
            Expr::Tex3DCall(tex, uvw, _w) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let t = self.emit_expr(tex, _ast)?;
                let u = self.emit_expr(uvw, _ast)?;
                let tmp = self.tmp_var();
                self.emit_line(&format!("let {}: vec4 = wtex3d({}, {});", tmp, t, u));
                Ok(tmp)
            }
            Expr::RtTraceCall(as_, ray_flags, mask, ray, payload) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let a = self.emit_expr(as_, _ast)?;
                let f = self.emit_expr(ray_flags, _ast)?;
                let m = self.emit_expr(mask, _ast)?;
                // Ray is a RayDesc struct: expand to origin (vec3), direction (vec3), tmin, tmax.
                let r = self.emit_expr(ray, _ast)?;
                let origin = format!("{}.origin", r);
                let dir = format!("{}.direction", r);
                let tmin = format!("{}.tmin", r);
                let tmax = format!("{}.tmax", r);
                let p = self.emit_expr(payload, _ast)?;
                self.emit_line(&format!("wrttrace({}, {}, {}, {}, {}, {}, {}, {});", a, f, m, origin, dir, tmin, tmax, p));
                Ok(String::new())
            }
            Expr::DdxCall(x) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let xs = self.emit_expr(x, _ast)?;
                let tmp = self.tmp_var();
                self.emit_line(&format!("let {}: scalar = wddx({});", tmp, xs));
                Ok(tmp)
            }
            Expr::DdyCall(x) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let xs = self.emit_expr(x, _ast)?;
                let tmp = self.tmp_var();
                self.emit_line(&format!("let {}: scalar = wddy({});", tmp, xs));
                Ok(tmp)
            }
            Expr::FwidthCall(x) => {
                self.instruction_count += 1;
                self.wave_op_count += 1;
                let xs = self.emit_expr(x, _ast)?;
                let tmp = self.tmp_var();
                self.emit_line(&format!("let {}: scalar = wfwidth({});", tmp, xs));
                Ok(tmp)
            }
            Expr::Call(receiver, name, args) => {
                self.instruction_count += 1;
                let arg_strs: Result<Vec<String>, _> = args.iter().map(|a| self.emit_expr(a, _ast)).collect();
                let arg_strs = arg_strs?;

                if name == "Append" {
                    if let Some(recv) = receiver {
                        let recv_str = self.emit_expr(recv, _ast)?;
                        self.emit_line(&format!("stream_append({}, {});", recv_str, arg_strs.join(", ")));
                    }
                    return Ok(String::new());
                }

                let mut arg_strs = arg_strs;
                if let Some(recv) = receiver {
                    let recv_str = self.emit_expr(recv, _ast)?;
                    arg_strs.insert(0, recv_str);
                }

                match name.as_str() {
                    "mul" => {
                        if arg_strs.len() >= 2 {
                            let tmp = self.tmp_var();
                            self.emit_line(&format!("let {}: wave = wpmat({}, {});", tmp, arg_strs[0], arg_strs[1]));
                            return Ok(tmp);
                        }
                    }
                    "dot" => {
                        if arg_strs.len() >= 2 {
                            let tmp = self.tmp_var();
                            self.emit_line(&format!("let {}: scalar = wvdot({}, {});", tmp, arg_strs[0], arg_strs[1]));
                            return Ok(tmp);
                        }
                    }
                    "cross" => {
                        if arg_strs.len() >= 2 {
                            let tmp = self.tmp_var();
                            self.emit_line(&format!("let {}: vec3 = wvcross({}, {});", tmp, arg_strs[0], arg_strs[1]));
                            return Ok(tmp);
                        }
                    }
                    "normalize" => {
                        if arg_strs.len() >= 1 {
                            let tmp = self.tmp_var();
                            self.emit_line(&format!("let {}: {} = wvnorm({});", tmp, "vec3", arg_strs[0]));
                            return Ok(tmp);
                        }
                    }
                    "lerp" => {
                        if arg_strs.len() >= 3 {
                            let tmp = self.tmp_var();
                            self.emit_line(&format!("let {}: scalar = wvlerp({}, {}, {});", tmp, arg_strs[0], arg_strs[1], arg_strs[2]));
                            return Ok(tmp);
                        }
                    }
                    "saturate" => {
                        if arg_strs.len() >= 1 {
                            let tmp = self.tmp_var();
                            self.emit_line(&format!("let {}: scalar = wvsat({});", tmp, arg_strs[0]));
                            return Ok(tmp);
                        }
                    }
                    "clamp" => {
                        if arg_strs.len() >= 3 {
                            let tmp = self.tmp_var();
                            self.emit_line(&format!("let {}: scalar = wvclamp({}, {}, {});", tmp, arg_strs[0], arg_strs[1], arg_strs[2]));
                            return Ok(tmp);
                        }
                    }
                    "Sample" | "SampleLevel" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: vec4 = wtex({}, {}, {});", tmp, arg_strs[0], arg_strs[1], arg_strs.get(2).unwrap_or(&"0".to_string())));
                        return Ok(tmp);
                    }
                    "SampleCmp" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: vec4 = wtex_sample_cmp({}, {}, {});", tmp, arg_strs[0], arg_strs[1], arg_strs[2]));
                        return Ok(tmp);
                    }
                    "Gather" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: vec4 = wtex_gather({}, {}, {});", tmp, arg_strs[0], arg_strs[1], arg_strs.get(2).unwrap_or(&"0".to_string())));
                        return Ok(tmp);
                    }
                    "SampleCube" | "SampleCubeLevel" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: vec4 = wtex_cube_sample({}, {}, {});", tmp, arg_strs[0], arg_strs[1], arg_strs.get(2).unwrap_or(&"0".to_string())));
                        return Ok(tmp);
                    }
                    "Store" => {
                        if arg_strs.len() >= 2 {
                            let is_struct_buf = if let Some(recv) = receiver {
                                if let Expr::Ident(name) = recv.as_ref() {
                                    matches!(self.get_resource_type(name), Some(ShaderType::RWStructuredBuffer(_)))
                                } else { false }
                            } else { false };
                            let is_byte_buf = if let Some(recv) = receiver {
                                if let Expr::Ident(name) = recv.as_ref() {
                                    matches!(self.get_resource_type(name), Some(ShaderType::RWByteAddressBuffer))
                                } else { false }
                            } else { false };
                            if is_struct_buf {
                                self.emit_line(&format!("uav_struct_store({}, {}, {});", arg_strs[0], arg_strs[1], arg_strs[2]));
                            } else if is_byte_buf {
                                self.emit_line(&format!("uav_byte_store({}, {}, {});", arg_strs[0], arg_strs[1], arg_strs[2]));
                            } else {
                                self.emit_line(&format!("rwstore({}, {}, {});", arg_strs[0], arg_strs[1], arg_strs[2]));
                            }
                        }
                        return Ok(String::new());
                    }
                    "Load" => {
                        if arg_strs.len() >= 1 {
                            let is_srv_struct_buf = if let Some(recv) = receiver {
                                if let Expr::Ident(name) = recv.as_ref() {
                                    matches!(self.get_resource_type(name), Some(ShaderType::StructuredBuffer(_)))
                                } else { false }
                            } else { false };
                            let is_uav_struct_buf = if let Some(recv) = receiver {
                                if let Expr::Ident(name) = recv.as_ref() {
                                    matches!(self.get_resource_type(name), Some(ShaderType::RWStructuredBuffer(_)))
                                } else { false }
                            } else { false };
                            let is_srv_byte_buf = if let Some(recv) = receiver {
                                if let Expr::Ident(name) = recv.as_ref() {
                                    matches!(self.get_resource_type(name), Some(ShaderType::ByteAddressBuffer))
                                } else { false }
                            } else { false };
                            let is_uav_byte_buf = if let Some(recv) = receiver {
                                if let Expr::Ident(name) = recv.as_ref() {
                                    matches!(self.get_resource_type(name), Some(ShaderType::RWByteAddressBuffer))
                                } else { false }
                            } else { false };
                            let tmp = self.tmp_var();
                            if is_srv_struct_buf {
                                self.emit_line(&format!("let {}: vec4 = srv_struct_load({}, {});", tmp, arg_strs[0], arg_strs[1]));
                            } else if is_uav_struct_buf {
                                self.emit_line(&format!("let {}: vec4 = uav_struct_load({}, {});", tmp, arg_strs[0], arg_strs[1]));
                            } else if is_srv_byte_buf {
                                self.emit_line(&format!("let {}: scalar = srv_byte_load({}, {});", tmp, arg_strs[0], arg_strs[1]));
                            } else if is_uav_byte_buf {
                                self.emit_line(&format!("let {}: scalar = uav_byte_load({}, {});", tmp, arg_strs[0], arg_strs[1]));
                            } else {
                                self.emit_line(&format!("let {}: vec4 = rwload({}, {});", tmp, arg_strs[0], arg_strs[1]));
                            }
                            return Ok(tmp);
                        }
                    }
                    "InterlockedAdd" | "InterlockedMin" | "InterlockedMax" |
                    "InterlockedAnd" | "InterlockedOr" | "InterlockedXor" | "InterlockedExchange" => {
                        let is_uav = if let Some(recv) = receiver {
                            if let Expr::Ident(name) = recv.as_ref() {
                                self.is_uav_resource(name)
                            } else { false }
                        } else { false };
                        let is_gs = if let Some(recv) = receiver {
                            if let Expr::Ident(name) = recv.as_ref() {
                                self.is_group_shared(name)
                            } else { false }
                        } else { false };
                        let prefix = if is_uav || !is_gs { "uav_atomic_" } else { "gsm_atomic_" };
                        let op = match name.as_str() {
                            "InterlockedAdd" => format!("{}add", prefix),
                            "InterlockedMin" => format!("{}min", prefix),
                            "InterlockedMax" => format!("{}max", prefix),
                            "InterlockedAnd" => format!("{}and", prefix),
                            "InterlockedOr" => format!("{}or", prefix),
                            "InterlockedXor" => format!("{}xor", prefix),
                            "InterlockedExchange" => format!("{}exchange", prefix),
                            _ => format!("{}add", prefix),
                        };
                        let tmp = self.tmp_var();
                        if arg_strs.len() >= 3 {
                            self.emit_line(&format!("let {}: scalar = {}({}, {}, {});", tmp, op, arg_strs[0], arg_strs[1], arg_strs[2]));
                        } else {
                            self.emit_line(&format!("let {}: scalar = {}({}, {});", tmp, op, arg_strs[0], arg_strs[1]));
                        }
                        self.wave_op_count += 1;
                        return Ok(tmp);
                    }
                    "float2" | "float3" | "float4" => {
                        // qslc parses floatN(...) as a vector constructor; vecN is an
                        // unknown call there, so the qslc-core dialect uses floatN.
                        let vec_ty = if name == "float2" { "float2" } else if name == "float3" { "float3" } else { "float4" };
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: {} = {}({});", tmp, vec_ty, vec_ty, arg_strs.join(", ")));
                        return Ok(tmp);
                    }
                    // Math intrinsics mapped to QSL ops
                    "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "atan2" |
                    "exp" | "exp2" | "log" | "log2" | "sqrt" | "rsqrt" | "rcp" |
                    "abs" | "sign" | "floor" | "ceil" | "frac" => {
                        let tmp = self.tmp_var();
                        let op = match name.as_str() {
                            "rsqrt" => "wrsqrt", "rcp" => "wrcp",
                            "sin" => "wsin", "cos" => "wcos", "tan" => "wtan",
                            "exp" => "wexp", "exp2" => "wexp2", "log" => "wlog", "log2" => "wlog2",
                            "sqrt" => "wsqrt", "abs" => "wabs", "sign" => "wsign",
                            "floor" => "wfloor", "ceil" => "wceil", "frac" => "wfrac",
                            "asin" => "wasin", "acos" => "wacos", "atan" => "watan", "atan2" => "watan2",
                            _ => name.as_str(),
                        };
                        self.emit_line(&format!("let {}: scalar = {}({});", tmp, op, arg_strs.join(", ")));
                        return Ok(tmp);
                    }
                    "DispatchThreadId" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: vec3 = dispatch_thread_id();", tmp));
                        return Ok(tmp);
                    }
                    "GroupThreadId" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: vec3 = group_thread_id();", tmp));
                        return Ok(tmp);
                    }
                    "GroupId" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: vec3 = group_id();", tmp));
                        return Ok(tmp);
                    }
                    "GroupMemoryBarrier" | "GroupMemoryBarrierWithGroupSync" => {
                        self.emit_line("group_memory_barrier();");
                        return Ok(String::new());
                    }
                    "DeviceMemoryBarrier" => {
                        self.emit_line("device_memory_barrier();");
                        return Ok(String::new());
                    }
                    "AllMemoryBarrier" | "AllMemoryBarrierWithGroupSync" => {
                        self.emit_line("all_memory_barrier();");
                        return Ok(String::new());
                    }
                    // Wave intrinsics
                    "WaveActiveSum" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: scalar = wave_active_sum({});", tmp, arg_strs.join(", ")));
                        return Ok(tmp);
                    }
                    "WaveActiveMin" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: scalar = wave_active_min({});", tmp, arg_strs.join(", ")));
                        return Ok(tmp);
                    }
                    "WaveActiveMax" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: scalar = wave_active_max({});", tmp, arg_strs.join(", ")));
                        return Ok(tmp);
                    }
                    "WaveActiveAllTrue" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: scalar = wave_active_all_true({});", tmp, arg_strs.join(", ")));
                        return Ok(tmp);
                    }
                    "WaveActiveAnyTrue" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: scalar = wave_active_any_true({});", tmp, arg_strs.join(", ")));
                        return Ok(tmp);
                    }
                    "WaveActiveBallot" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: vec4 = wave_active_ballot({});", tmp, arg_strs.join(", ")));
                        return Ok(tmp);
                    }
                    "WavePrefixSum" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: scalar = wave_prefix_sum({});", tmp, arg_strs.join(", ")));
                        return Ok(tmp);
                    }
                    "WaveReadLaneAt" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: scalar = wave_read_lane_at({});", tmp, arg_strs.join(", ")));
                        return Ok(tmp);
                    }
                    "WaveGetLaneIndex" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: scalar = wave_get_lane_index();", tmp));
                        return Ok(tmp);
                    }
                    // Hull/Domain tessellation builtins
                    "patch_load" => {
                        if arg_strs.len() >= 2 {
                            let tmp = self.tmp_var();
                            self.emit_line(&format!("let {}: vec4 = patch_load({}, {});", tmp, arg_strs[0], arg_strs[1]));
                            return Ok(tmp);
                        }
                    }
                    "patch_store" => {
                        if arg_strs.len() >= 3 {
                            self.emit_line(&format!("patch_store({}, {}, {});", arg_strs[0], arg_strs[1], arg_strs[2]));
                        }
                        return Ok(String::new());
                    }
                    "set_edge_tess" => {
                        if arg_strs.len() >= 2 {
                            self.emit_line(&format!("set_edge_tess({}, {});", arg_strs[0], arg_strs[1]));
                        }
                        return Ok(String::new());
                    }
                    "set_inside_tess" => {
                        if arg_strs.len() >= 1 {
                            self.emit_line(&format!("set_inside_tess({});", arg_strs[0]));
                        }
                        return Ok(String::new());
                    }
                    "domain_location" => {
                        let tmp = self.tmp_var();
                        self.emit_line(&format!("let {}: vec3 = domain_location();", tmp));
                        return Ok(tmp);
                    }
                    "pow" | "fmod" | "min" | "max" | "smoothstep" | "step" |
                    "reflect" | "refract" | "length" | "distance" | "transpose" => {
                        let tmp = self.tmp_var();
                        let op = match name.as_str() {
                            "length" => "wlength", "distance" => "wdist",
                            "reflect" => "wreflect", "refract" => "wrefract",
                            "smoothstep" => "wsmoothstep", "step" => "wstep",
                            "transpose" => "wtranspose",
                            _ => name.as_str(),
                        };
                        self.emit_line(&format!("let {}: scalar = {}({});", tmp, op, arg_strs.join(", ")));
                        return Ok(tmp);
                    }
                    _ => {}
                }

                let tmp = self.tmp_var();
                self.emit_line(&format!("let {}: scalar = {}({});", tmp, name, arg_strs.join(", ")));
                Ok(tmp)
            }
            Expr::Unary(op, expr) => {
                let e = self.emit_expr(expr, _ast)?;
                // qslc's front-end has no unary-operator productions (its lexer
                // rejects '!'/'~', its parser has no prefix '-' arm), so unary
                // operators are emitted in the dialect's call form. Negation
                // lowers to a binary subtraction from zero so it needs no new
                // opcode on the QIS2 side.
                let op_str = match op {
                    UnaryOp::Neg => return Ok(format!("(0 - {})", e)),
                    UnaryOp::Not => format!("wvnot({})", e),
                    UnaryOp::BitNot => format!("wvbitnot({})", e),
                    _ => e.clone(),
                };
                Ok(op_str)
            }
            Expr::Binary(op, lhs, rhs) => {
                let l = self.emit_expr(lhs, _ast)?;
                let r = self.emit_expr(rhs, _ast)?;
                // Operators qslc's lexer can tokenize stay infix; the ones whose
                // characters qslc rejects outright ('! ~ < > % & | ^') are
                // emitted in the dialect's call form instead, so the generated
                // source is always parseable by the single QSL front-end.
                let op_str = match op {
                    BinaryOp::Add => "+",
                    BinaryOp::Sub => "-",
                    BinaryOp::Mul => "*",
                    BinaryOp::Div => "/",
                    BinaryOp::Mod => return Ok(format!("wvmod({}, {})", l, r)),
                    BinaryOp::And => return Ok(format!("wvland({}, {})", l, r)),
                    BinaryOp::Or => return Ok(format!("wvlor({}, {})", l, r)),
                    BinaryOp::BitAnd => return Ok(format!("wvband({}, {})", l, r)),
                    BinaryOp::BitOr => return Ok(format!("wvbor({}, {})", l, r)),
                    BinaryOp::BitXor => return Ok(format!("wvbxor({}, {})", l, r)),
                    BinaryOp::Shl => return Ok(format!("wvshl({}, {})", l, r)),
                    BinaryOp::Shr => return Ok(format!("wvshr({}, {})", l, r)),
                    BinaryOp::Eq => return Ok(format!("wveq({}, {})", l, r)),
                    BinaryOp::Neq => return Ok(format!("wvne({}, {})", l, r)),
                    BinaryOp::Lt => return Ok(format!("wvlt({}, {})", l, r)),
                    BinaryOp::Gt => return Ok(format!("wvgt({}, {})", l, r)),
                    BinaryOp::Leq => return Ok(format!("wvle({}, {})", l, r)),
                    BinaryOp::Geq => return Ok(format!("wvge({}, {})", l, r)),
                };
                Ok(format!("({} {} {})", l, op_str, r))
            }
            Expr::Cast(_ty, expr) => {
                self.emit_expr(expr, _ast)
            }
            Expr::Construct(ty, args) => {
                let arg_strs: Result<Vec<String>, _> = args.iter().map(|a| self.emit_expr(a, _ast)).collect();
                let arg_strs = arg_strs?;
                // floatN constructor names: qslc maps them to vector constructs
                let ty_name = match &ty.raw_type {
                    RawType::Vector(ScalarType::Float, VectorSize::Vec2) => "float2",
                    RawType::Vector(ScalarType::Float, VectorSize::Vec3) => "float3",
                    RawType::Vector(ScalarType::Float, VectorSize::Vec4) => "float4",
                    _ => "scalar",
                };
                let tmp = self.tmp_var();
                self.emit_line(&format!("let {}: {} = {}({});", tmp, ty_name, ty_name, arg_strs.join(", ")));
                Ok(tmp)
            }
            _ => Ok("0".to_string()),
        }
    }

    /// HLSL input semantic -> qslc fetch op. POSITION/NORMAL/TANGENT/COLOR and
    /// vertex ids fetch through wgeo, TEXCOORD through wtex (graphics-dialect
    /// ops that qslc lowers to NOP placeholders; they declare the wave reg the
    /// body reads, keeping the emitted QSL compile-valid).
    fn input_fetch(sem: &Semantic) -> Option<(&'static str, u32)> {
        let key: String = match sem {
            Semantic::Position | Semantic::Normal | Semantic::Tangent | Semantic::Color => "POSITION".to_string(),
            Semantic::TexCoord => "TEXCOORD".to_string(),
            Semantic::VertexId | Semantic::InstanceId | Semantic::PrimitiveId => "VERTEXID".to_string(),
            Semantic::Custom(name) => name.to_ascii_uppercase(),
            _ => return None,
        };
        match key.as_str() {
            "POSITION" | "NORMAL" | "TANGENT" | "COLOR" | "VERTEXID" | "INSTANCEID" | "PRIMITIVEID" => Some(("wgeo", 0)),
            "TEXCOORD" => Some(("wtex", 0)),
            _ => None,
        }
    }

    /// Pick the member a struct-typed return lowers to: SV_Position when the
    /// struct carries one, otherwise its first member.
    fn struct_return_member(&self, struct_name: &str) -> String {
        if let Some(members) = self.struct_members.get(struct_name) {
            if let Some(m) = members.iter().find(|m| m.semantics.iter().any(|s| s.semantic == Semantic::Position)) {
                return m.name.clone();
            }
            if let Some(first) = members.first() {
                return first.name.clone();
            }
        }
        struct_name.to_string()
    }
}

// ── qslc-core dialect declaration tags ───────────────────────────────────
// These tag strings appear only inside the trailing `// decl ...` comments of
// the emitted source; they are the wrapper-less dialect's replacement for the
// binding declaration syntax qslc refuses to parse. They use the historical
// graphics-dialect spelling so the emitted text stays readable and the
// consuming runtime keeps a stable vocabulary.

/// Shader/register type tag for a reflected [`ShaderType`].
fn shader_type_tag(ty: &ShaderType) -> &'static str {
    match ty {
        ShaderType::Scalar(_) => "scalar",
        ShaderType::Vector(_, VectorSize::Vec2) => "vec2",
        ShaderType::Vector(_, VectorSize::Vec3) => "vec3",
        ShaderType::Vector(_, VectorSize::Vec4) => "vec4",
        ShaderType::Matrix(_, _) => "mat4",
        ShaderType::Struct(_) => "struct",
        ShaderType::Texture(TextureDim::Dim1D) => "tex1d",
        ShaderType::Texture(TextureDim::Dim2D) => "tex2d",
        ShaderType::Texture(TextureDim::Dim3D) => "tex3d",
        ShaderType::Texture(TextureDim::DimCube) => "texcube",
        ShaderType::Sampler => "smp",
        ShaderType::Ray => "ray",
        ShaderType::RayPayload => "raypayload",
        ShaderType::ConstantBuffer(_) => "cbuffer",
        ShaderType::StructuredBuffer(_) => "sbuf",
        ShaderType::RWStructuredBuffer(_) => "rbuf",
        ShaderType::ByteAddressBuffer => "bytebuf",
        ShaderType::RWByteAddressBuffer => "rbytebuf",
        ShaderType::WaveTensor => "wavetensor",
        ShaderType::SphereVec => "spherevec",
        ShaderType::WaveSampler => "wavesmp",
        ShaderType::WaveAttention => "waveattn",
    }
}

/// Resource tag including the writability the bind type implies, so a UAV and
/// an SRV over the same texture dimension stay distinguishable in the comment.
fn resource_type_tag(bind: BindType, ty: &ShaderType) -> &'static str {
    match (bind, ty) {
        (BindType::Uav, ShaderType::Texture(TextureDim::Dim2D)) => "rwtexture2d",
        (BindType::Uav, ShaderType::Texture(TextureDim::Dim3D)) => "rwtexture3d",
        (BindType::Uav, ShaderType::Texture(TextureDim::DimCube)) => "rwtexturecube",
        (BindType::Uav, ShaderType::StructuredBuffer(_)) | (BindType::Uav, ShaderType::RWStructuredBuffer(_)) => "rbuf",
        (BindType::Uav, ShaderType::ByteAddressBuffer) | (BindType::Uav, ShaderType::RWByteAddressBuffer) => "rbytebuf",
        _ => shader_type_tag(ty),
    }
}

/// Binding-kind keyword used in the `// decl <kind> <name>` comment.
fn bind_kind_tag(bind: BindType) -> &'static str {
    match bind {
        BindType::Cbv => "cbv",
        BindType::Srv => "srv",
        BindType::Uav => "uav",
        BindType::Sampler => "sampler",
        BindType::Wave => "wave",
    }
}

/// Uppercase semantic name used in the `// decl input <name>: <ty> sem=<S>` comment.
fn semantic_tag(sem: &Semantic) -> String {
    match sem {
        Semantic::Position => "POSITION".to_string(),
        Semantic::Normal => "NORMAL".to_string(),
        Semantic::Tangent => "TANGENT".to_string(),
        Semantic::Color => "COLOR".to_string(),
        Semantic::TexCoord => "TEXCOORD".to_string(),
        Semantic::VertexId => "VERTEXID".to_string(),
        Semantic::InstanceId => "INSTANCEID".to_string(),
        Semantic::PrimitiveId => "PRIMITIVEID".to_string(),
        Semantic::DispatchThreadId => "SV_DISPATCHTHREADID".to_string(),
        Semantic::GroupId => "SV_GROUPID".to_string(),
        Semantic::GroupThreadId => "SV_GROUPTHREADID".to_string(),
        Semantic::Custom(name) => name.to_ascii_uppercase(),
    }
}
