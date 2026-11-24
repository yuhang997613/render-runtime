use crate::types::*;
use crate::hlsl_parser::*;
use crate::ShaderError;

pub struct Reflector;

impl Reflector {
    pub fn new() -> Self {
        Reflector
    }

    pub fn reflect(&self, ast: &HlslAST, entry: &str, stage: ShaderStage) -> Result<ShaderReflection, ShaderError> {
        let entry_func = ast.functions.iter()
            .find(|f| f.name == entry)
            .ok_or_else(|| ShaderError::Reflect(format!("Entry point '{}' not found", entry)))?;

        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut resources = Vec::new();
        let mut constant_buffers = Vec::new();
        let mut wave_buffers = Vec::new();
        let mut thread_group_size = [1u32, 1, 1];
        let mut wave_register_count = 0u8;
        let mut wave_op_count = 0u32;
        let mut total_insts = 0u32;

        for attr in &entry_func.attributes {
            if attr.name == "numthreads" && attr.args.len() >= 3 {
                thread_group_size = [
                    attr.args[0].parse().unwrap_or(1),
                    attr.args[1].parse().unwrap_or(1),
                    attr.args[2].parse().unwrap_or(1),
                ];
            }
        }

        for param in &entry_func.params {
            for sem in &param.semantics {
                let format = self.semantic_to_format(&sem.semantic, &param.ty);
                inputs.push(InputElement {
                    semantic: sem.semantic.clone(),
                    index: sem.index,
                    format,
                    slot: 0,
                    offset: 0,
                    instance_step: 0,
                });
            }
        }

        let ret_format = self.type_to_format(&entry_func.return_type);
        match stage {
            ShaderStage::Vertex => {
                outputs.push(OutputElement {
                    semantic: Semantic::Position,
                    index: 0,
                    format: ElementFormat::R32G32B32A32_FLOAT,
                });
            }
            ShaderStage::Fragment => {
                outputs.push(OutputElement {
                    semantic: Semantic::Custom("SV_Target".to_string()),
                    index: 0,
                    format: ret_format,
                });
            }
            ShaderStage::Wave => {
                outputs.push(OutputElement {
                    semantic: Semantic::Custom("SV_WaveTarget".to_string()),
                    index: 0,
                    format: ElementFormat::WAVE_FORMAT,
                });
            }
            _ => {}
        }

        for cb in &ast.cbuffers {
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
                offset += self.align_offset(size, 16);
            }
            constant_buffers.push(ConstantBufferInfo {
                name: cb.name.clone(),
                slot: cb.slot,
                size: offset,
                variables: vars,
            });
        }

        for wb in &ast.wave_buffers {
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
                offset += self.align_offset(size, 32);
            }
            wave_buffers.push(WaveBufferInfo {
                name: wb.name.clone(),
                slot: wb.slot,
                size: offset,
                variables: vars,
            });
            if wb.slot as u8 + 1 > wave_register_count {
                wave_register_count = wb.slot as u8 + 1;
            }
        }

        for res in &ast.global_resources {
            let (bind_type, shader_type) = self.classify_resource(&res.ty);
            resources.push(ResourceBinding {
                slot: res.slot,
                space: res.space,
                name: res.name.clone(),
                bind_type,
                shader_type,
            });
            if bind_type == BindType::Wave && res.slot as u8 + 1 > wave_register_count {
                wave_register_count = res.slot as u8 + 1;
            }
        }

        let instruction_count = self.estimate_instructions(entry_func, &mut wave_op_count, &mut total_insts);
        let wave_op_intensity = if total_insts > 0 {
            wave_op_count as f32 / total_insts as f32
        } else {
            0.0
        };

        if wave_register_count == 0 {
            wave_register_count = 16;
        }

        Ok(ShaderReflection {
            stage,
            entry_point: entry.to_string(),
            thread_group_size,
            inputs,
            outputs,
            resources,
            constant_buffers,
            wave_buffers,
            instruction_count,
            wave_register_count,
            wave_size: 32,
            wave_op_intensity,
        })
    }

    fn align_offset(&self, size: u32, alignment: u32) -> u32 {
        (size + alignment - 1) & !(alignment - 1)
    }

    fn type_size(&self, ty: &TypeRef) -> u32 {
        match &ty.raw_type {
            RawType::Simple(_) => 4,
            RawType::Vector(_, VectorSize::Vec2) => 8,
            RawType::Vector(_, VectorSize::Vec3) => 12,
            RawType::Vector(_, VectorSize::Vec4) => 16,
            RawType::Matrix(_, MatrixSize::Mat2x2) => 16,
            RawType::Matrix(_, MatrixSize::Mat3x3) => 36,
            RawType::Matrix(_, MatrixSize::Mat4x4) => 64,
            RawType::Matrix(_, MatrixSize::Mat3x4) => 48,
            RawType::Matrix(_, MatrixSize::Mat4x3) => 48,
            RawType::WaveTensor | RawType::SphereVec => 32,
            RawType::WaveAttentionType => 128,
            _ => 16,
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
            RawType::StructuredBuf(n, rw) => {
                if *rw { ShaderType::RWStructuredBuffer(n.clone()) }
                else { ShaderType::StructuredBuffer(n.clone()) }
            }
            RawType::WaveTensor => ShaderType::WaveTensor,
            RawType::SphereVec => ShaderType::SphereVec,
            RawType::WaveSampler => ShaderType::WaveSampler,
            RawType::WaveAttentionType => ShaderType::WaveAttention,
            _ => ShaderType::Scalar(ScalarType::Float),
        }
    }

    fn classify_resource(&self, ty: &TypeRef) -> (BindType, ShaderType) {
        match &ty.raw_type {
            RawType::Texture(d) => (BindType::Srv, ShaderType::Texture(*d)),
            RawType::Sampler | RawType::SamplerCmp => (BindType::Sampler, ShaderType::Sampler),
            RawType::Uav(d) => (BindType::Uav, ShaderType::Texture(*d)),
            RawType::StructuredBuf(n, true) => (BindType::Uav, ShaderType::RWStructuredBuffer(n.clone())),
            RawType::StructuredBuf(n, false) => (BindType::Srv, ShaderType::StructuredBuffer(n.clone())),
            RawType::WaveSampler => (BindType::Wave, ShaderType::WaveSampler),
            RawType::WaveTensor | RawType::SphereVec => (BindType::Wave, ShaderType::WaveTensor),
            _ => (BindType::Srv, ShaderType::Scalar(ScalarType::Float)),
        }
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

    fn estimate_instructions(&self, func: &FunctionDecl, wave_ops: &mut u32, total: &mut u32) -> u32 {
        let mut count = 0u32;
        for stmt in &func.body {
            count += self.count_stmt_insts(stmt, wave_ops, total);
        }
        count
    }

    fn count_stmt_insts(&self, stmt: &Stmt, wave_ops: &mut u32, total: &mut u32) -> u32 {
        match stmt {
            Stmt::Block(stmts) => stmts.iter().map(|s| self.count_stmt_insts(s, wave_ops, total)).sum(),
            Stmt::Return(expr) => {
                *total += 1;
                1 + expr.as_ref().map(|e| self.count_expr_insts(e, wave_ops, total)).unwrap_or(0)
            }
            Stmt::If(_, then, else_) => {
                *total += 1;
                1 + self.count_stmt_insts(then, wave_ops, total) + else_.as_ref().map(|e| self.count_stmt_insts(e, wave_ops, total)).unwrap_or(0)
            }
            Stmt::For(_, _, _, body) | Stmt::While(_, body) | Stmt::DoWhile(_, body) => {
                *total += 2;
                2 + self.count_stmt_insts(body, wave_ops, total)
            }
            Stmt::VarDecl(vd) => {
                *total += 1;
                1 + vd.init.as_ref().map(|e| self.count_expr_insts(e, wave_ops, total)).unwrap_or(0)
            }
            Stmt::Assign(_, _, rhs) => {
                *total += 1;
                1 + self.count_expr_insts(rhs, wave_ops, total)
            }
            Stmt::ExprStmt(e) => self.count_expr_insts(e, wave_ops, total),
            Stmt::Discard => {
                *total += 1;
                1
            }
            _ => 0,
        }
    }

    fn count_expr_insts(&self, expr: &Expr, wave_ops: &mut u32, total: &mut u32) -> u32 {
        let is_wave = matches!(expr,
            Expr::WaveMul(_, _) | Expr::WaveAdd(_, _) | Expr::WaveAttn(_, _, _) |
            Expr::WaveConv(_, _, _) | Expr::WaveNorm(_) | Expr::WaveSample(_, _) |
            Expr::WaveLerp(_, _, _) | Expr::SphereEmbed(_) |
            Expr::BayesianConfidence(_, _, _) | Expr::WaveRead(_, _) | Expr::WaveWrite(_, _, _)
        );
        if is_wave {
            *wave_ops += 1;
        }
        match expr {
            Expr::WaveMul(a, b) | Expr::WaveAdd(a, b) => {
                *total += 1;
                1 + self.count_expr_insts(a, wave_ops, total) + self.count_expr_insts(b, wave_ops, total)
            }
            Expr::WaveAttn(q, k, v) | Expr::WaveConv(q, k, v) | Expr::WaveLerp(q, k, v) | Expr::BayesianConfidence(q, k, v) => {
                *total += 1;
                1 + self.count_expr_insts(q, wave_ops, total) + self.count_expr_insts(k, wave_ops, total) + self.count_expr_insts(v, wave_ops, total)
            }
            Expr::WaveNorm(e) | Expr::SphereEmbed(e) => {
                *total += 1;
                1 + self.count_expr_insts(e, wave_ops, total)
            }
            Expr::WaveSample(tex, uv) | Expr::WaveRead(tex, uv) => {
                *total += 1;
                1 + self.count_expr_insts(tex, wave_ops, total) + self.count_expr_insts(uv, wave_ops, total)
            }
            Expr::WaveWrite(buf, idx, val) => {
                *total += 1;
                1 + self.count_expr_insts(buf, wave_ops, total) + self.count_expr_insts(idx, wave_ops, total) + self.count_expr_insts(val, wave_ops, total)
            }
            Expr::Call(_, _, args) | Expr::Construct(_, args) => {
                *total += 1;
                args.iter().map(|a| self.count_expr_insts(a, wave_ops, total)).sum::<u32>() + 1
            }
            Expr::Unary(_, e) => {
                *total += 1;
                1 + self.count_expr_insts(e, wave_ops, total)
            }
            Expr::Binary(_, l, r) => {
                *total += 1;
                1 + self.count_expr_insts(l, wave_ops, total) + self.count_expr_insts(r, wave_ops, total)
            }
            Expr::Member(e, _) | Expr::Swizzle(e, _) => self.count_expr_insts(e, wave_ops, total),
            Expr::Index(o, i) => self.count_expr_insts(o, wave_ops, total) + self.count_expr_insts(i, wave_ops, total),
            Expr::Ternary(c, t, e) => {
                *total += 1;
                1 + self.count_expr_insts(c, wave_ops, total) + self.count_expr_insts(t, wave_ops, total) + self.count_expr_insts(e, wave_ops, total)
            }
            Expr::Cast(_, e) => {
                *total += 1;
                1 + self.count_expr_insts(e, wave_ops, total)
            }
            _ => 0,
        }
    }
}
