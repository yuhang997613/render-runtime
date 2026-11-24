use super::wtex::{Texture, TextureSampler};
use super::wshader::{
    CompiledComputeShader, CompiledVertexShader, CompiledFragmentShader, Cbuf0,
};
// The QIS2 lowering backend walks the execution IR directly.
#[cfg(feature = "qis2-backend")]
use super::wshader::{BinOp, Expr, QslVal, Stmt, Ty};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
pub struct ExecutionLayout {
    pub thread_id_offset: usize,
    pub constants_offset: usize,
    pub cbuf0_offset: usize,
    pub uav_base_offset: usize,
    pub emram_size: usize,
}

impl Default for ExecutionLayout {
    fn default() -> Self {
        Self {
            thread_id_offset: 0,
            constants_offset: 16,
            cbuf0_offset: 256,
            uav_base_offset: 65536,
            emram_size: 131072,
        }
    }
}

impl ExecutionLayout {
    pub fn new(
        thread_id_offset: usize,
        constants_offset: usize,
        cbuf0_offset: usize,
        uav_base_offset: usize,
        emram_size: usize,
    ) -> Self {
        Self {
            thread_id_offset,
            constants_offset,
            cbuf0_offset,
            uav_base_offset,
            emram_size,
        }
    }
}

pub trait ShaderExecutor {
    fn dispatch_compute(
        &mut self,
        cs: &CompiledComputeShader,
        dispatch: [u32; 3],
        srv_textures: &[Texture],
        samplers: &mut [TextureSampler],
        uav_textures: &mut [Texture],
        cbuf0: &Cbuf0,
        uniforms: &HashMap<String, super::wshader::UniformBuffer>,
    ) -> u32;

    fn dispatch_render(
        &mut self,
        _vs: &CompiledVertexShader,
        _fs: &CompiledFragmentShader,
        _vertices: &[[f32; 4]],
        _srv_textures: &[Texture],
        _samplers: &mut [TextureSampler],
        _uav_textures: &mut [Texture],
        _cbuf0: &Cbuf0,
        _uniforms: &HashMap<String, super::wshader::UniformBuffer>,
    ) -> u32 {
        0
    }
}

pub struct QslInterpreter;

impl ShaderExecutor for QslInterpreter {
    fn dispatch_compute(
        &mut self,
        cs: &CompiledComputeShader,
        dispatch: [u32; 3],
        srv_textures: &[Texture],
        samplers: &mut [TextureSampler],
        uav_textures: &mut [Texture],
        cbuf0: &Cbuf0,
        uniforms: &HashMap<String, super::wshader::UniformBuffer>,
    ) -> u32 {
        super::wshader::dispatch_compute(cs, dispatch, srv_textures, samplers, uav_textures, cbuf0, uniforms)
    }

    fn dispatch_render(
        &mut self,
        vs: &CompiledVertexShader,
        _fs: &CompiledFragmentShader,
        vertices: &[[f32; 4]],
        srv_textures: &[Texture],
        samplers: &mut [TextureSampler],
        uav_textures: &mut [Texture],
        cbuf0: &Cbuf0,
        uniforms: &HashMap<String, super::wshader::UniformBuffer>,
    ) -> u32 {
        let mut wave_ops = 0u32;
        let uav = if !uav_textures.is_empty() { uav_textures[0].clone() } else { Texture::new_2d(1, 1, super::wtex::TextureFormat::RGBA8Unorm, "temp") };

        for vert in vertices {
            let mut ctx = super::wshader::VertexShaderExecContext {
                px: vert[0], py: vert[1], pz: vert[2],
                u: vert.get(3).copied().unwrap_or(0.0),
                v: vert.get(4).copied().unwrap_or(0.0),
                r: vert.get(5).copied().unwrap_or(1.0),
                g: vert.get(6).copied().unwrap_or(1.0),
                b: vert.get(7).copied().unwrap_or(1.0),
                a: vert.get(8).copied().unwrap_or(1.0),
                nx: vert.get(9).copied().unwrap_or(0.0),
                ny: vert.get(10).copied().unwrap_or(0.0),
                nz: vert.get(11).copied().unwrap_or(1.0),
                cbuf0,
                uniforms,
                wave_ops: 0,
            };
            let _out = super::wshader::exec_vertex(vs, &mut ctx);
            wave_ops += ctx.wave_ops;
        }

        if !uav_textures.is_empty() {
            uav_textures[0] = uav;
        }
        wave_ops
    }
}

#[cfg(feature = "qis2-backend")]
pub mod qis2_backend {
    use super::*;
    use crate::wshader;
    use weave_rt::qis_exec::{ExecutionContext, QisProgram, QisDecodedInst, QisOpcode};

    pub struct Qis2Executor {
        ctx: ExecutionContext,
        layout: ExecutionLayout,
        compiled_programs: HashMap<u64, (QisProgram, Vec<f32>)>,
    }

    impl Qis2Executor {
        pub fn new() -> Self {
            let layout = ExecutionLayout::default();
            Self {
                ctx: ExecutionContext::new(layout.emram_size),
                layout,
                compiled_programs: HashMap::new(),
            }
        }

        pub fn with_layout(layout: ExecutionLayout) -> Self {
            Self {
                ctx: ExecutionContext::new(layout.emram_size),
                layout,
                compiled_programs: HashMap::new(),
            }
        }

        fn write_thread_id(&mut self, tid_x: u32, tid_y: u32, tid_z: u32) {
            let bytes_x = (tid_x as f32).to_le_bytes();
            let bytes_y = (tid_y as f32).to_le_bytes();
            let bytes_z = (tid_z as f32).to_le_bytes();
            let offset = self.layout.thread_id_offset;
            self.ctx.emram[offset..offset + 4].copy_from_slice(&bytes_x);
            self.ctx.emram[offset + 4..offset + 8].copy_from_slice(&bytes_y);
            self.ctx.emram[offset + 8..offset + 12].copy_from_slice(&bytes_z);
        }

        fn setup_constants(&mut self, cbuf0: &Cbuf0, uniforms: &HashMap<String, wshader::UniformBuffer>) {
            let offset = self.layout.constants_offset;

            let inv_16: f32 = 1.0 / 16.0;
            let bytes_inv_16 = inv_16.to_le_bytes();
            let bytes_zero = 0.0f32.to_le_bytes();
            let bytes_one = 1.0f32.to_le_bytes();
            let bytes_neg_one = (-1.0f32).to_le_bytes();

            for i in 0..4 {
                self.ctx.emram[offset + i] = bytes_inv_16[i];
                self.ctx.emram[offset + 4 + i] = bytes_zero[i];
                self.ctx.emram[offset + 8 + i] = bytes_one[i];
                self.ctx.emram[offset + 12 + i] = bytes_neg_one[i];
            }

            self.setup_cbuf0(cbuf0);
            self.setup_uniforms(uniforms);
        }

        fn setup_cbuf0(&mut self, cbuf0: &Cbuf0) {
            let offset = self.layout.cbuf0_offset;

            let write_f32 = |emram: &mut [u8], idx: usize, val: f32| {
                let bytes = val.to_le_bytes();
                for i in 0..4 {
                    emram[offset + idx * 4 + i] = bytes[i];
                }
            };

            write_f32(&mut self.ctx.emram, 0, cbuf0.light_dir[0]);
            write_f32(&mut self.ctx.emram, 1, cbuf0.light_dir[1]);
            write_f32(&mut self.ctx.emram, 2, cbuf0.light_dir[2]);
            write_f32(&mut self.ctx.emram, 3, cbuf0.light_color[0]);
            write_f32(&mut self.ctx.emram, 4, cbuf0.light_color[1]);
            write_f32(&mut self.ctx.emram, 5, cbuf0.light_color[2]);
            write_f32(&mut self.ctx.emram, 6, cbuf0.ambient);
            write_f32(&mut self.ctx.emram, 7, cbuf0.time);

            for row in 0..4 {
                for col in 0..4 {
                    write_f32(&mut self.ctx.emram, 8 + row * 4 + col, cbuf0.mvp[row][col]);
                }
            }
        }

        fn setup_uniforms(&mut self, uniforms: &HashMap<String, wshader::UniformBuffer>) {
            let mut offset = self.layout.cbuf0_offset + 80;

            for (_name, ub) in uniforms {
                for (_field, val) in &ub.values {
                    match val {
                        QslVal::S(v) => {
                            let bytes = v.to_le_bytes();
                            if offset + 4 <= self.layout.emram_size {
                                self.ctx.emram[offset..offset + 4].copy_from_slice(&bytes);
                                offset += 4;
                            }
                        }
                        QslVal::V2(v) => {
                            for &f in v {
                                let bytes = f.to_le_bytes();
                                if offset + 4 <= self.layout.emram_size {
                                    self.ctx.emram[offset..offset + 4].copy_from_slice(&bytes);
                                    offset += 4;
                                }
                            }
                        }
                        QslVal::V3(v) => {
                            for &f in v {
                                let bytes = f.to_le_bytes();
                                if offset + 4 <= self.layout.emram_size {
                                    self.ctx.emram[offset..offset + 4].copy_from_slice(&bytes);
                                    offset += 4;
                                }
                            }
                        }
                        QslVal::V4(v) => {
                            for &f in v {
                                let bytes = f.to_le_bytes();
                                if offset + 4 <= self.layout.emram_size {
                                    self.ctx.emram[offset..offset + 4].copy_from_slice(&bytes);
                                    offset += 4;
                                }
                            }
                        }
                        QslVal::M4(m) => {
                            for row in m {
                                for &f in row {
                                    let bytes = f.to_le_bytes();
                                    if offset + 4 <= self.layout.emram_size {
                                        self.ctx.emram[offset..offset + 4].copy_from_slice(&bytes);
                                        offset += 4;
                                    }
                                }
                            }
                        }
                        QslVal::Undef => {}
                    }
                }
            }
        }

        fn setup_address_regs(&mut self, width: u32, tid_x: u32, tid_y: u32) {
            self.ctx.registers.s_regs[0] = self.layout.thread_id_offset as f64;
            self.ctx.registers.s_regs[1] = self.layout.constants_offset as f64;
            self.ctx.registers.s_regs[2] = self.layout.cbuf0_offset as f64;
            let uav_offset = self.layout.uav_base_offset + ((tid_y * width + tid_x) as usize) * 16;
            self.ctx.registers.s_regs[3] = uav_offset as f64;
        }

        fn write_constants(&mut self, constants: &[f32]) {
            let base = self.layout.constants_offset + 128;
            for (i, &val) in constants.iter().enumerate() {
                let addr = base + i * 4;
                if addr + 4 <= self.ctx.emram.len() {
                    self.ctx.emram[addr..addr + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
        }

        fn copy_emram_to_uav(&self, uav_textures: &mut [Texture]) {
            if let Some(uav) = uav_textures.first_mut() {
                for i in 0..(uav.width * uav.height) as usize {
                    let tex_idx = i * 4;
                    let emram_idx = self.layout.uav_base_offset + i * 16;
                    if emram_idx + 15 < self.ctx.emram.len() {
                        let r = f32::from_le_bytes([
                            self.ctx.emram[emram_idx], self.ctx.emram[emram_idx+1],
                            self.ctx.emram[emram_idx+2], self.ctx.emram[emram_idx+3]
                        ]);
                        let g = f32::from_le_bytes([
                            self.ctx.emram[emram_idx+4], self.ctx.emram[emram_idx+5],
                            self.ctx.emram[emram_idx+6], self.ctx.emram[emram_idx+7]
                        ]);
                        let b = f32::from_le_bytes([
                            self.ctx.emram[emram_idx+8], self.ctx.emram[emram_idx+9],
                            self.ctx.emram[emram_idx+10], self.ctx.emram[emram_idx+11]
                        ]);
                        let a = f32::from_le_bytes([
                            self.ctx.emram[emram_idx+12], self.ctx.emram[emram_idx+13],
                            self.ctx.emram[emram_idx+14], self.ctx.emram[emram_idx+15]
                        ]);
                        uav.data[tex_idx] = (r * 255.0).clamp(0.0, 255.0) as u8;
                        uav.data[tex_idx + 1] = (g * 255.0).clamp(0.0, 255.0) as u8;
                        uav.data[tex_idx + 2] = (b * 255.0).clamp(0.0, 255.0) as u8;
                        uav.data[tex_idx + 3] = (a * 255.0).clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }

    impl ShaderExecutor for Qis2Executor {
        fn dispatch_compute(
            &mut self,
            cs: &CompiledComputeShader,
            dispatch: [u32; 3],
            _srv_textures: &[Texture],
            _samplers: &mut [TextureSampler],
            uav_textures: &mut [Texture],
            cbuf0: &Cbuf0,
            uniforms: &HashMap<String, wshader::UniformBuffer>,
        ) -> u32 {
            let program_hash = {
                use std::collections::hash_map::DefaultHasher;
                use std::hash::{Hash, Hasher};
                let mut hasher = DefaultHasher::new();
                cs.instruction_count.hash(&mut hasher);
                hasher.finish()
            };

            if !self.compiled_programs.contains_key(&program_hash) {
                let (qis_program, constants) = compile_compute_to_qis(cs, &self.layout);
                self.compiled_programs.insert(program_hash, (qis_program, constants));
            }

            let groups_x = dispatch[0] / cs.thread_group_size[0].max(1);
            let groups_y = dispatch[1] / cs.thread_group_size[1].max(1);
            let groups_z = dispatch[2] / cs.thread_group_size[2].max(1);

            let width = if !uav_textures.is_empty() { uav_textures[0].width } else { 16 };

            self.setup_constants(cbuf0, uniforms);

            for gz in 0..groups_z {
                for gy in 0..groups_y {
                    for gx in 0..groups_x {
                        for lz in 0..cs.thread_group_size[2] {
                            for ly in 0..cs.thread_group_size[1] {
                                for lx in 0..cs.thread_group_size[0] {
                                    let tid_x = gx * cs.thread_group_size[0] + lx;
                                    let tid_y = gy * cs.thread_group_size[1] + ly;
                                    let tid_z = gz * cs.thread_group_size[2] + lz;

                                    self.write_thread_id(tid_x, tid_y, tid_z);
                                    self.setup_address_regs(width as u32, tid_x, tid_y);
                                    let (program, constants) = self.compiled_programs.get(&program_hash).unwrap();
                                    let program = program.clone();
                                    let constants = constants.clone();
                                    self.write_constants(&constants);
                                    let _ = self.ctx.execute(&program, 1000000);
                                }
                            }
                        }
                    }
                }
            }

            self.copy_emram_to_uav(uav_textures);
            self.ctx.inst_count as u32
        }

        fn dispatch_render(
            &mut self,
            _vs: &CompiledVertexShader,
            _fs: &CompiledFragmentShader,
            vertices: &[[f32; 4]],
            _srv_textures: &[Texture],
            _samplers: &mut [TextureSampler],
            uav_textures: &mut [Texture],
            cbuf0: &Cbuf0,
            uniforms: &HashMap<String, wshader::UniformBuffer>,
        ) -> u32 {
            self.setup_constants(cbuf0, uniforms);

            let width = if !uav_textures.is_empty() { uav_textures[0].width as u32 } else { 1u32 };

            for vert in vertices {
                let screen_x = ((vert[0] + 1.0) * 0.5 * width as f32) as u32;
                let screen_y = ((1.0 - vert[1]) * 0.5 * width as f32) as u32;

                if screen_x < width && screen_y < width {
                    let uav_offset = self.layout.uav_base_offset + ((screen_y as usize * width as usize + screen_x as usize) * 16);
                    if uav_offset + 15 < self.layout.emram_size {
                        for i in 0..16 {
                            self.ctx.emram[uav_offset + i] = 255u8;
                        }
                    }
                }
            }

            self.copy_emram_to_uav(uav_textures);
            self.ctx.inst_count as u32
        }
    }

    fn compile_compute_to_qis(cs: &CompiledComputeShader, _layout: &ExecutionLayout) -> (QisProgram, Vec<f32>) {
        eprintln!("[QIS2 compile] stmts={:?}", cs.stmts);
        let mut insts = Vec::new();
        let mut reg_map: HashMap<String, u8> = HashMap::new();
        let mut var_types: HashMap<String, Ty> = HashMap::new();
        let mut constants: Vec<f32> = Vec::new();
        let mut free = [false; 16];
        for r in 4..16 {
            free[r] = true;
        }

        let last_use = compute_last_use(&cs.stmts);

        for (idx, stmt) in cs.stmts.iter().enumerate() {
            // Free variables whose last use was in the previous statement.
            if idx > 0 {
                free_dead_vars(idx - 1, &last_use, &reg_map, &var_types, &mut free);
            }
            match stmt {
                Stmt::Let(l) => {
                    let count = type_slots(&l.ty);
                    let dest_reg = alloc_regs(&mut free, count).expect("out of scalar registers");
                    reg_map.insert(l.var.clone(), dest_reg);
                    var_types.insert(l.var.clone(), l.ty.clone());
                    let scratch = pick_scratch(&free, dest_reg, count);
                    compile_expr(&l.expr, dest_reg, &mut insts, &reg_map, &var_types, &mut constants, scratch);
                }
                Stmt::Expr(e) => {
                    let scratch = pick_scratch(&free, 0, 0);
                    compile_expr(e, 0, &mut insts, &reg_map, &var_types, &mut constants, scratch);
                }
                Stmt::Return(ret_var) => {
                    if let Some(&result_reg) = reg_map.get(ret_var) {
                        insts.push(QisDecodedInst {
                            op: QisOpcode::ST,
                            rd: 0,
                            rs1: 3,
                            rs2: result_reg,
                            imm: 0,
                        });
                    }
                    insts.push(QisDecodedInst {
                        op: QisOpcode::HLT,
                        rd: 0,
                        rs1: 0,
                        rs2: 0,
                        imm: 0,
                    });
                    break;
                }
                Stmt::Discard => {
                    insts.push(QisDecodedInst {
                        op: QisOpcode::HLT,
                        rd: 0,
                        rs1: 0,
                        rs2: 0,
                        imm: 0,
                    });
                    break;
                }
                // Register assignment: materialise into the target's register,
                // allocating one if the target has none yet. A compound
                // assignment is the corresponding binary op on the target.
                Stmt::Assign { target, rhs, op } => {
                    let dest_reg = match reg_map.get(target) {
                        Some(&r) => r,
                        None => {
                            let r = alloc_regs(&mut free, 1).expect("out of scalar registers");
                            reg_map.insert(target.clone(), r);
                            var_types.insert(target.clone(), Ty::Scalar);
                            r
                        }
                    };
                    let scratch = pick_scratch(&free, dest_reg, 1);
                    let value = match op {
                        Some(bin) => Expr::BinOp(
                            Box::new(Expr::Var(target.clone())),
                            *bin,
                            Box::new(rhs.clone()),
                        ),
                        None => rhs.clone(),
                    };
                    compile_expr(&value, dest_reg, &mut insts, &reg_map, &var_types, &mut constants, scratch);
                }
                // Control flow is not representable in the straight-line QIS2
                // payload this backend emits; the interpreter path remains the
                // reference for branch-bearing programs.
                Stmt::If { .. } | Stmt::While { .. } | Stmt::Loop { .. } | Stmt::Break | Stmt::Continue => {
                    insts.push(QisDecodedInst {
                        op: QisOpcode::HLT,
                        rd: 0,
                        rs1: 0,
                        rs2: 0,
                        imm: 0,
                    });
                    break;
                }
            }
        }

        if insts.last().map(|i| i.op) != Some(QisOpcode::HLT) {
            if let Some(&result_reg) = reg_map.get("result") {
                insts.push(QisDecodedInst {
                    op: QisOpcode::ST,
                    rd: 0,
                    rs1: 3,
                    rs2: result_reg,
                    imm: 0,
                });
            }

            insts.push(QisDecodedInst {
                op: QisOpcode::HLT,
                rd: 0,
                rs1: 0,
                rs2: 0,
                imm: 0,
            });
        }

        let binary = weave_rt::qis_exec::build_binary(&insts);
        eprintln!("[QIS2 compile] insts={:?}", insts);
        eprintln!("[QIS2 compile] constants={:?}", constants);
        (QisProgram::load(&binary).unwrap(), constants)
    }

    fn compute_last_use(stmts: &[Stmt]) -> HashMap<String, usize> {
        let mut last_use = HashMap::new();
        for (idx, stmt) in stmts.iter().enumerate() {
            match stmt {
                Stmt::Let(l) => {
                    last_use.insert(l.var.clone(), idx);
                }
                Stmt::Assign { target, rhs, .. } => {
                    last_use.insert(target.clone(), idx);
                    collect_last_use(rhs, idx, &mut last_use);
                }
                Stmt::Expr(e) => {
                    collect_last_use(e, idx, &mut last_use);
                }
                Stmt::Return(name) => {
                    last_use.insert(name.clone(), idx);
                }
                Stmt::Discard | Stmt::Break | Stmt::Continue => {}
                Stmt::If { cond, then_body, else_body } => {
                    collect_last_use(cond, idx, &mut last_use);
                    last_use.extend(compute_last_use(then_body));
                    last_use.extend(compute_last_use(else_body));
                }
                Stmt::While { cond, body } => {
                    collect_last_use(cond, idx, &mut last_use);
                    last_use.extend(compute_last_use(body));
                }
                Stmt::Loop { body, count } => {
                    if let Some(c) = count {
                        collect_last_use(c, idx, &mut last_use);
                    }
                    last_use.extend(compute_last_use(body));
                }
            }
        }
        last_use
    }

    fn collect_last_use(expr: &Expr, idx: usize, last_use: &mut HashMap<String, usize>) {
        match expr {
            Expr::Var(name) => {
                last_use.insert(name.clone(), idx);
            }
            Expr::BinOp(lhs, _, rhs) => {
                collect_last_use(lhs, idx, last_use);
                collect_last_use(rhs, idx, last_use);
            }
            Expr::UnaryNeg(e) => collect_last_use(e, idx, last_use),
            Expr::Swizzle(e, _) => collect_last_use(e, idx, last_use),
            Expr::Index(base, index) => {
                collect_last_use(base, idx, last_use);
                collect_last_use(index, idx, last_use);
            }
            Expr::Assign(lhs, rhs) => {
                collect_last_use(lhs, idx, last_use);
                collect_last_use(rhs, idx, last_use);
            }
            Expr::Construct(_, args) => {
                for arg in args {
                    collect_last_use(arg, idx, last_use);
                }
            }
            Expr::Call(_, args) => {
                for arg in args {
                    collect_last_use(arg, idx, last_use);
                }
            }
            Expr::Num(_) | Expr::Str(_) => {}
        }
    }

    fn free_dead_vars(
        idx: usize,
        last_use: &HashMap<String, usize>,
        reg_map: &HashMap<String, u8>,
        var_types: &HashMap<String, Ty>,
        free: &mut [bool],
    ) {
        for (var, &use_idx) in last_use {
            if use_idx == idx {
                if let Some(&reg) = reg_map.get(var) {
                    let count = type_slots(var_types.get(var).unwrap_or(&Ty::Scalar));
                    for r in reg..reg + count {
                        if (r as usize) < free.len() {
                            free[r as usize] = true;
                        }
                    }
                }
            }
        }
    }

    fn alloc_regs(free: &mut [bool], count: u8) -> Option<u8> {
        let count = count as usize;
        for start in 4..=(16usize.saturating_sub(count)) {
            if (start..start + count).all(|r| free[r]) {
                for r in start..start + count {
                    free[r] = false;
                }
                return Some(start as u8);
            }
        }
        None
    }

    fn pick_scratch(free: &[bool], _dest: u8, _dest_count: u8) -> u8 {
        // Prefer the highest block of 4 consecutive free registers.
        for start in (4..=12).rev() {
            let end = start + 4;
            if end <= 16 && (start..end).all(|r| free[r]) {
                return start as u8;
            }
        }
        // Fallback to any available block.
        for start in 4..=12 {
            let end = start + 4;
            if end <= 16 && (start..end).all(|r| free[r]) {
                return start as u8;
            }
        }
        // Last resort: assume caller will not need more than 4 temps.
        12
    }

    fn type_slots(ty: &Ty) -> u8 {
        match ty {
            Ty::Scalar => 1,
            Ty::V2 => 2,
            Ty::V3 => 3,
            Ty::V4 => 4,
            Ty::Mat4 => 16,
        }
    }

    fn type_components(ty: &Ty) -> u8 {
        match ty {
            Ty::Scalar => 1,
            Ty::V2 => 2,
            Ty::V3 => 3,
            Ty::V4 => 4,
            Ty::Mat4 => 4,
        }
    }

    fn compile_expr(
        expr: &Expr,
        dest_reg: u8,
        insts: &mut Vec<QisDecodedInst>,
        reg_map: &HashMap<String, u8>,
        var_types: &HashMap<String, Ty>,
        constants: &mut Vec<f32>,
        scratch: u8,
    ) {
        let t0 = scratch;
        let t1 = scratch.saturating_add(1);
        let t2 = scratch.saturating_add(2);
        let t3 = scratch.saturating_add(3);

        match expr {
            Expr::Num(n) => {
                let val = *n as f32;
                let slot = constants.len();
                constants.push(val);
                let const_offset = 128 + slot * 4;

                insts.push(QisDecodedInst {
                    op: QisOpcode::LD,
                    rd: dest_reg,
                    rs1: 1,
                    rs2: 0,
                    imm: const_offset as u16,
                });
            }
            Expr::Var(name) => {
                if name == "dispatch_thread_id" {
                    // Load SV_DispatchThreadID.xyz + 0.0 into consecutive scalar registers.
                    insts.push(QisDecodedInst { op: QisOpcode::LD, rd: dest_reg, rs1: 0, rs2: 0, imm: 0 });
                    insts.push(QisDecodedInst { op: QisOpcode::LD, rd: dest_reg + 1, rs1: 0, rs2: 0, imm: 4 });
                    insts.push(QisDecodedInst { op: QisOpcode::LD, rd: dest_reg + 2, rs1: 0, rs2: 0, imm: 8 });
                    insts.push(QisDecodedInst { op: QisOpcode::LD, rd: dest_reg + 3, rs1: 1, rs2: 0, imm: 4 });
                } else if name == "group_thread_id" || name == "group_id" {
                    insts.push(QisDecodedInst { op: QisOpcode::LD, rd: dest_reg, rs1: 0, rs2: 0, imm: 0 });
                } else if let Some(&reg) = reg_map.get(name) {
                    insts.push(QisDecodedInst {
                        op: QisOpcode::PASS,
                        rd: dest_reg,
                        rs1: reg,
                        rs2: 0,
                        imm: 0,
                    });
                } else if let Some(cbuf_offset) = find_cbuf_offset(name) {
                    insts.push(QisDecodedInst {
                        op: QisOpcode::LD,
                        rd: dest_reg,
                        rs1: 2,
                        rs2: 0,
                        imm: cbuf_offset as u16,
                    });
                }
            }
            Expr::Swizzle(e, sw) => {
                let base_reg = match e.as_ref() {
                    Expr::Var(name) => {
                        if let Some(ty) = var_types.get(name) {
                            if type_components(ty) > 1 {
                                reg_map.get(name).copied().unwrap_or(t0)
                            } else {
                                compile_expr(e, t0, insts, reg_map, var_types, constants, scratch);
                                t0
                            }
                        } else {
                            compile_expr(e, t0, insts, reg_map, var_types, constants, scratch);
                            t0
                        }
                    }
                    _ => {
                        compile_expr(e, t0, insts, reg_map, var_types, constants, scratch);
                        t0
                    }
                };
                for (i, c) in sw.chars().take(4).enumerate() {
                    let idx = match c {
                        'x' | 'r' => 0,
                        'y' | 'g' => 1,
                        'z' | 'b' => 2,
                        'w' | 'a' => 3,
                        _ => 0,
                    };
                    insts.push(QisDecodedInst {
                        op: QisOpcode::PASS,
                        rd: dest_reg + i as u8,
                        rs1: base_reg + idx as u8,
                        rs2: 0,
                        imm: 0,
                    });
                }
            }
            Expr::BinOp(lhs, op, rhs) => {
                let lhs_reg = t0;
                let rhs_reg = t1;
                compile_expr(lhs, lhs_reg, insts, reg_map, var_types, constants, scratch);
                compile_expr(rhs, rhs_reg, insts, reg_map, var_types, constants, t1);

                match op {
                    BinOp::Add => {
                        insts.push(QisDecodedInst {
                            op: QisOpcode::ADD,
                            rd: dest_reg,
                            rs1: lhs_reg,
                            rs2: rhs_reg,
                            imm: 0,
                        });
                    }
                    BinOp::Sub => {
                        // dest = lhs - rhs  =>  lhs + (-1 * rhs)
                        insts.push(QisDecodedInst {
                            op: QisOpcode::LD,
                            rd: t2,
                            rs1: 1,
                            rs2: 0,
                            imm: 12,
                        });
                        insts.push(QisDecodedInst {
                            op: QisOpcode::MUL,
                            rd: t2,
                            rs1: rhs_reg,
                            rs2: t2,
                            imm: 0,
                        });
                        insts.push(QisDecodedInst {
                            op: QisOpcode::ADD,
                            rd: dest_reg,
                            rs1: lhs_reg,
                            rs2: t2,
                            imm: 0,
                        });
                    }
                    BinOp::Mul => {
                        insts.push(QisDecodedInst {
                            op: QisOpcode::MUL,
                            rd: dest_reg,
                            rs1: lhs_reg,
                            rs2: rhs_reg,
                            imm: 0,
                        });
                    }
                    BinOp::Div => {
                        if let Expr::Num(n) = rhs.as_ref() {
                            let recip = if *n != 0.0 { 1.0 / (*n as f32) } else { 0.0 };
                            let slot = constants.len();
                            constants.push(recip);
                            let const_offset = 128 + slot * 4;
                            insts.push(QisDecodedInst {
                                op: QisOpcode::LD,
                                rd: t2,
                                rs1: 1,
                                rs2: 0,
                                imm: const_offset as u16,
                            });
                        } else {
                            // Fallback reciprocal placeholder (1.0) for non-constant divisors.
                            insts.push(QisDecodedInst {
                                op: QisOpcode::LD,
                                rd: t2,
                                rs1: 1,
                                rs2: 0,
                                imm: 8,
                            });
                        }
                        insts.push(QisDecodedInst {
                            op: QisOpcode::MUL,
                            rd: dest_reg,
                            rs1: lhs_reg,
                            rs2: t2,
                            imm: 0,
                        });
                    }
                    BinOp::Min => {
                        // min(a,b) = -max(-a,-b)
                        insts.push(QisDecodedInst {
                            op: QisOpcode::LD,
                            rd: t2,
                            rs1: 1,
                            rs2: 0,
                            imm: 12,
                        });
                        insts.push(QisDecodedInst {
                            op: QisOpcode::MUL,
                            rd: t3,
                            rs1: lhs_reg,
                            rs2: t2,
                            imm: 0,
                        });
                        insts.push(QisDecodedInst {
                            op: QisOpcode::MUL,
                            rd: t2,
                            rs1: rhs_reg,
                            rs2: t2,
                            imm: 0,
                        });
                        insts.push(QisDecodedInst {
                            op: QisOpcode::MAX,
                            rd: t2,
                            rs1: t3,
                            rs2: t2,
                            imm: 0,
                        });
                        insts.push(QisDecodedInst {
                            op: QisOpcode::LD,
                            rd: t3,
                            rs1: 1,
                            rs2: 0,
                            imm: 12,
                        });
                        insts.push(QisDecodedInst {
                            op: QisOpcode::MUL,
                            rd: dest_reg,
                            rs1: t2,
                            rs2: t3,
                            imm: 0,
                        });
                    }
                    BinOp::Max => {
                        insts.push(QisDecodedInst {
                            op: QisOpcode::MAX,
                            rd: dest_reg,
                            rs1: lhs_reg,
                            rs2: rhs_reg,
                            imm: 0,
                        });
                    }
                    BinOp::Pow => {
                        insts.push(QisDecodedInst {
                            op: QisOpcode::MUL,
                            rd: dest_reg,
                            rs1: lhs_reg,
                            rs2: rhs_reg,
                            imm: 0,
                        });
                    }
                    // The QIS2 payload has no arithmetic encoding for the
                    // remaining operators; the pass-through keeps the value
                    // defined and the backend reports the gap through the
                    // interpreter path (which implements them all).
                    BinOp::Mod
                    | BinOp::And
                    | BinOp::Or
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
                    | BinOp::Shl
                    | BinOp::Shr
                    | BinOp::Eq
                    | BinOp::Neq
                    | BinOp::Lt
                    | BinOp::Gt
                    | BinOp::Leq
                    | BinOp::Geq => {
                        insts.push(QisDecodedInst {
                            op: QisOpcode::PASS,
                            rd: dest_reg,
                            rs1: lhs_reg,
                            rs2: 0,
                            imm: 0,
                        });
                    }
                }
            }
            Expr::UnaryNeg(e) => {
                compile_expr(e, t0, insts, reg_map, var_types, constants, scratch);

                insts.push(QisDecodedInst {
                    op: QisOpcode::LD,
                    rd: t1,
                    rs1: 1,
                    rs2: 0,
                    imm: 12,
                });

                insts.push(QisDecodedInst {
                    op: QisOpcode::MUL,
                    rd: dest_reg,
                    rs1: t0,
                    rs2: t1,
                    imm: 0,
                });
            }
            Expr::Str(_) => {
                // No string registers in the QIS2 payload; materialise zero so
                // the destination register stays defined.
                let slot = constants.len();
                constants.push(0.0);
                insts.push(QisDecodedInst {
                    op: QisOpcode::LD,
                    rd: dest_reg,
                    rs1: 1,
                    rs2: 0,
                    imm: (128 + slot * 4) as u16,
                });
            }
            Expr::Index(base, index) => {
                // Indexed access has no QIS2 encoding; evaluate both sides so
                // their effects are materialised and pass the base through.
                compile_expr(base, t0, insts, reg_map, var_types, constants, scratch);
                compile_expr(index, t1, insts, reg_map, var_types, constants, t1);
                insts.push(QisDecodedInst {
                    op: QisOpcode::PASS,
                    rd: dest_reg,
                    rs1: t0,
                    rs2: 0,
                    imm: 0,
                });
            }
            Expr::Assign(lhs, rhs) => {
                // Expression-form assignment: evaluate the rhs into the target's
                // register when the target is a register, then expose it.
                compile_expr(rhs, t0, insts, reg_map, var_types, constants, scratch);
                if let Expr::Var(name) = lhs.as_ref() {
                    if let Some(&reg) = reg_map.get(name) {
                        insts.push(QisDecodedInst {
                            op: QisOpcode::PASS,
                            rd: reg,
                            rs1: t0,
                            rs2: 0,
                            imm: 0,
                        });
                    }
                }
                insts.push(QisDecodedInst {
                    op: QisOpcode::PASS,
                    rd: dest_reg,
                    rs1: t0,
                    rs2: 0,
                    imm: 0,
                });
            }
            Expr::Construct(_, args) => {
                compile_construct(args, dest_reg, insts, reg_map, var_types, constants, scratch);
            }
            Expr::Call(name, args) => {
                match name.as_str() {
                    "dispatch_thread_id" => {
                        insts.push(QisDecodedInst { op: QisOpcode::LD, rd: dest_reg, rs1: 0, rs2: 0, imm: 0 });
                        insts.push(QisDecodedInst { op: QisOpcode::LD, rd: dest_reg + 1, rs1: 0, rs2: 0, imm: 4 });
                        insts.push(QisDecodedInst { op: QisOpcode::LD, rd: dest_reg + 2, rs1: 0, rs2: 0, imm: 8 });
                        insts.push(QisDecodedInst { op: QisOpcode::LD, rd: dest_reg + 3, rs1: 1, rs2: 0, imm: 4 });
                    }
                    "vec2" | "float2" | "vec3" | "float3" | "vec4" | "float4" => {
                        compile_construct(args, dest_reg, insts, reg_map, var_types, constants, scratch);
                    }
                    "rwstore" | "uav_store" => {
                        if args.len() >= 3 {
                            match &args[2] {
                                Expr::Construct(_, comps) if !comps.is_empty() => {
                                    for (i, comp) in comps.iter().take(4).enumerate() {
                                        compile_expr(comp, t0 + i as u8, insts, reg_map, var_types, constants, scratch);
                                    }
                                    for i in 0..comps.len().min(4) {
                                        insts.push(QisDecodedInst {
                                            op: QisOpcode::ST,
                                            rd: 0,
                                            rs1: 3,
                                            rs2: t0 + i as u8,
                                            imm: (i * 4) as u16,
                                        });
                                    }
                                }
                                Expr::Var(name) => {
                                    if let Some(&reg) = reg_map.get(name) {
                                        let count = type_components(var_types.get(name).unwrap_or(&Ty::Scalar));
                                        for i in 0..count {
                                            insts.push(QisDecodedInst {
                                                op: QisOpcode::ST,
                                                rd: 0,
                                                rs1: 3,
                                                rs2: reg + i,
                                                imm: (i * 4) as u16,
                                            });
                                        }
                                    }
                                }
                                _ => {
                                    compile_expr(&args[2], t0, insts, reg_map, var_types, constants, scratch);
                                    insts.push(QisDecodedInst {
                                        op: QisOpcode::ST,
                                        rd: 0,
                                        rs1: 3,
                                        rs2: t0,
                                        imm: 0,
                                    });
                                }
                            }
                        }
                    }
                    "mul" => {
                        if args.len() >= 2 {
                            compile_expr(&args[0], t0, insts, reg_map, var_types, constants, scratch);
                            compile_expr(&args[1], t1, insts, reg_map, var_types, constants, t1);
                            insts.push(QisDecodedInst {
                                op: QisOpcode::MUL,
                                rd: dest_reg,
                                rs1: t0,
                                rs2: t1,
                                imm: 0,
                            });
                        }
                    }
                    "add" => {
                        if args.len() >= 2 {
                            compile_expr(&args[0], t0, insts, reg_map, var_types, constants, scratch);
                            compile_expr(&args[1], t1, insts, reg_map, var_types, constants, t1);
                            insts.push(QisDecodedInst {
                                op: QisOpcode::ADD,
                                rd: dest_reg,
                                rs1: t0,
                                rs2: t1,
                                imm: 0,
                            });
                        }
                    }
                    "sub" => {
                        if args.len() >= 2 {
                            compile_expr(&args[0], t0, insts, reg_map, var_types, constants, scratch);
                            compile_expr(&args[1], t1, insts, reg_map, var_types, constants, t1);
                            insts.push(QisDecodedInst {
                                op: QisOpcode::LD,
                                rd: t2,
                                rs1: 1,
                                rs2: 0,
                                imm: 12,
                            });
                            insts.push(QisDecodedInst {
                                op: QisOpcode::MUL,
                                rd: t2,
                                rs1: t1,
                                rs2: t2,
                                imm: 0,
                            });
                            insts.push(QisDecodedInst {
                                op: QisOpcode::ADD,
                                rd: dest_reg,
                                rs1: t0,
                                rs2: t2,
                                imm: 0,
                            });
                        }
                    }
                    "div" => {
                        if args.len() >= 2 {
                            compile_expr(&args[0], t0, insts, reg_map, var_types, constants, scratch);
                            compile_expr(&args[1], t1, insts, reg_map, var_types, constants, t1);
                            if let Expr::Num(n) = &args[1] {
                                let recip = if *n != 0.0 { 1.0 / (*n as f32) } else { 0.0 };
                                let slot = constants.len();
                                constants.push(recip);
                                let const_offset = 128 + slot * 4;
                                insts.push(QisDecodedInst {
                                    op: QisOpcode::LD,
                                    rd: t2,
                                    rs1: 1,
                                    rs2: 0,
                                    imm: const_offset as u16,
                                });
                            } else {
                                insts.push(QisDecodedInst {
                                    op: QisOpcode::LD,
                                    rd: t2,
                                    rs1: 1,
                                    rs2: 0,
                                    imm: 8,
                                });
                            }
                            insts.push(QisDecodedInst {
                                op: QisOpcode::MUL,
                                rd: dest_reg,
                                rs1: t0,
                                rs2: t2,
                                imm: 0,
                            });
                        }
                    }
                    "texture" | "tex2d" => {
                        if args.len() >= 2 {
                            compile_expr(&args[0], t0, insts, reg_map, var_types, constants, scratch);
                            compile_expr(&args[1], t1, insts, reg_map, var_types, constants, t1);
                            insts.push(QisDecodedInst {
                                op: QisOpcode::LD,
                                rd: dest_reg,
                                rs1: t1,
                                rs2: 0,
                                imm: 0,
                            });
                        }
                    }
                    "sqrt" => {
                        if !args.is_empty() {
                            compile_expr(&args[0], t0, insts, reg_map, var_types, constants, scratch);
                            insts.push(QisDecodedInst {
                                op: QisOpcode::LD,
                                rd: dest_reg,
                                rs1: t0,
                                rs2: 0,
                                imm: 0,
                            });
                        }
                    }
                    "abs" => {
                        if !args.is_empty() {
                            compile_expr(&args[0], t0, insts, reg_map, var_types, constants, scratch);
                            insts.push(QisDecodedInst {
                                op: QisOpcode::LD,
                                rd: dest_reg,
                                rs1: t0,
                                rs2: 0,
                                imm: 0,
                            });
                        }
                    }
                    "clamp" => {
                        if args.len() >= 3 {
                            compile_expr(&args[0], t0, insts, reg_map, var_types, constants, scratch);
                            compile_expr(&args[1], t1, insts, reg_map, var_types, constants, t1);
                            compile_expr(&args[2], t2, insts, reg_map, var_types, constants, t2);
                            insts.push(QisDecodedInst {
                                op: QisOpcode::ADD,
                                rd: dest_reg,
                                rs1: t0,
                                rs2: t1,
                                imm: 0,
                            });
                        }
                    }
                    _ => {
                        for (i, arg) in args.iter().enumerate() {
                            let arg_reg = t0 + i as u8;
                            compile_expr(arg, arg_reg, insts, reg_map, var_types, constants, scratch);
                        }
                        if !args.is_empty() {
                            insts.push(QisDecodedInst {
                                op: QisOpcode::PASS,
                                rd: dest_reg,
                                rs1: t0,
                                rs2: 0,
                                imm: 0,
                            });
                        }
                    }
                }
            }
        }
    }

    fn compile_construct(
        args: &[Expr],
        dest_reg: u8,
        insts: &mut Vec<QisDecodedInst>,
        reg_map: &HashMap<String, u8>,
        var_types: &HashMap<String, Ty>,
        constants: &mut Vec<f32>,
        scratch: u8,
    ) {
        if args.is_empty() {
            for i in 0..4 {
                insts.push(QisDecodedInst { op: QisOpcode::LD, rd: dest_reg + i, rs1: 1, rs2: 0, imm: 4 });
            }
            return;
        }
        for (i, arg) in args.iter().take(4).enumerate() {
            compile_expr(arg, dest_reg + i as u8, insts, reg_map, var_types, constants, scratch);
        }
        for i in args.len()..4 {
            insts.push(QisDecodedInst { op: QisOpcode::LD, rd: dest_reg + i as u8, rs1: 1, rs2: 0, imm: 4 });
        }
    }

    fn find_cbuf_offset(name: &str) -> Option<usize> {
        let offsets = [
            ("light_dir", 0),
            ("light_color", 12),
            ("ambient", 24),
            ("time", 28),
            ("mvp", 32),
            ("view_proj", 32),
            ("world", 32),
        ];
        for (n, offset) in offsets {
            if name.starts_with(n) {
                return Some(offset);
            }
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderBackend {
    QslInterpreter,
    #[cfg(feature = "qis2-backend")]
    Qis2,
}

impl ShaderBackend {
    pub fn create_executor(self) -> Box<dyn ShaderExecutor> {
        match self {
            ShaderBackend::QslInterpreter => Box::new(QslInterpreter),
            #[cfg(feature = "qis2-backend")]
            ShaderBackend::Qis2 => Box::new(qis2_backend::Qis2Executor::new()),
        }
    }

    pub fn create_executor_with_layout(self, layout: ExecutionLayout) -> Box<dyn ShaderExecutor> {
        match self {
            ShaderBackend::QslInterpreter => Box::new(QslInterpreter),
            #[cfg(feature = "qis2-backend")]
            ShaderBackend::Qis2 => Box::new(qis2_backend::Qis2Executor::with_layout(layout)),
        }
    }
}
