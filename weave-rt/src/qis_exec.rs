use crate::{Result, WeaveRtError};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
#[allow(non_camel_case_types)]
pub enum QisOpcode {
    // QOP 量子运算 (0x0x)
    QQ = 0x00,
    QFT = 0x04,
    QWT = 0x08,
    QENT = 0x0C,
    // WOP 波算子 (0x1x)
    WCONV = 0x10,
    WATT = 0x14,
    WPOOL = 0x18,
    WNORM = 0x1C,
    // MOP 矩阵/MoE (0x2x)
    MSP = 0x20,
    MRT = 0x24,
    MAC = 0x28,
    MMA = 0x2C,
    // TOP 熵隧穿 (0x3x)
    TTC = 0x30,
    TTM = 0x34,
    TTQ = 0x38,
    // POP 光子-操作 (0x4x)
    POP_POE = 0x40,
    POP_PTR = 0x44,
    POP_PQC = 0x48,
    // EMQ 电磁-量子 (0x5x)
    EMQ_RABI = 0x50,
    EMQ_CPMG = 0x54,
    // BRH 分支/跳转 (0x6x)
    BEQ = 0x60,
    BNE = 0x64,
    JMP = 0x68,
    JAL = 0x6C,
    // LSU 加载/存储 (0x7x)
    LD = 0x70,
    ST = 0x74,
    // SCALAR 标量 ALU (0x9x) — v3.1 新增, 与 RTL 统一
    PASS = 0x90,
    ADD = 0x94,
    MUL = 0x98,
    MAX = 0x9C,
    // SYS 系统 (0xFx)
    BARRIER = 0xF0,
    NOP = 0xF1,
    HLT = 0xFF,
}

impl QisOpcode {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x00 => Some(QisOpcode::QQ),
            0x04 => Some(QisOpcode::QFT),
            0x08 => Some(QisOpcode::QWT),
            0x0C => Some(QisOpcode::QENT),
            0x10 => Some(QisOpcode::WCONV),
            0x14 => Some(QisOpcode::WATT),
            0x18 => Some(QisOpcode::WPOOL),
            0x1C => Some(QisOpcode::WNORM),
            0x20 => Some(QisOpcode::MSP),
            0x24 => Some(QisOpcode::MRT),
            0x28 => Some(QisOpcode::MAC),
            0x2C => Some(QisOpcode::MMA),
            0x30 => Some(QisOpcode::TTC),
            0x34 => Some(QisOpcode::TTM),
            0x38 => Some(QisOpcode::TTQ),
            0x40 => Some(QisOpcode::POP_POE),
            0x44 => Some(QisOpcode::POP_PTR),
            0x48 => Some(QisOpcode::POP_PQC),
            0x50 => Some(QisOpcode::EMQ_RABI),
            0x54 => Some(QisOpcode::EMQ_CPMG),
            0x60 => Some(QisOpcode::BEQ),
            0x64 => Some(QisOpcode::BNE),
            0x68 => Some(QisOpcode::JMP),
            0x6C => Some(QisOpcode::JAL),
            0x70 => Some(QisOpcode::LD),
            0x74 => Some(QisOpcode::ST),
            0x90 => Some(QisOpcode::PASS),
            0x94 => Some(QisOpcode::ADD),
            0x98 => Some(QisOpcode::MUL),
            0x9C => Some(QisOpcode::MAX),
            0xF0 => Some(QisOpcode::BARRIER),
            0xF1 => Some(QisOpcode::NOP),
            0xFF => Some(QisOpcode::HLT),
            _ => None,
        }
    }

    fn name(&self) -> &'static str {
        match self {
            QisOpcode::QQ => "QQ",
            QisOpcode::QFT => "QFT",
            QisOpcode::QWT => "QWT",
            QisOpcode::QENT => "QENT",
            QisOpcode::WCONV => "WCONV",
            QisOpcode::WATT => "WATT",
            QisOpcode::WPOOL => "WPOOL",
            QisOpcode::WNORM => "WNORM",
            QisOpcode::MSP => "MSP",
            QisOpcode::MRT => "MRT",
            QisOpcode::MAC => "MAC",
            QisOpcode::MMA => "MMA",
            QisOpcode::TTC => "TTC",
            QisOpcode::TTM => "TTM",
            QisOpcode::TTQ => "TTQ",
            QisOpcode::POP_POE => "POP_POE",
            QisOpcode::POP_PTR => "POP_PTR",
            QisOpcode::POP_PQC => "POP_PQC",
            QisOpcode::EMQ_RABI => "EMQ_RABI",
            QisOpcode::EMQ_CPMG => "EMQ_CPMG",
            QisOpcode::BEQ => "BEQ",
            QisOpcode::BNE => "BNE",
            QisOpcode::JMP => "JMP",
            QisOpcode::JAL => "JAL",
            QisOpcode::LD => "LD",
            QisOpcode::ST => "ST",
            QisOpcode::PASS => "PASS",
            QisOpcode::ADD => "ADD",
            QisOpcode::MUL => "MUL",
            QisOpcode::MAX => "MAX",
            QisOpcode::BARRIER => "BARRIER",
            QisOpcode::NOP => "NOP",
            QisOpcode::HLT => "HLT",
        }
    }

    pub fn latency(&self) -> u32 {
        match self {
            QisOpcode::QQ => 3,
            QisOpcode::QFT => 8,
            QisOpcode::QWT => 6,
            QisOpcode::QENT => 2,
            QisOpcode::WCONV => 4,
            QisOpcode::WATT => 8,
            QisOpcode::WPOOL => 3,
            QisOpcode::WNORM => 2,
            QisOpcode::MSP => 5,
            QisOpcode::MRT => 4,
            QisOpcode::MAC => 12,
            QisOpcode::MMA => 16,
            QisOpcode::TTC => 4,
            QisOpcode::TTM => 6,
            QisOpcode::TTQ => 8,
            QisOpcode::POP_POE => 3,
            QisOpcode::POP_PTR => 2,
            QisOpcode::POP_PQC => 4,
            QisOpcode::EMQ_RABI => 5,
            QisOpcode::EMQ_CPMG => 6,
            QisOpcode::BEQ | QisOpcode::BNE | QisOpcode::JMP | QisOpcode::JAL => 1,
            QisOpcode::LD => 2,
            QisOpcode::ST => 1,
            QisOpcode::PASS => 2,
            QisOpcode::ADD => 3,
            QisOpcode::MUL => 3,
            QisOpcode::MAX => 3,
            QisOpcode::BARRIER | QisOpcode::NOP | QisOpcode::HLT => 1,
        }
    }

    pub fn family(&self) -> &'static str {
        match self {
            QisOpcode::LD | QisOpcode::ST => "memory",
            QisOpcode::BEQ | QisOpcode::BNE | QisOpcode::JMP | QisOpcode::JAL => "branch",
            QisOpcode::BARRIER | QisOpcode::NOP | QisOpcode::HLT => "system",
            _ => "scalar",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QisDecodedInst {
    pub op: QisOpcode,
    pub rd: u8,
    pub rs1: u8,
    pub rs2: u8,
    pub imm: u16,
}

#[derive(Debug, Clone)]
pub struct QisProgram {
    pub magic: [u8; 4],
    pub version: u16,
    pub insts: Vec<QisDecodedInst>,
    pub entry_point: u64,
    pub symbols: Vec<Symbol>,
    pub debug_info_offset: u32,
    pub checksum: u32,
}

#[derive(Debug, Clone)]
pub struct Symbol {
    pub name: String,
    pub offset: u32,
    pub kind: SymbolKind,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SymbolKind {
    Function,
    GlobalVar,
    LocalVar,
    Label,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(non_camel_case_types)]
pub enum TextureFmt {
    RGBA8_UNORM,
    RGBA16F,
    RGBA32F,
    BC1,
    BC7,
}

#[derive(Debug, Clone)]
pub struct TextureData {
    pub width: u32,
    pub height: u32,
    pub format: TextureFmt,
    pub pixels: Vec<[f32; 4]>,
}

#[derive(Debug, Clone)]
pub struct RenderTarget {
    pub pixels: Vec<[f32; 4]>,
    pub width: u32,
    pub height: u32,
    pub format: TextureFmt,
}

impl RenderTarget {
    pub fn new(w: u32, h: u32) -> Self {
        Self {
            pixels: vec![[0.0, 0.0, 0.0, 1.0]; (w * h) as usize],
            width: w,
            height: h,
            format: TextureFmt::RGBA32F,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Vertex {
    pub position: [f32; 4],
    pub attributes: HashMap<String, [f32; 4]>,
}

#[derive(Debug, Clone, Default)]
pub struct RasterStats {
    pub pixels_shaded: u32,
    pub triangles_processed: u32,
    pub discard_count: u32,
    pub total_cycles: u64,
}

#[derive(Debug, Clone)]
pub struct RegisterFile {
    pub s_regs: [f64; 16],
    pub v_regs: [[f32; 4]; 32],
    pub m_regs: [[[f32; 4]; 4]; 8],
    pub p_regs: [bool; 4],
    pub pc: u32,
    pub halted: bool,
    pub barriers_hit: u32,
    pub discard: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StepOutcome {
    Continue,
    JumpRel(i32),
    JumpAbs(u32),
    Halt,
    BarrierWait,
    Discard,
}

fn sign_extend_12(value: u16) -> i32 {
    if value >= 0x800 {
        (value as i32) - 4096
    } else {
        value as i32
    }
}

#[derive(Debug, Clone)]
pub struct ExecResult {
    pub cycles: u64,
    pub instructions_executed: u64,
    pub halted: bool,
    pub barriers: u32,
    pub final_regs: [f64; 16],
    pub frame_count: u64,
}

#[derive(Debug, Clone)]
pub struct ThreadState {
    pub v_regs: [[f32; 4]; 32],
    pub s_regs: [f64; 16],
    pub flags: u8,
    pub discarded: bool,
    pub lane_id: u8,
}

impl ThreadState {
    pub fn new(lane_id: u8) -> Self {
        Self {
            v_regs: [[0.0f32; 4]; 32],
            s_regs: [0.0f64; 16],
            flags: 0,
            discarded: false,
            lane_id,
        }
    }
}

#[derive(Debug, Clone)]
pub struct WaveInput {
    pub lane_id: u8,
    pub attributes: HashMap<String, [f32; 4]>,
}

#[derive(Debug, Clone, Default)]
pub struct WaveResult {
    pub outputs: Vec<[f32; 4]>,
    pub discarded_mask: u32,
    pub cycles_executed: u64,
}

#[derive(Debug, Clone)]
pub struct WaveContext {
    pub threads: [ThreadState; 32],
    pub active_mask: u32,
    pub current_pc: u32,
    pub m_regs: [[[f32; 4]; 4]; 8],
    pub emram: Vec<u8>,
}

impl WaveContext {
    pub fn new() -> Self {
        let threads: [ThreadState; 32] = core::array::from_fn(|i| ThreadState::new(i as u8));
        Self {
            threads,
            active_mask: 0xFFFFFFFF,
            current_pc: 0,
            m_regs: [[[0.0; 4]; 4]; 8],
            emram: vec![0u8; 65536],
        }
    }

    pub fn set_mreg(&mut self, reg: u8, value: [[f32; 4]; 4]) {
        if reg < 8 {
            self.m_regs[reg as usize] = value;
        }
    }

    pub fn execute_wave(&mut self, program: &QisProgram, inputs: &[WaveInput]) -> WaveResult {
        for input in inputs {
            if (input.lane_id as usize) < 32 {
                let lane = input.lane_id as usize;
                for (name, val) in &input.attributes {
                    if let Some(idx) = name.strip_prefix("v") {
                        if let Ok(vidx) = idx.parse::<usize>() {
                            if vidx < 32 {
                                self.threads[lane].v_regs[vidx] = *val;
                            }
                        }
                    } else if let Some(idx) = name.strip_prefix("s") {
                        if let Ok(sidx) = idx.parse::<usize>() {
                            if sidx < 16 {
                                self.threads[lane].s_regs[sidx] = val[0] as f64;
                            }
                        }
                    }
                }
            }
        }

        let mut cycles: u64 = 0;
        self.current_pc = 0;
        self.active_mask = 0xFFFFFFFF;

        while self.current_pc < program.insts.len() as u32 && self.active_mask != 0 {
            let pc_idx = self.current_pc as usize;
            let inst = program.insts[pc_idx];
            let m_regs = self.m_regs;

            let emram = &mut self.emram;
            for lane in 0..32 {
                let mask_bit = 1u32 << lane;
                if (self.active_mask & mask_bit) == 0 {
                    continue;
                }
                let discarded = {
                    let thread = &mut self.threads[lane];
                    let outcome = Self::step_thread(thread, &inst, &m_regs, &mut *emram);
                    thread.discarded || matches!(outcome, StepOutcome::Discard)
                };
                if discarded {
                    self.threads[lane].discarded = true;
                    self.active_mask &= !mask_bit;
                }
            }

            cycles += 1;

            match inst.op {
                QisOpcode::BEQ | QisOpcode::BNE => {
                    let lane0 = &self.threads[0];
                    let rs1 = lane0.s_regs[inst.rs1 as usize];
                    let rs2 = lane0.s_regs[inst.rs2 as usize];
                    let taken = if inst.op == QisOpcode::BEQ {
                        (rs1 - rs2).abs() < 1e-10
                    } else {
                        (rs1 - rs2).abs() >= 1e-10
                    };
                    if taken {
                        let rel = sign_extend_12(inst.imm);
                        if rel >= 0 {
                            self.current_pc = self.current_pc.wrapping_add(rel as u32);
                        } else {
                            self.current_pc = self.current_pc.wrapping_sub((-rel) as u32);
                        }
                    } else {
                        self.current_pc += 1;
                    }
                }
                QisOpcode::JMP => {
                    self.current_pc = inst.imm as u32;
                }
                QisOpcode::JAL => {
                    for lane in 0..32 {
                        if (self.active_mask & (1u32 << lane)) != 0 {
                            self.threads[lane].s_regs[inst.rd as usize] = (self.current_pc + 1) as f64;
                        }
                    }
                    self.current_pc = inst.imm as u32;
                }
                QisOpcode::HLT => {
                    break;
                }
                QisOpcode::BARRIER => {
                    self.current_pc += 1;
                    cycles += 10;
                }
                _ => {
                    self.current_pc += 1;
                }
            }
        }

        let mut outputs = Vec::with_capacity(32);
        let mut discarded_mask = 0u32;
        for lane in 0..32 {
            outputs.push(self.threads[lane].v_regs[0]);
            if self.threads[lane].discarded {
                discarded_mask |= 1u32 << lane;
            }
        }

        WaveResult {
            outputs,
            discarded_mask,
            cycles_executed: cycles,
        }
    }

    fn step_thread(thread: &mut ThreadState, inst: &QisDecodedInst, m_regs: &[[[f32; 4]; 4]; 8], emram: &mut [u8]) -> StepOutcome {
        match inst.op {
            QisOpcode::PASS => {
                if inst.rd < 32 && inst.rs1 < 32 {
                    thread.v_regs[inst.rd as usize] = thread.v_regs[inst.rs1 as usize];
                }
                if inst.rd < 16 && inst.rs1 < 16 {
                    thread.s_regs[inst.rd as usize] = thread.s_regs[inst.rs1 as usize];
                }
            }
            QisOpcode::ADD => {
                if inst.rd < 16 && inst.rs1 < 16 && inst.rs2 < 16 {
                    thread.s_regs[inst.rd as usize] = thread.s_regs[inst.rs1 as usize] + thread.s_regs[inst.rs2 as usize];
                }
                if inst.rd < 32 && inst.rs1 < 32 && inst.rs2 < 32 {
                    for i in 0..4 {
                        thread.v_regs[inst.rd as usize][i] = thread.v_regs[inst.rs1 as usize][i] + thread.v_regs[inst.rs2 as usize][i];
                    }
                }
            }
            QisOpcode::MUL => {
                if inst.rd < 16 && inst.rs1 < 16 && inst.rs2 < 16 {
                    thread.s_regs[inst.rd as usize] = thread.s_regs[inst.rs1 as usize] * thread.s_regs[inst.rs2 as usize];
                }
                if inst.rd < 32 && inst.rs1 < 32 && inst.rs2 < 32 {
                    for i in 0..4 {
                        thread.v_regs[inst.rd as usize][i] = thread.v_regs[inst.rs1 as usize][i] * thread.v_regs[inst.rs2 as usize][i];
                    }
                }
            }
            QisOpcode::MAX => {
                if inst.rd < 16 && inst.rs1 < 16 && inst.rs2 < 16 {
                    thread.s_regs[inst.rd as usize] = thread.s_regs[inst.rs1 as usize].max(thread.s_regs[inst.rs2 as usize]);
                }
                if inst.rd < 32 && inst.rs1 < 32 && inst.rs2 < 32 {
                    for i in 0..4 {
                        thread.v_regs[inst.rd as usize][i] = thread.v_regs[inst.rs1 as usize][i].max(thread.v_regs[inst.rs2 as usize][i]);
                    }
                }
            }
            QisOpcode::MAC => {
                if inst.rd < 16 && inst.rs1 < 16 && inst.rs2 < 16 {
                    thread.s_regs[inst.rd as usize] += thread.s_regs[inst.rs1 as usize] * thread.s_regs[inst.rs2 as usize];
                }
                if inst.rd < 32 && inst.rs1 < 32 && inst.rs2 < 32 {
                    for i in 0..4 {
                        thread.v_regs[inst.rd as usize][i] += thread.v_regs[inst.rs1 as usize][i] * thread.v_regs[inst.rs2 as usize][i];
                    }
                }
            }
            QisOpcode::MMA => {
                let rd = inst.rd as usize;
                let rs1 = inst.rs1 as usize;
                let rs2 = inst.rs2 as usize;
                if rd < 8 && rs1 < 8 && rs2 < 8 {
                    let mut accum = [[0.0f32; 4]; 4];
                    for i in 0..4 {
                        for j in 0..4 {
                            for k in 0..4 {
                                accum[i][j] += m_regs[rs1][i][k] * m_regs[rs2][k][j];
                            }
                        }
                    }
                    for i in 0..4 {
                        for j in 0..4 {
                            thread.v_regs[rd * 4 + i][j] = accum[i][j];
                        }
                    }
                }
            }
            QisOpcode::MSP => {
                let rd = inst.rd as usize;
                let rs1 = inst.rs1 as usize;
                if rd < 8 && rs1 < 32 {
                    let v = thread.v_regs[rs1];
                    for i in 0..4 {
                        thread.s_regs[rd * 4 + i] = v[i] as f64;
                    }
                }
            }
            QisOpcode::MRT => {
                let rd = inst.rd as usize;
                let rs1 = inst.rs1 as usize;
                if rd < 32 && rs1 < 8 {
                    for i in 0..4 {
                        thread.v_regs[rd][i] = thread.s_regs[rs1 * 4 + i] as f32;
                    }
                }
            }
            QisOpcode::WATT => {
                let rd = inst.rd as usize;
                let rs1 = inst.rs1 as usize;
                let rs2 = inst.rs2 as usize;
                if rd < 32 && rs1 < 32 && rs2 < 8 {
                    let v = thread.v_regs[rs1];
                    let w = m_regs[rs2];
                    let mut result = [0.0f32; 4];
                    for i in 0..4 {
                        for j in 0..4 {
                            result[i] += v[j] * w[i][j];
                        }
                    }
                    result = apply_gelu(result);
                    thread.v_regs[rd] = result;
                }
            }
            QisOpcode::WNORM => {
                let rd = inst.rd as usize;
                let rs1 = inst.rs1 as usize;
                if rd < 32 && rs1 < 32 {
                    let v = thread.v_regs[rs1];
                    let norm = (v[0].powi(2) + v[1].powi(2) + v[2].powi(2) + v[3].powi(2)).sqrt() + 1e-6;
                    thread.v_regs[rd] = [v[0]/norm, v[1]/norm, v[2]/norm, v[3]/norm];
                }
            }
            QisOpcode::WCONV => {
                let rd = inst.rd as usize;
                let rs1 = inst.rs1 as usize;
                let rs2 = inst.rs2 as usize;
                if rd < 32 && rs1 < 32 && rs2 < 8 {
                    let v = thread.v_regs[rs1];
                    let w = m_regs[rs2];
                    let mut result = [0.0f32; 4];
                    for i in 0..4 {
                        for j in 0..4 {
                            result[i] += v[j] * w[i][j];
                        }
                    }
                    result = apply_sigmoid(result);
                    thread.v_regs[rd] = result;
                }
            }
            QisOpcode::WPOOL => {
                let rd = inst.rd as usize;
                let rs1 = inst.rs1 as usize;
                if rd < 32 && rs1 < 32 {
                    let v = thread.v_regs[rs1];
                    let max_val = v[0].max(v[1]).max(v[2]).max(v[3]);
                    thread.v_regs[rd] = [max_val, max_val, max_val, max_val];
                }
            }
            QisOpcode::TTC => {
                let rd = inst.rd as usize;
                let rs1 = inst.rs1 as usize;
                if rd < 32 && rs1 < 32 {
                    let v = thread.v_regs[rs1];
                    thread.v_regs[rd] = apply_tanh(v);
                }
            }
            QisOpcode::TTM => {
                let rd = inst.rd as usize;
                let rs1 = inst.rs1 as usize;
                if rd < 16 && rs1 < 16 {
                    thread.s_regs[rd] = thread.s_regs[rs1].tanh();
                }
            }
            QisOpcode::TTQ => {
                let rd = inst.rd as usize;
                let rs1 = inst.rs1 as usize;
                if rd < 32 && rs1 < 32 {
                    let v = thread.v_regs[rs1];
                    thread.v_regs[rd] = apply_relu(v);
                }
            }
            QisOpcode::EMQ_RABI => {
                let rd = inst.rd as usize;
                if rd < 32 {
                    let val = inst.imm as f32 / 1024.0;
                    thread.v_regs[rd] = [val, val, val, val];
                }
                if rd < 16 {
                    thread.s_regs[rd] = inst.imm as f64 / 1024.0;
                }
            }
            QisOpcode::EMQ_CPMG => {
                // CPMG 动力学解耦: 对向量做符号翻转去相干抑制
                let rd = inst.rd as usize;
                let rs1 = inst.rs1 as usize;
                if rd < 32 && rs1 < 32 {
                    let v = thread.v_regs[rs1];
                    thread.v_regs[rd] = v.map(|x| -x);
                }
            }
            QisOpcode::LD => {
                if inst.rd < 16 && inst.rs1 < 16 {
                    let base = thread.s_regs[inst.rs1 as usize] as usize;
                    let addr = base + inst.imm as usize;
                    if addr + 4 <= emram.len() {
                        let bytes = [emram[addr], emram[addr+1], emram[addr+2], emram[addr+3]];
                        thread.s_regs[inst.rd as usize] = f32::from_le_bytes(bytes) as f64;
                    }
                }
            }
            QisOpcode::ST => {
                if inst.rs1 < 16 && inst.rs2 < 16 {
                    let base = thread.s_regs[inst.rs1 as usize] as usize;
                    let addr = base.wrapping_add(inst.imm as usize);
                    if addr + 4 <= emram.len() {
                        let bytes = (thread.s_regs[inst.rs2 as usize] as f32).to_le_bytes();
                        emram[addr..addr + 4].copy_from_slice(&bytes);
                    }
                }
            }
            _ => {}
        }
        StepOutcome::Continue
    }
}

fn apply_gelu(v: [f32; 4]) -> [f32; 4] {
    v.map(|x| x * (1.0 + ((x * 1.41421356).tanh() + (x * 1.41421356).powi(3) * 0.044715).tanh()) / 2.0)
}

fn apply_sigmoid(v: [f32; 4]) -> [f32; 4] {
    v.map(|x| 1.0 / (1.0 + (-x).exp()))
}

fn apply_tanh(v: [f32; 4]) -> [f32; 4] {
    v.map(|x| x.tanh())
}

fn apply_relu(v: [f32; 4]) -> [f32; 4] {
    v.map(|x| x.max(0.0))
}

#[derive(Debug, Clone)]
pub struct ExecutionContext {
    pub registers: RegisterFile,
    pub emram: Vec<u8>,
    pub cycle_count: u64,
    pub inst_count: u64,
    pub trace_log: Vec<String>,
    pub tracing_enabled: bool,
    pub frame_count: u64,
    pub present_count: u64,
    pub textures: HashMap<u32, TextureData>,
    pub constant_buffers: HashMap<u32, Vec<u8>>,
    pub render_target: Option<RenderTarget>,
    pub depth_buffer: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Rasterizer {
    pub framebuffer: RenderTarget,
    pub depth_buffer: Vec<f32>,
    pub width: u32,
    pub height: u32,
}

impl Rasterizer {
    pub fn new(w: u32, h: u32) -> Self {
        Self {
            framebuffer: RenderTarget::new(w, h),
            depth_buffer: vec![1.0f32; (w * h) as usize],
            width: w,
            height: h,
        }
    }

    pub fn clear(&mut self, color: [f32; 4], depth: f32) {
        for p in &mut self.framebuffer.pixels {
            *p = color;
        }
        for d in &mut self.depth_buffer {
            *d = depth;
        }
    }

    fn edge_fn(a: [f32; 2], b: [f32; 2], p: [f32; 2]) -> f32 {
        (p[0] - a[0]) * (b[1] - a[1]) - (p[1] - a[1]) * (b[0] - a[0])
    }

    pub fn draw_triangle(
        &mut self,
        v0: &Vertex,
        v1: &Vertex,
        v2: &Vertex,
        vs_qis: &QisProgram,
        ps_qis: &QisProgram,
        _ctx: &mut ExecutionContext,
    ) -> RasterStats {
        let mut stats = RasterStats::default();
        stats.triangles_processed = 1;

        let mut out_v0 = v0.clone();
        let mut out_v1 = v1.clone();
        let mut out_v2 = v2.clone();

        {
            let mut wave = WaveContext::new();
            let mut inputs = Vec::new();
            for i in 0..3 {
                let v = [&v0, &v1, &v2][i];
                let mut attrs = HashMap::new();
                attrs.insert("v0".to_string(), v.position);
                for (k, val) in &v.attributes {
                    attrs.insert(k.clone(), *val);
                }
                inputs.push(WaveInput { lane_id: i as u8, attributes: attrs });
            }
            let _ = wave.execute_wave(vs_qis, &inputs);
            out_v0.position = wave.threads[0].v_regs[0];
            out_v1.position = wave.threads[1].v_regs[0];
            out_v2.position = wave.threads[2].v_regs[0];
            stats.total_cycles += 0;
        }

        let p0 = if out_v0.position[3].abs() > 1e-10 {
            [out_v0.position[0] / out_v0.position[3], out_v0.position[1] / out_v0.position[3]]
        } else {
            [out_v0.position[0], out_v0.position[1]]
        };
        let p1 = if out_v1.position[3].abs() > 1e-10 {
            [out_v1.position[0] / out_v1.position[3], out_v1.position[1] / out_v1.position[3]]
        } else {
            [out_v1.position[0], out_v1.position[1]]
        };
        let p2 = if out_v2.position[3].abs() > 1e-10 {
            [out_v2.position[0] / out_v2.position[3], out_v2.position[1] / out_v2.position[3]]
        } else {
            [out_v2.position[0], out_v2.position[1]]
        };

        let s0 = [(p0[0] * 0.5 + 0.5) * self.width as f32, (p0[1] * 0.5 + 0.5) * self.height as f32];
        let s1 = [(p1[0] * 0.5 + 0.5) * self.width as f32, (p1[1] * 0.5 + 0.5) * self.height as f32];
        let s2 = [(p2[0] * 0.5 + 0.5) * self.width as f32, (p2[1] * 0.5 + 0.5) * self.height as f32];

        let min_x = s0[0].min(s1[0]).min(s2[0]).max(0.0) as i32;
        let max_x = s0[0].max(s1[0]).max(s2[0]).min((self.width - 1) as f32) as i32;
        let min_y = s0[1].min(s1[1]).min(s2[1]).max(0.0) as i32;
        let max_y = s0[1].max(s1[1]).max(s2[1]).min((self.height - 1) as f32) as i32;

        let area = Self::edge_fn(s0, s1, s2);
        if area.abs() < 1e-10 {
            return stats;
        }
        let inv_area = 1.0 / area;

        for py in min_y..=max_y {
            for px in min_x..=max_x {
                let p = [px as f32 + 0.5, py as f32 + 0.5];
                let w0 = Self::edge_fn(s1, s2, p) * inv_area;
                let w1 = Self::edge_fn(s2, s0, p) * inv_area;
                let w2 = Self::edge_fn(s0, s1, p) * inv_area;

                if w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6 {
                    let depth = w0 * out_v0.position[2] + w1 * out_v1.position[2] + w2 * out_v2.position[2];
                    let idx = (py as u32 * self.width + px as u32) as usize;

                    if depth >= self.depth_buffer[idx] {
                        continue;
                    }

                    let mut color = [0.0f32; 4];
                    if let Some(c0) = v0.attributes.get("color") {
                        if let Some(c1) = v1.attributes.get("color") {
                            if let Some(c2) = v2.attributes.get("color") {
                                for i in 0..4 {
                                    color[i] = w0 * c0[i] + w1 * c1[i] + w2 * c2[i];
                                }
                            }
                        }
                    }

                    let mut wave = WaveContext::new();
                    let mut attrs = HashMap::new();
                    attrs.insert("v0".to_string(), color);
                    attrs.insert("v1".to_string(), [w0, w1, w2, depth]);
                    let inputs = [WaveInput { lane_id: 0, attributes: attrs }];
                    let result = wave.execute_wave(ps_qis, &inputs);
                    stats.total_cycles += result.cycles_executed;
                    stats.discard_count += result.discarded_mask.count_ones();

                    if result.discarded_mask & 1 == 0 {
                        let out_color = result.outputs[0];
                        self.framebuffer.pixels[idx] = out_color;
                        self.depth_buffer[idx] = depth;
                        stats.pixels_shaded += 1;
                    }
                }
            }
        }

        stats
    }
}

const QIS2_MAGIC: &[u8; 4] = b"QIS2";
const QIS2_VERSION: u16 = 0x0200;

fn decode_inst(word: u32) -> Result<QisDecodedInst> {
    let op_val = (word & 0xFF) as u8;
    let rd = ((word >> 8) & 0xF) as u8;
    let rs1 = ((word >> 12) & 0xF) as u8;
    let rs2 = ((word >> 16) & 0xF) as u8;
    let imm = ((word >> 20) & 0xFFF) as u16;
    let op = QisOpcode::from_u8(op_val)
        .ok_or_else(|| WeaveRtError::Other(format!("Invalid opcode: 0x{:02X}", op_val)))?;
    Ok(QisDecodedInst { op, rd, rs1, rs2, imm })
}

fn encode_inst(inst: &QisDecodedInst) -> [u8; 4] {
    let word = (inst.op as u32 & 0xFF)
        | ((inst.rd as u32 & 0xF) << 8)
        | ((inst.rs1 as u32 & 0xF) << 12)
        | ((inst.rs2 as u32 & 0xF) << 16)
        | ((inst.imm as u32 & 0xFFF) << 20);
    word.to_le_bytes()
}

pub fn build_binary(insts: &[QisDecodedInst]) -> Vec<u8> {
    let mut binary = Vec::new();
    binary.extend_from_slice(QIS2_MAGIC);
    binary.extend_from_slice(&QIS2_VERSION.to_le_bytes());
    binary.extend_from_slice(&(insts.len() as u32).to_le_bytes());
    binary.extend_from_slice(&0u64.to_le_bytes());
    for inst in insts {
        binary.extend_from_slice(&encode_inst(inst));
    }
    let hlt = QisDecodedInst { op: QisOpcode::HLT, rd: 0, rs1: 0, rs2: 0, imm: 0 };
    binary.extend_from_slice(&encode_inst(&hlt));
    binary.extend_from_slice(&0u32.to_le_bytes());
    binary.extend_from_slice(&0u32.to_le_bytes());
    let checksum: u32 = binary.iter().map(|&b| b as u32).sum();
    binary.extend_from_slice(&checksum.to_le_bytes());
    binary
}

impl QisProgram {
    pub fn load(data: &[u8]) -> Result<QisProgram> {
        if data.len() < 22 {
            return Err(WeaveRtError::Other("QIS2 binary too short".to_string()));
        }
        let magic = [data[0], data[1], data[2], data[3]];
        if &magic != QIS2_MAGIC {
            return Err(WeaveRtError::Other(format!("Invalid magic: {:?}", magic)));
        }
        let version = u16::from_le_bytes([data[4], data[5]]);
        if version != QIS2_VERSION {
            return Err(WeaveRtError::Other(format!("Unsupported version: 0x{:04X}", version)));
        }
        let num_insts = u32::from_le_bytes([data[6], data[7], data[8], data[9]]);
        let entry_point = u64::from_le_bytes([data[10], data[11], data[12], data[13], data[14], data[15], data[16], data[17]]);
        let mut offset = 18;

        let mut insts = Vec::with_capacity(num_insts as usize);
        for _ in 0..num_insts {
            if offset + 4 > data.len() {
                return Err(WeaveRtError::Other("Binary too short for instructions".to_string()));
            }
            let word = u32::from_le_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]]);
            insts.push(decode_inst(word)?);
            offset += 4;
        }

        if offset + 4 <= data.len() {
            let hlt_word = u32::from_le_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]]);
            let hlt_inst = decode_inst(hlt_word)?;
            if hlt_inst.op != QisOpcode::HLT {
                return Err(WeaveRtError::Other("Trailer is not HLT".to_string()));
            }
            offset += 4;
        }

        if offset + 4 > data.len() {
            return Err(WeaveRtError::Other("Binary too short for symbol count".to_string()));
        }
        let symbol_count = u32::from_le_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]]);
        offset += 4;

        let mut symbols = Vec::with_capacity(symbol_count as usize);
        for _ in 0..symbol_count {
            if offset + 1 > data.len() {
                return Err(WeaveRtError::Other("Binary too short for symbol name length".to_string()));
            }
            let name_len = data[offset] as usize;
            offset += 1;

            if offset + name_len + 4 + 1 > data.len() {
                return Err(WeaveRtError::Other("Binary too short for symbol data".to_string()));
            }
            let name = String::from_utf8_lossy(&data[offset..offset + name_len]).to_string();
            offset += name_len;

            let sym_offset = u32::from_le_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]]);
            offset += 4;

            let kind = match data[offset] {
                0 => SymbolKind::Function,
                1 => SymbolKind::GlobalVar,
                2 => SymbolKind::LocalVar,
                3 => SymbolKind::Label,
                _ => SymbolKind::LocalVar,
            };
            offset += 1;

            symbols.push(Symbol { name, offset: sym_offset, kind });
        }

        if offset + 4 > data.len() {
            return Err(WeaveRtError::Other("Binary too short for debug info offset".to_string()));
        }
        let debug_info_offset = u32::from_le_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]]);
        offset += 4;

        if offset + 4 > data.len() {
            return Err(WeaveRtError::Other("Binary too short for checksum".to_string()));
        }
        let stored_checksum = u32::from_le_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]]);
        let computed_checksum: u32 = data[..offset].iter().map(|&b| b as u32).sum();
        if stored_checksum != computed_checksum {
            return Err(WeaveRtError::Other(format!(
                "Checksum mismatch: stored 0x{:08X}, computed 0x{:08X}",
                stored_checksum, computed_checksum
            )));
        }

        Ok(QisProgram {
            magic,
            version,
            insts,
            entry_point,
            symbols,
            debug_info_offset,
            checksum: stored_checksum,
        })
    }

    pub fn disasm(&self) -> Vec<String> {
        self.insts.iter().map(|inst| {
            format!(
                "{:<10} r{}, r{}, r{}, 0x{:03X}",
                inst.op.name(), inst.rd, inst.rs1, inst.rs2, inst.imm
            )
        }).collect()
    }
}

impl RegisterFile {
    pub fn new() -> Self {
        Self {
            s_regs: [0.0; 16],
            v_regs: [[0.0; 4]; 32],
            m_regs: [[[0.0; 4]; 4]; 8],
            p_regs: [false; 4],
            pc: 0,
            halted: false,
            barriers_hit: 0,
            discard: false,
        }
    }
}

impl ExecutionContext {
    pub fn new(emram_size_bytes: usize) -> Self {
        Self {
            registers: RegisterFile::new(),
            emram: vec![0u8; emram_size_bytes],
            cycle_count: 0,
            inst_count: 0,
            trace_log: Vec::new(),
            tracing_enabled: false,
            frame_count: 0,
            present_count: 0,
            textures: HashMap::new(),
            constant_buffers: HashMap::new(),
            render_target: None,
            depth_buffer: Vec::new(),
        }
    }

    pub fn set_reg(&mut self, reg: u8, value: f64) {
        if reg < 16 {
            self.registers.s_regs[reg as usize] = value;
        }
    }

    pub fn get_reg(&self, reg: u8) -> f64 {
        if reg < 16 {
            self.registers.s_regs[reg as usize]
        } else {
            0.0
        }
    }

    pub fn set_vreg(&mut self, reg: u8, value: [f32; 4]) {
        if reg < 32 {
            self.registers.v_regs[reg as usize] = value;
        }
    }

    pub fn get_vreg(&self, reg: u8) -> [f32; 4] {
        if reg < 32 {
            self.registers.v_regs[reg as usize]
        } else {
            [0.0; 4]
        }
    }

    pub fn set_mreg(&mut self, reg: u8, value: [[f32; 4]; 4]) {
        if reg < 8 {
            self.registers.m_regs[reg as usize] = value;
        }
    }

    pub fn add_texture(&mut self, handle: u32, tex: TextureData) {
        self.textures.insert(handle, tex);
    }

    pub fn enable_tracing(&mut self) {
        self.tracing_enabled = true;
    }

    fn trace(&mut self, msg: String) {
        if self.tracing_enabled {
            self.trace_log.push(msg);
        }
    }

    fn sample_texture(&self, handle: u32, u: f32, v: f32, _sampler: u16) -> [f32; 4] {
        let tex = match self.textures.get(&handle) {
            Some(t) => t,
            None => return [1.0, 0.0, 1.0, 1.0],
        };
        let w = tex.width as f32;
        let h = tex.height as f32;
        let fu = u.max(0.0).min(1.0) * (w - 1.0);
        let fv = v.max(0.0).min(1.0) * (h - 1.0);
        let x0 = fu.floor() as u32;
        let y0 = fv.floor() as u32;
        let x1 = (x0 + 1).min(tex.width - 1);
        let y1 = (y0 + 1).min(tex.height - 1);
        let fx = fu - x0 as f32;
        let fy = fv - y0 as f32;
        let idx00 = (y0 * tex.width + x0) as usize;
        let idx10 = (y0 * tex.width + x1) as usize;
        let idx01 = (y1 * tex.width + x0) as usize;
        let idx11 = (y1 * tex.width + x1) as usize;
        let p00 = tex.pixels[idx00];
        let p10 = tex.pixels[idx10];
        let p01 = tex.pixels[idx01];
        let p11 = tex.pixels[idx11];
        let mut out = [0.0f32; 4];
        for i in 0..4 {
            let top = p00[i] * (1.0 - fx) + p10[i] * fx;
            let bot = p01[i] * (1.0 - fx) + p11[i] * fx;
            out[i] = top * (1.0 - fy) + bot * fy;
        }
        out
    }

    pub fn execute(&mut self, program: &QisProgram, max_cycles: u64) -> ExecResult {
        self.registers.pc = 0;
        self.registers.halted = false;
        self.registers.discard = false;
        self.cycle_count = 0;
        self.inst_count = 0;
        self.trace_log.clear();
        self.present_count = 0;

        while !self.registers.halted && self.cycle_count < max_cycles {
            let pc_idx = self.registers.pc as usize;
            if pc_idx >= program.insts.len() {
                break;
            }
            let inst = program.insts[pc_idx];
            let outcome = self.step(&inst);
            self.inst_count += 1;
            self.cycle_count += 1;

            if self.tracing_enabled {
                self.trace(format!(
                    "PC={} {:<10} r{}={:.4}",
                    pc_idx, inst.op.name(), inst.rd,
                    if (inst.rd as usize) < 16 { self.registers.s_regs[inst.rd as usize] } else { 0.0 }
                ));
            }

            match outcome {
                StepOutcome::Continue => {
                    self.registers.pc += 1;
                }
                StepOutcome::JumpRel(offset) => {
                    if offset >= 0 {
                        self.registers.pc = self.registers.pc.wrapping_add(offset as u32);
                    } else {
                        self.registers.pc = self.registers.pc.wrapping_sub((-offset) as u32);
                    }
                }
                StepOutcome::JumpAbs(target) => {
                    self.registers.pc = target;
                }
                StepOutcome::Halt => {
                    self.registers.halted = true;
                }
                StepOutcome::BarrierWait => {
                    self.registers.barriers_hit += 1;
                    self.registers.pc += 1;
                    self.cycle_count += 10;
                }
                StepOutcome::Discard => {
                    self.registers.discard = true;
                    self.registers.pc += 1;
                }
            }
        }

        ExecResult {
            cycles: self.cycle_count,
            instructions_executed: self.inst_count,
            halted: self.registers.halted,
            barriers: self.registers.barriers_hit,
            final_regs: self.registers.s_regs,
            frame_count: self.present_count,
        }
    }

    pub fn step(&mut self, inst: &QisDecodedInst) -> StepOutcome {
        let rd = inst.rd as usize;
        let rs1 = inst.rs1 as usize;
        let rs2 = inst.rs2 as usize;
        let imm = inst.imm;

        match inst.op {
            QisOpcode::NOP => StepOutcome::Continue,
            QisOpcode::HLT => StepOutcome::Halt,
            QisOpcode::BARRIER => StepOutcome::BarrierWait,

            QisOpcode::LD => {
                if rd < 16 && rs1 < 16 {
                    let base_addr = self.registers.s_regs[rs1] as usize;
                    let offset = imm as usize;
                    let addr = base_addr + offset;
                    if addr + 4 <= self.emram.len() {
                        let val = f32::from_le_bytes([
                            self.emram[addr], self.emram[addr+1],
                            self.emram[addr+2], self.emram[addr+3]
                        ]);
                        self.registers.s_regs[rd] = val as f64;
                    }
                }
                StepOutcome::Continue
            }
            QisOpcode::ST => {
                if rs1 < 16 {
                    let base_addr = self.registers.s_regs[rs1] as usize;
                    let offset = imm as usize;
                    let addr = base_addr + offset;
                    if addr + 4 <= self.emram.len() {
                        let val = if rs2 < 16 {
                            self.registers.s_regs[rs2] as f32
                        } else if rs2 < 32 {
                            let comp = (imm / 4).min(3) as usize;
                            self.registers.v_regs[rs2][comp]
                        } else {
                            0.0f32
                        };
                        let bytes = val.to_le_bytes();
                        self.emram[addr..addr+4].copy_from_slice(&bytes);
                    }
                }
                StepOutcome::Continue
            }

            QisOpcode::WCONV => {
                let kernel_factor = 1.0 + (imm as f64) / 256.0;
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                self.registers.s_regs[rd] = s1 * kernel_factor;
                StepOutcome::Continue
            }
            QisOpcode::WATT => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                let s2 = if rs2 < 16 { self.registers.s_regs[rs2] } else { 0.0 };
                let immf = imm as f64;
                self.registers.s_regs[rd] = (s1 * s2) / (1.0 + immf);
                StepOutcome::Continue
            }
            QisOpcode::WPOOL => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                let immf = imm as f64;
                self.registers.s_regs[rd] = s1 / (immf + 1.0);
                StepOutcome::Continue
            }
            QisOpcode::WNORM => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                self.registers.s_regs[rd] = s1 / (s1.abs() + 1.0);
                StepOutcome::Continue
            }
            QisOpcode::MAC => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                let s2 = if rs2 < 16 { self.registers.s_regs[rs2] } else { 0.0 };
                self.registers.s_regs[rd] = s1 * s2 + self.registers.s_regs[rd];
                StepOutcome::Continue
            }
            QisOpcode::MMA => {
                let acc = self.registers.s_regs[rd];
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                let s2 = if rs2 < 16 { self.registers.s_regs[rs2] } else { 0.0 };
                let tile = imm as f64 / 4095.0;
                self.registers.s_regs[rd] = acc + s1 * s2 * (1.0 + tile);
                StepOutcome::Continue
            }
            QisOpcode::MSP => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                let num_experts = (imm as f64).max(1.0);
                self.registers.s_regs[rd] = (s1.abs() * num_experts).floor() % num_experts;
                StepOutcome::Continue
            }
            QisOpcode::MRT => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                let s2 = if rs2 < 16 { self.registers.s_regs[rs2] } else { 0.0 };
                self.registers.s_regs[rd] = s1 * s2.tanh();
                StepOutcome::Continue
            }
            QisOpcode::PASS => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                self.registers.s_regs[rd] = s1;
                StepOutcome::Continue
            }
            QisOpcode::ADD => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                let s2 = if rs2 < 16 { self.registers.s_regs[rs2] } else { 0.0 };
                self.registers.s_regs[rd] = s1 + s2;
                StepOutcome::Continue
            }
            QisOpcode::MUL => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                let s2 = if rs2 < 16 { self.registers.s_regs[rs2] } else { 0.0 };
                self.registers.s_regs[rd] = s1 * s2;
                StepOutcome::Continue
            }
            QisOpcode::MAX => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                let s2 = if rs2 < 16 { self.registers.s_regs[rs2] } else { 0.0 };
                self.registers.s_regs[rd] = s1.max(s2);
                StepOutcome::Continue
            }
            QisOpcode::TTC => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                self.registers.s_regs[rd] = s1 * (imm as f64).cosh().recip();
                StepOutcome::Continue
            }
            QisOpcode::TTM => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                self.registers.s_regs[rd] = s1 * (imm as f64).tanh();
                StepOutcome::Continue
            }
            QisOpcode::TTQ => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                let immf = imm as f64;
                self.registers.s_regs[rd] = s1 * (1.0 - (-immf * 0.01).exp());
                StepOutcome::Continue
            }
            QisOpcode::EMQ_RABI => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                let s2 = if rs2 < 16 { self.registers.s_regs[rs2] } else { 0.0 };
                let omega = imm as f64 / 1024.0;
                self.registers.s_regs[rd] = s1 * omega.cos() + s2 * omega.sin();
                StepOutcome::Continue
            }
            QisOpcode::EMQ_CPMG => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                self.registers.s_regs[rd] = -s1;
                StepOutcome::Continue
            }
            QisOpcode::QQ | QisOpcode::QFT | QisOpcode::QWT | QisOpcode::QENT => {
                // 标量仿真: 将 QOP 族映射为简单的位/算术操作
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                let s2 = if rs2 < 16 { self.registers.s_regs[rs2] } else { 0.0 };
                let val = match inst.op {
                    QisOpcode::QQ => s1,              // 量子四元: 透传
                    QisOpcode::QFT => s1 * (imm as f64 % 8.0 + 1.0), // 模拟 QFT 缩放
                    QisOpcode::QWT => s1 * ((imm as f64 + 1.0).ln() + 1.0), // 模拟小波缩放
                    QisOpcode::QENT => s1 * s2,       // 纠缠: 乘积
                    _ => s1,
                };
                self.registers.s_regs[rd] = val;
                StepOutcome::Continue
            }
            QisOpcode::POP_POE | QisOpcode::POP_PTR | QisOpcode::POP_PQC => {
                // 光子-操作: 标量仿真下简化为加性偏置
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                let bias = (imm as f64) * 0.01;
                self.registers.s_regs[rd] = s1 + bias;
                StepOutcome::Continue
            }
            QisOpcode::BEQ => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                let s2 = if rs2 < 16 { self.registers.s_regs[rs2] } else { 0.0 };
                if (s1 - s2).abs() < 1e-10 {
                    StepOutcome::JumpRel(sign_extend_12(imm))
                } else {
                    StepOutcome::Continue
                }
            }
            QisOpcode::BNE => {
                let s1 = if rs1 < 16 { self.registers.s_regs[rs1] } else { 0.0 };
                let s2 = if rs2 < 16 { self.registers.s_regs[rs2] } else { 0.0 };
                if (s1 - s2).abs() >= 1e-10 {
                    StepOutcome::JumpRel(sign_extend_12(imm))
                } else {
                    StepOutcome::Continue
                }
            }
            QisOpcode::JMP => {
                StepOutcome::JumpAbs(imm as u32)
            }
            QisOpcode::JAL => {
                self.registers.s_regs[rd] = (self.registers.pc + 1) as f64;
                StepOutcome::JumpAbs(imm as u32)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_inst(op: QisOpcode, rd: u8, rs1: u8, rs2: u8, imm: u16) -> QisDecodedInst {
        QisDecodedInst { op, rd, rs1, rs2, imm }
    }

    fn f32_approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    fn v4_approx_eq(a: [f32; 4], b: [f32; 4]) -> bool {
        f32_approx_eq(a[0], b[0]) && f32_approx_eq(a[1], b[1]) &&
        f32_approx_eq(a[2], b[2]) && f32_approx_eq(a[3], b[3])
    }

    #[test]
    fn test_qis_load_binary() {
        let insts = vec![
            make_inst(QisOpcode::NOP, 0, 0, 0, 0),
            make_inst(QisOpcode::HLT, 0, 0, 0, 0),
        ];
        let binary = build_binary(&insts);
        let program = QisProgram::load(&binary).unwrap();
        assert_eq!(&program.magic, b"QIS2");
        assert_eq!(program.version, 0x0200);
        assert_eq!(program.insts.len(), 2);
        assert_eq!(program.insts[0].op, QisOpcode::NOP);
        assert_eq!(program.insts[1].op, QisOpcode::HLT);
    }

    #[test]
    fn test_qis_execute_nop() {
        let insts = vec![
            make_inst(QisOpcode::NOP, 0, 0, 0, 0),
            make_inst(QisOpcode::NOP, 0, 0, 0, 0),
            make_inst(QisOpcode::NOP, 0, 0, 0, 0),
            make_inst(QisOpcode::HLT, 0, 0, 0, 0),
        ];
        let binary = build_binary(&insts);
        let program = QisProgram::load(&binary).unwrap();
        let mut ctx = ExecutionContext::new(4096);
        let result = ctx.execute(&program, 1000);
        assert!(result.halted);
        assert_eq!(result.instructions_executed, 4);
        assert_eq!(result.cycles, 4);
    }

    #[test]
    fn test_qis_wconv_watt() {
        let insts = vec![
            make_inst(QisOpcode::WCONV, 1, 0, 0, 256),
            make_inst(QisOpcode::WATT, 2, 1, 1, 0),
            make_inst(QisOpcode::HLT, 0, 0, 0, 0),
        ];
        let binary = build_binary(&insts);
        let program = QisProgram::load(&binary).unwrap();
        let mut ctx = ExecutionContext::new(4096);
        ctx.set_reg(0, 2.0);
        let result = ctx.execute(&program, 1000);
        assert!(result.halted);
        let r1 = result.final_regs[1];
        let r2 = result.final_regs[2];
        assert!((r1 - 4.0).abs() < 1e-10, "WCONV r1 should be 4.0, got {}", r1);
        assert!((r2 - 16.0).abs() < 1e-10, "WATT r2 should be 16.0, got {}", r2);
    }

    #[test]
    fn test_qis_branch() {
        let insts = vec![
            make_inst(QisOpcode::BEQ, 0, 0, 0, 2),
            make_inst(QisOpcode::NOP, 0, 0, 0, 0),
            make_inst(QisOpcode::BNE, 0, 1, 0, 1),
            make_inst(QisOpcode::JMP, 0, 0, 0, 5),
            make_inst(QisOpcode::NOP, 0, 0, 0, 0),
            make_inst(QisOpcode::HLT, 0, 0, 0, 0),
        ];
        let binary = build_binary(&insts);
        let program = QisProgram::load(&binary).unwrap();
        let mut ctx = ExecutionContext::new(4096);
        let result = ctx.execute(&program, 1000);
        assert!(result.halted);
    }

    #[test]
    fn test_qis_graphics_pipeline() {
        let insts = vec![
            make_inst(QisOpcode::WATT, 3, 2, 2, 1),
            make_inst(QisOpcode::WCONV, 4, 3, 0, 256),
            make_inst(QisOpcode::HLT, 0, 0, 0, 0),
        ];
        let binary = build_binary(&insts);
        let program = QisProgram::load(&binary).unwrap();
        let mut ctx = ExecutionContext::new(65536);
        ctx.set_reg(0, 1.0);
        let result = ctx.execute(&program, 1000);
        assert!(result.halted);
        assert!(result.instructions_executed >= 3);
    }

    #[test]
    fn test_qis_checksum_validation() {
        let insts = vec![
            make_inst(QisOpcode::NOP, 0, 0, 0, 0),
            make_inst(QisOpcode::HLT, 0, 0, 0, 0),
        ];
        let mut binary = build_binary(&insts);
        let len = binary.len();
        binary[len - 1] = binary[len - 1].wrapping_add(1);
        let result = QisProgram::load(&binary);
        assert!(result.is_err());
    }

    #[test]
    fn test_qis_disasm() {
        let insts = vec![
            make_inst(QisOpcode::MAC, 1, 2, 3, 256),
            make_inst(QisOpcode::HLT, 0, 0, 0, 0),
        ];
        let binary = build_binary(&insts);
        let program = QisProgram::load(&binary).unwrap();
        let dis = program.disasm();
        assert_eq!(dis.len(), 2);
        assert!(dis[0].contains("MAC"));
        assert!(dis[0].contains("r1"));
        assert!(dis[1].contains("HLT"));
    }

    #[test]
    fn test_qis_mac_accumulate() {
        let insts = vec![
            make_inst(QisOpcode::MAC, 3, 1, 2, 0),
            make_inst(QisOpcode::MAC, 3, 1, 2, 0),
            make_inst(QisOpcode::HLT, 0, 0, 0, 0),
        ];
        let binary = build_binary(&insts);
        let program = QisProgram::load(&binary).unwrap();
        let mut ctx = ExecutionContext::new(4096);
        ctx.set_reg(1, 3.0);
        ctx.set_reg(2, 4.0);
        ctx.set_reg(3, 5.0);
        let result = ctx.execute(&program, 1000);
        assert!(result.halted);
        assert!((result.final_regs[3] - 29.0).abs() < 1e-10, "MAC: expected 29.0 got {}", result.final_regs[3]);
    }

    #[test]
    fn test_qis_wpool_wnorm() {
        let insts = vec![
            make_inst(QisOpcode::WPOOL, 1, 0, 0, 3),
            make_inst(QisOpcode::WNORM, 2, 1, 0, 0),
            make_inst(QisOpcode::HLT, 0, 0, 0, 0),
        ];
        let binary = build_binary(&insts);
        let program = QisProgram::load(&binary).unwrap();
        let mut ctx = ExecutionContext::new(4096);
        ctx.set_reg(0, 8.0);
        let result = ctx.execute(&program, 1000);
        assert!(result.halted);
        assert!((result.final_regs[1] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_qis_jal() {
        let insts = vec![
            make_inst(QisOpcode::JAL, 1, 0, 0, 2),
            make_inst(QisOpcode::NOP, 0, 0, 0, 0),
            make_inst(QisOpcode::NOP, 0, 0, 0, 0),
            make_inst(QisOpcode::HLT, 0, 0, 0, 0),
        ];
        let binary = build_binary(&insts);
        let program = QisProgram::load(&binary).unwrap();
        let mut ctx = ExecutionContext::new(4096);
        let result = ctx.execute(&program, 1000);
        assert!(result.halted);
        assert!((result.final_regs[1] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_qis_ld_st() {
        let insts = vec![
            make_inst(QisOpcode::ST, 0, 0, 1, 0),
            make_inst(QisOpcode::LD, 2, 0, 0, 0),
            make_inst(QisOpcode::HLT, 0, 0, 0, 0),
        ];
        let binary = build_binary(&insts);
        let program = QisProgram::load(&binary).unwrap();
        let mut ctx = ExecutionContext::new(4096);
        ctx.set_reg(0, 0.0);
        ctx.set_reg(1, 42.0);
        let result = ctx.execute(&program, 1000);
        assert!(result.halted);
        assert!((result.final_regs[2] - 42.0).abs() < 1e-10);
    }

    #[test]
    fn test_render_target_clear() {
        let mut rast = Rasterizer::new(16, 16);
        rast.clear([1.0, 0.0, 0.0, 1.0], 1.0);
        for p in &rast.framebuffer.pixels {
            assert!(v4_approx_eq(*p, [1.0, 0.0, 0.0, 1.0]));
        }
        for d in &rast.depth_buffer {
            assert!(f32_approx_eq(*d, 1.0));
        }
    }

    #[test]
    fn test_depth_test() {
        let mut rast = Rasterizer::new(4, 4);
        rast.clear([0.0, 0.0, 0.0, 1.0], 1.0);
        let mut attrs0 = HashMap::new();
        attrs0.insert("color".to_string(), [1.0, 0.0, 0.0, 1.0]);
        let v0 = Vertex { position: [-1.0, -1.0, 0.5, 1.0], attributes: attrs0 };
        let mut attrs1 = HashMap::new();
        attrs1.insert("color".to_string(), [0.0, 1.0, 0.0, 1.0]);
        let v1 = Vertex { position: [1.0, -1.0, 0.5, 1.0], attributes: attrs1 };
        let mut attrs2 = HashMap::new();
        attrs2.insert("color".to_string(), [0.0, 0.0, 1.0, 1.0]);
        let v2 = Vertex { position: [0.0, 1.0, 0.5, 1.0], attributes: attrs2 };
        let ps_insts = vec![make_inst(QisOpcode::HLT, 0, 0, 0, 0)];
        let vs_insts = vec![make_inst(QisOpcode::HLT, 0, 0, 0, 0)];
        let ps_bin = build_binary(&ps_insts);
        let vs_bin = build_binary(&vs_insts);
        let ps_prog = QisProgram::load(&ps_bin).unwrap();
        let vs_prog = QisProgram::load(&vs_bin).unwrap();
        let mut ctx = ExecutionContext::new(1024*1024);
        let stats = rast.draw_triangle(&v0, &v1, &v2, &vs_prog, &ps_prog, &mut ctx);
        assert!(stats.pixels_shaded > 0);
    }

    #[test]
    fn test_rasterize_triangle() {
        let mut rast = Rasterizer::new(8, 8);
        rast.clear([0.0, 0.0, 0.0, 1.0], 1.0);
        let mut attrs0 = HashMap::new();
        attrs0.insert("color".to_string(), [1.0, 1.0, 1.0, 1.0]);
        let v0 = Vertex { position: [-0.5, -0.5, 0.5, 1.0], attributes: attrs0 };
        let mut attrs1 = HashMap::new();
        attrs1.insert("color".to_string(), [1.0, 1.0, 1.0, 1.0]);
        let v1 = Vertex { position: [0.5, -0.5, 0.5, 1.0], attributes: attrs1 };
        let mut attrs2 = HashMap::new();
        attrs2.insert("color".to_string(), [1.0, 1.0, 1.0, 1.0]);
        let v2 = Vertex { position: [0.0, 0.5, 0.5, 1.0], attributes: attrs2 };
        let ps_insts = vec![make_inst(QisOpcode::HLT, 0, 0, 0, 0)];
        let vs_insts = vec![make_inst(QisOpcode::HLT, 0, 0, 0, 0)];
        let ps_bin = build_binary(&ps_insts);
        let vs_bin = build_binary(&vs_insts);
        let ps_prog = QisProgram::load(&ps_bin).unwrap();
        let vs_prog = QisProgram::load(&vs_bin).unwrap();
        let mut ctx = ExecutionContext::new(1024*1024);
        let stats = rast.draw_triangle(&v0, &v1, &v2, &vs_prog, &ps_prog, &mut ctx);
        assert!(stats.triangles_processed == 1);
        assert!(stats.pixels_shaded > 0);
    }

    const ISA_REFERENCE: &[(&str, u8)] = &[
        ("QQ", 0x00), ("QFT", 0x04), ("QWT", 0x08), ("QENT", 0x0C),
        ("WCONV", 0x10), ("WATT", 0x14), ("WPOOL", 0x18), ("WNORM", 0x1C),
        ("MSP", 0x20), ("MRT", 0x24), ("MAC", 0x28), ("MMA", 0x2C),
        ("TTC", 0x30), ("TTM", 0x34), ("TTQ", 0x38),
        ("POP_POE", 0x40), ("POP_PTR", 0x44), ("POP_PQC", 0x48),
        ("EMQ_RABI", 0x50), ("EMQ_CPMG", 0x54),
        ("BEQ", 0x60), ("BNE", 0x64), ("JMP", 0x68), ("JAL", 0x6C),
        ("LD", 0x70), ("ST", 0x74),
        ("PASS", 0x90), ("ADD", 0x94), ("MUL", 0x98), ("MAX", 0x9C),
        ("BARRIER", 0xF0), ("NOP", 0xF1), ("HLT", 0xFF),
    ];

    fn opcode_to_u8(op: QisOpcode) -> u8 {
        op as u8
    }

    #[test]
    fn test_isa_opcode_encoding_aligned_with_rtl() {
        for &(name, expected_code) in ISA_REFERENCE {
            let op = QisOpcode::from_u8(expected_code)
                .unwrap_or_else(|| panic!("opcode 0x{:02X} ({}) not found in QisOpcode", expected_code, name));
            let actual_code = opcode_to_u8(op);
            assert_eq!(
                actual_code, expected_code,
                "ISA encoding mismatch: {} expected 0x{:02X}, got 0x{:02X}",
                name, expected_code, actual_code
            );
        }
    }

    #[test]
    fn test_isa_reference_count_matches_rtl() {
        let rtl_count = 33;
        assert_eq!(
            ISA_REFERENCE.len(),
            rtl_count,
            "ISA reference count mismatch: expected {} (RTL qis_pkg.vh), got {}",
            rtl_count,
            ISA_REFERENCE.len()
        );
    }

    #[test]
    fn test_isa_encode_decode_roundtrip() {
        for &(name, code) in ISA_REFERENCE {
            let op = QisOpcode::from_u8(code)
                .unwrap_or_else(|| panic!("from_u8 failed for {} (0x{:02X})", name, code));
            assert_eq!(opcode_to_u8(op), code, "roundtrip failed for {}", name);
        }
    }

    #[test]
    fn test_isa_latency_aligned_with_rtl() {
        let rtl_latencies: &[(&str, u32)] = &[
            ("QQ", 3), ("QFT", 8), ("QWT", 6), ("QENT", 2),
            ("WCONV", 4), ("WATT", 8), ("WPOOL", 3), ("WNORM", 2),
            ("MSP", 5), ("MRT", 4), ("MAC", 12), ("MMA", 16),
            ("TTC", 4), ("TTM", 6), ("TTQ", 8),
            ("POP_POE", 3), ("POP_PTR", 2), ("POP_PQC", 4),
            ("EMQ_RABI", 5), ("EMQ_CPMG", 6),
            ("BEQ", 1), ("BNE", 1), ("JMP", 1), ("JAL", 1),
            ("LD", 2), ("ST", 1),
            ("PASS", 2), ("ADD", 3), ("MUL", 3), ("MAX", 3),
            ("BARRIER", 1), ("NOP", 1), ("HLT", 1),
        ];
        for &(name, expected_lat) in rtl_latencies {
            let code = ISA_REFERENCE.iter()
                .find(|(n, _)| *n == name)
                .map(|(_, c)| *c)
                .unwrap_or_else(|| panic!("opcode {} not in reference table", name));
            let op = QisOpcode::from_u8(code).unwrap();
            let actual_lat = op.latency();
            assert_eq!(
                actual_lat, expected_lat,
                "ISA latency mismatch: {} expected {} cycles, got {}",
                name, expected_lat, actual_lat
            );
        }
    }

    #[test]
    fn test_isa_scalar_family_correct_code_range() {
        let scalar_ops = ["PASS", "ADD", "MUL", "MAX"];
        for name in &scalar_ops {
            let code = ISA_REFERENCE.iter()
                .find(|(n, _)| *n == *name)
                .map(|(_, c)| *c)
                .unwrap();
            assert_eq!(code & 0xF0, 0x90, "{} should be in SCALAR family (0x9x), got 0x{:02X}", name, code);
        }
    }

    #[test]
    fn test_isa_brh_family_correct_code_range() {
        let brh_ops = ["BEQ", "BNE", "JMP", "JAL"];
        for name in &brh_ops {
            let code = ISA_REFERENCE.iter()
                .find(|(n, _)| *n == *name)
                .map(|(_, c)| *c)
                .unwrap();
            assert_eq!(code & 0xF0, 0x60, "{} should be in BRH family (0x6x), got 0x{:02X}", name, code);
        }
    }

    #[test]
    fn test_isa_lsu_family_correct_code_range() {
        let lsu_ops = ["LD", "ST"];
        for name in &lsu_ops {
            let code = ISA_REFERENCE.iter()
                .find(|(n, _)| *n == *name)
                .map(|(_, c)| *c)
                .unwrap();
            assert_eq!(code & 0xF0, 0x70, "{} should be in LSU family (0x7x), got 0x{:02X}", name, code);
        }
    }
}
