
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MicrocodeOp {
    SETCLKF,
    SETVOLT,
    PWRGATE,
    UNGATE,
    NOCROUTE,
    PCURES,
    INVALCACHE,
    FLUSHTLB,
    SETDOMAIN,
    WBINVD,
    SENDMBX,
    READREG,
    WRITEREG,
    TRACE,
    NOP,
}

#[derive(Debug, Clone, Copy)]
pub struct Microinstruction {
    pub op: MicrocodeOp,
    pub arg0: u32,
    pub arg1: u32,
    pub arg2: u32,
    pub delay_ns: u32,
}

#[derive(Debug, Clone)]
pub struct UcodeEngine {
    pub imem: Vec<Microinstruction>,
    pub pc: u32,
    pub regs: [u32; 16],
    pub running: bool,
    pub cycle_count: u64,
}

impl UcodeEngine {
    pub fn new() -> Self {
        Self {
            imem: Vec::new(),
            pc: 0,
            regs: [0; 16],
            running: false,
            cycle_count: 0,
        }
    }

    pub fn load_microcode(&mut self, program: &[Microinstruction]) {
        self.imem = program.to_vec();
        self.pc = 0;
        self.running = true;
        self.cycle_count = 0;
    }

    pub fn step(&mut self) -> bool {
        if !self.running || (self.pc as usize) >= self.imem.len() {
            self.running = false;
            return false;
        }
        let instr = self.imem[self.pc as usize];
        match instr.op {
            MicrocodeOp::NOP | MicrocodeOp::TRACE => {}
            MicrocodeOp::SETCLKF => {
                if (instr.arg0 as usize) < 16 {
                    self.regs[instr.arg0 as usize] = instr.arg1;
                }
            }
            MicrocodeOp::SETVOLT => {
                if (instr.arg0 as usize) < 16 {
                    self.regs[instr.arg0 as usize] = instr.arg1;
                }
            }
            MicrocodeOp::PWRGATE => {
                if (instr.arg0 as usize) < 16 {
                    self.regs[instr.arg0 as usize] |= 1 << instr.arg1;
                }
            }
            MicrocodeOp::UNGATE => {
                if (instr.arg0 as usize) < 16 {
                    self.regs[instr.arg0 as usize] &= !(1 << instr.arg1);
                }
            }
            MicrocodeOp::PCURES => {}
            MicrocodeOp::SENDMBX => {}
            MicrocodeOp::WRITEREG => {
                if (instr.arg0 as usize) < 16 {
                    self.regs[instr.arg0 as usize] = instr.arg1;
                }
            }
            MicrocodeOp::READREG => {
                if (instr.arg0 as usize) < 16 {
                    let _ = self.regs[instr.arg0 as usize];
                }
            }
            _ => {}
        }
        self.pc += 1;
        self.cycle_count += 1;
        if (self.pc as usize) >= self.imem.len() {
            self.running = false;
        }
        self.running
    }

    pub fn run(&mut self, steps: u32) -> u32 {
        let mut executed = 0u32;
        for _ in 0..steps {
            if self.step() {
                executed += 1;
            } else {
                executed += 1;
                break;
            }
        }
        executed
    }

    pub fn reset(&mut self) {
        self.pc = 0;
        self.regs = [0; 16];
        self.running = false;
        self.cycle_count = 0;
    }
}

impl Default for UcodeEngine {
    fn default() -> Self {
        Self::new()
    }
}
