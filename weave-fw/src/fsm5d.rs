
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhysicalDomain {
    Photonic,
    Electronic,
    Magnetic,
    Quantum,
    Thermal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum FsmStep {
    S0_E_Prog,
    S1_E_Exec,
    S2_E_Commit,
    S3_P_Prog,
    S4_P_Exec,
    S5_P_Commit,
    S6_M_Prog,
    S7_M_Exec,
    S8_M_Commit,
    S9_Q_Prog,
    S10_Q_Exec,
    S11_Th_Update,
}

pub use FsmStep::*;

#[derive(Debug, Clone)]
pub struct Fsm5dMicrocode {
    pub cycle_count: u64,
    pub current_step: usize,
    pub domain_masks: [u32; 5],
    pub step_latency_ns: [u32; 12],
    pub pipeline_depth: u8,
    domain_ticks: [u64; 5],
}

impl Fsm5dMicrocode {
    pub fn new() -> Self {
        let mut step_latency_ns = [0u32; 12];
        step_latency_ns[0] = 10;
        step_latency_ns[1] = 100;
        step_latency_ns[2] = 20;
        step_latency_ns[3] = 10;
        step_latency_ns[4] = 100;
        step_latency_ns[5] = 20;
        step_latency_ns[6] = 10;
        step_latency_ns[7] = 100;
        step_latency_ns[8] = 20;
        step_latency_ns[9] = 10;
        step_latency_ns[10] = 100;
        step_latency_ns[11] = 5;
        Self {
            cycle_count: 0,
            current_step: 0,
            domain_masks: [0; 5],
            step_latency_ns,
            pipeline_depth: 1,
            domain_ticks: [0; 5],
        }
    }

    pub fn tick(&mut self) -> (FsmStep, PhysicalDomain) {
        let step = match self.current_step {
            0 => S0_E_Prog,
            1 => S1_E_Exec,
            2 => S2_E_Commit,
            3 => S3_P_Prog,
            4 => S4_P_Exec,
            5 => S5_P_Commit,
            6 => S6_M_Prog,
            7 => S7_M_Exec,
            8 => S8_M_Commit,
            9 => S9_Q_Prog,
            10 => S10_Q_Exec,
            11 => S11_Th_Update,
            _ => unreachable!(),
        };
        let domain = match self.current_step {
            0..=2 => {
                self.domain_ticks[1] += 1;
                PhysicalDomain::Electronic
            }
            3..=5 => {
                self.domain_ticks[0] += 1;
                PhysicalDomain::Photonic
            }
            6..=8 => {
                self.domain_ticks[2] += 1;
                PhysicalDomain::Magnetic
            }
            9..=10 => {
                self.domain_ticks[3] += 1;
                PhysicalDomain::Quantum
            }
            11 => {
                self.domain_ticks[4] += 1;
                PhysicalDomain::Thermal
            }
            _ => unreachable!(),
        };
        self.current_step += 1;
        if self.current_step >= 12 {
            self.current_step = 0;
            self.cycle_count += 1;
        }
        (step, domain)
    }

    pub fn run_cycle(&mut self) -> [u64; 5] {
        let start_cycle = self.cycle_count;
        while self.cycle_count == start_cycle {
            self.tick();
        }
        [3, 3, 3, 2, 1]
    }

    pub fn set_step_latency(&mut self, step: usize, ns: u32) {
        if step < 12 {
            self.step_latency_ns[step] = ns;
        }
    }

    pub fn get_domain_utilization(&self) -> [f32; 5] {
        let total_ticks: u64 = self.domain_ticks.iter().sum();
        if total_ticks == 0 {
            return [0.0f32; 5];
        }
        [
            self.domain_ticks[0] as f32 / total_ticks as f32,
            self.domain_ticks[1] as f32 / total_ticks as f32,
            self.domain_ticks[2] as f32 / total_ticks as f32,
            self.domain_ticks[3] as f32 / total_ticks as f32,
            self.domain_ticks[4] as f32 / total_ticks as f32,
        ]
    }
}

impl Default for Fsm5dMicrocode {
    fn default() -> Self {
        Self::new()
    }
}
