#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaskDomain {
    Quantum,
    Render,
    Compute,
    Network,
    Storage,
    Translate,
    System,
    Neural,
}

#[derive(Debug, Clone)]
pub struct PcuConfig {
    pub pcu_id: u32,
    pub domain: TaskDomain,
    pub frequency_mhz: u32,
    pub voltage_mv: u32,
    pub cu_count: u8,
    pub emram_banks: u8,
}

impl Default for PcuConfig {
    fn default() -> Self {
        Self {
            pcu_id: 0,
            domain: TaskDomain::Compute,
            frequency_mhz: 2200,
            voltage_mv: 600,
            cu_count: 4,
            emram_banks: 4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PcuState {
    pub config: PcuConfig,
    pub active: bool,
}

impl PcuState {
    pub fn new(pcu_id: u32) -> Self {
        Self {
            config: PcuConfig {
                pcu_id,
                ..Default::default()
            },
            active: false,
        }
    }

    pub fn reset(&mut self) {
        self.config.frequency_mhz = 2200;
        self.config.voltage_mv = 600;
        self.config.domain = TaskDomain::Compute;
        self.active = false;
    }

    pub fn set_frequency(&mut self, freq_mhz: u32) {
        self.config.frequency_mhz = freq_mhz;
    }

    pub fn set_voltage(&mut self, voltage_mv: u32) {
        self.config.voltage_mv = voltage_mv;
    }

    pub fn get_power_mw(&self) -> f64 {
        const C: f64 = 2.0e-9;
        let v = self.config.voltage_mv as f64 / 1000.0;
        let f = self.config.frequency_mhz as f64 * 1e6;
        C * v * v * f * 1000.0
    }

    pub fn set_domain(&mut self, domain: TaskDomain) {
        self.config.domain = domain;
        self.active = true;
    }
}

#[derive(Debug, Clone)]
pub struct PcuArray {
    pub pcu_count: u32,
    pub pcus: Vec<PcuState>,
    pub grid_width: u32,
    pub grid_height: u32,
}

impl PcuArray {
    pub fn new(width: u32, height: u32) -> Self {
        let pcu_count = width * height;
        let pcus = (0..pcu_count).map(|i| PcuState::new(i)).collect();
        Self {
            pcu_count,
            pcus,
            grid_width: width,
            grid_height: height,
        }
    }

    pub fn reset_all(&mut self) {
        for pcu in &mut self.pcus {
            pcu.reset();
        }
    }

    pub fn get_total_power_w(&self) -> f64 {
        self.pcus.iter().map(|p| p.get_power_mw()).sum::<f64>() / 1000.0
    }

    pub fn allocate_domain(&mut self, domain: TaskDomain, count: u32) -> Vec<u32> {
        let mut allocated = Vec::new();
        for pcu in &mut self.pcus {
            if !pcu.active && allocated.len() < count as usize {
                pcu.set_domain(domain);
                allocated.push(pcu.config.pcu_id);
            }
        }
        allocated
    }
}
