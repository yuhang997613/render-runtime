
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BootStage {
    PowerOn,
    ClkInit,
    EmramInit,
    NocInit,
    PcuDiscovery,
    BistTest,
    FwLoad,
    DriverHandshake,
    Running,
    Fault,
}

#[derive(Debug, Clone)]
pub struct BistResult {
    pub pcu_count: u32,
    pub emram_mb: u32,
    pub hbm_gb: f64,
    pub defects: Vec<u32>,
    pub clocks_stable: bool,
    pub thermal_ok: bool,
}

#[derive(Debug, Clone)]
pub struct WeaveBootRom {
    pub stage: BootStage,
    pub bist: Option<BistResult>,
    pub fw_version: u64,
    pub boot_time_us: u64,
}

impl WeaveBootRom {
    pub fn new() -> Self {
        Self {
            stage: BootStage::PowerOn,
            bist: None,
            fw_version: 0,
            boot_time_us: 0,
        }
    }

    pub fn power_on_reset(&mut self) {
        self.stage = BootStage::ClkInit;
        self.boot_time_us = 0;
    }

    pub fn run_bist(&mut self) -> BistResult {
        let result = BistResult {
            pcu_count: 65536,
            emram_mb: 4096,
            hbm_gb: 64.0,
            defects: Vec::new(),
            clocks_stable: true,
            thermal_ok: true,
        };
        self.bist = Some(result.clone());
        self.stage = BootStage::BistTest;
        self.boot_time_us += 1000;
        result
    }

    pub fn load_fw_image(&mut self, _data: &[u8]) {
        self.stage = BootStage::FwLoad;
        self.boot_time_us += 2000;
        self.fw_version = 0x00010000;
    }

    pub fn handshake_driver(&mut self) {
        self.stage = BootStage::DriverHandshake;
        self.boot_time_us += 100;
    }

    pub fn advance_stage(&mut self) -> BootStage {
        let (next_stage, delay_us) = match self.stage {
            BootStage::PowerOn => (BootStage::ClkInit, 0),
            BootStage::ClkInit => (BootStage::EmramInit, 50),
            BootStage::EmramInit => (BootStage::NocInit, 200),
            BootStage::NocInit => (BootStage::PcuDiscovery, 100),
            BootStage::PcuDiscovery => (BootStage::BistTest, 500),
            BootStage::BistTest => {
                if let Some(ref bist) = self.bist {
                    if !bist.defects.is_empty() {
                        self.stage = BootStage::Fault;
                        return BootStage::Fault;
                    }
                }
                (BootStage::FwLoad, 1000)
            }
            BootStage::FwLoad => (BootStage::DriverHandshake, 0),
            BootStage::DriverHandshake => (BootStage::Running, 0),
            BootStage::Running => (BootStage::Running, 0),
            BootStage::Fault => (BootStage::Fault, 0),
        };
        self.stage = next_stage.clone();
        self.boot_time_us += delay_us;
        next_stage
    }

    pub fn get_boot_time_ms(&self) -> f64 {
        self.boot_time_us as f64 / 1000.0
    }
}

impl Default for WeaveBootRom {
    fn default() -> Self {
        Self::new()
    }
}
