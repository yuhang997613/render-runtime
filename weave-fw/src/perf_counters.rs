
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PerfCounterId {
    Cycles = 0,
    Instructions = 1,
    PcUtilized = 2,
    PcStalled = 3,
    EmramReads = 4,
    EmramWrites = 5,
    HbmReads = 6,
    HbmWrites = 7,
    NocPackets = 8,
    RtRays = 9,
    TexSamples = 10,
    PixelOutput = 11,
    PowerMw = 12,
    TempC = 13,
}

#[derive(Debug, Clone, Copy)]
pub struct PmuCounter {
    pub value: u64,
    pub enabled: bool,
}

impl Default for PmuCounter {
    fn default() -> Self {
        Self {
            value: 0,
            enabled: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Pmu {
    pub counters: [PmuCounter; 14],
    pub overflow_int: bool,
}

impl Pmu {
    pub fn new() -> Self {
        Self {
            counters: [PmuCounter::default(); 14],
            overflow_int: false,
        }
    }

    pub fn enable(&mut self, id: u8) {
        if (id as usize) < 14 {
            self.counters[id as usize].enabled = true;
        }
    }

    pub fn disable(&mut self, id: u8) {
        if (id as usize) < 14 {
            self.counters[id as usize].enabled = false;
        }
    }

    pub fn reset(&mut self, id: u8) {
        if (id as usize) < 14 {
            self.counters[id as usize].value = 0;
        }
    }

    pub fn reset_all(&mut self) {
        for c in &mut self.counters {
            c.value = 0;
        }
    }

    pub fn read(&self, id: u8) -> u64 {
        if (id as usize) < 14 {
            self.counters[id as usize].value
        } else {
            0
        }
    }

    pub fn increment(&mut self, id: u8, delta: u64) {
        if (id as usize) < 14 {
            let c = &mut self.counters[id as usize];
            if c.enabled {
                c.value = c.value.saturating_add(delta);
            }
        }
    }

    pub fn snapshot(&self) -> Vec<(u8, u64)> {
        self.counters
            .iter()
            .enumerate()
            .map(|(i, c)| (i as u8, c.value))
            .collect()
    }

    pub fn get_ips(&self, cycle_hz: f64) -> f64 {
        let cycles = self.read(PerfCounterId::Cycles as u8);
        let instrs = self.read(PerfCounterId::Instructions as u8);
        if cycles == 0 {
            return 0.0;
        }
        let ipc = instrs as f64 / cycles as f64;
        ipc * cycle_hz
    }
}

impl Default for Pmu {
    fn default() -> Self {
        Self::new()
    }
}
