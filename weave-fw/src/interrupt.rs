
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum IrqSource {
    CommandComplete = 0,
    FrameComplete = 1,
    PageFault = 2,
    ThermalAlert = 3,
    PowerAlert = 4,
    EccError = 5,
    GpuHang = 6,
    Timer = 7,
    MailboxMsg = 8,
    DmaComplete = 9,
    ComputeComplete = 10,
    DisplayVBlank = 11,
}

impl IrqSource {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(IrqSource::CommandComplete),
            1 => Some(IrqSource::FrameComplete),
            2 => Some(IrqSource::PageFault),
            3 => Some(IrqSource::ThermalAlert),
            4 => Some(IrqSource::PowerAlert),
            5 => Some(IrqSource::EccError),
            6 => Some(IrqSource::GpuHang),
            7 => Some(IrqSource::Timer),
            8 => Some(IrqSource::MailboxMsg),
            9 => Some(IrqSource::DmaComplete),
            10 => Some(IrqSource::ComputeComplete),
            11 => Some(IrqSource::DisplayVBlank),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct IrqEntry {
    pub source: IrqSource,
    pub pcu_id: u32,
    pub timestamp_ns: u64,
    pub data: u32,
    pub handled: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct IrqHandler {
    pub callback_addr: u32,
    pub priority: u8,
    pub masked: bool,
}

#[derive(Debug, Clone)]
pub struct InterruptController {
    pub pending: VecDeque<IrqEntry>,
    pub handlers: HashMap<u8, IrqHandler>,
    pub irq_count: [u64; 12],
    pub enabled: [bool; 12],
    time_ns: u64,
}

impl InterruptController {
    pub fn new() -> Self {
        Self {
            pending: VecDeque::new(),
            handlers: HashMap::new(),
            irq_count: [0; 12],
            enabled: [true; 12],
            time_ns: 0,
        }
    }

    pub fn enable(&mut self, source: IrqSource) {
        let idx = source as u8 as usize;
        if idx < 12 {
            self.enabled[idx] = true;
        }
    }

    pub fn disable(&mut self, source: IrqSource) {
        let idx = source as u8 as usize;
        if idx < 12 {
            self.enabled[idx] = false;
        }
    }

    pub fn register_handler(&mut self, source: IrqSource, handler: IrqHandler) {
        self.handlers.insert(source as u8, handler);
    }

    pub fn unregister_handler(&mut self, source: IrqSource) {
        self.handlers.remove(&(source as u8));
    }

    pub fn raise_irq(&mut self, source: IrqSource, pcu_id: u32, data: u32) {
        let idx = source as u8 as usize;
        if idx >= 12 || !self.enabled[idx] {
            return;
        }
        self.irq_count[idx] += 1;
        self.time_ns += 250;
        self.pending.push_back(IrqEntry {
            source,
            pcu_id,
            timestamp_ns: self.time_ns,
            data,
            handled: false,
        });
    }

    pub fn service_one(&mut self) -> Option<IrqEntry> {
        if let Some(mut entry) = self.pending.pop_front() {
            entry.handled = true;
            Some(entry)
        } else {
            None
        }
    }

    pub fn service_all(&mut self) -> usize {
        let mut count = 0usize;
        while self.service_one().is_some() {
            count += 1;
        }
        count
    }

    pub fn get_count(&self, source: IrqSource) -> u64 {
        let idx = source as u8 as usize;
        if idx < 12 { self.irq_count[idx] } else { 0 }
    }
}

impl Default for InterruptController {
    fn default() -> Self {
        Self::new()
    }
}
