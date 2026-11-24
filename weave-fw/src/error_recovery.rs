
use std::collections::{VecDeque, HashSet, HashMap};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ErrorType {
    EccSingleBit = 0,
    EccDoubleBit = 1,
    PcuHang = 2,
    NoCTimeout = 3,
    ThermalTrip = 4,
    WatchdogTimeout = 5,
    CommandHang = 6,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryAction {
    None,
    Retry,
    ResetPcu,
    DisablePcu,
    ResetDomain,
    ResetChip,
    Shutdown,
}

#[derive(Debug, Clone, Copy)]
pub struct ErrorEntry {
    pub err_type: ErrorType,
    pub pcu_id: u32,
    pub timestamp_ns: u64,
    pub action: RecoveryAction,
}

#[derive(Debug, Clone)]
pub struct ErrorRecovery {
    pub log: VecDeque<ErrorEntry>,
    pub counts: [u64; 7],
    pub defective: HashSet<u32>,
    pub hang_counts: HashMap<u32, u8>,
    pub watchdog_us: u64,
    time_ns: u64,
    watchdog_elapsed_us: u64,
}

impl ErrorRecovery {
    pub fn new() -> Self {
        Self {
            log: VecDeque::new(),
            counts: [0; 7],
            defective: HashSet::new(),
            hang_counts: HashMap::new(),
            watchdog_us: 1000000,
            time_ns: 0,
            watchdog_elapsed_us: 0,
        }
    }

    pub fn report_error(&mut self, err_type: ErrorType, pcu_id: u32) -> RecoveryAction {
        let idx = err_type as u8 as usize;
        if idx < 7 {
            self.counts[idx] += 1;
        }
        self.time_ns += 100;
        let action = match err_type {
            ErrorType::EccSingleBit => RecoveryAction::Retry,
            ErrorType::EccDoubleBit => RecoveryAction::ResetPcu,
            ErrorType::PcuHang => {
                let count = self.hang_counts.entry(pcu_id).or_insert(0);
                *count += 1;
                if *count >= 3 {
                    self.defective.insert(pcu_id);
                    RecoveryAction::DisablePcu
                } else {
                    RecoveryAction::ResetPcu
                }
            }
            ErrorType::NoCTimeout => RecoveryAction::ResetDomain,
            ErrorType::ThermalTrip => RecoveryAction::None,
            ErrorType::WatchdogTimeout => RecoveryAction::ResetChip,
            ErrorType::CommandHang => RecoveryAction::ResetPcu,
        };
        self.log.push_back(ErrorEntry {
            err_type,
            pcu_id,
            timestamp_ns: self.time_ns,
            action,
        });
        action
    }

    pub fn get_defective_pcus(&self) -> Vec<u32> {
        self.defective.iter().copied().collect()
    }

    pub fn mark_defective(&mut self, pcu_id: u32) {
        self.defective.insert(pcu_id);
    }

    pub fn reset_pcu(&mut self, pcu_id: u32) {
        self.hang_counts.insert(pcu_id, 0);
    }

    pub fn run_watchdog(&mut self) -> Vec<RecoveryAction> {
        self.watchdog_elapsed_us += 1000;
        let mut actions = Vec::new();
        if self.watchdog_elapsed_us >= self.watchdog_us {
            self.watchdog_elapsed_us = 0;
            actions.push(RecoveryAction::ResetChip);
        }
        actions
    }
}

impl Default for ErrorRecovery {
    fn default() -> Self {
        Self::new()
    }
}
