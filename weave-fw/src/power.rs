
use crate::FwError;
use crate::Result;
use std::ops::RangeBounds;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerState {
    Off,
    Sleep,
    Idle,
    LowPerf,
    Nominal,
    Turbo,
    MaxTurbo,
}

#[derive(Debug, Clone, Copy)]
pub struct VfEntry {
    pub state: PowerState,
    pub voltage_mv: u32,
    pub freq_mhz: u32,
    pub power_mw: f64,
}

fn get_vf_entry(state: PowerState) -> VfEntry {
    match state {
        PowerState::Off => VfEntry { state, voltage_mv: 0, freq_mhz: 0, power_mw: 0.0 },
        PowerState::Sleep => VfEntry { state, voltage_mv: 300, freq_mhz: 50, power_mw: 1.0 },
        PowerState::Idle => VfEntry { state, voltage_mv: 400, freq_mhz: 200, power_mw: 10.0 },
        PowerState::LowPerf => VfEntry { state, voltage_mv: 500, freq_mhz: 1000, power_mw: 150.0 },
        PowerState::Nominal => VfEntry { state, voltage_mv: 600, freq_mhz: 2200, power_mw: 620.0 },
        PowerState::Turbo => VfEntry { state, voltage_mv: 700, freq_mhz: 2800, power_mw: 1200.0 },
        PowerState::MaxTurbo => VfEntry { state, voltage_mv: 800, freq_mhz: 3200, power_mw: 1900.0 },
    }
}

#[derive(Debug, Clone)]
pub struct PcuPowerState {
    pub pcu_id: u32,
    pub current_state: PowerState,
    pub temperature_c: f32,
    pub leakage_mw: f32,
    pub active_cus: u8,
    pub gated: bool,
}

#[derive(Debug, Clone)]
pub struct PowerManager {
    pub pcu_states: Vec<PcuPowerState>,
    pub global_state: PowerState,
    pub power_budget_w: f64,
    pub current_total_w: f64,
}

impl PowerManager {
    pub fn new(pcu_count: u32, budget_w: f64) -> Self {
        let mut pcu_states = Vec::with_capacity(pcu_count as usize);
        for i in 0..pcu_count {
            pcu_states.push(PcuPowerState {
                pcu_id: i,
                current_state: PowerState::Off,
                temperature_c: 25.0,
                leakage_mw: 0.5,
                active_cus: 0,
                gated: false,
            });
        }
        let mut pm = Self {
            pcu_states,
            global_state: PowerState::Off,
            power_budget_w: budget_w,
            current_total_w: 0.0,
        };
        pm.recalculate_total_power();
        pm
    }

    fn recalculate_total_power(&mut self) {
        let mut total_mw = 0.0f64;
        for pcu in &self.pcu_states {
            if !pcu.gated {
                let vf = get_vf_entry(pcu.current_state);
                total_mw += vf.power_mw + pcu.leakage_mw as f64;
            }
        }
        self.current_total_w = total_mw / 1000.0;
    }

    pub fn set_global_state(&mut self, state: PowerState) {
        self.global_state = state;
        for pcu in &mut self.pcu_states {
            if !pcu.gated {
                pcu.current_state = state;
                pcu.temperature_c = 25.0 + ((pcu.pcu_id as f32) * 0.1) % 20.0;
                pcu.active_cus = if state == PowerState::Off { 0 } else { 8 };
            }
        }
        self.recalculate_total_power();
    }

    pub fn set_pcu_state(&mut self, pcu_id: u32, state: PowerState) -> Result<()> {
        if (pcu_id as usize) >= self.pcu_states.len() {
            return Err(FwError::InvalidPcuId);
        }
        let pcu = &mut self.pcu_states[pcu_id as usize];
        if !pcu.gated {
            pcu.current_state = state;
        }
        self.recalculate_total_power();
        Ok(())
    }

    pub fn get_total_power(&self) -> f64 {
        self.current_total_w
    }

    pub fn set_power_budget(&mut self, w: f64) {
        self.power_budget_w = w;
    }

    pub fn dvfs_transition(&mut self, pcu_id: u32, target_state: PowerState) -> Result<(u32, u32)> {
        if (pcu_id as usize) >= self.pcu_states.len() {
            return Err(FwError::InvalidPcuId);
        }
        let pcu = &mut self.pcu_states[pcu_id as usize];
        let old_vf = get_vf_entry(pcu.current_state);
        let new_vf = get_vf_entry(target_state);
        pcu.current_state = target_state;
        self.recalculate_total_power();
        let transition_ns = 500u32;
        Ok((transition_ns, new_vf.freq_mhz - old_vf.freq_mhz))
    }

    pub fn power_gate_pcus<R: RangeBounds<u32>>(&mut self, range: R) {
        let start = match range.start_bound() {
            std::ops::Bound::Included(&s) => s,
            std::ops::Bound::Excluded(&s) => s + 1,
            std::ops::Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            std::ops::Bound::Included(&e) => e + 1,
            std::ops::Bound::Excluded(&e) => e,
            std::ops::Bound::Unbounded => self.pcu_states.len() as u32,
        };
        for i in start..end {
            if (i as usize) < self.pcu_states.len() {
                self.pcu_states[i as usize].gated = true;
                self.pcu_states[i as usize].current_state = PowerState::Off;
            }
        }
        self.recalculate_total_power();
    }

    pub fn ungate_pcus<R: RangeBounds<u32>>(&mut self, range: R) {
        let start = match range.start_bound() {
            std::ops::Bound::Included(&s) => s,
            std::ops::Bound::Excluded(&s) => s + 1,
            std::ops::Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            std::ops::Bound::Included(&e) => e + 1,
            std::ops::Bound::Excluded(&e) => e,
            std::ops::Bound::Unbounded => self.pcu_states.len() as u32,
        };
        for i in start..end {
            if (i as usize) < self.pcu_states.len() {
                self.pcu_states[i as usize].gated = false;
                self.pcu_states[i as usize].current_state = self.global_state;
            }
        }
        self.recalculate_total_power();
    }

    pub fn get_hotspot(&self) -> (u32, f32) {
        let mut max_temp = -f32::INFINITY;
        let mut max_id = 0u32;
        for pcu in &self.pcu_states {
            if pcu.temperature_c > max_temp {
                max_temp = pcu.temperature_c;
                max_id = pcu.pcu_id;
            }
        }
        (max_id, max_temp)
    }
}
