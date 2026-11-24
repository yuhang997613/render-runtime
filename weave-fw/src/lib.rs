use std::fmt;

pub mod boot;
pub mod fsm5d;
pub mod power;
pub mod interrupt;
pub mod microcode;
pub mod mailbox;
pub mod thermal;
pub mod error_recovery;
pub mod perf_counters;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FwError {
    InvalidState,
    InvalidPcuId,
    BistFailed,
    BootFailed,
    MicrocodeHalt,
    MailboxFull,
    ThermalEmergency,
    PowerBudgetExceeded,
    WatchdogTimeout,
    InvalidArgument,
}

impl fmt::Display for FwError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FwError::InvalidState => write!(f, "Invalid state transition"),
            FwError::InvalidPcuId => write!(f, "Invalid PCU ID"),
            FwError::BistFailed => write!(f, "BIST failed"),
            FwError::BootFailed => write!(f, "Boot sequence failed"),
            FwError::MicrocodeHalt => write!(f, "Microcode engine halted"),
            FwError::MailboxFull => write!(f, "Mailbox queue full"),
            FwError::ThermalEmergency => write!(f, "Thermal emergency shutdown"),
            FwError::PowerBudgetExceeded => write!(f, "Power budget exceeded"),
            FwError::WatchdogTimeout => write!(f, "Watchdog timeout"),
            FwError::InvalidArgument => write!(f, "Invalid argument"),
        }
    }
}

pub type Result<T> = std::result::Result<T, FwError>;

#[cfg(test)]
mod tests {
    use crate::boot::*;
    use crate::fsm5d::*;
    use crate::power::*;
    use crate::interrupt::*;
    use crate::microcode::*;
    use crate::mailbox::*;
    use crate::thermal::*;
    use crate::error_recovery::*;

    #[test]
    fn test_boot_sequence() {
        let mut rom = WeaveBootRom::new();
        assert_eq!(rom.stage, BootStage::PowerOn);
        rom.power_on_reset();
        assert_eq!(rom.stage, BootStage::ClkInit);
        let bist = rom.run_bist();
        assert!(bist.clocks_stable);
        assert!(bist.thermal_ok);
        assert_eq!(bist.pcu_count, 65536);
        rom.load_fw_image(&[0u8; 4096]);
        rom.handshake_driver();
        loop {
            let stage = rom.advance_stage();
            if stage == BootStage::Running {
                break;
            }
            if stage == BootStage::Fault {
                panic!("Boot entered fault state");
            }
        }
        assert_eq!(rom.stage, BootStage::Running);
        assert!(rom.get_boot_time_ms() > 0.0);
    }

    #[test]
    fn test_fsm5d_cycling() {
        let mut fsm = Fsm5dMicrocode::new();
        assert_eq!(fsm.cycle_count, 0);
        let util0 = fsm.get_domain_utilization();
        assert_eq!(util0, [0.0f32; 5]);
        for _ in 0..12 {
            let (step, domain) = fsm.tick();
            assert!(matches!(step, S0_E_Prog | S1_E_Exec | S2_E_Commit |
                S3_P_Prog | S4_P_Exec | S5_P_Commit |
                S6_M_Prog | S7_M_Exec | S8_M_Commit |
                S9_Q_Prog | S10_Q_Exec | S11_Th_Update));
            assert!(matches!(domain, PhysicalDomain::Electronic | PhysicalDomain::Photonic |
                PhysicalDomain::Magnetic | PhysicalDomain::Quantum | PhysicalDomain::Thermal));
        }
        assert_eq!(fsm.cycle_count, 1);
        let cycles = fsm.run_cycle();
        assert_eq!(cycles[0], 3);
        assert_eq!(cycles[1], 3);
        assert_eq!(cycles[2], 3);
        assert_eq!(cycles[3], 2);
        assert_eq!(cycles[4], 1);
        let util = fsm.get_domain_utilization();
        assert!(util[0] > 0.0);
        assert!(util[1] > 0.0);
        assert!(util[2] > 0.0);
        assert!(util[3] > 0.0);
        assert!(util[4] > 0.0);
    }

    #[test]
    fn test_power_state_transitions() {
        let mut pm = PowerManager::new(16, 100.0);
        assert_eq!(pm.global_state, PowerState::Off);
        pm.set_global_state(PowerState::Nominal);
        assert_eq!(pm.global_state, PowerState::Nominal);
        let p0 = pm.get_total_power();
        assert!(p0 > 0.0 && p0 < 100.0);
        let tt = pm.dvfs_transition(0, PowerState::Turbo).unwrap();
        assert!(tt.0 > 0);
        let p1 = pm.get_total_power();
        assert!(p1 > p0);
        pm.power_gate_pcus(8..16);
        let p2 = pm.get_total_power();
        assert!(p2 < p1);
        pm.ungate_pcus(8..16);
        let (hot_pcu, hot_temp) = pm.get_hotspot();
        assert!(hot_pcu < 16);
        assert!(hot_temp > 20.0);
    }

    #[test]
    fn test_interrupt_servicing() {
        let mut ic = InterruptController::new();
        assert_eq!(ic.get_count(IrqSource::Timer), 0);
        let handler = IrqHandler {
            callback_addr: 0x1000,
            priority: 11,
            masked: false,
        };
        ic.register_handler(IrqSource::Timer, handler);
        ic.enable(IrqSource::Timer);
        ic.raise_irq(IrqSource::ThermalAlert, 0, 0xDEAD);
        ic.raise_irq(IrqSource::Timer, 1, 0xBEEF);
        assert_eq!(ic.service_all(), 2);
        assert_eq!(ic.get_count(IrqSource::Timer), 1);
        assert_eq!(ic.get_count(IrqSource::ThermalAlert), 1);
        ic.disable(IrqSource::Timer);
        ic.raise_irq(IrqSource::Timer, 2, 0xCAFE);
        assert_eq!(ic.service_all(), 0);
    }

    #[test]
    fn test_microcode_execution() {
        let mut ucode = UcodeEngine::new();
        let program = vec![
            Microinstruction { op: MicrocodeOp::SETCLKF, arg0: 0, arg1: 2200, arg2: 0, delay_ns: 0 },
            Microinstruction { op: MicrocodeOp::NOP, arg0: 0, arg1: 0, arg2: 0, delay_ns: 0 },
            Microinstruction { op: MicrocodeOp::WRITEREG, arg0: 0, arg1: 42, arg2: 0, delay_ns: 0 },
            Microinstruction { op: MicrocodeOp::TRACE, arg0: 0, arg1: 0, arg2: 0, delay_ns: 0 },
        ];
        ucode.load_microcode(&program);
        let steps = ucode.run(4);
        assert_eq!(steps, 4);
        assert_eq!(ucode.regs[0], 42);
        ucode.reset();
        assert_eq!(ucode.pc, 0);
        assert_eq!(ucode.cycle_count, 0);
    }

    #[test]
    fn test_mailbox_roundtrip() {
        let mut mbx = Mailbox::new();
        let (h2f, f2h) = mbx.get_pending_count();
        assert_eq!(h2f, 0);
        assert_eq!(f2h, 0);
        let mut payload = [0u32; 14];
        payload[0] = 0x1234;
        mbx.host_send(MbxType::SubmitCmdbuf, payload);
        let (h2f, _) = mbx.get_pending_count();
        assert_eq!(h2f, 1);
        let msg = mbx.fw_receive().unwrap();
        assert_eq!(msg.msg_type, MbxType::SubmitCmdbuf);
        assert_eq!(msg.payload[0], 0x1234);
        let mut resp = [0u32; 14];
        resp[0] = 0x5678;
        mbx.fw_send(MbxType::QueryStatus, resp);
        let reply = mbx.host_receive().unwrap();
        assert_eq!(reply.msg_type, MbxType::QueryStatus);
        assert_eq!(reply.payload[0], 0x5678);
    }

    #[test]
    fn test_thermal_throttling() {
        let mut tm = ThermalManager::new(64);
        assert!(!tm.throttling_active);
        for _ in 0..100 {
            tm.update_temps(1.0);
            tm.manage_fans();
        }
        let action = tm.check_throttling();
        assert!(matches!(action, ThrottleAction::None | ThrottleAction::ReduceClock));
        for _ in 0..500 {
            tm.update_temps(2.0);
            tm.manage_fans();
        }
        let temp = tm.read_temp(0);
        assert!(temp > 50.0);
    }

    #[test]
    fn test_error_recovery() {
        let mut er = ErrorRecovery::new();
        let a1 = er.report_error(ErrorType::EccSingleBit, 0);
        assert_eq!(a1, RecoveryAction::Retry);
        let a2 = er.report_error(ErrorType::EccDoubleBit, 1);
        assert_eq!(a2, RecoveryAction::ResetPcu);
        for _ in 0..3 {
            er.report_error(ErrorType::PcuHang, 2);
        }
        let defective = er.get_defective_pcus();
        assert!(defective.contains(&2));
        let actions = er.run_watchdog();
        assert!(actions.is_empty() || actions.contains(&RecoveryAction::ResetChip));
    }
}
