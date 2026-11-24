pub mod command;
pub mod context;
pub mod descriptor;
pub mod device;
pub mod domain;
pub mod drm;
pub mod emram;
pub mod fence;
pub mod ffi;
pub mod llm_scheduler;
pub mod memory;
pub mod noc;
pub mod pcu;
pub mod qis_exec;
pub mod queue;
pub mod wddm;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeaveRtError {
    OutOfMemory,
    QueueFull,
    InvalidCommand,
    DeviceLost,
    InvalidArgument,
    Other(String),
}

impl std::fmt::Display for WeaveRtError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WeaveRtError::OutOfMemory => write!(f, "Out of memory"),
            WeaveRtError::QueueFull => write!(f, "Queue is full"),
            WeaveRtError::InvalidCommand => write!(f, "Invalid command"),
            WeaveRtError::DeviceLost => write!(f, "Device lost"),
            WeaveRtError::InvalidArgument => write!(f, "Invalid argument"),
            WeaveRtError::Other(msg) => write!(f, "{}", msg),
        }
    }
}

impl std::error::Error for WeaveRtError {}

pub type Result<T> = std::result::Result<T, WeaveRtError>;

pub use device::*;
pub use context::*;
pub use qis_exec::*;
pub use llm_scheduler::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emram::EmramManager;
    use crate::queue::QueueType;
    use crate::domain::{Fsm5dScheduler, PhysicalDomain};
    use crate::pcu::{PcuArray, TaskDomain};
    use crate::memory::MemoryManager;

    #[test]
    fn test_device_creation() {
        let config = DeviceConfig::default();
        let device = WeaveDevice::new(config);
        let info = device.get_device_info();
        assert_eq!(info.pcu_count, 65536);
        assert!(info.total_tops > 250.0);
        assert_eq!(info.emram_gb, 4.0);
        assert!(info.hbm_bw_gbs > 1000.0);
        assert!(info.power_w > 80.0);
    }

    #[test]
    fn test_memory_allocation() {
        let mut mgr = MemoryManager::new(64.0);
        let used_before = mgr.get_emram_used_bytes();
        let alloc = mgr.allocate_emram(1024 * 1024, TaskDomain::Render);
        assert!(alloc.is_ok());
        let a = alloc.unwrap();
        assert!(a.size_bytes >= 1024 * 1024);
        assert!(mgr.get_emram_used_bytes() > used_before);
        mgr.free_emram(a);
    }

    #[test]
    fn test_command_submission() {
        let config = DeviceConfig::default();
        let mut device = WeaveDevice::new(config);
        let mut cmdbuf = device.create_command_buffer();
        let _ = cmdbuf.dispatch(64, 1, 1);
        let _ = cmdbuf.barrier();
        let result = device.execute_command_list(QueueType::Compute, cmdbuf);
        assert!(result.is_ok());
    }

    #[test]
    fn test_multi_domain_allocation() {
        let mut scheduler = Fsm5dScheduler::new(65536);
        let per_domain = 65536 / 5;
        let pcus_e = scheduler.allocate_pcus(PhysicalDomain::Electronic, per_domain);
        let pcus_p = scheduler.allocate_pcus(PhysicalDomain::Photonic, per_domain / 2);
        assert_eq!(pcus_e.len(), per_domain as usize);
        assert_eq!(pcus_p.len(), (per_domain / 2) as usize);
        assert_eq!(scheduler.get_current_domain(), PhysicalDomain::Photonic);
        scheduler.tick();
        assert_ne!(scheduler.get_current_domain(), PhysicalDomain::Photonic);
    }

    #[test]
    fn test_power_calculation() {
        let mut pcus = PcuArray::new(256, 256);
        let p1 = pcus.get_total_power_w();
        for pcu in pcus.pcus.iter_mut().take(100) {
            pcu.set_frequency(2800);
            pcu.set_voltage(750);
        }
        let p2 = pcus.get_total_power_w();
        assert!(p2 > p1);
        assert!(p1 > 80.0);
    }

    #[test]
    fn test_emram_alloc_free() {
        let mut mgr = EmramManager::new(4096);
        let a1 = mgr.allocate(1024 * 1024, TaskDomain::Compute).unwrap();
        let used1 = mgr.get_used_bytes();
        let a2 = mgr.allocate(2 * 1024 * 1024, TaskDomain::Render).unwrap();
        let used2 = mgr.get_used_bytes();
        assert!(used2 > used1);
        mgr.free(a1);
        mgr.free(a2);
        mgr.defragment();
        assert!(mgr.get_used_bytes() < used2);
    }

    #[test]
    fn test_qis_device_execute() {
        use crate::qis_exec::{QisOpcode, QisDecodedInst, build_binary};

        let insts = [
            QisDecodedInst { op: QisOpcode::MAC, rd: 0, rs1: 1, rs2: 2, imm: 0 },
            QisDecodedInst { op: QisOpcode::MAC, rd: 0, rs1: 1, rs2: 2, imm: 0 },
            QisDecodedInst { op: QisOpcode::NOP, rd: 0, rs1: 0, rs2: 0, imm: 0 },
            QisDecodedInst { op: QisOpcode::HLT, rd: 0, rs1: 0, rs2: 0, imm: 0 },
        ];
        let binary = build_binary(&insts);

        assert_eq!(&binary[0..4], b"QIS2");
        assert_eq!(binary.len(), 4 + 2 + 4 + 8 + 5 * 4 + 4 + 4 + 4);

        let config = DeviceConfig::default();
        let mut device = WeaveDevice::new(config);
        let program = device.load_qis_program(&binary).unwrap();
        let result = device.execute_qis_with_inputs(&program, &[(1, 3.0), (2, 4.0)]).unwrap();
        assert!(result.halted);
        assert!((result.final_regs[0] - 24.0).abs() < 1e-10, "MAC 3*4+3*4=24, got {}", result.final_regs[0]);
        assert!(result.instructions_executed >= 4);
    }
}
