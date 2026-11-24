use crate::command::CommandBuffer;
use crate::descriptor::{DescriptorHeap, DescriptorType};
use crate::fence::{Fence, FenceValue};
use crate::memory::{MemoryManager, MemoryType};
use crate::noc::NocScheduler;
use crate::pcu::PcuArray;
use crate::qis_exec::{ExecResult, ExecutionContext, QisProgram};
use crate::queue::{CommandQueue, QueueType};
use crate::Result;

#[derive(Debug, Clone)]
pub struct DeviceConfig {
    pub pcu_width: u32,
    pub pcu_height: u32,
    pub hbm_gb: f64,
    pub clock_mhz: u32,
    pub voltage_mv: u32,
}

impl Default for DeviceConfig {
    fn default() -> Self {
        Self {
            pcu_width: 256,
            pcu_height: 256,
            hbm_gb: 64.0,
            clock_mhz: 2200,
            voltage_mv: 600,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub device_name: String,
    pub vendor_id: u32,
    pub total_tops: f64,
    pub emram_gb: f64,
    pub hbm_gb: f64,
    pub hbm_bw_gbs: f64,
    pub emram_bw_gbs: f64,
    pub power_w: f64,
    pub pcu_count: u32,
}

#[derive(Debug)]
pub struct WeaveDevice {
    pub config: DeviceConfig,
    pub pcu_array: PcuArray,
    pub memory_manager: MemoryManager,
    pub noc: NocScheduler,
    pub graphics_queue: CommandQueue,
    pub compute_queue: CommandQueue,
    pub copy_queue: CommandQueue,
    pub neural_queue: CommandQueue,
}

impl WeaveDevice {
    pub fn new(config: DeviceConfig) -> Self {
        let pcu_array = PcuArray::new(config.pcu_width, config.pcu_height);
        let memory_manager = MemoryManager::new(config.hbm_gb);
        let noc = NocScheduler::new(config.pcu_width, config.pcu_height);

        let graphics_queue = CommandQueue::new(QueueType::Graphics, pcu_array.clone());
        let compute_queue = CommandQueue::new(QueueType::Compute, pcu_array.clone());
        let copy_queue = CommandQueue::new(QueueType::Copy, pcu_array.clone());
        let neural_queue = CommandQueue::new(QueueType::Neural, pcu_array.clone());

        Self {
            config,
            pcu_array,
            memory_manager,
            noc,
            graphics_queue,
            compute_queue,
            copy_queue,
            neural_queue,
        }
    }

    pub fn create_command_buffer(&self) -> CommandBuffer {
        CommandBuffer::new()
    }

    pub fn create_descriptor_heap(
        &self,
        heap_type: DescriptorType,
        capacity: u32,
    ) -> DescriptorHeap {
        DescriptorHeap::new(heap_type, capacity)
    }

    pub fn create_fence(&self) -> Fence {
        Fence::new()
    }

    pub fn execute_command_list(&mut self, queue_type: QueueType, mut cmdbuf: CommandBuffer) -> Result<FenceValue> {
        let queue = match queue_type {
            QueueType::Graphics => &mut self.graphics_queue,
            QueueType::Compute => &mut self.compute_queue,
            QueueType::Copy => &mut self.copy_queue,
            QueueType::Neural => &mut self.neural_queue,
        };

        cmdbuf.execute_on(queue)?;
        Ok(queue.execute())
    }

    pub fn wait_for_fence(&self, fence: &Fence, value: FenceValue, timeout_ms: u64) -> bool {
        fence.wait(value, timeout_ms)
    }

    pub fn present(&mut self) {
        let _ = self.graphics_queue.execute();
    }

    pub fn get_device_info(&self) -> DeviceInfo {
        let pcu_count = self.config.pcu_width * self.config.pcu_height;
        let tops_per_pcu = 2.0 * (self.config.clock_mhz as f64 / 1000.0);
        let total_tops = tops_per_pcu * pcu_count as f64 / 1000.0;

        DeviceInfo {
            device_name: "Weave Summer Accelerator".to_string(),
            vendor_id: 0x5756,
            total_tops,
            emram_gb: 4.0,
            hbm_gb: self.config.hbm_gb,
            hbm_bw_gbs: self.memory_manager.get_bandwidth_gbs(MemoryType::Hbm3e),
            emram_bw_gbs: self.memory_manager.get_bandwidth_gbs(MemoryType::Emram),
            power_w: self.pcu_array.get_total_power_w(),
            pcu_count,
        }
    }

    pub fn load_qis_program(&self, data: &[u8]) -> Result<QisProgram> {
        QisProgram::load(data)
    }

    pub fn execute_qis(&mut self, program: &QisProgram) -> Result<ExecResult> {
        let emram_size = (self.config.pcu_width * self.config.pcu_height * 256) as usize;
        let mut ctx = ExecutionContext::new(emram_size);
        Ok(ctx.execute(program, u64::MAX))
    }

    pub fn execute_qis_with_inputs(&mut self, program: &QisProgram, inputs: &[(u8, f64)]) -> Result<ExecResult> {
        let emram_size = (self.config.pcu_width * self.config.pcu_height * 256) as usize;
        let mut ctx = ExecutionContext::new(emram_size);
        for &(reg, val) in inputs {
            ctx.set_reg(reg, val);
        }
        Ok(ctx.execute(program, u64::MAX))
    }
}

impl Clone for WeaveDevice {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            pcu_array: self.pcu_array.clone(),
            memory_manager: self.memory_manager.clone(),
            noc: self.noc.clone(),
            graphics_queue: self.graphics_queue.clone(),
            compute_queue: self.compute_queue.clone(),
            copy_queue: self.copy_queue.clone(),
            neural_queue: self.neural_queue.clone(),
        }
    }
}
