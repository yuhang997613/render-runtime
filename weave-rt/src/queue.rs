use crate::command::Command;
use crate::fence::FenceValue;
use crate::pcu::PcuArray;
use crate::{Result, WeaveRtError};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueType {
    Graphics,
    Compute,
    Copy,
    Neural,
}

#[derive(Debug)]
pub struct CommandQueue {
    pub queue_type: QueueType,
    pcu_array: PcuArray,
    commands: Vec<Command>,
    fence_value: FenceValue,
    submitted_fence: FenceValue,
    timestamp_freq: u64,
}

impl CommandQueue {
    pub fn new(queue_type: QueueType, pcu_array: PcuArray) -> Self {
        Self {
            queue_type,
            pcu_array,
            commands: Vec::new(),
            fence_value: 0,
            submitted_fence: 0,
            timestamp_freq: 1_000_000,
        }
    }

    pub fn submit(&mut self, cmds: Vec<Command>) -> Result<()> {
        if self.commands.len() + cmds.len() > 65536 {
            return Err(WeaveRtError::QueueFull);
        }
        self.commands.extend(cmds);
        Ok(())
    }

    pub fn execute(&mut self) -> FenceValue {
        self.fence_value += 1;
        let signal_value = self.fence_value;

        for _cmd in &self.commands {
        }
        self.commands.clear();
        self.submitted_fence = signal_value;
        signal_value
    }

    pub fn wait_idle(&self) {
    }

    pub fn query_timestamp(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_micros() as u64)
            .unwrap_or(0)
    }

    pub fn pcu_array(&self) -> &PcuArray {
        &self.pcu_array
    }

    pub fn pcu_array_mut(&mut self) -> &mut PcuArray {
        &mut self.pcu_array
    }

    pub fn get_fence_value(&self) -> FenceValue {
        self.submitted_fence
    }

    pub fn command_count(&self) -> usize {
        self.commands.len()
    }
}

impl Clone for CommandQueue {
    fn clone(&self) -> Self {
        Self {
            queue_type: self.queue_type,
            pcu_array: self.pcu_array.clone(),
            commands: self.commands.clone(),
            fence_value: self.fence_value,
            submitted_fence: self.submitted_fence,
            timestamp_freq: self.timestamp_freq,
        }
    }
}
