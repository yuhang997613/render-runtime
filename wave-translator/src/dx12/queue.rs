use crate::CommandListType;
use super::command_list::WaveGraphicsCommandList;
use super::fence::WaveFence;

#[derive(Debug)]
pub struct WaveCommandQueue {
    pub queue_type: CommandListType,
    pub submitted_fence_value: u64,
    pub fence: WaveFence,
}

impl WaveCommandQueue {
    pub fn new(queue_type: CommandListType) -> Self {
        Self {
            queue_type,
            submitted_fence_value: 0,
            fence: WaveFence::new(0),
        }
    }

    pub fn execute_command_lists(&mut self, lists: &[&WaveGraphicsCommandList]) {
        for list in lists {
            let _ = list;
        }
        self.submitted_fence_value += 1;
        self.fence.signal(self.submitted_fence_value);
    }

    pub fn signal(&self, fence: &WaveFence, value: u64) {
        fence.signal(value);
    }

    pub fn wait(&self, fence: &WaveFence, value: u64) {
        fence.wait(value, u64::MAX);
    }
}
