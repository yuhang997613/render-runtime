use std::collections::HashMap;
use crate::CommandListType;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimelineWait {
    pub fence_id: u32,
    pub value: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QueueSubmission {
    pub queue_type: CommandListType,
    pub fence_value: u64,
    pub completion_timestamp_ns: u64,
}

#[derive(Debug, Default)]
pub struct FenceTracker {
    pub timelines: HashMap<u32, Vec<TimelineWait>>,
    pub queue_submissions: Vec<QueueSubmission>,
    pub completed_values: HashMap<u32, u64>,
}

impl FenceTracker {
    pub fn new() -> Self {
        Self {
            timelines: HashMap::new(),
            queue_submissions: Vec::new(),
            completed_values: HashMap::new(),
        }
    }

    pub fn signal_fence(&mut self, fence_id: u32, value: u64) {
        self.completed_values.insert(fence_id, value);
        self.queue_submissions.push(QueueSubmission {
            queue_type: CommandListType::Direct,
            fence_value: value,
            completion_timestamp_ns: 0,
        });
    }

    pub fn wait_fence(&mut self, fence_id: u32, value: u64) {
        self.timelines.entry(fence_id).or_default().push(TimelineWait {
            fence_id,
            value,
        });
    }

    pub fn is_signaled(&self, fence_id: u32, value: u64) -> bool {
        self.completed_values.get(&fence_id).copied().unwrap_or(0) >= value
    }

    pub fn get_completion_estimate(&self, fence_value: u64) -> u64 {
        for sub in &self.queue_submissions {
            if sub.fence_value >= fence_value {
                return sub.completion_timestamp_ns;
            }
        }
        0
    }

    pub fn get_completed_value(&self, fence_id: u32) -> u64 {
        self.completed_values.get(&fence_id).copied().unwrap_or(0)
    }
}
