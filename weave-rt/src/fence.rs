use std::sync::atomic::{AtomicU64, Ordering};

pub type FenceValue = u64;

#[derive(Debug)]
pub struct Fence {
    value: AtomicU64,
}

impl Fence {
    pub fn new() -> Self {
        Self {
            value: AtomicU64::new(0),
        }
    }

    pub fn signal(&self, value: FenceValue) {
        self.value.store(value, Ordering::Release);
    }

    pub fn wait(&self, value: FenceValue, _timeout_ms: u64) -> bool {
        loop {
            let current = self.value.load(Ordering::Acquire);
            if current >= value {
                return true;
            }
            std::thread::yield_now();
        }
    }

    pub fn get_completed_value(&self) -> FenceValue {
        self.value.load(Ordering::Acquire)
    }
}

impl Default for Fence {
    fn default() -> Self {
        Self::new()
    }
}
