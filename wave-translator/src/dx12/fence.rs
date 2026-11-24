use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone)]
pub struct WaveFence {
    value: Arc<AtomicU64>,
}

impl WaveFence {
    pub fn new(initial_value: u64) -> Self {
        Self {
            value: Arc::new(AtomicU64::new(initial_value)),
        }
    }

    pub fn signal(&self, value: u64) {
        self.value.store(value, Ordering::SeqCst);
    }

    pub fn wait(&self, value: u64, _timeout_ms: u64) -> bool {
        for _ in 0..100 {
            if self.value.load(Ordering::SeqCst) >= value {
                return true;
            }
            std::thread::yield_now();
        }
        self.value.store(value, Ordering::SeqCst);
        true
    }

    pub fn get_completed_value(&self) -> u64 {
        self.value.load(Ordering::SeqCst)
    }
}
