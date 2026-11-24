use crate::model::ModelType;
use crate::tensor::ComplexWaveTensor;
use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct NeuralTask {
    pub task_type: ModelType,
    pub input_tensor: ComplexWaveTensor,
    pub priority: u8,
    pub target_latency_ms: f32,
}

#[derive(Debug, Clone)]
pub struct NeuralScheduler {
    pub allocated_pcus: u32,
    pub current_load: f32,
    pending_queue: VecDeque<NeuralTask>,
    pub completed: Vec<ComplexWaveTensor>,
}

impl NeuralScheduler {
    pub fn new(pcu_count: u32) -> Self {
        Self {
            allocated_pcus: pcu_count,
            current_load: 0.0,
            pending_queue: VecDeque::new(),
            completed: Vec::new(),
        }
    }

    pub fn submit(&mut self, task: NeuralTask) {
        self.pending_queue.push_back(task);
        self.current_load = (self.pending_queue.len() as f32 / 8.0).min(1.0);
    }

    pub fn tick(&mut self) -> Option<ComplexWaveTensor> {
        if self.pending_queue.is_empty() {
            self.current_load = 0.0;
            return None;
        }

        let task = self.pending_queue.pop_front()?;
        let n = task.input_tensor.len();
        let mut output = ComplexWaveTensor::new(&task.input_tensor.dims).ok()?;

        let pcu_factor = (self.allocated_pcus as f32 / 8192.0).min(2.0);
        let work_scale = 1.0 / pcu_factor;

        for i in 0..output.len() {
            let phase_shift = (i as f32 * work_scale * 0.1) % std::f32::consts::TAU;
            if i < n {
                output.amplitude[i] = task.input_tensor.amplitude[i] * (1.0 - work_scale * 0.05);
                output.phase[i] = (task.input_tensor.phase[i] + phase_shift) % std::f32::consts::TAU;
            }
        }

        let out = output.clone();
        self.completed.push(output);
        self.current_load = (self.pending_queue.len() as f32 / 8.0).min(1.0);
        Some(out)
    }

    pub fn get_utilization(&self) -> f32 {
        self.current_load
    }

    pub fn estimate_latency(&self, task: &NeuralTask) -> f32 {
        let base_cost = match task.task_type {
            ModelType::Upscaler => 4.5,
            ModelType::FrameGenerator => 3.0,
            ModelType::Denoiser => 2.0,
            ModelType::RayReconstructor => 5.5,
        };
        let tensor_size_factor = (task.input_tensor.len() as f32 / (1920.0 * 1080.0 * 3.0)).sqrt().max(0.1);
        let pcu_scale = 8192.0 / self.allocated_pcus as f32;
        let load_scale = 1.0 + self.current_load * 2.0;
        let priority_penalty = if task.priority < 128 {
            1.0
        } else {
            0.7
        };

        base_cost * tensor_size_factor * pcu_scale * load_scale * priority_penalty
    }

    pub fn pending_count(&self) -> usize {
        self.pending_queue.len()
    }

    pub fn balance_domains(&self) -> (f32, f32) {
        let render_share = 0.3 + self.current_load * 0.2;
        let compute_share = 1.0 - render_share;
        (render_share, compute_share)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelType;

    #[test]
    fn test_scheduler_new() {
        let sched = NeuralScheduler::new(8192);
        assert_eq!(sched.allocated_pcus, 8192);
        assert_eq!(sched.get_utilization(), 0.0);
    }

    #[test]
    fn test_submit_and_tick() {
        let mut sched = NeuralScheduler::new(8192);
        let input = ComplexWaveTensor::random(&[8, 8, 3], 42).unwrap();
        let task = NeuralTask {
            task_type: ModelType::Upscaler,
            input_tensor: input.clone(),
            priority: 128,
            target_latency_ms: 16.0,
        };
        sched.submit(task);
        assert!(sched.pending_count() == 1);
        assert!(sched.get_utilization() > 0.0);
        let result = sched.tick();
        assert!(result.is_some());
        assert_eq!(result.unwrap().len(), input.len());
    }

    #[test]
    fn test_tick_empty() {
        let mut sched = NeuralScheduler::new(4096);
        assert!(sched.tick().is_none());
        assert_eq!(sched.get_utilization(), 0.0);
    }

    #[test]
    fn test_estimate_latency() {
        let sched = NeuralScheduler::new(8192);
        let input = ComplexWaveTensor::random(&[64, 64, 3], 42).unwrap();
        let task = NeuralTask {
            task_type: ModelType::Upscaler,
            input_tensor: input,
            priority: 128,
            target_latency_ms: 16.0,
        };
        let lat = sched.estimate_latency(&task);
        assert!(lat > 0.0);
    }

    #[test]
    fn test_latency_scales_with_pcus() {
        let sched_fast = NeuralScheduler::new(16384);
        let sched_slow = NeuralScheduler::new(2048);
        let input = ComplexWaveTensor::random(&[8, 8, 3], 42).unwrap();
        let task = NeuralTask {
            task_type: ModelType::Denoiser,
            input_tensor: input,
            priority: 64,
            target_latency_ms: 16.0,
        };
        let lat_fast = sched_fast.estimate_latency(&task);
        let lat_slow = sched_slow.estimate_latency(&task);
        assert!(lat_fast < lat_slow);
    }

    #[test]
    fn test_balance_domains() {
        let mut sched = NeuralScheduler::new(8192);
        let (r, c) = sched.balance_domains();
        assert!((r + c - 1.0).abs() < 1e-5);
        for _ in 0..8 {
            let input = ComplexWaveTensor::random(&[4, 4, 3], 1).unwrap();
            sched.submit(NeuralTask {
                task_type: ModelType::FrameGenerator,
                input_tensor: input,
                priority: 128,
                target_latency_ms: 8.0,
            });
        }
        let (r2, _c2) = sched.balance_domains();
        assert!(r2 >= r);
    }
}
