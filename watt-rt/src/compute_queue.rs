#[derive(Debug, Clone)]
pub enum ComputeCommand {
    Dispatch { x: u32, y: u32, z: u32, shader: String },
    DispatchIndirect { buffer_slot: usize, byte_offset: u32, shader: String },
    CopyTexture { src_slot: usize, dst_slot: usize },
    CopyBuffer { src_slot: usize, dst_slot: usize, size_bytes: u32 },
    ClearUav { slot: usize, value: [f32; 4] },
    Barrier(BarrierType),
    SetMarker(String),
    BeginEvent(String),
    EndEvent,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BarrierType {
    Uav,
    Resource,
    Aliasing,
    All,
}

#[derive(Debug, Clone)]
pub struct Fence {
    pub id: u64,
    pub value: u64,
    pub signaled: bool,
}

#[derive(Debug, Clone)]
pub struct Event {
    pub id: u64,
    pub signaled: bool,
}

#[derive(Debug, Clone)]
pub struct CommandList {
    pub name: String,
    pub commands: Vec<ComputeCommand>,
    pub is_recording: bool,
}

impl CommandList {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            commands: Vec::new(),
            is_recording: false,
        }
    }

    pub fn begin(&mut self) {
        self.is_recording = true;
    }

    pub fn end(&mut self) {
        self.is_recording = false;
    }

    pub fn dispatch(&mut self, x: u32, y: u32, z: u32, shader: &str) {
        if self.is_recording {
            self.commands.push(ComputeCommand::Dispatch {
                x,
                y,
                z,
                shader: shader.to_string(),
            });
        }
    }

    pub fn copy_texture(&mut self, src: usize, dst: usize) {
        if self.is_recording {
            self.commands.push(ComputeCommand::CopyTexture {
                src_slot: src,
                dst_slot: dst,
            });
        }
    }

    pub fn clear_uav(&mut self, slot: usize, value: [f32; 4]) {
        if self.is_recording {
            self.commands.push(ComputeCommand::ClearUav { slot, value });
        }
    }

    pub fn barrier(&mut self, barrier_type: BarrierType) {
        if self.is_recording {
            self.commands.push(ComputeCommand::Barrier(barrier_type));
        }
    }

    pub fn set_marker(&mut self, name: &str) {
        if self.is_recording {
            self.commands.push(ComputeCommand::SetMarker(name.to_string()));
        }
    }
}

#[derive(Debug, Clone)]
pub struct ComputeQueue {
    pub pending_commands: Vec<ComputeCommand>,
    pub fences: Vec<Fence>,
    pub events: Vec<Event>,
    pub stats: QueueStats,
    next_fence_id: u64,
    next_event_id: u64,
}

#[derive(Debug, Clone, Default)]
pub struct QueueStats {
    pub total_dispatches: u64,
    pub total_wave_ops: u64,
    pub total_barriers: u64,
    pub total_copies: u64,
    pub submitted_command_lists: u64,
}

impl ComputeQueue {
    pub fn new() -> Self {
        Self {
            pending_commands: Vec::new(),
            fences: Vec::new(),
            events: Vec::new(),
            stats: QueueStats::default(),
            next_fence_id: 0,
            next_event_id: 0,
        }
    }

    pub fn submit(&mut self, cmd_list: &CommandList) {
        for cmd in &cmd_list.commands {
            self.pending_commands.push(cmd.clone());
        }
        self.stats.submitted_command_lists += 1;
    }

    pub fn dispatch_immediate(&mut self, x: u32, y: u32, z: u32, shader: &str) {
        self.pending_commands.push(ComputeCommand::Dispatch {
            x,
            y,
            z,
            shader: shader.to_string(),
        });
    }

    pub fn create_fence(&mut self, initial_value: u64) -> u64 {
        let id = self.next_fence_id;
        self.next_fence_id += 1;
        self.fences.push(Fence {
            id,
            value: initial_value,
            signaled: false,
        });
        id
    }

    pub fn signal_fence(&mut self, fence_id: u64, value: u64) {
        if let Some(fence) = self.fences.iter_mut().find(|f| f.id == fence_id) {
            fence.value = value;
            fence.signaled = true;
        }
    }

    pub fn wait_fence(&self, fence_id: u64, wait_value: u64) -> bool {
        if let Some(fence) = self.fences.iter().find(|f| f.id == fence_id) {
            fence.value >= wait_value
        } else {
            false
        }
    }

    pub fn create_event(&mut self) -> u64 {
        let id = self.next_event_id;
        self.next_event_id += 1;
        self.events.push(Event {
            id,
            signaled: false,
        });
        id
    }

    pub fn set_event(&mut self, event_id: u64) {
        if let Some(event) = self.events.iter_mut().find(|e| e.id == event_id) {
            event.signaled = true;
        }
    }

    pub fn reset_event(&mut self, event_id: u64) {
        if let Some(event) = self.events.iter_mut().find(|e| e.id == event_id) {
            event.signaled = false;
        }
    }

    pub fn execute_all(&mut self, estimated_wave_ops_per_dispatch: u64) {
        for cmd in &self.pending_commands {
            match cmd {
                ComputeCommand::Dispatch { .. } | ComputeCommand::DispatchIndirect { .. } => {
                    self.stats.total_dispatches += 1;
                    self.stats.total_wave_ops += estimated_wave_ops_per_dispatch;
                }
                ComputeCommand::CopyTexture { .. } | ComputeCommand::CopyBuffer { .. } => {
                    self.stats.total_copies += 1;
                }
                ComputeCommand::Barrier(_) => {
                    self.stats.total_barriers += 1;
                }
                ComputeCommand::ClearUav { .. } => {}
                ComputeCommand::SetMarker(_) => {}
                ComputeCommand::BeginEvent(_) => {}
                ComputeCommand::EndEvent => {}
            }
        }
        self.pending_commands.clear();
    }

    pub fn get_stats(&self) -> &QueueStats {
        &self.stats
    }

    pub fn clear(&mut self) {
        self.pending_commands.clear();
    }
}

impl Default for ComputeQueue {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_command_list_record() {
        let mut cmd_list = CommandList::new("test_list");
        assert!(!cmd_list.is_recording);
        assert_eq!(cmd_list.commands.len(), 0);

        cmd_list.begin();
        assert!(cmd_list.is_recording);

        cmd_list.dispatch(8, 8, 1, "test_shader");
        cmd_list.set_marker("after_dispatch");

        cmd_list.end();
        assert!(!cmd_list.is_recording);
        assert_eq!(cmd_list.commands.len(), 2);
    }

    #[test]
    fn test_command_list_dispatch() {
        let mut cmd_list = CommandList::new("dispatch_test");
        cmd_list.begin();
        cmd_list.dispatch(16, 16, 2, "compute_shader");
        cmd_list.end();

        assert_eq!(cmd_list.commands.len(), 1);
        match &cmd_list.commands[0] {
            ComputeCommand::Dispatch { x, y, z, shader } => {
                assert_eq!(*x, 16);
                assert_eq!(*y, 16);
                assert_eq!(*z, 2);
                assert_eq!(shader, "compute_shader");
            }
            _ => panic!("Expected Dispatch command"),
        }
    }

    #[test]
    fn test_queue_submit() {
        let mut queue = ComputeQueue::new();
        let mut cmd_list = CommandList::new("submit_test");
        cmd_list.begin();
        cmd_list.dispatch(4, 4, 1, "shader_a");
        cmd_list.dispatch(8, 8, 1, "shader_b");
        cmd_list.end();

        assert_eq!(queue.pending_commands.len(), 0);
        queue.submit(&cmd_list);
        assert_eq!(queue.pending_commands.len(), 2);
        assert_eq!(queue.stats.submitted_command_lists, 1);
    }

    #[test]
    fn test_fence_signal_wait() {
        let mut queue = ComputeQueue::new();
        let fence_id = queue.create_fence(0);

        assert!(!queue.wait_fence(fence_id, 5));

        queue.signal_fence(fence_id, 3);
        assert!(!queue.wait_fence(fence_id, 5));
        assert!(queue.wait_fence(fence_id, 2));

        queue.signal_fence(fence_id, 10);
        assert!(queue.wait_fence(fence_id, 5));
        assert!(queue.wait_fence(fence_id, 10));
    }

    #[test]
    fn test_event_set_reset() {
        let mut queue = ComputeQueue::new();
        let event_id = queue.create_event();

        assert!(!queue.events.iter().find(|e| e.id == event_id).unwrap().signaled);

        queue.set_event(event_id);
        assert!(queue.events.iter().find(|e| e.id == event_id).unwrap().signaled);

        queue.reset_event(event_id);
        assert!(!queue.events.iter().find(|e| e.id == event_id).unwrap().signaled);
    }

    #[test]
    fn test_barrier_types() {
        let mut cmd_list = CommandList::new("barrier_test");
        cmd_list.begin();
        cmd_list.barrier(BarrierType::Uav);
        cmd_list.barrier(BarrierType::Resource);
        cmd_list.barrier(BarrierType::Aliasing);
        cmd_list.barrier(BarrierType::All);
        cmd_list.end();

        assert_eq!(cmd_list.commands.len(), 4);

        let mut queue = ComputeQueue::new();
        queue.submit(&cmd_list);
        queue.execute_all(100);

        assert_eq!(queue.stats.total_barriers, 4);
    }

    #[test]
    fn test_stats_accumulation() {
        let mut queue = ComputeQueue::new();

        queue.dispatch_immediate(1, 1, 1, "shader1");
        queue.dispatch_immediate(2, 2, 1, "shader2");

        let mut cmd_list = CommandList::new("stats_test");
        cmd_list.begin();
        cmd_list.dispatch(4, 4, 1, "shader3");
        cmd_list.copy_texture(0, 1);
        cmd_list.barrier(BarrierType::Uav);
        cmd_list.end();

        queue.submit(&cmd_list);
        queue.execute_all(50);

        assert_eq!(queue.stats.total_dispatches, 3);
        assert_eq!(queue.stats.total_wave_ops, 150);
        assert_eq!(queue.stats.total_copies, 1);
        assert_eq!(queue.stats.total_barriers, 1);
        assert_eq!(queue.stats.submitted_command_lists, 1);
    }

    #[test]
    fn test_clear_uav() {
        let mut cmd_list = CommandList::new("clear_uav_test");
        cmd_list.begin();
        cmd_list.clear_uav(0, [1.0, 0.5, 0.0, 1.0]);
        cmd_list.end();

        assert_eq!(cmd_list.commands.len(), 1);
        match &cmd_list.commands[0] {
            ComputeCommand::ClearUav { slot, value } => {
                assert_eq!(*slot, 0);
                assert_eq!(*value, [1.0, 0.5, 0.0, 1.0]);
            }
            _ => panic!("Expected ClearUav command"),
        }
    }

    #[test]
    fn test_multiple_submits() {
        let mut queue = ComputeQueue::new();

        let mut list1 = CommandList::new("list1");
        list1.begin();
        list1.dispatch(1, 1, 1, "shader1");
        list1.end();

        let mut list2 = CommandList::new("list2");
        list2.begin();
        list2.dispatch(2, 2, 1, "shader2");
        list2.dispatch(3, 3, 1, "shader3");
        list2.end();

        queue.submit(&list1);
        queue.submit(&list2);

        assert_eq!(queue.pending_commands.len(), 3);
        assert_eq!(queue.stats.submitted_command_lists, 2);

        queue.execute_all(10);
        assert_eq!(queue.stats.total_dispatches, 3);
        assert_eq!(queue.stats.total_wave_ops, 30);
    }

    #[test]
    fn test_marker_events() {
        let mut cmd_list = CommandList::new("marker_test");
        cmd_list.begin();
        cmd_list.set_marker("start_marker");
        cmd_list.dispatch(1, 1, 1, "shader_a");
        cmd_list.set_marker("mid_marker");
        cmd_list.dispatch(2, 2, 1, "shader_b");
        cmd_list.set_marker("end_marker");
        cmd_list.end();

        assert_eq!(cmd_list.commands.len(), 5);

        let markers: Vec<&str> = cmd_list
            .commands
            .iter()
            .filter_map(|cmd| match cmd {
                ComputeCommand::SetMarker(name) => Some(name.as_str()),
                _ => None,
            })
            .collect();

        assert_eq!(markers, vec!["start_marker", "mid_marker", "end_marker"]);
    }
}
