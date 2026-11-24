use crate::queue::CommandQueue;
use crate::{Result, WeaveRtError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandType {
    DispatchCompute,
    DispatchGraphics,
    CopyTexture,
    CopyBuffer,
    ClearRenderTarget,
    DrawIndexed,
    DrawProcedural,
    RayTrace,
    SetRenderState,
    Present,
    Barrier,
}

#[derive(Debug, Clone)]
pub struct Command {
    pub cmd_type: CommandType,
    pub arguments: Vec<u32>,
    pub dependencies: Vec<u64>,
    pub estimated_us: f64,
}

impl Command {
    pub fn new(cmd_type: CommandType) -> Self {
        let estimated_us = match cmd_type {
            CommandType::DispatchCompute => 100.0,
            CommandType::DispatchGraphics => 50.0,
            CommandType::CopyTexture => 20.0,
            CommandType::CopyBuffer => 10.0,
            CommandType::ClearRenderTarget => 5.0,
            CommandType::DrawIndexed => 5.0,
            CommandType::DrawProcedural => 5.0,
            CommandType::RayTrace => 500.0,
            CommandType::SetRenderState => 1.0,
            CommandType::Present => 100.0,
            CommandType::Barrier => 1.0,
        };
        Self {
            cmd_type,
            arguments: Vec::new(),
            dependencies: Vec::new(),
            estimated_us,
        }
    }
}

#[derive(Debug)]
pub struct CommandBuffer {
    commands: Vec<Command>,
    closed: bool,
}

impl CommandBuffer {
    pub fn new() -> Self {
        Self {
            commands: Vec::new(),
            closed: false,
        }
    }

    pub fn push(&mut self, cmd: Command) -> Result<()> {
        if self.closed {
            return Err(WeaveRtError::InvalidCommand);
        }
        self.commands.push(cmd);
        Ok(())
    }

    pub fn reset(&mut self) {
        self.commands.clear();
        self.closed = false;
    }

    pub fn close(&mut self) {
        self.closed = true;
    }

    pub fn execute_on(&mut self, queue: &mut CommandQueue) -> Result<()> {
        self.close();
        queue.submit(self.commands.drain(..).collect())
    }

    pub fn clear_rt(&mut self, rt_handle: u32) -> Result<()> {
        let mut cmd = Command::new(CommandType::ClearRenderTarget);
        cmd.arguments.push(rt_handle);
        self.push(cmd)
    }

    pub fn draw_indexed(&mut self, index_count: u32, start_index: u32, base_vertex: i32) -> Result<()> {
        let mut cmd = Command::new(CommandType::DrawIndexed);
        cmd.arguments.push(index_count);
        cmd.arguments.push(start_index);
        cmd.arguments.push(base_vertex as u32);
        self.push(cmd)
    }

    pub fn dispatch(&mut self, thread_group_x: u32, thread_group_y: u32, thread_group_z: u32) -> Result<()> {
        let mut cmd = Command::new(CommandType::DispatchCompute);
        cmd.arguments.push(thread_group_x);
        cmd.arguments.push(thread_group_y);
        cmd.arguments.push(thread_group_z);
        self.push(cmd)
    }

    pub fn raytrace(&mut self, width: u32, height: u32, depth: u32) -> Result<()> {
        let mut cmd = Command::new(CommandType::RayTrace);
        cmd.arguments.push(width);
        cmd.arguments.push(height);
        cmd.arguments.push(depth);
        self.push(cmd)
    }

    pub fn copy_texture(&mut self, src: u32, dst: u32) -> Result<()> {
        let mut cmd = Command::new(CommandType::CopyTexture);
        cmd.arguments.push(src);
        cmd.arguments.push(dst);
        self.push(cmd)
    }

    pub fn barrier(&mut self) -> Result<()> {
        let cmd = Command::new(CommandType::Barrier);
        self.push(cmd)
    }

    pub fn present(&mut self) -> Result<()> {
        let cmd = Command::new(CommandType::Present);
        self.push(cmd)
    }

    pub fn command_count(&self) -> usize {
        self.commands.len()
    }
}

impl Default for CommandBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for CommandBuffer {
    fn clone(&self) -> Self {
        Self {
            commands: self.commands.clone(),
            closed: self.closed,
        }
    }
}
