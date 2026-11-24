use crate::Format;
use super::resource::WaveResource;

#[derive(Debug, Clone)]
pub struct WaveSwapchain {
    pub width: u32,
    pub height: u32,
    pub format: Format,
    pub buffer_count: u8,
    pub buffers: Vec<WaveResource>,
    pub current_buffer: u8,
    pub vsync: bool,
    pub present_flags: u32,
}

impl WaveSwapchain {
    pub fn new(width: u32, height: u32, format: Format, buffer_count: u8) -> Self {
        let count = buffer_count.max(2);
        let mut buffers = Vec::with_capacity(count as usize);
        for _ in 0..count {
            buffers.push(WaveResource::new_texture2d(width as u64, height, format, 1));
        }
        Self {
            width,
            height,
            format,
            buffer_count: count,
            buffers,
            current_buffer: 0,
            vsync: true,
            present_flags: 0,
        }
    }

    pub fn present(&mut self, sync_interval: u32, flags: u32) {
        self.vsync = sync_interval > 0;
        self.present_flags = flags;
        self.current_buffer = (self.current_buffer + 1) % self.buffer_count;
    }

    pub fn get_current_back_buffer_index(&self) -> u8 {
        self.current_buffer
    }

    pub fn resize_buffers(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
        let count = self.buffer_count as usize;
        self.buffers.clear();
        for _ in 0..count {
            self.buffers.push(WaveResource::new_texture2d(width as u64, height, self.format, 1));
        }
        self.current_buffer = 0;
    }
}
