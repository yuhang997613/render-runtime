#[derive(Debug, Default, Clone)]
pub struct WddmMiniport {
    adapter_started: bool,
    device_count: u32,
}

impl WddmMiniport {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn adapter_start(&mut self) -> bool {
        self.adapter_started = true;
        true
    }

    pub fn adapter_stop(&mut self) {
        self.adapter_started = false;
    }

    pub fn create_device(&mut self) -> u32 {
        let id = self.device_count;
        self.device_count += 1;
        id
    }

    pub fn destroy_device(&mut self, _device_id: u32) {
        self.device_count = self.device_count.saturating_sub(1);
    }

    pub fn patch_command_list(&self, _command_list_id: u64) {
    }

    pub fn submit_command(&self, _command_list_id: u64) -> u64 {
        1
    }

    pub fn dma_completed(&self, _fence_value: u64) -> bool {
        true
    }

    pub fn build_paging_buffer(&self, _size: u64) -> u64 {
        0
    }
}

#[derive(Debug, Default, Clone)]
pub struct WddmUmd {
    adapter_opened: bool,
    context_count: u32,
}

impl WddmUmd {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn open_adapter(&mut self) -> bool {
        self.adapter_opened = true;
        true
    }

    pub fn create_context(&mut self) -> u32 {
        let id = self.context_count;
        self.context_count += 1;
        id
    }

    pub fn allocate_resource(&self, _size: u64) -> u64 {
        0x1000
    }

    pub fn free_resource(&self, _resource: u64) {
    }

    pub fn render(&self, _cmdbuf: &[u8]) {
    }

    pub fn present(&self) {
    }
}

#[cfg(target_os = "windows")]
pub mod windows {
    use super::*;

    pub fn create_miniport() -> WddmMiniport {
        WddmMiniport::new()
    }

    pub fn create_umd() -> WddmUmd {
        WddmUmd::new()
    }
}

#[cfg(not(target_os = "windows"))]
pub mod mock {
    use super::*;

    pub fn create_miniport() -> WddmMiniport {
        let mut mp = WddmMiniport::new();
        mp.adapter_start();
        mp
    }

    pub fn create_umd() -> WddmUmd {
        let mut umd = WddmUmd::new();
        umd.open_adapter();
        umd
    }
}
