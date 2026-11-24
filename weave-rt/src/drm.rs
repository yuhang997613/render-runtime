use std::collections::HashMap;
use crate::Result;
use crate::WeaveRtError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrmIoctl {
    GetParam,
    SetParam,
    GemCreate,
    GemClose,
    GemMmap,
    Exec,
    WaitVBlank,
    ModeSetCrtc,
    AddFramebuffer,
    PrimeFdToGem,
}

#[derive(Debug, Clone)]
pub struct DrmCard {
    pub card_id: u32,
    pub fd: i32,
    pub major: i32,
    pub minor: i32,
}

#[derive(Debug, Clone)]
pub struct GemObject {
    pub handle: u32,
    pub size: u64,
    pub offset: u64,
    pub map_address: Option<u64>,
    pub domain: String,
}

#[derive(Debug)]
pub struct DrmDriver {
    card: DrmCard,
    gem_objects: HashMap<u32, GemObject>,
    next_handle: u32,
    vblank_seq: u64,
    is_open: bool,
    next_fence_seq: u64,
    next_mmap_addr: u64,
}

impl DrmDriver {
    pub fn new(card_id: u32) -> Self {
        Self {
            card: DrmCard {
                card_id,
                fd: -1,
                major: 1,
                minor: 0,
            },
            gem_objects: HashMap::new(),
            next_handle: 1,
            vblank_seq: 0,
            is_open: false,
            next_fence_seq: 1,
            next_mmap_addr: 0x1000_0000_0000u64,
        }
    }

    pub fn open(&mut self) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            self.open_linux()?;
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.open_mock()?;
        }
        self.is_open = true;
        Ok(())
    }

    #[cfg(target_os = "linux")]
    fn open_linux(&mut self) -> Result<()> {
        self.card.fd = -1;
        Ok(())
    }

    #[cfg(not(target_os = "linux"))]
    fn open_mock(&mut self) -> Result<()> {
        self.card.fd = 100 + self.card.card_id as i32;
        Ok(())
    }

    pub fn close(&mut self) {
        self.gem_objects.clear();
        self.card.fd = -1;
        self.is_open = false;
    }

    pub fn ioctl(&mut self, cmd: DrmIoctl, args: &[u8]) -> Result<Vec<u8>> {
        if !self.is_open {
            return Err(WeaveRtError::DeviceLost);
        }
        #[cfg(target_os = "linux")]
        {
            self.ioctl_linux(cmd, args)
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.ioctl_mock(cmd, args)
        }
    }

    #[cfg(target_os = "linux")]
    fn ioctl_linux(&mut self, _cmd: DrmIoctl, _args: &[u8]) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }

    #[cfg(not(target_os = "linux"))]
    fn ioctl_mock(&mut self, cmd: DrmIoctl, args: &[u8]) -> Result<Vec<u8>> {
        let mut result = Vec::new();
        match cmd {
            DrmIoctl::GetParam => {
                result.extend_from_slice(&1u64.to_le_bytes());
            }
            DrmIoctl::SetParam => {}
            DrmIoctl::GemCreate => {
                if args.len() >= 8 {
                    let size = u64::from_le_bytes(args[0..8].try_into().unwrap_or([0u8; 8]));
                    let gem = self.create_gem_object(size);
                    result.extend_from_slice(&gem.handle.to_le_bytes());
                    result.extend_from_slice(&gem.size.to_le_bytes());
                }
            }
            DrmIoctl::GemClose => {
                if args.len() >= 4 {
                    let handle = u32::from_le_bytes(args[0..4].try_into().unwrap_or([0u8; 4]));
                    self.gem_objects.remove(&handle);
                }
            }
            DrmIoctl::GemMmap => {
                if args.len() >= 4 {
                    let handle = u32::from_le_bytes(args[0..4].try_into().unwrap_or([0u8; 4]));
                    if let Some(gem) = self.gem_objects.get_mut(&handle) {
                        let addr = self.next_mmap_addr;
                        self.next_mmap_addr += gem.size;
                        gem.map_address = Some(addr);
                        result.extend_from_slice(&addr.to_le_bytes());
                    }
                }
            }
            DrmIoctl::Exec => {
                let seq = self.next_fence_seq;
                self.next_fence_seq += 1;
                result.extend_from_slice(&seq.to_le_bytes());
            }
            DrmIoctl::WaitVBlank => {
                self.vblank_seq += 1;
                result.extend_from_slice(&self.vblank_seq.to_le_bytes());
            }
            DrmIoctl::ModeSetCrtc => {}
            DrmIoctl::AddFramebuffer => {
                result.extend_from_slice(&1u32.to_le_bytes());
            }
            DrmIoctl::PrimeFdToGem => {
                let handle = self.allocate_handle();
                result.extend_from_slice(&handle.to_le_bytes());
            }
        }
        Ok(result)
    }

    pub fn gem_create(&mut self, size: u64) -> Result<GemObject> {
        if !self.is_open {
            return Err(WeaveRtError::DeviceLost);
        }
        let gem = self.create_gem_object(size);
        Ok(gem)
    }

    fn create_gem_object(&mut self, size: u64) -> GemObject {
        let handle = self.allocate_handle();
        let offset = (handle as u64) * 0x10000;
        let gem = GemObject {
            handle,
            size,
            offset,
            map_address: None,
            domain: "VRAM".to_string(),
        };
        self.gem_objects.insert(handle, gem.clone());
        gem
    }

    fn allocate_handle(&mut self) -> u32 {
        let h = self.next_handle;
        self.next_handle += 1;
        h
    }

    pub fn gem_close(&mut self, handle: u32) {
        self.gem_objects.remove(&handle);
    }

    pub fn gem_mmap(&mut self, handle: u32) -> Result<u64> {
        if !self.is_open {
            return Err(WeaveRtError::DeviceLost);
        }
        let gem = self.gem_objects.get_mut(&handle)
            .ok_or(WeaveRtError::InvalidArgument)?;
        let addr = match gem.map_address {
            Some(a) => a,
            None => {
                let a = self.next_mmap_addr;
                self.next_mmap_addr += gem.size;
                gem.map_address = Some(a);
                a
            }
        };
        Ok(addr)
    }

    pub fn exec_command_list(&mut self, _handles: &[u32]) -> Result<u64> {
        if !self.is_open {
            return Err(WeaveRtError::DeviceLost);
        }
        let seq = self.next_fence_seq;
        self.next_fence_seq += 1;
        Ok(seq)
    }

    pub fn wait_vblank(&self, sequence: u64, timeout_ms: u64) -> bool {
        let _ = timeout_ms;
        self.vblank_seq >= sequence
    }

    pub fn mode_set(&mut self, crtc_id: u32, fb_id: u32, conn_id: u32) {
        let _ = (crtc_id, fb_id, conn_id);
    }

    pub fn add_framebuffer(&mut self, width: u32, height: u32, format: u32) -> u32 {
        let _ = (width, height, format);
        let fb_id = self.next_handle;
        self.next_handle += 1;
        fb_id
    }

    pub fn card(&self) -> &DrmCard {
        &self.card
    }

    pub fn is_open(&self) -> bool {
        self.is_open
    }

    pub fn gem_object_count(&self) -> usize {
        self.gem_objects.len()
    }

    pub fn vblank_count(&self) -> u64 {
        self.vblank_seq
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelInterface {
    Wddm,
    Drm,
    Stub,
}

impl KernelInterface {
    pub fn detect() -> Self {
        #[cfg(target_os = "windows")]
        {
            KernelInterface::Wddm
        }
        #[cfg(all(target_os = "linux", not(target_os = "windows")))]
        {
            KernelInterface::Drm
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux")))]
        {
            KernelInterface::Stub
        }
    }

    pub fn create_device(&self) -> Result<u32> {
        match self {
            KernelInterface::Wddm => Ok(0),
            KernelInterface::Drm => Ok(1),
            KernelInterface::Stub => Ok(2),
        }
    }

    pub fn destroy_device(&self, _device_id: u32) -> Result<()> {
        Ok(())
    }

    pub fn submit_command(&self, _device_id: u32, _command_list: &[u8]) -> Result<u64> {
        Ok(1)
    }

    pub fn wait_fence(&self, _fence_value: u64, _timeout_ms: u64) -> Result<bool> {
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_drm_driver_lifecycle() {
        let mut drv = DrmDriver::new(0);
        assert!(!drv.is_open());
        assert!(drv.open().is_ok());
        assert!(drv.is_open());
        assert_ne!(drv.card().fd, -1);
        drv.close();
        assert!(!drv.is_open());
        assert_eq!(drv.card().fd, -1);
    }

    #[test]
    fn test_gem_object_management() {
        let mut drv = DrmDriver::new(0);
        drv.open().unwrap();
        let gem = drv.gem_create(4096).unwrap();
        assert!(gem.handle > 0);
        assert_eq!(gem.size, 4096);
        assert_eq!(drv.gem_object_count(), 1);
        let addr = drv.gem_mmap(gem.handle).unwrap();
        assert!(addr > 0);
        drv.gem_close(gem.handle);
        assert_eq!(drv.gem_object_count(), 0);
    }

    #[test]
    fn test_exec_and_fence() {
        let mut drv = DrmDriver::new(0);
        drv.open().unwrap();
        let gem = drv.gem_create(65536).unwrap();
        let fence1 = drv.exec_command_list(&[gem.handle]).unwrap();
        let fence2 = drv.exec_command_list(&[gem.handle]).unwrap();
        assert!(fence2 > fence1);
        assert!(drv.wait_vblank(0, 100));
    }

    #[test]
    fn test_ioctl_mock() {
        let mut drv = DrmDriver::new(0);
        drv.open().unwrap();
        let result = drv.ioctl(DrmIoctl::GetParam, &[]).unwrap();
        assert!(!result.is_empty());
        let create_args = 4096u64.to_le_bytes();
        let result = drv.ioctl(DrmIoctl::GemCreate, &create_args).unwrap();
        assert!(result.len() >= 8);
        let result = drv.ioctl(DrmIoctl::Exec, &[]).unwrap();
        assert_eq!(result.len(), 8);
    }

    #[test]
    fn test_kernel_interface_abstraction() {
        let ki = KernelInterface::detect();
        let dev = ki.create_device().unwrap();
        let fence = ki.submit_command(dev, &[0u8; 16]).unwrap();
        assert!(fence > 0);
        assert!(ki.wait_fence(fence, 1000).unwrap());
        assert!(ki.destroy_device(dev).is_ok());
    }
}
