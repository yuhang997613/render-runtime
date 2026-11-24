use crate::emram::{EmramAllocation, EmramManager};
use crate::pcu::TaskDomain;
use crate::{Result, WeaveRtError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryType {
    Emram,
    Hbm3e,
    Lpddr5x,
}

#[derive(Debug, Clone)]
pub struct MemoryRegion {
    pub region_type: MemoryType,
    pub base_addr: u64,
    pub size_bytes: u64,
    pub mapped_pcus: Vec<u32>,
}

#[derive(Debug, Clone)]
struct HbmAllocation {
    offset: u64,
    size: u64,
}

#[derive(Debug)]
pub struct MemoryManager {
    emram: EmramManager,
    hbm_size_bytes: u64,
    hbm_used: u64,
    hbm_allocs: Vec<HbmAllocation>,
    l2_cache_dirty: bool,
    regions: Vec<MemoryRegion>,
    next_addr: u64,
}

impl MemoryManager {
    pub fn new(hbm_gb: f64) -> Self {
        let emram_mb = 4096;
        let hbm_bytes = (hbm_gb * 1024.0 * 1024.0 * 1024.0) as u64;
        let mut regions = Vec::new();

        regions.push(MemoryRegion {
            region_type: MemoryType::Emram,
            base_addr: 0,
            size_bytes: emram_mb as u64 * 1024 * 1024,
            mapped_pcus: Vec::new(),
        });
        regions.push(MemoryRegion {
            region_type: MemoryType::Hbm3e,
            base_addr: emram_mb as u64 * 1024 * 1024,
            size_bytes: hbm_bytes,
            mapped_pcus: Vec::new(),
        });

        Self {
            emram: EmramManager::new(emram_mb),
            hbm_size_bytes: hbm_bytes,
            hbm_used: 0,
            hbm_allocs: Vec::new(),
            l2_cache_dirty: false,
            regions,
            next_addr: emram_mb as u64 * 1024 * 1024 + hbm_bytes,
        }
    }

    pub fn allocate_emram(&mut self, size: u64, domain: TaskDomain) -> Result<EmramAllocation> {
        self.emram.allocate(size, domain)
    }

    pub fn free_emram(&mut self, allocation: EmramAllocation) {
        self.emram.free(allocation);
    }

    pub fn allocate_hbm(&mut self, size: u64) -> Result<u64> {
        if self.hbm_used + size > self.hbm_size_bytes {
            return Err(WeaveRtError::OutOfMemory);
        }

        let offset = self
            .hbm_allocs
            .last()
            .map(|a| a.offset + a.size)
            .unwrap_or(self.regions[1].base_addr);

        self.hbm_allocs.push(HbmAllocation { offset, size });
        self.hbm_used += size;
        Ok(offset)
    }

    pub fn copy_gpu_to_gpu(&mut self, _src: u64, _dst: u64, _size: u64) {
        self.l2_cache_dirty = true;
    }

    pub fn copy_gpu_to_cpu(&mut self) {
        self.l2_cache_dirty = false;
    }

    pub fn copy_cpu_to_gpu(&mut self) {
        self.l2_cache_dirty = true;
    }

    pub fn flush_l2(&mut self) {
        self.l2_cache_dirty = false;
    }

    pub fn get_bandwidth_gbs(&self, mtype: MemoryType) -> f64 {
        match mtype {
            MemoryType::Emram => 8192.0,
            MemoryType::Hbm3e => 1638.4,
            MemoryType::Lpddr5x => 100.0,
        }
    }

    pub fn get_emram_used_bytes(&self) -> u64 {
        self.emram.get_used_bytes()
    }

    pub fn get_emram_free_bytes(&self) -> u64 {
        self.emram.get_free_bytes()
    }

    pub fn get_hbm_used_bytes(&self) -> u64 {
        self.hbm_used
    }

    pub fn get_hbm_free_bytes(&self) -> u64 {
        self.hbm_size_bytes.saturating_sub(self.hbm_used)
    }

    pub fn emram_manager(&self) -> &EmramManager {
        &self.emram
    }
}

impl Clone for MemoryManager {
    fn clone(&self) -> Self {
        Self {
            emram: self.emram.clone(),
            hbm_size_bytes: self.hbm_size_bytes,
            hbm_used: self.hbm_used,
            hbm_allocs: self.hbm_allocs.clone(),
            l2_cache_dirty: self.l2_cache_dirty,
            regions: self.regions.clone(),
            next_addr: self.next_addr,
        }
    }
}
