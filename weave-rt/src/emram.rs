use crate::pcu::TaskDomain;
use crate::{Result, WeaveRtError};

#[derive(Debug, Clone)]
pub struct EmramConfig {
    pub total_size_mb: u64,
    pub bank_size_kb: u64,
    pub num_banks: u32,
}

#[derive(Debug, Clone)]
pub struct EmramAllocation {
    pub id: u64,
    pub offset_bytes: u64,
    pub size_bytes: u64,
    pub bank_mask: u32,
    pub domain: TaskDomain,
}

#[derive(Debug)]
pub struct EmramManager {
    config: EmramConfig,
    bank_bitmap: Vec<u64>,
    allocations: Vec<EmramAllocation>,
    next_id: u64,
    used_bytes: u64,
}

impl EmramManager {
    pub fn new(total_mb: u64) -> Self {
        let bank_size_kb = 1024;
        let bank_size_bytes = bank_size_kb * 1024;
        let total_bytes = total_mb * 1024 * 1024;
        let num_banks = (total_bytes / bank_size_bytes) as u32;
        let bitmap_size = (num_banks as usize + 63) / 64;

        Self {
            config: EmramConfig {
                total_size_mb: total_mb,
                bank_size_kb,
                num_banks,
            },
            bank_bitmap: vec![0u64; bitmap_size],
            allocations: Vec::new(),
            next_id: 1,
            used_bytes: 0,
        }
    }

    fn find_free_banks(&self, banks_needed: u32) -> Option<u32> {
        let mut consecutive = 0u32;
        let mut start = 0u32;
        for i in 0..self.config.num_banks {
            if !self.is_bank_allocated(i) {
                if consecutive == 0 {
                    start = i;
                }
                consecutive += 1;
                if consecutive >= banks_needed {
                    return Some(start);
                }
            } else {
                consecutive = 0;
            }
        }
        None
    }

    fn is_bank_allocated(&self, bank: u32) -> bool {
        let idx = (bank / 64) as usize;
        let bit = bank % 64;
        (self.bank_bitmap[idx] & (1u64 << bit)) != 0
    }

    fn set_bank(&mut self, bank: u32, allocated: bool) {
        let idx = (bank / 64) as usize;
        let bit = bank % 64;
        if allocated {
            self.bank_bitmap[idx] |= 1u64 << bit;
        } else {
            self.bank_bitmap[idx] &= !(1u64 << bit);
        }
    }

    pub fn allocate(&mut self, size_bytes: u64, domain: TaskDomain) -> Result<EmramAllocation> {
        let bank_size_bytes = self.config.bank_size_kb * 1024;
        let banks_needed = ((size_bytes + bank_size_bytes - 1) / bank_size_bytes) as u32;

        if banks_needed > self.config.num_banks {
            return Err(WeaveRtError::OutOfMemory);
        }

        let start_bank = self.find_free_banks(banks_needed)
            .ok_or(WeaveRtError::OutOfMemory)?;

        let mut bank_mask = 0u32;
        for i in 0..banks_needed {
            self.set_bank(start_bank + i, true);
            if i < 32 {
                bank_mask |= 1u32 << i;
            }
        }

        let alloc_size = banks_needed as u64 * bank_size_bytes;
        let id = self.next_id;
        self.next_id += 1;
        self.used_bytes += alloc_size;

        let alloc = EmramAllocation {
            id,
            offset_bytes: start_bank as u64 * bank_size_bytes,
            size_bytes: alloc_size,
            bank_mask,
            domain,
        };
        self.allocations.push(alloc.clone());
        Ok(alloc)
    }

    pub fn free(&mut self, allocation: EmramAllocation) {
        if let Some(pos) = self.allocations.iter().position(|a| a.id == allocation.id) {
            self.allocations.remove(pos);
        }

        let bank_size_bytes = self.config.bank_size_kb * 1024;
        let start_bank = (allocation.offset_bytes / bank_size_bytes) as u32;
        let banks_used = (allocation.size_bytes / bank_size_bytes) as u32;

        for i in 0..banks_used {
            self.set_bank(start_bank + i, false);
        }

        self.used_bytes = self.used_bytes.saturating_sub(allocation.size_bytes);
    }

    pub fn defragment(&mut self) {
        let mut allocs = self.allocations.drain(..).collect::<Vec<_>>();
        self.bank_bitmap.fill(0);
        self.used_bytes = 0;

        for alloc in &mut allocs {
            let bank_size_bytes = self.config.bank_size_kb * 1024;
            let banks_needed = (alloc.size_bytes / bank_size_bytes) as u32;
            if let Some(start_bank) = self.find_free_banks(banks_needed) {
                alloc.offset_bytes = start_bank as u64 * bank_size_bytes;
                for i in 0..banks_needed {
                    self.set_bank(start_bank + i, true);
                }
                self.used_bytes += alloc.size_bytes;
            }
        }
        self.allocations = allocs;
    }

    pub fn get_used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn get_free_bytes(&self) -> u64 {
        let total = self.config.total_size_mb * 1024 * 1024;
        total.saturating_sub(self.used_bytes)
    }
}

impl Clone for EmramManager {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            bank_bitmap: self.bank_bitmap.clone(),
            allocations: self.allocations.clone(),
            next_id: self.next_id,
            used_bytes: self.used_bytes,
        }
    }
}
