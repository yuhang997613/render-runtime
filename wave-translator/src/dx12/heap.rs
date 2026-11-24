#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DescriptorHeapType {
    CbvSrvUav,
    Sampler,
    Rtv,
    Dsv,
}

#[derive(Debug, Clone)]
pub struct WaveDescriptorHeap {
    pub heap_type: DescriptorHeapType,
    pub num_descriptors: u32,
    pub descriptor_size: u32,
    pub cpu_base: u64,
    pub gpu_base: u64,
    pub allocated: Vec<bool>,
    next_free: usize,
}

impl WaveDescriptorHeap {
    pub fn new(heap_type: DescriptorHeapType, count: u32) -> Self {
        let descriptor_size = match heap_type {
            DescriptorHeapType::CbvSrvUav => 32,
            DescriptorHeapType::Sampler => 32,
            DescriptorHeapType::Rtv => 32,
            DescriptorHeapType::Dsv => 32,
        };
        Self {
            heap_type,
            num_descriptors: count,
            descriptor_size,
            cpu_base: 0x1000000,
            gpu_base: 0x2000000,
            allocated: vec![false; count as usize],
            next_free: 0,
        }
    }

    pub fn allocate(&mut self) -> Option<usize> {
        for i in self.next_free..self.num_descriptors as usize {
            if !self.allocated[i] {
                self.allocated[i] = true;
                self.next_free = i + 1;
                return Some(i);
            }
        }
        for i in 0..self.next_free {
            if !self.allocated[i] {
                self.allocated[i] = true;
                self.next_free = i + 1;
                return Some(i);
            }
        }
        None
    }

    pub fn free(&mut self, index: usize) {
        if index < self.num_descriptors as usize {
            self.allocated[index] = false;
            if index < self.next_free {
                self.next_free = index;
            }
        }
    }

    pub fn get_cpu_descriptor_handle(&self, index: usize) -> u64 {
        self.cpu_base + index as u64 * self.descriptor_size as u64
    }

    pub fn get_gpu_descriptor_handle(&self, index: usize) -> u64 {
        self.gpu_base + index as u64 * self.descriptor_size as u64
    }
}
