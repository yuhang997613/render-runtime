#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DescriptorType {
    Cbv,
    Srv,
    Uav,
    Sampler,
    Rtv,
    Dsv,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureFormat {
    R8G8B8A8Unorm,
    B8G8R8A8Unorm,
    R32G32B32A32Float,
    D32Float,
    Bc7Unorm,
    R32Float,
    R16G16B16A16Float,
    R8Unorm,
}

#[derive(Debug, Clone, Copy)]
pub struct Descriptor {
    pub desc_type: DescriptorType,
    pub gpu_ptr: u64,
    pub size_bytes: u64,
    pub format: TextureFormat,
}

impl Default for Descriptor {
    fn default() -> Self {
        Self {
            desc_type: DescriptorType::Cbv,
            gpu_ptr: 0,
            size_bytes: 0,
            format: TextureFormat::R8G8B8A8Unorm,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DescriptorHeap {
    pub heap_type: DescriptorType,
    pub descriptors: Vec<Descriptor>,
    pub cpu_handle_base: u64,
    pub gpu_handle_base: u64,
}

impl DescriptorHeap {
    pub fn new(heap_type: DescriptorType, capacity: u32) -> Self {
        Self {
            heap_type,
            descriptors: vec![Descriptor::default(); capacity as usize],
            cpu_handle_base: 0,
            gpu_handle_base: 0,
        }
    }

    pub fn create_cbv(&mut self, index: u32, gpu_ptr: u64, size: u64) {
        if (index as usize) < self.descriptors.len() {
            self.descriptors[index as usize] = Descriptor {
                desc_type: DescriptorType::Cbv,
                gpu_ptr,
                size_bytes: size,
                format: TextureFormat::R8G8B8A8Unorm,
            };
        }
    }

    pub fn create_srv(
        &mut self,
        index: u32,
        gpu_ptr: u64,
        size: u64,
        format: TextureFormat,
    ) {
        if (index as usize) < self.descriptors.len() {
            self.descriptors[index as usize] = Descriptor {
                desc_type: DescriptorType::Srv,
                gpu_ptr,
                size_bytes: size,
                format,
            };
        }
    }

    pub fn create_uav(
        &mut self,
        index: u32,
        gpu_ptr: u64,
        size: u64,
        format: TextureFormat,
    ) {
        if (index as usize) < self.descriptors.len() {
            self.descriptors[index as usize] = Descriptor {
                desc_type: DescriptorType::Uav,
                gpu_ptr,
                size_bytes: size,
                format,
            };
        }
    }

    pub fn create_rtv(
        &mut self,
        index: u32,
        gpu_ptr: u64,
        size: u64,
        format: TextureFormat,
    ) {
        if (index as usize) < self.descriptors.len() {
            self.descriptors[index as usize] = Descriptor {
                desc_type: DescriptorType::Rtv,
                gpu_ptr,
                size_bytes: size,
                format,
            };
        }
    }

    pub fn create_dsv(
        &mut self,
        index: u32,
        gpu_ptr: u64,
        size: u64,
        format: TextureFormat,
    ) {
        if (index as usize) < self.descriptors.len() {
            self.descriptors[index as usize] = Descriptor {
                desc_type: DescriptorType::Dsv,
                gpu_ptr,
                size_bytes: size,
                format,
            };
        }
    }

    pub fn get_cpu_handle(&self, index: u32) -> u64 {
        self.cpu_handle_base + (index as u64) * 32
    }

    pub fn copy_descriptors(
        &mut self,
        dst_start: u32,
        src: &DescriptorHeap,
        src_start: u32,
        count: u32,
    ) {
        for i in 0..count {
            let dst_idx = (dst_start + i) as usize;
            let src_idx = (src_start + i) as usize;
            if dst_idx < self.descriptors.len() && src_idx < src.descriptors.len() {
                self.descriptors[dst_idx] = src.descriptors[src_idx];
            }
        }
    }
}
