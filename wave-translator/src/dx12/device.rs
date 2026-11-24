use std::fmt;
use std::sync::atomic::{AtomicU32, Ordering};
use crate::{CommandListType, Format, Result};
use super::queue::WaveCommandQueue;
use super::command_list::WaveGraphicsCommandList;
use super::heap::{WaveDescriptorHeap, DescriptorHeapType};
use super::resource::WaveResource;
use super::fence::WaveFence;
use super::pipeline_state::{PipelineStateDesc, WavePipelineState};
use super::root_signature::WaveRootSignature;
use super::swapchain::WaveSwapchain;

pub trait DeviceBackend: fmt::Debug {
    fn create_command_queue(&self, queue_type: CommandListType) -> Result<WaveCommandQueue>;
    fn create_command_allocator(&self, queue_type: CommandListType) -> Result<()>;
    fn create_graphics_pipeline_state(&self, desc: &PipelineStateDesc) -> Result<WavePipelineState>;
    fn create_root_signature(&self, parameters: Vec<super::root_signature::RootParameter>, static_samplers: Vec<super::root_signature::StaticSamplerDesc>) -> Result<WaveRootSignature>;
    fn create_descriptor_heap(&self, heap_type: DescriptorHeapType, count: u32) -> Result<WaveDescriptorHeap>;
    fn create_committed_resource(&self, size: u64, is_texture: bool, format: Format) -> Result<WaveResource>;
    fn create_fence(&self, initial_value: u64) -> Result<WaveFence>;
}

#[derive(Debug)]
struct StubBackend;

impl DeviceBackend for StubBackend {
    fn create_command_queue(&self, queue_type: CommandListType) -> Result<WaveCommandQueue> {
        Ok(WaveCommandQueue::new(queue_type))
    }

    fn create_command_allocator(&self, _queue_type: CommandListType) -> Result<()> {
        Ok(())
    }

    fn create_graphics_pipeline_state(&self, desc: &PipelineStateDesc) -> Result<WavePipelineState> {
        let qsl = super::pipeline_state::PsoCache::compile_to_qsl(desc)?;
        let qis = super::pipeline_state::PsoCache::compile_to_qis(&qsl)?;
        Ok(WavePipelineState {
            desc_hash: desc.hash(),
            compiled_qsl: Some(qsl),
            qis_binary: Some(qis),
        })
    }

    fn create_root_signature(&self, parameters: Vec<super::root_signature::RootParameter>, static_samplers: Vec<super::root_signature::StaticSamplerDesc>) -> Result<WaveRootSignature> {
        Ok(WaveRootSignature::new(parameters, static_samplers))
    }

    fn create_descriptor_heap(&self, heap_type: DescriptorHeapType, count: u32) -> Result<WaveDescriptorHeap> {
        Ok(WaveDescriptorHeap::new(heap_type, count))
    }

    fn create_committed_resource(&self, size: u64, is_texture: bool, format: Format) -> Result<WaveResource> {
        if is_texture {
            Ok(WaveResource::new_texture2d(size, 1, format, 1))
        } else {
            Ok(WaveResource::new_buffer(size))
        }
    }

    fn create_fence(&self, initial_value: u64) -> Result<WaveFence> {
        Ok(WaveFence::new(initial_value))
    }
}

pub struct WaveDevice {
    backend: Box<dyn DeviceBackend>,
    ref_count: AtomicU32,
}

impl fmt::Debug for WaveDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WaveDevice")
            .field("ref_count", &self.ref_count.load(Ordering::SeqCst))
            .finish()
    }
}

impl WaveDevice {
    pub fn new(backend: Box<dyn DeviceBackend>) -> Self {
        Self {
            backend,
            ref_count: AtomicU32::new(1),
        }
    }

    pub fn new_stub() -> Self {
        Self::new(Box::new(StubBackend))
    }

    pub fn add_ref(&self) -> u32 {
        self.ref_count.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub fn release(&self) -> u32 {
        let prev = self.ref_count.fetch_sub(1, Ordering::SeqCst);
        prev - 1
    }

    pub fn ref_count(&self) -> u32 {
        self.ref_count.load(Ordering::SeqCst)
    }

    pub fn check_feature_support(&self) -> bool {
        true
    }

    pub fn get_descriptor_handle_increment_size(&self, heap_type: DescriptorHeapType) -> u32 {
        match heap_type {
            DescriptorHeapType::CbvSrvUav => 32,
            DescriptorHeapType::Sampler => 32,
            DescriptorHeapType::Rtv => 32,
            DescriptorHeapType::Dsv => 32,
        }
    }

    pub fn create_command_queue(&self, queue_type: CommandListType) -> Result<WaveCommandQueue> {
        self.backend.create_command_queue(queue_type)
    }

    pub fn create_command_list(&self, _queue_type: CommandListType) -> Result<WaveGraphicsCommandList> {
        Ok(WaveGraphicsCommandList::new())
    }

    pub fn create_graphics_pipeline_state(&self, desc: &PipelineStateDesc) -> Result<WavePipelineState> {
        self.backend.create_graphics_pipeline_state(desc)
    }

    pub fn create_root_signature(&self, parameters: Vec<super::root_signature::RootParameter>, static_samplers: Vec<super::root_signature::StaticSamplerDesc>) -> Result<WaveRootSignature> {
        self.backend.create_root_signature(parameters, static_samplers)
    }

    pub fn create_descriptor_heap(&self, heap_type: DescriptorHeapType, count: u32) -> Result<WaveDescriptorHeap> {
        self.backend.create_descriptor_heap(heap_type, count)
    }

    pub fn create_committed_resource(&self, size: u64, is_texture: bool, format: Format) -> Result<WaveResource> {
        self.backend.create_committed_resource(size, is_texture, format)
    }

    pub fn create_fence(&self, initial_value: u64) -> Result<WaveFence> {
        self.backend.create_fence(initial_value)
    }

    pub fn create_swapchain(&self, width: u32, height: u32, format: Format, buffer_count: u8) -> Result<WaveSwapchain> {
        Ok(WaveSwapchain::new(width, height, format, buffer_count))
    }
}
