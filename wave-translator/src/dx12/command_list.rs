use crate::{Format, PrimitiveTopology, Result, WaveTranslateError};
use std::sync::atomic::{AtomicUsize, Ordering};

static COMMAND_LIST_ID: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexBufferView {
    pub gpu_address: u64,
    pub size_in_bytes: u32,
    pub stride_in_bytes: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexBufferView {
    pub gpu_address: u64,
    pub size_in_bytes: u32,
    pub format: Format,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CpuDescriptorHandle {
    pub ptr: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuDescriptorHandle {
    pub ptr: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderTargetBlendDesc {
    pub blend_enable: bool,
    pub logic_op_enable: bool,
    pub write_mask: u8,
}

#[derive(Debug, Clone)]
pub enum GraphicsCmd {
    OMSetRenderTargets {
        rtvs: Vec<CpuDescriptorHandle>,
        dsv: Option<CpuDescriptorHandle>,
    },
    ClearRenderTargetView {
        rtv: CpuDescriptorHandle,
        color: [f32; 4],
    },
    ClearDepthStencilView {
        dsv: CpuDescriptorHandle,
        depth: f32,
        stencil: u8,
    },
    IASetVertexBuffers {
        start_slot: u32,
        views: Vec<VertexBufferView>,
    },
    IASetIndexBuffer {
        view: IndexBufferView,
    },
    IASetPrimitiveTopology {
        topology: PrimitiveTopology,
    },
    VSSetShader {
        shader_bytecode: Vec<u8>,
    },
    PSSetShader {
        shader_bytecode: Vec<u8>,
    },
    CSSetShader {
        shader_bytecode: Vec<u8>,
    },
    RSSetViewports {
        viewports: Vec<Viewport>,
    },
    RSSetScissorRects {
        rects: Vec<Rect>,
    },
    SetGraphicsRootSignature {
        root_sig_hash: u64,
    },
    SetComputeRootSignature {
        root_sig_hash: u64,
    },
    SetGraphicsRootDescriptorTable {
        root_parameter_index: u32,
        base_descriptor: GpuDescriptorHandle,
    },
    SetComputeRootDescriptorTable {
        root_parameter_index: u32,
        base_descriptor: GpuDescriptorHandle,
    },
    SetPipelineState {
        pso_hash: u64,
    },
    DrawIndexedInstanced {
        index_count_per_instance: u32,
        instance_count: u32,
        start_index_location: u32,
        base_vertex_location: i32,
        start_instance_location: u32,
    },
    DrawInstanced {
        vertex_count_per_instance: u32,
        instance_count: u32,
        start_vertex_location: u32,
        start_instance_location: u32,
    },
    Dispatch {
        thread_group_x: u32,
        thread_group_y: u32,
        thread_group_z: u32,
    },
    CopyBufferRegion {
        dst: u64,
        dst_offset: u64,
        src: u64,
        src_offset: u64,
        size: u64,
    },
    CopyTextureRegion {
        dst: u64,
        src: u64,
        width: u32,
        height: u32,
    },
    ResourceBarrier {
        barriers: Vec<ResourceBarrierDesc>,
    },
    ExecuteBundle {
        bundle_id: u64,
    },
    Close,
    Reset,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResourceBarrierDesc {
    pub resource: u64,
    pub state_before: u32,
    pub state_after: u32,
}

#[derive(Debug)]
pub struct WaveGraphicsCommandList {
    pub id: u64,
    pub commands: Vec<GraphicsCmd>,
    pub is_closed: bool,
    pub is_reset: bool,
}

impl WaveGraphicsCommandList {
    pub fn new() -> Self {
        let id = COMMAND_LIST_ID.fetch_add(1, Ordering::Relaxed) as u64;
        Self {
            id,
            commands: Vec::new(),
            is_closed: false,
            is_reset: true,
        }
    }

    pub fn reset(&mut self) -> Result<()> {
        self.commands.clear();
        self.is_closed = false;
        self.is_reset = true;
        self.commands.push(GraphicsCmd::Reset);
        Ok(())
    }

    pub fn close(&mut self) -> Result<()> {
        if self.is_closed {
            return Err(WaveTranslateError::InvalidState("Command list already closed".into()));
        }
        self.commands.push(GraphicsCmd::Close);
        self.is_closed = true;
        Ok(())
    }

    pub fn om_set_render_targets(&mut self, rtvs: &[CpuDescriptorHandle], dsv: Option<CpuDescriptorHandle>) {
        self.commands.push(GraphicsCmd::OMSetRenderTargets {
            rtvs: rtvs.to_vec(),
            dsv,
        });
    }

    pub fn clear_rtv(&mut self, rtv: CpuDescriptorHandle, color: [f32; 4]) {
        self.commands.push(GraphicsCmd::ClearRenderTargetView { rtv, color });
    }

    pub fn clear_dsv(&mut self, dsv: CpuDescriptorHandle, depth: f32, stencil: u8) {
        self.commands.push(GraphicsCmd::ClearDepthStencilView { dsv, depth, stencil });
    }

    pub fn ia_set_vertex_buffers(&mut self, start_slot: u32, views: &[VertexBufferView]) {
        self.commands.push(GraphicsCmd::IASetVertexBuffers {
            start_slot,
            views: views.to_vec(),
        });
    }

    pub fn ia_set_index_buffer(&mut self, view: IndexBufferView) {
        self.commands.push(GraphicsCmd::IASetIndexBuffer { view });
    }

    pub fn ia_set_primitive_topology(&mut self, topology: PrimitiveTopology) {
        self.commands.push(GraphicsCmd::IASetPrimitiveTopology { topology });
    }

    pub fn vs_set_shader(&mut self, bytecode: &[u8]) {
        self.commands.push(GraphicsCmd::VSSetShader { shader_bytecode: bytecode.to_vec() });
    }

    pub fn ps_set_shader(&mut self, bytecode: &[u8]) {
        self.commands.push(GraphicsCmd::PSSetShader { shader_bytecode: bytecode.to_vec() });
    }

    pub fn cs_set_shader(&mut self, bytecode: &[u8]) {
        self.commands.push(GraphicsCmd::CSSetShader { shader_bytecode: bytecode.to_vec() });
    }

    pub fn rs_set_viewports(&mut self, viewports: &[Viewport]) {
        self.commands.push(GraphicsCmd::RSSetViewports { viewports: viewports.to_vec() });
    }

    pub fn rs_set_scissor_rects(&mut self, rects: &[Rect]) {
        self.commands.push(GraphicsCmd::RSSetScissorRects { rects: rects.to_vec() });
    }

    pub fn set_graphics_root_signature(&mut self, root_sig_hash: u64) {
        self.commands.push(GraphicsCmd::SetGraphicsRootSignature { root_sig_hash });
    }

    pub fn set_compute_root_signature(&mut self, root_sig_hash: u64) {
        self.commands.push(GraphicsCmd::SetComputeRootSignature { root_sig_hash });
    }

    pub fn set_graphics_descriptor_table(&mut self, root_parameter_index: u32, base_descriptor: GpuDescriptorHandle) {
        self.commands.push(GraphicsCmd::SetGraphicsRootDescriptorTable {
            root_parameter_index,
            base_descriptor,
        });
    }

    pub fn set_compute_descriptor_table(&mut self, root_parameter_index: u32, base_descriptor: GpuDescriptorHandle) {
        self.commands.push(GraphicsCmd::SetComputeRootDescriptorTable {
            root_parameter_index,
            base_descriptor,
        });
    }

    pub fn set_pipeline_state(&mut self, pso_hash: u64) {
        self.commands.push(GraphicsCmd::SetPipelineState { pso_hash });
    }

    pub fn draw_indexed(&mut self, index_count_per_instance: u32, instance_count: u32, start_index_location: u32, base_vertex_location: i32, start_instance_location: u32) {
        self.commands.push(GraphicsCmd::DrawIndexedInstanced {
            index_count_per_instance,
            instance_count,
            start_index_location,
            base_vertex_location,
            start_instance_location,
        });
    }

    pub fn draw_instanced(&mut self, vertex_count_per_instance: u32, instance_count: u32, start_vertex_location: u32, start_instance_location: u32) {
        self.commands.push(GraphicsCmd::DrawInstanced {
            vertex_count_per_instance,
            instance_count,
            start_vertex_location,
            start_instance_location,
        });
    }

    pub fn dispatch(&mut self, thread_group_x: u32, thread_group_y: u32, thread_group_z: u32) {
        self.commands.push(GraphicsCmd::Dispatch {
            thread_group_x,
            thread_group_y,
            thread_group_z,
        });
    }

    pub fn copy_buffer_region(&mut self, dst: u64, dst_offset: u64, src: u64, src_offset: u64, size: u64) {
        self.commands.push(GraphicsCmd::CopyBufferRegion { dst, dst_offset, src, src_offset, size });
    }

    pub fn copy_texture_region(&mut self, dst: u64, src: u64, width: u32, height: u32) {
        self.commands.push(GraphicsCmd::CopyTextureRegion { dst, src, width, height });
    }

    pub fn resource_barrier(&mut self, barriers: &[ResourceBarrierDesc]) {
        self.commands.push(GraphicsCmd::ResourceBarrier { barriers: barriers.to_vec() });
    }

    pub fn execute_bundle(&mut self, bundle_id: u64) {
        self.commands.push(GraphicsCmd::ExecuteBundle { bundle_id });
    }

    pub fn command_count(&self) -> usize {
        self.commands.len()
    }
}
