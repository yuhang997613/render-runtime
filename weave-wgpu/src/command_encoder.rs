use crate::device::{BufferId, TextureViewId, WeaveBuffer, WeaveTexture, BindGroupId};
use crate::pipeline::{WeaveRenderPipeline, WeaveComputePipeline};

#[derive(Debug, Clone, Copy)]
pub struct Color {
    pub r: f64,
    pub g: f64,
    pub b: f64,
    pub a: f64,
}

impl Color {
    pub const BLACK: Color = Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 };
    pub const WHITE: Color = Color { r: 1.0, g: 1.0, b: 1.0, a: 1.0 };
    pub const TRANSPARENT: Color = Color { r: 0.0, g: 0.0, b: 0.0, a: 0.0 };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadOp {
    Clear,
    Load,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreOp {
    Store,
    Discard,
}

#[derive(Debug, Clone)]
pub struct ColorAttachment {
    pub view: TextureViewId,
    pub resolve_target: Option<TextureViewId>,
    pub load_op: LoadOp,
    pub store_op: StoreOp,
    pub clear_value: Color,
}

#[derive(Debug, Clone)]
pub struct DepthStencilAttachment {
    pub view: TextureViewId,
    pub depth_load_op: LoadOp,
    pub depth_store_op: StoreOp,
    pub clear_depth: f32,
    pub stencil_load_op: LoadOp,
    pub stencil_store_op: StoreOp,
    pub clear_stencil: u32,
}

#[derive(Debug, Clone)]
pub struct RenderPassDescriptor {
    pub label: Option<String>,
    pub color_attachments: Vec<ColorAttachment>,
    pub depth_stencil_attachment: Option<DepthStencilAttachment>,
}

#[derive(Debug, Clone)]
pub struct ComputePassDescriptor {
    pub label: Option<String>,
}

#[derive(Debug, Clone)]
pub enum RenderPassCmd {
    SetPipeline(WeaveRenderPipeline),
    SetBindGroup { index: u32, bind_group: BindGroupId },
    SetVertexBuffer { slot: u32, buffer: BufferId, offset: u64 },
    SetIndexBuffer { buffer: BufferId, offset: u64 },
    Draw { vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32 },
    DrawIndexed { index_count: u32, instance_count: u32, first_index: u32, base_vertex: i32, first_instance: u32 },
}

#[derive(Debug, Clone)]
pub enum ComputePassCmd {
    SetPipeline(WeaveComputePipeline),
    SetBindGroup { index: u32, bind_group: BindGroupId },
    Dispatch { workgroups: [u32; 3] },
    DispatchIndirect { buffer: BufferId, offset: u64 },
}

#[derive(Debug)]
pub struct RenderPass {
    #[allow(dead_code)]
    pub(crate) desc: RenderPassDescriptor,
    pub(crate) commands: Vec<RenderPassCmd>,
}

impl RenderPass {
    pub fn set_pipeline(&mut self, pipeline: &WeaveRenderPipeline) {
        self.commands.push(RenderPassCmd::SetPipeline(pipeline.clone()));
    }

    pub fn set_bind_group(&mut self, index: u32, bind_group: &crate::device::WeaveBindGroup) {
        self.commands.push(RenderPassCmd::SetBindGroup {
            index,
            bind_group: bind_group.id,
        });
    }

    pub fn set_vertex_buffer(&mut self, slot: u32, buffer: &WeaveBuffer, offset: u64) {
        self.commands.push(RenderPassCmd::SetVertexBuffer {
            slot,
            buffer: buffer.id,
            offset,
        });
    }

    pub fn set_index_buffer(&mut self, buffer: &WeaveBuffer, offset: u64) {
        self.commands.push(RenderPassCmd::SetIndexBuffer {
            buffer: buffer.id,
            offset,
        });
    }

    pub fn draw(&mut self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32) {
        self.commands.push(RenderPassCmd::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        });
    }

    pub fn draw_indexed(&mut self, index_count: u32, instance_count: u32, first_index: u32, base_vertex: i32, first_instance: u32) {
        self.commands.push(RenderPassCmd::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            base_vertex,
            first_instance,
        });
    }
}

#[derive(Debug)]
pub struct ComputePass {
    #[allow(dead_code)]
    pub(crate) desc: ComputePassDescriptor,
    pub(crate) commands: Vec<ComputePassCmd>,
}

impl ComputePass {
    pub fn set_pipeline(&mut self, pipeline: &WeaveComputePipeline) {
        self.commands.push(ComputePassCmd::SetPipeline(pipeline.clone()));
    }

    pub fn set_bind_group(&mut self, index: u32, bind_group: &crate::device::WeaveBindGroup) {
        self.commands.push(ComputePassCmd::SetBindGroup {
            index,
            bind_group: bind_group.id,
        });
    }

    pub fn dispatch_workgroups(&mut self, x: u32, y: u32, z: u32) {
        self.commands.push(ComputePassCmd::Dispatch {
            workgroups: [x, y, z],
        });
    }
}

#[derive(Debug, Clone)]
pub enum WgpuCmd {
    CopyBufferToBuffer {
        src: BufferId,
        src_offset: u64,
        dst: BufferId,
        dst_offset: u64,
        size: u64,
    },
    CopyBufferToTexture,
    ClearTexture(TextureViewId),
    BeginRenderPass,
    BeginComputePass,
    EndPass,
}

#[derive(Debug, Clone)]
pub struct CommandBuffer {
    pub commands: Vec<WgpuCmd>,
}

#[derive(Debug)]
pub struct WeaveCommandEncoder {
    pub(crate) commands: Vec<WgpuCmd>,
}

impl WeaveCommandEncoder {
    pub fn new() -> Self {
        WeaveCommandEncoder {
            commands: Vec::new(),
        }
    }

    pub fn copy_buffer_to_buffer(
        &mut self,
        src: &WeaveBuffer,
        src_offset: u64,
        dst: &WeaveBuffer,
        dst_offset: u64,
        size: u64,
    ) {
        self.commands.push(WgpuCmd::CopyBufferToBuffer {
            src: src.id,
            src_offset,
            dst: dst.id,
            dst_offset,
            size,
        });
    }

    pub fn copy_buffer_to_texture(&mut self) {
        self.commands.push(WgpuCmd::CopyBufferToTexture);
    }

    pub fn clear_texture(&mut self, texture: &WeaveTexture) {
        self.commands.push(WgpuCmd::ClearTexture(texture.view_id));
    }

    pub fn begin_render_pass(&mut self, desc: RenderPassDescriptor) -> RenderPass {
        self.commands.push(WgpuCmd::BeginRenderPass);
        RenderPass {
            desc,
            commands: Vec::new(),
        }
    }

    pub fn begin_compute_pass(&mut self, desc: ComputePassDescriptor) -> ComputePass {
        self.commands.push(WgpuCmd::BeginComputePass);
        ComputePass {
            desc,
            commands: Vec::new(),
        }
    }

    pub fn finish(mut self) -> Result<CommandBuffer, &'static str> {
        Ok(CommandBuffer {
            commands: self.commands.drain(..).collect(),
        })
    }
}
