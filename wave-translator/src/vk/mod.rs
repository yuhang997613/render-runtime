use crate::Format;
use crate::Result;
use crate::dx12::WavePipelineState;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VkStructureType {
    GraphicsPipelineCreateInfo,
    ComputePipelineCreateInfo,
    PipelineLayoutCreateInfo,
    ImageViewCreateInfo,
    FramebufferCreateInfo,
    RenderPassCreateInfo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VkExtent2D {
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VkOffset2D {
    pub x: i32,
    pub y: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VkRect2D {
    pub offset: VkOffset2D,
    pub extent: VkExtent2D,
}

#[derive(Debug, Clone, Copy)]
pub struct VkViewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VkPipelineBindPoint {
    Graphics,
    Compute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VkPrimitiveTopology {
    PointList,
    LineList,
    LineStrip,
    TriangleList,
    TriangleStrip,
    TriangleFan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VkPolygonMode {
    Fill,
    Line,
    Point,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VkCullModeFlags {
    None,
    Front,
    Back,
    FrontAndBack,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VkFrontFace {
    CounterClockwise,
    Clockwise,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VkPipelineRasterizationStateCreateInfo {
    pub depth_clamp_enable: bool,
    pub rasterizer_discard_enable: bool,
    pub polygon_mode: VkPolygonMode,
    pub cull_mode: VkCullModeFlags,
    pub front_face: VkFrontFace,
    pub depth_bias_enable: bool,
    pub depth_bias_constant_factor: f32,
    pub line_width: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VkPipelineColorBlendAttachmentState {
    pub blend_enable: bool,
    pub color_write_mask: u8,
}

#[derive(Debug, Clone)]
pub struct VkPipelineColorBlendStateCreateInfo {
    pub logic_op_enable: bool,
    pub attachments: Vec<VkPipelineColorBlendAttachmentState>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VkPipelineDepthStencilStateCreateInfo {
    pub depth_test_enable: bool,
    pub depth_write_enable: bool,
    pub stencil_test_enable: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VkVertexInputBindingDescription {
    pub binding: u32,
    pub stride: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VkVertexInputAttributeDescription {
    pub location: u32,
    pub binding: u32,
    pub format: Format,
    pub offset: u32,
}

#[derive(Debug, Clone)]
pub struct VkPipelineVertexInputStateCreateInfo {
    pub vertex_binding_descriptions: Vec<VkVertexInputBindingDescription>,
    pub vertex_attribute_descriptions: Vec<VkVertexInputAttributeDescription>,
}

#[derive(Debug, Clone)]
pub struct VkPipelineInputAssemblyStateCreateInfo {
    pub topology: VkPrimitiveTopology,
    pub primitive_restart_enable: bool,
}

#[derive(Debug, Clone)]
pub struct VkPipelineViewportStateCreateInfo {
    pub viewports: Vec<VkViewport>,
    pub scissors: Vec<VkRect2D>,
}

#[derive(Debug, Clone)]
pub struct VkPipelineMultisampleStateCreateInfo {
    pub rasterization_samples: u32,
}

#[derive(Debug, Clone)]
pub struct VkPipelineShaderStageCreateInfo {
    pub stage: VkShaderStageFlags,
    pub module: u64,
    pub name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VkShaderStageFlags {
    pub flags: u32,
}

impl VkShaderStageFlags {
    pub const VERTEX: Self = Self { flags: 0x00000001 };
    pub const FRAGMENT: Self = Self { flags: 0x00000010 };
    pub const COMPUTE: Self = Self { flags: 0x00000020 };
}

#[derive(Debug, Clone)]
pub struct VkGraphicsPipelineCreateInfo {
    pub stages: Vec<VkPipelineShaderStageCreateInfo>,
    pub vertex_input_state: VkPipelineVertexInputStateCreateInfo,
    pub input_assembly_state: VkPipelineInputAssemblyStateCreateInfo,
    pub viewport_state: VkPipelineViewportStateCreateInfo,
    pub rasterization_state: VkPipelineRasterizationStateCreateInfo,
    pub multisample_state: VkPipelineMultisampleStateCreateInfo,
    pub depth_stencil_state: Option<VkPipelineDepthStencilStateCreateInfo>,
    pub color_blend_state: VkPipelineColorBlendStateCreateInfo,
    pub layout: u64,
    pub render_pass: u64,
    pub subpass: u32,
}

#[derive(Debug, Clone, Default)]
pub struct VkDevice {
    pub handle: u64,
}

impl VkDevice {
    pub fn new() -> Self {
        Self { handle: 1 }
    }
}

#[derive(Debug, Clone, Default)]
pub struct VkCommandBuffer {
    pub handle: u64,
    pub commands: Vec<VkCmd>,
}

#[derive(Debug, Clone)]
pub enum VkCmd {
    BindPipeline { bind_point: VkPipelineBindPoint, pipeline: u64 },
    BindVertexBuffers { first_binding: u32, buffers: Vec<u64>, offsets: Vec<u64> },
    BindIndexBuffer { buffer: u64, offset: u64 },
    SetViewport { first_viewport: u32, viewports: Vec<VkViewport> },
    SetScissor { first_scissor: u32, scissors: Vec<VkRect2D> },
    Draw { vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32 },
    DrawIndexed { index_count: u32, instance_count: u32, first_index: u32, vertex_offset: i32, first_instance: u32 },
    Dispatch { group_count_x: u32, group_count_y: u32, group_count_z: u32 },
    PipelineBarrier,
    BeginRenderPass,
    EndRenderPass,
    ClearColorImage { image: u64, color: [f32; 4] },
    ClearDepthStencil { image: u64, depth: f32, stencil: u32 },
    CopyBuffer { src: u64, dst: u64, size: u64 },
    CopyImage { src: u64, dst: u64, width: u32, height: u32 },
}

impl VkCommandBuffer {
    pub fn new() -> Self {
        Self { handle: 1, commands: Vec::new() }
    }

    pub fn cmd_bind_pipeline(&mut self, bind_point: VkPipelineBindPoint, pipeline: u64) {
        self.commands.push(VkCmd::BindPipeline { bind_point, pipeline });
    }

    pub fn cmd_draw(&mut self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32) {
        self.commands.push(VkCmd::Draw { vertex_count, instance_count, first_vertex, first_instance });
    }

    pub fn cmd_draw_indexed(&mut self, index_count: u32, instance_count: u32, first_index: u32, vertex_offset: i32, first_instance: u32) {
        self.commands.push(VkCmd::DrawIndexed { index_count, instance_count, first_index, vertex_offset, first_instance });
    }

    pub fn cmd_dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.commands.push(VkCmd::Dispatch { group_count_x: x, group_count_y: y, group_count_z: z });
    }

    pub fn cmd_pipeline_barrier(&mut self) {
        self.commands.push(VkCmd::PipelineBarrier);
    }
}

#[derive(Debug, Clone)]
pub struct VkPipeline {
    pub handle: u64,
    pub create_info: VkGraphicsPipelineCreateInfo,
    pub wave_pso: Option<WavePipelineState>,
}

pub fn translate_vk_pipeline(_device: &VkDevice, create_info: &VkGraphicsPipelineCreateInfo) -> Result<VkPipeline> {
    Ok(VkPipeline {
        handle: 1,
        create_info: create_info.clone(),
        wave_pso: None,
    })
}

pub fn vk_cmd_to_wave(cmd: &VkCmd) -> Option<crate::dx12::command_list::GraphicsCmd> {
    match cmd {
        VkCmd::Draw { vertex_count, instance_count, first_vertex, first_instance } => {
            Some(crate::dx12::command_list::GraphicsCmd::DrawInstanced {
                vertex_count_per_instance: *vertex_count,
                instance_count: *instance_count,
                start_vertex_location: *first_vertex,
                start_instance_location: *first_instance,
            })
        }
        VkCmd::DrawIndexed { index_count, instance_count, first_index, vertex_offset, first_instance } => {
            Some(crate::dx12::command_list::GraphicsCmd::DrawIndexedInstanced {
                index_count_per_instance: *index_count,
                instance_count: *instance_count,
                start_index_location: *first_index,
                base_vertex_location: *vertex_offset,
                start_instance_location: *first_instance,
            })
        }
        VkCmd::Dispatch { group_count_x, group_count_y, group_count_z } => {
            Some(crate::dx12::command_list::GraphicsCmd::Dispatch {
                thread_group_x: *group_count_x,
                thread_group_y: *group_count_y,
                thread_group_z: *group_count_z,
            })
        }
        VkCmd::PipelineBarrier => {
            Some(crate::dx12::command_list::GraphicsCmd::ResourceBarrier { barriers: vec![] })
        }
        _ => None,
    }
}
