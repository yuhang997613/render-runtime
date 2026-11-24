use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_SHADER_ID: AtomicU64 = AtomicU64::new(1);

pub type ShaderModuleId = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Compute,
}

#[derive(Debug, Clone)]
pub enum ShaderSource {
    Wgsl(String),
    Hlsl(String),
    Glsl(String),
    Qsl(String),
}

#[derive(Debug, Clone)]
pub struct ShaderModuleDesc {
    pub label: Option<String>,
    pub source: ShaderSource,
    pub stage: ShaderStage,
}

#[derive(Debug, Clone)]
pub struct VertexBufferLayout {
    pub array_stride: u64,
    pub step_mode: VertexStepMode,
    pub attributes: Vec<VertexAttribute>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VertexStepMode {
    Vertex,
    Instance,
}

#[derive(Debug, Clone, Copy)]
pub struct VertexAttribute {
    pub format: VertexFormat,
    pub offset: u64,
    pub shader_location: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VertexFormat {
    Float32x2,
    Float32x3,
    Float32x4,
    Uint32,
}

#[derive(Debug, Clone)]
pub struct VertexState {
    pub module: ShaderModuleId,
    pub entry_point: String,
    pub buffers: Vec<VertexBufferLayout>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendFactor {
    Zero,
    One,
    SrcAlpha,
    OneMinusSrcAlpha,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendOperation {
    Add,
    Subtract,
}

#[derive(Debug, Clone, Copy)]
pub struct BlendComponent {
    pub src_factor: BlendFactor,
    pub dst_factor: BlendFactor,
    pub operation: BlendOperation,
}

#[derive(Debug, Clone, Copy)]
pub struct BlendState {
    pub color: BlendComponent,
    pub alpha: BlendComponent,
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct ColorWrite: u32 {
        const RED = 1;
        const GREEN = 2;
        const BLUE = 4;
        const ALPHA = 8;
        const ALL = 0xF;
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ColorTargetState {
    pub format: u32,
    pub blend: Option<BlendState>,
    pub write_mask: ColorWrite,
}

#[derive(Debug, Clone)]
pub struct FragmentState {
    pub module: ShaderModuleId,
    pub entry_point: String,
    pub targets: Vec<ColorTargetState>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrimitiveTopology {
    PointList,
    LineList,
    LineStrip,
    TriangleList,
    TriangleStrip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrontFace {
    Cw,
    Ccw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CullMode {
    None,
    Front,
    Back,
}

#[derive(Debug, Clone, Copy)]
pub struct PrimitiveState {
    pub topology: PrimitiveTopology,
    pub front_face: FrontFace,
    pub cull_mode: CullMode,
}

impl Default for PrimitiveState {
    fn default() -> Self {
        PrimitiveState {
            topology: PrimitiveTopology::TriangleList,
            front_face: FrontFace::Ccw,
            cull_mode: CullMode::None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareFunction {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StencilOperation {
    Keep,
    Zero,
    Replace,
    Invert,
    IncrementClamp,
    DecrementClamp,
    IncrementWrap,
    DecrementWrap,
}

#[derive(Debug, Clone, Copy)]
pub struct StencilFaceState {
    pub compare: CompareFunction,
    pub fail_op: StencilOperation,
    pub depth_fail_op: StencilOperation,
    pub pass_op: StencilOperation,
}

impl Default for StencilFaceState {
    fn default() -> Self {
        StencilFaceState {
            compare: CompareFunction::Always,
            fail_op: StencilOperation::Keep,
            depth_fail_op: StencilOperation::Keep,
            pass_op: StencilOperation::Keep,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DepthStencilState {
    pub format: u32,
    pub depth_write_enabled: bool,
    pub depth_compare: CompareFunction,
    pub stencil_front: StencilFaceState,
    pub stencil_back: StencilFaceState,
}

#[derive(Debug, Clone, Copy)]
pub struct MultisampleState {
    pub count: u32,
    pub mask: u64,
    pub alpha_to_coverage_enabled: bool,
}

impl Default for MultisampleState {
    fn default() -> Self {
        MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PipelineLayout {
    pub bind_group_layouts: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct RenderPipelineDesc {
    pub label: Option<String>,
    pub layout: Option<PipelineLayout>,
    pub vertex: VertexState,
    pub fragment: Option<FragmentState>,
    pub primitive: PrimitiveState,
    pub depth_stencil: Option<DepthStencilState>,
    pub multisample: MultisampleState,
}

#[derive(Debug, Clone)]
pub struct ComputePipelineDesc {
    pub label: Option<String>,
    pub layout: Option<PipelineLayout>,
    pub module: ShaderModuleId,
    pub entry_point: String,
}

#[derive(Debug, Clone)]
pub struct WeaveRenderPipeline {
    pub id: u64,
    pub desc: RenderPipelineDesc,
}

#[derive(Debug, Clone)]
pub struct WeaveComputePipeline {
    pub id: u64,
    pub desc: ComputePipelineDesc,
}

#[derive(Debug, Default)]
pub struct PipelineCache {
    shaders: HashMap<u64, String>,
}

impl PipelineCache {
    pub fn new() -> Self {
        PipelineCache {
            shaders: HashMap::new(),
        }
    }

    pub fn get_or_create(&mut self, desc: ShaderModuleDesc) -> ShaderModuleId {
        let id = NEXT_SHADER_ID.fetch_add(1, Ordering::SeqCst);
        let source_str = match &desc.source {
            ShaderSource::Wgsl(s) => s.clone(),
            ShaderSource::Hlsl(s) => s.clone(),
            ShaderSource::Glsl(s) => s.clone(),
            ShaderSource::Qsl(s) => s.clone(),
        };
        self.shaders.insert(id, source_str);
        id
    }
}
