use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Compute,
    Geometry,
    Hull,
    Domain,
    RayGen,
    ClosestHit,
    Miss,
    AnyHit,
    Intersection,
    Wave,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarType {
    Bool,
    Int,
    Uint,
    Float,
    Half,
    Double,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VectorSize {
    Vec2,
    Vec3,
    Vec4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatrixSize {
    Mat2x2,
    Mat3x3,
    Mat4x4,
    Mat3x4,
    Mat4x3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureDim {
    Dim1D,
    Dim2D,
    Dim3D,
    DimCube,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ShaderType {
    Scalar(ScalarType),
    Vector(ScalarType, VectorSize),
    Matrix(ScalarType, MatrixSize),
    Struct(String),
    Texture(TextureDim),
    Sampler,
    Ray,
    RayPayload,
    ConstantBuffer(String),
    StructuredBuffer(String),
    RWStructuredBuffer(String),
    ByteAddressBuffer,
    RWByteAddressBuffer,
    WaveTensor,
    SphereVec,
    WaveSampler,
    WaveAttention,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BindType {
    Cbv,
    Srv,
    Uav,
    Sampler,
    Wave,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResourceBinding {
    pub slot: u32,
    pub space: u32,
    pub name: String,
    pub bind_type: BindType,
    pub shader_type: ShaderType,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Semantic {
    Position,
    Normal,
    Tangent,
    Color,
    TexCoord,
    VertexId,
    InstanceId,
    PrimitiveId,
    DispatchThreadId,
    GroupId,
    GroupThreadId,
    Custom(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum ElementFormat {
    R32_FLOAT,
    R32G32_FLOAT,
    R32G32B32_FLOAT,
    R32G32B32A32_FLOAT,
    R8G8B8A8_UNORM,
    B8G8R8A8_UNORM,
    R16G16B16A16_FLOAT,
    R32_UINT,
    R32_SINT,
    R32G32B32A32_FLOAT_PHASE,
    WAVE_FORMAT,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InputElement {
    pub semantic: Semantic,
    pub index: u8,
    pub format: ElementFormat,
    pub slot: u8,
    pub offset: u32,
    pub instance_step: u8,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WaveInputElement {
    pub name: String,
    pub format: ElementFormat,
    pub wave_register: u8,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OutputElement {
    pub semantic: Semantic,
    pub index: u8,
    pub format: ElementFormat,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConstantBufferVar {
    pub name: String,
    pub offset: u32,
    pub size: u32,
    pub var_type: ShaderType,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConstantBufferInfo {
    pub name: String,
    pub slot: u32,
    pub size: u32,
    pub variables: Vec<ConstantBufferVar>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WaveBufferInfo {
    pub name: String,
    pub slot: u32,
    pub size: u32,
    pub variables: Vec<ConstantBufferVar>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ShaderReflection {
    pub stage: ShaderStage,
    pub entry_point: String,
    pub thread_group_size: [u32; 3],
    pub inputs: Vec<InputElement>,
    pub outputs: Vec<OutputElement>,
    pub resources: Vec<ResourceBinding>,
    pub constant_buffers: Vec<ConstantBufferInfo>,
    pub wave_buffers: Vec<WaveBufferInfo>,
    pub instruction_count: u32,
    pub wave_register_count: u8,
    pub wave_size: u8,
    pub wave_op_intensity: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CompiledShader {
    pub stage: ShaderStage,
    pub entry_point: String,
    pub qsl_source: String,
    pub qis_binary: Vec<u8>,
    /// Internal QSL -> QIS2 (qslc) diagnostics. Empty when the QSL compiled
    /// cleanly; otherwise the QIS payload is empty and these carry the exact
    /// compiler errors (surfaced instead of silently swallowed).
    pub qsl_errors: Vec<String>,
    pub reflection: ShaderReflection,
    pub compile_time_ms: f32,
}

impl ShaderStage {
    pub fn as_str(&self) -> &'static str {
        match self {
            ShaderStage::Vertex => "vertex",
            ShaderStage::Fragment => "fragment",
            ShaderStage::Compute => "compute",
            ShaderStage::Geometry => "geometry",
            ShaderStage::Hull => "hull",
            ShaderStage::Domain => "domain",
            ShaderStage::RayGen => "raygen",
            ShaderStage::ClosestHit => "closesthit",
            ShaderStage::Miss => "miss",
            ShaderStage::AnyHit => "anyhit",
            ShaderStage::Intersection => "intersection",
            ShaderStage::Wave => "wave",
        }
    }
}

impl fmt::Display for ShaderStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

impl ElementFormat {
    pub fn component_count(&self) -> u32 {
        match self {
            ElementFormat::R32_FLOAT | ElementFormat::R32_UINT | ElementFormat::R32_SINT => 1,
            ElementFormat::R32G32_FLOAT => 2,
            ElementFormat::R32G32B32_FLOAT => 3,
            ElementFormat::R32G32B32A32_FLOAT | ElementFormat::R8G8B8A8_UNORM |
            ElementFormat::B8G8R8A8_UNORM | ElementFormat::R16G16B16A16_FLOAT => 4,
            ElementFormat::R32G32B32A32_FLOAT_PHASE => 8,
            ElementFormat::WAVE_FORMAT => 8,
        }
    }

    pub fn byte_size(&self) -> u32 {
        match self {
            ElementFormat::R32_FLOAT | ElementFormat::R32_UINT | ElementFormat::R32_SINT => 4,
            ElementFormat::R32G32_FLOAT => 8,
            ElementFormat::R32G32B32_FLOAT => 12,
            ElementFormat::R32G32B32A32_FLOAT | ElementFormat::R16G16B16A16_FLOAT => 16,
            ElementFormat::R8G8B8A8_UNORM | ElementFormat::B8G8R8A8_UNORM => 4,
            ElementFormat::R32G32B32A32_FLOAT_PHASE => 32,
            ElementFormat::WAVE_FORMAT => 32,
        }
    }
}
