use crate::types::*;
use crate::compiler::WeaveShaderCompiler;
use crate::ShaderError;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct WavePipelineState {
    pub wave_buffer_count: u8,
    pub wave_register_count: u8,
    pub wave_attention_heads: u8,
    pub enable_bayesian: bool,
}

impl Default for WavePipelineState {
    fn default() -> Self {
        Self {
            wave_buffer_count: 0,
            wave_register_count: 16,
            wave_attention_heads: 4,
            enable_bayesian: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PipelineDesc {
    pub vs: String,
    pub ps: Option<String>,
    pub cs: Option<String>,
    pub waves: Option<String>,
    pub input_layout: Vec<InputElement>,
    pub wave_input_layout: Vec<WaveInputElement>,
    pub blend_state: BlendState,
    pub raster_state: RasterState,
    pub depth_stencil: DepthStencilState,
    pub rt_formats: Vec<ElementFormat>,
    pub depth_format: Option<ElementFormat>,
    pub root_signature: RootSigDesc,
    pub num_render_targets: u8,
    pub wave_state: Option<WavePipelineState>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BlendState {
    pub enabled: bool,
    pub src_blend: BlendFactor,
    pub dst_blend: BlendFactor,
    pub blend_op: BlendOp,
    pub write_mask: u8,
}

impl Default for BlendState {
    fn default() -> Self {
        BlendState {
            enabled: false,
            src_blend: BlendFactor::One,
            dst_blend: BlendFactor::Zero,
            blend_op: BlendOp::Add,
            write_mask: 0xF,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendFactor {
    Zero,
    One,
    SrcAlpha,
    InvSrcAlpha,
    DstAlpha,
    InvDstAlpha,
    SrcColor,
    InvSrcColor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendOp {
    Add,
    Subtract,
    RevSubtract,
    Min,
    Max,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RasterState {
    pub fill_mode: FillMode,
    pub cull_mode: CullMode,
    pub depth_bias: i32,
    pub depth_clip: bool,
    pub scissor_enable: bool,
    pub multsample: bool,
}

impl Default for RasterState {
    fn default() -> Self {
        RasterState {
            fill_mode: FillMode::Solid,
            cull_mode: CullMode::Back,
            depth_bias: 0,
            depth_clip: true,
            scissor_enable: false,
            multsample: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillMode {
    Solid,
    Wireframe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CullMode {
    None,
    Front,
    Back,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DepthStencilState {
    pub depth_enable: bool,
    pub depth_write: bool,
    pub depth_func: ComparisonFunc,
    pub stencil_enable: bool,
    pub stencil_read_mask: u8,
    pub stencil_write_mask: u8,
    pub front_face: StencilOpDesc,
    pub back_face: StencilOpDesc,
}

impl Default for DepthStencilState {
    fn default() -> Self {
        DepthStencilState {
            depth_enable: true,
            depth_write: true,
            depth_func: ComparisonFunc::Less,
            stencil_enable: false,
            stencil_read_mask: 0xFF,
            stencil_write_mask: 0xFF,
            front_face: StencilOpDesc::default(),
            back_face: StencilOpDesc::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComparisonFunc {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StencilOpDesc {
    pub fail_op: StencilOp,
    pub depth_fail_op: StencilOp,
    pub pass_op: StencilOp,
    pub func: ComparisonFunc,
}

impl Default for StencilOpDesc {
    fn default() -> Self {
        StencilOpDesc {
            fail_op: StencilOp::Keep,
            depth_fail_op: StencilOp::Keep,
            pass_op: StencilOp::Keep,
            func: ComparisonFunc::Always,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StencilOp {
    Keep,
    Zero,
    Replace,
    IncrSat,
    DecrSat,
    Invert,
    Incr,
    Decr,
}

#[derive(Debug, Clone)]
pub struct RootSigDesc {
    pub parameters: Vec<RootParam>,
    pub static_samplers: Vec<StaticSampler>,
}

impl Default for RootSigDesc {
    fn default() -> Self {
        RootSigDesc {
            parameters: Vec::new(),
            static_samplers: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub enum RootParam {
    Table(Vec<DescriptorRange>),
    Constants(u32, u32),
    Cbv(u32),
    Srv(u32),
    Uav(u32),
    Descriptor(DescriptorRangeType, u32, u32),
}

#[derive(Debug, Clone)]
pub struct DescriptorRange {
    pub range_type: DescriptorRangeType,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DescriptorRangeType {
    Cbv,
    Srv,
    Uav,
    Sampler,
}

#[derive(Debug, Clone)]
pub struct StaticSampler {
    pub filter: FilterMode,
    pub address_u: AddressMode,
    pub address_v: AddressMode,
    pub shader_register: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterMode {
    MinMagMipLinear,
    MinMagMipPoint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddressMode {
    Wrap,
    Mirror,
    Clamp,
    Border,
}

#[derive(Debug, Clone)]
pub struct CompiledPipeline {
    pub vs: CompiledShader,
    pub ps: Option<CompiledShader>,
    pub cs: Option<CompiledShader>,
    pub waves: Option<CompiledShader>,
    pub desc: PipelineDesc,
    pub pipeline_hash: u64,
    pub qis_binaries: Vec<Vec<u8>>,
}

#[derive(Debug, Default)]
pub struct ShaderCache {
    cache: HashMap<u64, CompiledShader>,
    hits: u64,
    misses: u64,
}

impl ShaderCache {
    pub fn new() -> Self {
        ShaderCache::default()
    }

    pub fn get(&mut self, hash: u64) -> Option<&CompiledShader> {
        if let Some(shader) = self.cache.get(&hash) {
            self.hits += 1;
            Some(shader)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, hash: u64, shader: CompiledShader) {
        self.cache.insert(hash, shader);
    }

    pub fn hit_rate(&self) -> f32 {
        let total = self.hits + self.misses;
        if total == 0 { 0.0 } else { self.hits as f32 / total as f32 }
    }
}

pub struct PipelineCompiler {
    pub cache: ShaderCache,
    pub compiler: WeaveShaderCompiler,
}

impl PipelineCompiler {
    pub fn new() -> Self {
        PipelineCompiler {
            cache: ShaderCache::new(),
            compiler: WeaveShaderCompiler::new(),
        }
    }

    pub fn compile_pipeline(&mut self, desc: PipelineDesc, source: &str) -> Result<CompiledPipeline, ShaderError> {
        let mut qis_binaries = Vec::new();

        let vs = self.compiler.compile_hlsl(source, ShaderStage::Vertex, Some(&desc.vs))?;
        qis_binaries.push(vs.qis_binary.clone());

        let ps = if let Some(ps_name) = &desc.ps {
            let ps = self.compiler.compile_hlsl(source, ShaderStage::Fragment, Some(ps_name))?;
            qis_binaries.push(ps.qis_binary.clone());
            Some(ps)
        } else {
            None
        };

        let cs = if let Some(cs_name) = &desc.cs {
            let cs = self.compiler.compile_hlsl(source, ShaderStage::Compute, Some(cs_name))?;
            qis_binaries.push(cs.qis_binary.clone());
            Some(cs)
        } else {
            None
        };

        let waves = if let Some(waves_name) = &desc.waves {
            let waves = self.compiler.compile_hlsl(source, ShaderStage::Wave, Some(waves_name))?;
            qis_binaries.push(waves.qis_binary.clone());
            Some(waves)
        } else {
            None
        };

        let pipeline_hash = self.compute_pipeline_hash(&desc, source);

        Ok(CompiledPipeline {
            vs,
            ps,
            cs,
            waves,
            desc,
            pipeline_hash,
            qis_binaries,
        })
    }

    pub fn compile_shader(&mut self, source: &str, stage: ShaderStage, entry: &str) -> Result<CompiledShader, ShaderError> {
        self.compiler.compile_hlsl(source, stage, Some(entry))
    }

    fn compute_pipeline_hash(&self, desc: &PipelineDesc, source: &str) -> u64 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut hasher = DefaultHasher::new();
        source.hash(&mut hasher);
        desc.vs.hash(&mut hasher);
        desc.num_render_targets.hash(&mut hasher);
        if let Some(ref ps) = desc.ps {
            1u8.hash(&mut hasher);
            ps.hash(&mut hasher);
        }
        if let Some(ref cs) = desc.cs {
            2u8.hash(&mut hasher);
            cs.hash(&mut hasher);
        }
        if let Some(ref waves) = desc.waves {
            3u8.hash(&mut hasher);
            waves.hash(&mut hasher);
        }
        hasher.finish()
    }
}
