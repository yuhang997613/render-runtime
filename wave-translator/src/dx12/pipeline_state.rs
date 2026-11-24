use std::collections::{HashMap, hash_map::DefaultHasher};
use std::hash::{Hash, Hasher};
use crate::{Format, PrimitiveTopology, Result};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlendDesc {
    pub alpha_to_coverage_enable: bool,
    pub independent_blend_enable: bool,
    pub render_target_write_mask: [u8; 8],
}

impl Default for BlendDesc {
    fn default() -> Self {
        Self {
            alpha_to_coverage_enable: false,
            independent_blend_enable: false,
            render_target_write_mask: [0xF; 8],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterDesc {
    pub fill_mode: u32,
    pub cull_mode: u32,
    pub front_counter_clockwise: bool,
    pub depth_bias: i32,
    pub depth_clip_enable: bool,
    pub multisample_enable: bool,
}

impl Default for RasterDesc {
    fn default() -> Self {
        Self {
            fill_mode: 3,
            cull_mode: 3,
            front_counter_clockwise: false,
            depth_bias: 0,
            depth_clip_enable: true,
            multisample_enable: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepthStencilDesc {
    pub depth_enable: bool,
    pub depth_write_mask: u8,
    pub depth_func: u32,
    pub stencil_enable: bool,
}

impl Default for DepthStencilDesc {
    fn default() -> Self {
        Self {
            depth_enable: true,
            depth_write_mask: 1,
            depth_func: 3,
            stencil_enable: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct InputElement {
    pub semantic_name: String,
    pub semantic_index: u32,
    pub format: Format,
    pub input_slot: u32,
    pub aligned_byte_offset: u32,
}

#[derive(Debug, Clone)]
pub struct PipelineStateDesc {
    pub vs_bytecode: Vec<u8>,
    pub ps_bytecode: Vec<u8>,
    pub root_signature_hash: u64,
    pub blend_state: BlendDesc,
    pub raster_state: RasterDesc,
    pub depth_stencil_state: DepthStencilDesc,
    pub input_layout: Vec<InputElement>,
    pub primitive_topology: PrimitiveTopology,
    pub num_render_targets: u8,
    pub rtv_formats: Vec<Format>,
    pub dsv_format: Format,
}

impl PipelineStateDesc {
    pub fn hash(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.vs_bytecode.hash(&mut hasher);
        self.ps_bytecode.hash(&mut hasher);
        self.root_signature_hash.hash(&mut hasher);
        self.input_layout.hash(&mut hasher);
        self.primitive_topology.hash(&mut hasher);
        self.num_render_targets.hash(&mut hasher);
        self.rtv_formats.hash(&mut hasher);
        self.dsv_format.hash(&mut hasher);
        hasher.finish()
    }
}

#[derive(Debug, Clone)]
pub struct WavePipelineState {
    pub desc_hash: u64,
    pub compiled_qsl: Option<Vec<u8>>,
    pub qis_binary: Option<Vec<u8>>,
}

#[derive(Debug)]
pub struct PsoCache {
    cache: HashMap<u64, WavePipelineState>,
    max_entries: usize,
    access_order: Vec<u64>,
}

impl PsoCache {
    pub fn new() -> Self {
        Self {
            cache: HashMap::new(),
            max_entries: 4096,
            access_order: Vec::new(),
        }
    }

    pub fn with_max_entries(max_entries: usize) -> Self {
        Self {
            cache: HashMap::new(),
            max_entries,
            access_order: Vec::new(),
        }
    }

    pub fn get_or_compile(&mut self, desc: &PipelineStateDesc) -> Result<&WavePipelineState> {
        let hash = desc.hash();
        if !self.cache.contains_key(&hash) {
            let qsl = Self::compile_to_qsl(desc)?;
            let qis = Self::compile_to_qis(&qsl)?;
            let pso = WavePipelineState {
                desc_hash: hash,
                compiled_qsl: Some(qsl),
                qis_binary: Some(qis),
            };
            self.evict_if_needed();
            self.cache.insert(hash, pso);
            self.access_order.push(hash);
        } else {
            self.access_order.retain(|&h| h != hash);
            self.access_order.push(hash);
        }
        Ok(self.cache.get(&hash).unwrap())
    }

    pub fn invalidate(&mut self, hash: u64) {
        self.cache.remove(&hash);
        self.access_order.retain(|&h| h != hash);
    }

    pub fn compile_to_qsl(_desc: &PipelineStateDesc) -> Result<Vec<u8>> {
        let mut qsl = String::new();
        qsl.push_str("qsl_pipeline v1.0;\n");
        qsl.push_str("stage vs {\n");
        qsl.push_str("  wconv in_position -> out_clip;\n");
        qsl.push_str("}\n");
        qsl.push_str("stage ps {\n");
        qsl.push_str("  wtex sampler0, tex0 -> color;\n");
        qsl.push_str("  watt mac color, lit -> final_color;\n");
        qsl.push_str("}\n");
        Ok(qsl.into_bytes())
    }

    pub fn compile_to_qis(qsl: &[u8]) -> Result<Vec<u8>> {
        let mut qis = Vec::new();
        qis.push(0x7F);
        qis.push(b'Q');
        qis.push(b'I');
        qis.push(b'S');
        qis.extend_from_slice(&1u32.to_le_bytes());
        qis.extend_from_slice(qsl);
        Ok(qis)
    }

    fn evict_if_needed(&mut self) {
        while self.cache.len() >= self.max_entries && !self.access_order.is_empty() {
            let oldest = self.access_order.remove(0);
            self.cache.remove(&oldest);
        }
    }

    pub fn len(&self) -> usize {
        self.cache.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cache.is_empty()
    }
}
