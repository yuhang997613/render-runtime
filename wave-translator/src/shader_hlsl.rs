use crate::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderStage {
    VS,
    PS,
    CS,
    GS,
    HS,
    DS,
    RAY_GEN,
    CLOSEST_HIT,
    MISS,
    INTERSECTION,
}

#[derive(Debug, Clone)]
pub struct HlslShader {
    pub hlsl_source: String,
    pub stage: ShaderStage,
    pub entry_point: String,
}

#[derive(Debug, Clone)]
pub struct CompiledShader {
    pub qsl_source: String,
    pub qis_binary: Vec<u8>,
    pub wave_registers_used: u8,
    pub constant_buffer_bindings: Vec<(u32, u32)>,
    pub texture_bindings: Vec<(u32, u32)>,
    pub sampler_bindings: Vec<(u32, u32)>,
}

impl HlslShader {
    pub fn new(source: String, stage: ShaderStage, entry: String) -> Self {
        Self {
            hlsl_source: source,
            stage,
            entry_point: entry,
        }
    }

    pub fn compile(&self) -> Result<CompiledShader> {
        let stage_name = match self.stage {
            ShaderStage::VS => "vs",
            ShaderStage::PS => "ps",
            ShaderStage::CS => "cs",
            ShaderStage::GS => "gs",
            ShaderStage::HS => "hs",
            ShaderStage::DS => "ds",
            ShaderStage::RAY_GEN => "raygen",
            ShaderStage::CLOSEST_HIT => "closesthit",
            ShaderStage::MISS => "miss",
            ShaderStage::INTERSECTION => "intersection",
        };

        let mut qsl = String::new();
        qsl.push_str(&format!("qsl_shader stage={} entry={};\n", stage_name, self.entry_point));

        let mut cbuf_bindings = Vec::new();
        let mut tex_bindings = Vec::new();
        let mut smp_bindings = Vec::new();

        if self.hlsl_source.contains("Texture2D") {
            tex_bindings.push((0, 0));
            qsl.push_str("// Texture2D -> wtex binding\n");
        }
        if self.hlsl_source.contains("SamplerState") {
            smp_bindings.push((0, 0));
            qsl.push_str("// SamplerState -> sampler binding\n");
        }
        if self.hlsl_source.contains("cbuffer") {
            cbuf_bindings.push((0, 0));
            qsl.push_str("// cbuffer -> wcbv binding\n");
        }

        if self.hlsl_source.contains(".Sample(") {
            qsl.push_str("  wtex t0, s0 -> tex_color;\n");
        }
        if self.hlsl_source.contains("dot(") {
            qsl.push_str("  mac a, b -> dp_result;\n");
        }
        if self.hlsl_source.contains("mul(") {
            qsl.push_str("  mma mat, vec -> mma_result;\n");
        }

        match self.stage {
            ShaderStage::VS => {
                qsl.push_str("  wconv in_pos -> gl_Position;\n");
                qsl.push_str("  wconv in_uv -> v_uv;\n");
            }
            ShaderStage::PS => {
                qsl.push_str("  wtex t0, s0, v_uv -> color;\n");
                qsl.push_str("  watt mac color, 1.0 -> SV_Target0;\n");
            }
            ShaderStage::CS => {
                qsl.push_str("  watt mac group_id, 64 -> compute_addr;\n");
                qsl.push_str("  wuav u0[compute_addr] -> output;\n");
            }
            _ => {
                qsl.push_str("  wnop -> skip;\n");
            }
        }

        let mut qis = Vec::new();
        qis.push(0x7F);
        qis.push(b'Q');
        qis.push(b'I');
        qis.push(b'S');
        qis.extend_from_slice(&1u32.to_le_bytes());
        qis.extend_from_slice(qsl.as_bytes());

        let registers = match self.stage {
            ShaderStage::VS => 8,
            ShaderStage::PS => 16,
            ShaderStage::CS => 32,
            _ => 4,
        };

        Ok(CompiledShader {
            qsl_source: qsl,
            qis_binary: qis,
            wave_registers_used: registers,
            constant_buffer_bindings: cbuf_bindings,
            texture_bindings: tex_bindings,
            sampler_bindings: smp_bindings,
        })
    }
}
