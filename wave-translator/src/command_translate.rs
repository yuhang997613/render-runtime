use std::collections::HashMap;
use crate::Result;
use crate::dx12::command_list::GraphicsCmd;
use crate::dx12::pipeline_state::PsoCache;

#[derive(Debug, Clone)]
pub struct TranslatedCommandBuffer {
    pub qsl_source: String,
    pub qis_binary: Vec<u8>,
    pub estimated_cycles: u64,
    pub pcu_domains: Vec<String>,
}

#[derive(Debug)]
pub struct CommandTranslator {
    pub pso_cache: PsoCache,
    pub current_pso: Option<u64>,
    pub current_root_sig: Option<u64>,
    pub bound_descriptors: HashMap<u32, u64>,
}

impl CommandTranslator {
    pub fn new() -> Self {
        Self {
            pso_cache: PsoCache::new(),
            current_pso: None,
            current_root_sig: None,
            bound_descriptors: HashMap::new(),
        }
    }

    pub fn translate_command_list(&mut self, cmds: &[GraphicsCmd]) -> Result<TranslatedCommandBuffer> {
        let mut qsl = String::new();
        let mut cycles = 0u64;
        let mut domains = Vec::new();
        domains.push("wgeo".to_string());

        qsl.push_str("// Wave Translator generated QSL\n");
        qsl.push_str("wave_pipeline v1;\n\n");

        for cmd in cmds {
            match cmd {
                GraphicsCmd::SetGraphicsRootSignature { root_sig_hash } => {
                    self.current_root_sig = Some(*root_sig_hash);
                    qsl.push_str(&format!("// bind root_signature {:016x}\n", root_sig_hash));
                }
                GraphicsCmd::SetPipelineState { pso_hash } => {
                    self.current_pso = Some(*pso_hash);
                    qsl.push_str(&format!("// bind pso {:016x}\n", pso_hash));
                }
                GraphicsCmd::SetGraphicsRootDescriptorTable { root_parameter_index, base_descriptor } => {
                    self.bound_descriptors.insert(*root_parameter_index, base_descriptor.ptr);
                    qsl.push_str(&format!("// bind desc_table[{}] = {:016x}\n", root_parameter_index, base_descriptor.ptr));
                }
                GraphicsCmd::ClearRenderTargetView { color, .. } => {
                    if !domains.contains(&"wrop".to_string()) {
                        domains.push("wrop".to_string());
                    }
                    qsl.push_str(&format!(
                        "wrop clear rt_color=({}, {}, {}, {}) => wrop_out;\n",
                        color[0], color[1], color[2], color[3]
                    ));
                    cycles += 100;
                }
                GraphicsCmd::ClearDepthStencilView { depth, stencil, .. } => {
                    if !domains.contains(&"wrop".to_string()) {
                        domains.push("wrop".to_string());
                    }
                    qsl.push_str(&format!("wrop clear depth={} stencil={} => wrop_out;\n", depth, stencil));
                    cycles += 100;
                }
                GraphicsCmd::DrawIndexedInstanced { index_count_per_instance, instance_count, .. } => {
                    if !domains.contains(&"wgeo".to_string()) {
                        domains.push("wgeo".to_string());
                    }
                    if !domains.contains(&"wst".to_string()) {
                        domains.push("wst".to_string());
                    }
                    if !domains.contains(&"wrop".to_string()) {
                        domains.push("wrop".to_string());
                    }
                    qsl.push_str(&format!(
                        "wgeo draw_indexed count={} instances={} => wgeo_out;\n",
                        index_count_per_instance, instance_count
                    ));
                    qsl.push_str("wst dispatch vert => vst_out;\n");
                    qsl.push_str("wrop write rt => wrop_out;\n");
                    cycles += (*index_count_per_instance as u64) * (*instance_count as u64) * 20;
                }
                GraphicsCmd::DrawInstanced { vertex_count_per_instance, instance_count, .. } => {
                    if !domains.contains(&"wgeo".to_string()) {
                        domains.push("wgeo".to_string());
                    }
                    if !domains.contains(&"wst".to_string()) {
                        domains.push("wst".to_string());
                    }
                    if !domains.contains(&"wrop".to_string()) {
                        domains.push("wrop".to_string());
                    }
                    qsl.push_str(&format!(
                        "wgeo draw count={} instances={} => wgeo_out;\n",
                        vertex_count_per_instance, instance_count
                    ));
                    qsl.push_str("wst dispatch vert => vst_out;\n");
                    qsl.push_str("wrop write rt => wrop_out;\n");
                    cycles += (*vertex_count_per_instance as u64) * (*instance_count as u64) * 15;
                }
                GraphicsCmd::Dispatch { thread_group_x, thread_group_y, thread_group_z } => {
                    if !domains.contains(&"wst".to_string()) {
                        domains.push("wst".to_string());
                    }
                    qsl.push_str(&format!(
                        "wst dispatch compute groups=({}, {}, {}) => wst_out;\n",
                        thread_group_x, thread_group_y, thread_group_z
                    ));
                    cycles += (*thread_group_x as u64) * (*thread_group_y as u64) * (*thread_group_z as u64) * 50;
                }
                GraphicsCmd::CopyBufferRegion { size, .. } => {
                    if !domains.contains(&"wblt".to_string()) {
                        domains.push("wblt".to_string());
                    }
                    qsl.push_str(&format!("wblt copy_buffer size={} => wblt_out;\n", size));
                    cycles += size / 64 + 1;
                }
                GraphicsCmd::CopyTextureRegion { width, height, .. } => {
                    if !domains.contains(&"wblt".to_string()) {
                        domains.push("wblt".to_string());
                    }
                    qsl.push_str(&format!("wblt copy_tex {}x{} => wblt_out;\n", width, height));
                    cycles += (*width as u64) * (*height as u64) / 16 + 1;
                }
                GraphicsCmd::ResourceBarrier { .. } => {
                    if !domains.contains(&"wsync".to_string()) {
                        domains.push("wsync".to_string());
                    }
                    qsl.push_str("wsync barrier => wsync_complete;\n");
                    cycles += 50;
                }
                GraphicsCmd::OMSetRenderTargets { .. } => {
                    qsl.push_str("// om_set_render_targets\n");
                }
                GraphicsCmd::IASetVertexBuffers { .. } => {
                    qsl.push_str("// ia_set_vertex_buffers\n");
                }
                GraphicsCmd::IASetIndexBuffer { .. } => {
                    qsl.push_str("// ia_set_index_buffer\n");
                }
                GraphicsCmd::IASetPrimitiveTopology { .. } => {
                    qsl.push_str("// ia_set_primitive_topology\n");
                }
                GraphicsCmd::RSSetViewports { .. } => {
                    qsl.push_str("// rs_set_viewports\n");
                }
                GraphicsCmd::RSSetScissorRects { .. } => {
                    qsl.push_str("// rs_set_scissor_rects\n");
                }
                GraphicsCmd::VSSetShader { .. } => {
                    qsl.push_str("// vs_set_shader\n");
                }
                GraphicsCmd::PSSetShader { .. } => {
                    qsl.push_str("// ps_set_shader\n");
                }
                GraphicsCmd::CSSetShader { .. } => {
                    qsl.push_str("// cs_set_shader\n");
                }
                GraphicsCmd::SetComputeRootSignature { .. } => {
                    qsl.push_str("// set_compute_root_signature\n");
                }
                GraphicsCmd::SetComputeRootDescriptorTable { .. } => {
                    qsl.push_str("// set_compute_descriptor_table\n");
                }
                GraphicsCmd::ExecuteBundle { .. } => {
                    qsl.push_str("// execute_bundle\n");
                }
                GraphicsCmd::Close => {
                    qsl.push_str("// close\n");
                }
                GraphicsCmd::Reset => {
                    qsl.push_str("// reset\n");
                }
            }
        }

        let mut qis_binary = Vec::new();
        qis_binary.push(0x7F);
        qis_binary.push(b'Q');
        qis_binary.push(b'I');
        qis_binary.push(b'S');
        qis_binary.extend_from_slice(&1u32.to_le_bytes());
        qis_binary.extend_from_slice(qsl.as_bytes());

        Ok(TranslatedCommandBuffer {
            qsl_source: qsl,
            qis_binary,
            estimated_cycles: cycles,
            pcu_domains: domains,
        })
    }
}
