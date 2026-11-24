#![allow(non_camel_case_types)]

use std::fmt;

pub mod dx12;
pub mod vk;
pub mod pso_cache;
pub mod root_signature;
pub mod shader_hlsl;
pub mod command_translate;
pub mod resource_state;
pub mod fence_tracking;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Format {
    UNKNOWN,
    R8G8B8A8_UNORM,
    B8G8R8A8_UNORM,
    R32G32B32A32_FLOAT,
    R16G16B16A16_FLOAT,
    D32_FLOAT,
    D24_UNORM_S8_UINT,
    BC1_UNORM,
    BC3_UNORM,
    BC7_UNORM,
    R32_FLOAT,
    R32_UINT,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrimitiveTopology {
    Undefined,
    PointList,
    LineList,
    LineStrip,
    TriangleList,
    TriangleStrip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureLayout {
    Unknown,
    RowMajor,
    Optimal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CommandListType {
    Direct,
    Compute,
    Copy,
}

#[derive(Debug)]
pub enum WaveTranslateError {
    InvalidState(String),
    CompileError(String),
    DeviceLost,
    OutOfMemory,
    InvalidArgument(String),
    NotSupported,
}

impl fmt::Display for WaveTranslateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WaveTranslateError::InvalidState(msg) => write!(f, "Invalid state: {}", msg),
            WaveTranslateError::CompileError(msg) => write!(f, "Compile error: {}", msg),
            WaveTranslateError::DeviceLost => write!(f, "Device lost"),
            WaveTranslateError::OutOfMemory => write!(f, "Out of memory"),
            WaveTranslateError::InvalidArgument(msg) => write!(f, "Invalid argument: {}", msg),
            WaveTranslateError::NotSupported => write!(f, "Not supported"),
        }
    }
}

impl std::error::Error for WaveTranslateError {}

pub type Result<T> = std::result::Result<T, WaveTranslateError>;

#[cfg(test)]
mod tests {
    use crate::dx12::command_list::{WaveGraphicsCommandList, CpuDescriptorHandle, IndexBufferView, VertexBufferView};
    use crate::dx12::pipeline_state::{PipelineStateDesc, PsoCache, BlendDesc, RasterDesc, DepthStencilDesc};
    use crate::dx12::root_signature::{WaveRootSignature, RootParameter, DescriptorRange, DescriptorRangeType};
    use crate::resource_state::{ResourceState, StateTracker};
    use crate::shader_hlsl::{HlslShader, ShaderStage};
    use crate::command_translate::CommandTranslator;
    use crate::{Format, PrimitiveTopology};

    #[test]
    fn test_command_list_recording() {
        let mut list = WaveGraphicsCommandList::new();
        assert!(!list.is_closed);
        assert_eq!(list.command_count(), 0);

        let rtv = CpuDescriptorHandle { ptr: 0x1000 };
        list.clear_rtv(rtv, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(list.command_count(), 1);

        list.ia_set_primitive_topology(PrimitiveTopology::TriangleList);
        list.rs_set_viewports(&[crate::dx12::command_list::Viewport {
            x: 0.0, y: 0.0, width: 1920.0, height: 1080.0, min_depth: 0.0, max_depth: 1.0,
        }]);

        let ibv = IndexBufferView {
            gpu_address: 0x2000,
            size_in_bytes: 1024,
            format: Format::R32_UINT,
        };
        list.ia_set_index_buffer(ibv);

        let vbv = VertexBufferView {
            gpu_address: 0x3000,
            size_in_bytes: 4096,
            stride_in_bytes: 32,
        };
        list.ia_set_vertex_buffers(0, &[vbv]);

        list.set_graphics_root_signature(0xDEADBEEF);
        list.set_pipeline_state(0xCAFEBABE);
        list.draw_indexed(36, 1, 0, 0, 0);

        assert_eq!(list.command_count(), 8);

        list.close().unwrap();
        assert!(list.is_closed);

        assert!(list.close().is_err());

        list.reset().unwrap();
        assert!(!list.is_closed);
    }

    #[test]
    fn test_pso_compilation() {
        let mut cache = PsoCache::new();
        assert!(cache.is_empty());

        let desc = PipelineStateDesc {
            vs_bytecode: vec![0x00, 0x01, 0x02],
            ps_bytecode: vec![0x03, 0x04, 0x05],
            root_signature_hash: 0x1234,
            blend_state: BlendDesc::default(),
            raster_state: RasterDesc::default(),
            depth_stencil_state: DepthStencilDesc::default(),
            input_layout: vec![],
            primitive_topology: PrimitiveTopology::TriangleList,
            num_render_targets: 1,
            rtv_formats: vec![Format::R8G8B8A8_UNORM],
            dsv_format: Format::D32_FLOAT,
        };

        let hash1 = desc.hash();
        let pso1 = cache.get_or_compile(&desc).unwrap();
        assert_eq!(pso1.desc_hash, hash1);
        assert!(pso1.compiled_qsl.is_some());
        assert!(pso1.qis_binary.is_some());
        assert_eq!(cache.len(), 1);

        let pso2 = cache.get_or_compile(&desc).unwrap();
        assert_eq!(pso2.desc_hash, hash1);
        assert_eq!(cache.len(), 1);

        cache.invalidate(hash1);
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn test_pso_lru_eviction() {
        let mut cache = PsoCache::with_max_entries(3);
        let base_desc = PipelineStateDesc {
            vs_bytecode: vec![0],
            ps_bytecode: vec![0],
            root_signature_hash: 0,
            blend_state: BlendDesc::default(),
            raster_state: RasterDesc::default(),
            depth_stencil_state: DepthStencilDesc::default(),
            input_layout: vec![],
            primitive_topology: PrimitiveTopology::TriangleList,
            num_render_targets: 1,
            rtv_formats: vec![Format::R8G8B8A8_UNORM],
            dsv_format: Format::UNKNOWN,
        };

        for i in 0..4u8 {
            let mut desc = base_desc.clone();
            desc.vs_bytecode = vec![i];
            cache.get_or_compile(&desc).unwrap();
        }
        assert_eq!(cache.len(), 3);
    }

    #[test]
    fn test_root_signature_hashing() {
        let params1 = vec![
            RootParameter::Cbv(0),
            RootParameter::DescriptorTable(vec![
                DescriptorRange { range_type: DescriptorRangeType::Srv, num_descriptors: 4, base_shader_register: 0 },
            ]),
        ];
        let rs1 = WaveRootSignature::new(params1.clone(), vec![]);
        let rs2 = WaveRootSignature::new(params1, vec![]);
        assert_eq!(rs1.hash(), rs2.hash());

        let params2 = vec![RootParameter::Cbv(1)];
        let rs3 = WaveRootSignature::new(params2, vec![]);
        assert_ne!(rs1.hash(), rs3.hash());

        let bindings = rs1.translate_to_binding_model();
        assert!(!bindings.is_empty());
    }

    #[test]
    fn test_resource_state_transitions() {
        let mut tracker = StateTracker::new();
        assert_eq!(tracker.get_state(1), ResourceState::Common);

        tracker.transition(1, ResourceState::RenderTarget);
        assert!(tracker.has_pending_barriers());

        let barriers = tracker.flush_barriers();
        assert_eq!(barriers.len(), 1);
        assert_eq!(barriers[0].resource, 1);
        assert_eq!(barriers[0].state_before, ResourceState::Common);
        assert_eq!(barriers[0].state_after, ResourceState::RenderTarget);
        assert!(!tracker.has_pending_barriers());

        tracker.transition(1, ResourceState::Present);
        let barriers2 = tracker.flush_barriers();
        assert_eq!(barriers2.len(), 1);
        assert_eq!(barriers2[0].state_before, ResourceState::RenderTarget);
        assert_eq!(barriers2[0].state_after, ResourceState::Present);

        tracker.transition(2, ResourceState::CopyDest);
        tracker.transition(3, ResourceState::CopySource);
        assert_eq!(tracker.flush_barriers().len(), 2);
    }

    #[test]
    fn test_shader_compilation_stub() {
        let vs_src = r#"
            cbuffer Constants : register(b0) {
                float4x4 g_mvp;
            };
            Texture2D g_tex : register(t0);
            SamplerState g_sampler : register(s0);
            struct VSInput { float3 pos : POSITION; float2 uv : TEXCOORD0; };
            struct PSInput { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };
            PSInput VSMain(VSInput input) {
                PSInput output;
                output.pos = mul(g_mvp, float4(input.pos, 1.0));
                output.uv = input.uv;
                return output;
            }
        "#.to_string();
        let vs = HlslShader::new(vs_src, ShaderStage::VS, "VSMain".to_string());
        let compiled = vs.compile().unwrap();
        assert!(!compiled.qsl_source.is_empty());
        assert!(!compiled.qis_binary.is_empty());
        assert!(compiled.wave_registers_used > 0);
        assert!(!compiled.constant_buffer_bindings.is_empty());
        assert!(!compiled.texture_bindings.is_empty());
        assert!(!compiled.sampler_bindings.is_empty());

        let ps_src = r#"
            Texture2D g_tex : register(t0);
            SamplerState g_sampler : register(s0);
            struct PSInput { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };
            float4 PSMain(PSInput input) : SV_Target {
                return g_tex.Sample(g_sampler, input.uv);
            }
        "#.to_string();
        let ps = HlslShader::new(ps_src, ShaderStage::PS, "PSMain".to_string());
        let compiled_ps = ps.compile().unwrap();
        assert!(!compiled_ps.qsl_source.is_empty());
        assert_eq!(compiled_ps.wave_registers_used, 16);

        let cs_src = r#"
            RWTexture2D<float4> g_output : register(u0);
            [numthreads(8,8,1)]
            void CSMain(uint3 id : SV_DispatchThreadID) {
                g_output[id.xy] = float4(1,0,0,1);
            }
        "#.to_string();
        let cs = HlslShader::new(cs_src, ShaderStage::CS, "CSMain".to_string());
        let compiled_cs = cs.compile().unwrap();
        assert_eq!(compiled_cs.wave_registers_used, 32);
    }

    #[test]
    fn test_command_translation() {
        let mut list = WaveGraphicsCommandList::new();
        list.set_graphics_root_signature(0x1234);
        list.set_pipeline_state(0x5678);
        list.clear_rtv(CpuDescriptorHandle { ptr: 0x1000 }, [0.5, 0.5, 0.5, 1.0]);
        list.draw_indexed(36, 1, 0, 0, 0);
        list.close().unwrap();

        let mut translator = CommandTranslator::new();
        let result = translator.translate_command_list(&list.commands).unwrap();
        assert!(!result.qsl_source.is_empty());
        assert!(!result.qis_binary.is_empty());
        assert!(result.estimated_cycles > 0);
        assert!(result.pcu_domains.contains(&"wgeo".to_string()));
        assert!(result.pcu_domains.contains(&"wrop".to_string()));
    }

    #[test]
    fn test_descriptor_heap_allocation() {
        use crate::dx12::heap::{WaveDescriptorHeap, DescriptorHeapType};
        let mut heap = WaveDescriptorHeap::new(DescriptorHeapType::CbvSrvUav, 4);
        assert_eq!(heap.num_descriptors, 4);

        let i0 = heap.allocate().unwrap();
        let i1 = heap.allocate().unwrap();
        let i2 = heap.allocate().unwrap();
        let i3 = heap.allocate().unwrap();
        assert_eq!(i0, 0);
        assert_eq!(i1, 1);
        assert_eq!(i2, 2);
        assert_eq!(i3, 3);
        assert!(heap.allocate().is_none());

        heap.free(i1);
        let i4 = heap.allocate().unwrap();
        assert_eq!(i4, 1);
    }

    #[test]
    fn test_device_refcounting() {
        use crate::dx12::device::WaveDevice;
        let device = WaveDevice::new_stub();
        assert_eq!(device.ref_count(), 1);
        assert_eq!(device.add_ref(), 2);
        assert_eq!(device.ref_count(), 2);
        assert_eq!(device.release(), 1);
        assert_eq!(device.ref_count(), 1);
        assert!(device.check_feature_support());
    }

    #[test]
    fn test_fence_operations() {
        use crate::dx12::fence::WaveFence;
        let fence = WaveFence::new(0);
        assert_eq!(fence.get_completed_value(), 0);
        fence.signal(42);
        assert_eq!(fence.get_completed_value(), 42);
        assert!(fence.wait(42, 0));
    }

    #[test]
    fn test_disk_pso_cache() {
        use crate::pso_cache::{DiskPsoCache, CachedPsoEntry};
        let mut cache = DiskPsoCache::new(".pso_test_cache");
        assert!(cache.is_empty());
        assert_eq!(cache.get_hit_rate(), 0.0);

        cache.insert(0x1234, CachedPsoEntry {
            hash: 0,
            qsl_source: "test".to_string(),
            qis_binary: vec![1,2,3],
            compile_time_ms: 1.5,
            last_used: 0,
            hit_count: 0,
        });

        let entry = cache.lookup(0x1234);
        assert!(entry.is_some());
        assert_eq!(cache.get_hit_rate(), 1.0);

        assert!(cache.lookup(0xDEAD).is_none());
        assert!((cache.get_hit_rate() - 0.5).abs() < 0.01);

        std::fs::remove_dir_all(".pso_test_cache").ok();
    }
}
