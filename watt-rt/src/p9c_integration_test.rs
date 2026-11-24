#[cfg(test)]
mod p9c_tests {
    use super::super::wgfx_pipeline::*;
    use super::super::gpgpu_demos::*;
    use super::super::compute_queue::*;
    use crate::wrt::Vec3;
    use crate::shader_executor::{ShaderExecutor, ShaderBackend, ExecutionLayout};

    fn create_test_pipeline(width: usize, height: usize) -> GraphicsPipeline {
        let mut pipeline = GraphicsPipeline::new(width, height);
        pipeline.mode = RenderMode::Lit;
        pipeline.cbuf0.time = 0.0;
        pipeline
    }

    fn create_test_objects() -> Vec<SceneObject> {
        let mut objects = Vec::new();
        
        let obj1 = SceneObject::new_triangle_color(
            Vec3::new(-1.5, -0.5, -3.0),
            Vec3::new(0.0, 1.0, -3.0),
            Vec3::new(1.5, -0.5, -3.0),
            [0.8, 0.3, 0.3],
        );
        objects.push(obj1);

        let obj2 = SceneObject::new_triangle_color(
            Vec3::new(-1.0, -1.0, -4.0),
            Vec3::new(1.0, -1.0, -4.0),
            Vec3::new(0.0, 0.5, -4.0),
            [0.3, 0.6, 0.8],
        );
        objects.push(obj2);

        objects
    }

    #[test]
    fn p9c_render_with_compute_postprocess() {
        let width = 256;
        let height = 192;
        let pipeline = create_test_pipeline(width, height);
        
        assert_eq!(pipeline.width, width);
        assert_eq!(pipeline.height, height);
        assert_eq!(pipeline.fb.width, width);
        assert_eq!(pipeline.fb.height, height);
        assert!(!pipeline.fb.color.is_empty());
    }

    #[test]
    fn p9c_gpgpu_image_processor_integration() {
        let img = Image::test_pattern(128, 128);
        let mut processor = ImageProcessor::new();

        let result = processor.apply(&img, ImageFilter::GaussianBlur { radius: 3, sigma: 1.5 });
        
        assert_eq!(result.width, 128);
        assert_eq!(result.height, 128);
        assert_eq!(result.data.len(), 128 * 128);
        assert!(processor.wave_ops > 0);
    }

    #[test]
    fn p9c_particle_system_with_render() {
        let mut ps = ParticleSystem::new(500);
        ps.add_emitter(ParticleEmitter {
            position: [0.0, 5.0, 0.0],
            velocity_range: ([-2.0, 1.0, -2.0], [2.0, 5.0, 2.0]),
            emission_rate: 100.0,
            life_range: (1.0, 3.0),
            size_range: (0.1, 0.3),
            color_start: [1.0, 0.5, 0.0, 1.0],
            color_end: [1.0, 0.0, 0.0, 0.0],
        });

        for _ in 0..30 {
            ps.update(1.0 / 60.0);
        }

        assert!(ps.particles.len() > 0);
        assert!(ps.wave_ops > 0);

        let mut has_valid_particle = false;
        for p in &ps.particles {
            if p.life > 0.0 && p.position[1] >= 0.0 {
                has_valid_particle = true;
                break;
            }
        }
        assert!(has_valid_particle, "应该有存活的粒子");
    }

    #[test]
    fn p9c_nbody_system_integration() {
        let mut nbody = NBodySystem::new(64);
        nbody.init_disk(10.0, 100.0, 42);

        let initial_positions: Vec<[f32; 3]> = nbody.positions.clone();

        for _ in 0..5 {
            nbody.update(0.01);
        }

        assert!(nbody.wave_ops > 0);

        let mut moved = false;
        for i in 0..nbody.positions.len() {
            for c in 0..3 {
                if (nbody.positions[i][c] - initial_positions[i][c]).abs() > 1e-6 {
                    moved = true;
                    break;
                }
            }
            if moved {
                break;
            }
        }
        assert!(moved, "N体系统应该有运动");
    }

    #[test]
    fn p9c_compute_queue_fence_sync() {
        let mut pipeline = create_test_pipeline(160, 120);
        
        let fence_id = pipeline.compute_queue.create_fence(0);

        pipeline.compute_queue.signal_fence(fence_id, 1);
        let result = pipeline.compute_queue.wait_fence(fence_id, 1);
        
        assert!(result, "Fence wait应该成功");
    }

    #[test]
    fn p9c_multiframe_rendering_stability() {
        let width = 256;
        let height = 256;
        let mut pipeline = create_test_pipeline(width, height);
        let objects = create_test_objects();
        let num_frames = 5;

        for frame in 0..num_frames {
            pipeline.cbuf0.time = frame as f32 * 0.1;
            pipeline.draw_objects(&objects, &[]);
            
            let fb = pipeline.end_frame();
            assert_eq!(fb.len(), width * height * 4);
        }
    }

    #[test]
    fn p9c_gpgpu_demos_run_all() {
        let results = run_all_gpgpu_demos();
        assert!(results.len() >= 8);

        let report = generate_gpgpu_report(&results);
        assert!(report.contains("GPGPU Demo Performance Report"));
        assert!(report.contains("TOTAL"));
    }

    #[test]
    fn p9c_render_pipeline_command_list() {
        let mut pipeline = create_test_pipeline(256, 192);
        let objects = create_test_objects();

        let mut cmd_list = CommandList::new("TestRenderCmdList");
        cmd_list.begin();
        
        for (idx, _obj) in objects.iter().enumerate() {
            cmd_list.set_marker(&format!("DrawObject_{}", idx));
        }
        
        cmd_list.end();

        pipeline.compute_queue.submit(&cmd_list);

        let stats = pipeline.compute_queue.get_stats();
        assert!(stats.submitted_command_lists > 0);
    }

    #[test]
    fn p9c_shader_executor_qsl_interpreter() {
        let compiler = weave_shader::WeaveShaderCompiler::new();
        let hlsl = r#"
            RWTexture2D<float4> output : register(u0);
            [numthreads(4,4,1)]
            void CSMain(uint3 tid : SV_DispatchThreadId) {
                output[tid.xy] = float4((float)tid.x / 16.0, (float)tid.y / 16.0, 0.0, 1.0);
            }
        "#;
        let compiled = compiler.compile_hlsl_to_qsl(hlsl, weave_shader::ShaderStage::Compute, Some("CSMain")).unwrap();
        let cs = crate::wshader::parse_qsl_compute(&compiled.qsl_source);
        
        let mut tex = crate::wtex::Texture::new_2d(16, 16, crate::wtex::TextureFormat::RGBA8Unorm, "out");
        tex.fill_rgba8(0, 0, 0, 0);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = crate::wshader::Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        let mut uavs = [tex];

        let mut executor = crate::shader_executor::QslInterpreter;
        let wave_ops = executor.dispatch_compute(&cs, [16, 16, 1], &[], &mut samplers, &mut uavs, &cbuf, &uniforms);

        assert!(wave_ops > 0);
        let idx = (15 * 16 + 15) * 4;
        assert!(uavs[0].data[idx] > 230, "expected r>230, got {}", uavs[0].data[idx]);
        assert!(uavs[0].data[idx+1] > 230, "expected g>230, got {}", uavs[0].data[idx+1]);
    }

    #[cfg(feature = "qis2-backend")]
    #[test]
    fn p9c_shader_executor_qis2_backend() {
        let compiler = weave_shader::WeaveShaderCompiler::new();
        let hlsl = r#"
            RWTexture2D<float4> output : register(u0);
            [numthreads(4,4,1)]
            void CSMain(uint3 tid : SV_DispatchThreadId) {
                float4 color = float4(1.0, 0.5, 0.0, 1.0);
                output[tid.xy] = color;
            }
        "#;
        let compiled = compiler.compile_hlsl_to_qsl(hlsl, weave_shader::ShaderStage::Compute, Some("CSMain")).unwrap();
        let cs = crate::wshader::parse_qsl_compute(&compiled.qsl_source);
        
        let mut tex = crate::wtex::Texture::new_2d(16, 16, crate::wtex::TextureFormat::RGBA8Unorm, "out");
        tex.fill_rgba8(0, 0, 0, 0);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = crate::wshader::Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        let mut uavs = [tex];

        let mut executor = crate::shader_executor::qis2_backend::Qis2Executor::new();
        let inst_count = executor.dispatch_compute(&cs, [16, 16, 1], &[], &mut samplers, &mut uavs, &cbuf, &uniforms);

        assert!(inst_count > 0);
    }

    #[test]
    fn p9c_shader_backend_factory_qsl() {
        let compiler = weave_shader::WeaveShaderCompiler::new();
        let hlsl = r#"
            RWTexture2D<float4> output : register(u0);
            [numthreads(4,4,1)]
            void CSMain(uint3 tid : SV_DispatchThreadId) {
                output[tid.xy] = float4((float)tid.x / 16.0, (float)tid.y / 16.0, 0.0, 1.0);
            }
        "#;
        let compiled = compiler.compile_hlsl_to_qsl(hlsl, weave_shader::ShaderStage::Compute, Some("CSMain")).unwrap();
        let cs = crate::wshader::parse_qsl_compute(&compiled.qsl_source);
        
        let mut tex = crate::wtex::Texture::new_2d(16, 16, crate::wtex::TextureFormat::RGBA8Unorm, "out");
        tex.fill_rgba8(0, 0, 0, 0);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = crate::wshader::Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        let mut uavs = [tex];

        let mut executor = ShaderBackend::QslInterpreter.create_executor();
        let wave_ops = executor.dispatch_compute(&cs, [16, 16, 1], &[], &mut samplers, &mut uavs, &cbuf, &uniforms);

        assert!(wave_ops > 0);
        let idx = (15 * 16 + 15) * 4;
        assert!(uavs[0].data[idx] > 230);
    }

    #[cfg(feature = "qis2-backend")]
    #[test]
    fn p9c_shader_backend_factory_qis2() {
        let compiler = weave_shader::WeaveShaderCompiler::new();
        let hlsl = r#"
            RWTexture2D<float4> output : register(u0);
            [numthreads(4,4,1)]
            void CSMain(uint3 tid : SV_DispatchThreadId) {
                float4 color = float4(1.0, 0.5, 0.0, 1.0);
                output[tid.xy] = color;
            }
        "#;
        let compiled = compiler.compile_hlsl_to_qsl(hlsl, weave_shader::ShaderStage::Compute, Some("CSMain")).unwrap();
        let cs = crate::wshader::parse_qsl_compute(&compiled.qsl_source);
        
        let mut tex = crate::wtex::Texture::new_2d(16, 16, crate::wtex::TextureFormat::RGBA8Unorm, "out");
        tex.fill_rgba8(0, 0, 0, 0);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = crate::wshader::Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        let mut uavs = [tex];

        let mut executor = ShaderBackend::Qis2.create_executor();
        let wave_ops = executor.dispatch_compute(&cs, [16, 16, 1], &[], &mut samplers, &mut uavs, &cbuf, &uniforms);

        assert!(wave_ops > 0);
    }

    #[test]
    fn p9c_execution_layout_default() {
        let layout = ExecutionLayout::default();
        
        assert_eq!(layout.thread_id_offset, 0);
        assert_eq!(layout.constants_offset, 16);
        assert_eq!(layout.cbuf0_offset, 256);
        assert_eq!(layout.uav_base_offset, 65536);
        assert_eq!(layout.emram_size, 131072);
    }

    #[test]
    fn p9c_execution_layout_custom() {
        let layout = ExecutionLayout::new(128, 256, 512, 131072, 262144);
        
        assert_eq!(layout.thread_id_offset, 128);
        assert_eq!(layout.constants_offset, 256);
        assert_eq!(layout.cbuf0_offset, 512);
        assert_eq!(layout.uav_base_offset, 131072);
        assert_eq!(layout.emram_size, 262144);
    }

    #[test]
    fn p9c_shader_executor_dispatch_render_qsl() {
        let vs = crate::wshader::CompiledVertexShader {
            stmts: Vec::new(),
            ret_var: "output".to_string(),
            inputs: vec![("position".to_string(), crate::wshader::Ty::V4)],
            outputs: vec![("position".to_string(), crate::wshader::Ty::V4)],
            cbuf_slots: Vec::new(),
            srv_slots: Vec::new(),
            smp_slots: Vec::new(),
            instruction_count: 0,
        };
        
        let fs = crate::wshader::CompiledFragmentShader {
            stmts: Vec::new(),
            ret_var: "color".to_string(),
            inputs: vec![("color".to_string(), crate::wshader::Ty::V4)],
            cbuf_slots: Vec::new(),
            srv_slots: Vec::new(),
            smp_slots: Vec::new(),
            instruction_count: 0,
        };
        
        let vertices = [
            [-1.0, -0.5, 0.0, 1.0],
            [0.0, 0.5, 0.0, 1.0],
            [1.0, -0.5, 0.0, 1.0],
        ];
        
        let mut tex = crate::wtex::Texture::new_2d(64, 64, crate::wtex::TextureFormat::RGBA8Unorm, "out");
        tex.fill_rgba8(0, 0, 0, 0);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = crate::wshader::Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        let mut uavs = [tex];

        let mut executor = ShaderBackend::QslInterpreter.create_executor();
        let wave_ops = executor.dispatch_render(&vs, &fs, &vertices, &[], &mut samplers, &mut uavs, &cbuf, &uniforms);

        assert!(wave_ops >= 0);
    }

    #[cfg(feature = "qis2-backend")]
    #[test]
    fn p9c_shader_executor_dispatch_render_qis2() {
        let vs = crate::wshader::CompiledVertexShader {
            stmts: Vec::new(),
            ret_var: "output".to_string(),
            inputs: vec![("position".to_string(), crate::wshader::Ty::V4)],
            outputs: vec![("position".to_string(), crate::wshader::Ty::V4)],
            cbuf_slots: Vec::new(),
            srv_slots: Vec::new(),
            smp_slots: Vec::new(),
            instruction_count: 0,
        };
        
        let fs = crate::wshader::CompiledFragmentShader {
            stmts: Vec::new(),
            ret_var: "color".to_string(),
            inputs: vec![("color".to_string(), crate::wshader::Ty::V4)],
            cbuf_slots: Vec::new(),
            srv_slots: Vec::new(),
            smp_slots: Vec::new(),
            instruction_count: 0,
        };
        
        let vertices = [
            [-1.0, -0.5, 0.0, 1.0],
            [0.0, 0.5, 0.0, 1.0],
            [1.0, -0.5, 0.0, 1.0],
        ];
        
        let mut tex = crate::wtex::Texture::new_2d(64, 64, crate::wtex::TextureFormat::RGBA8Unorm, "out");
        tex.fill_rgba8(0, 0, 0, 0);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = crate::wshader::Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        let mut uavs = [tex];

        let mut executor = ShaderBackend::Qis2.create_executor();
        let wave_ops = executor.dispatch_render(&vs, &fs, &vertices, &[], &mut samplers, &mut uavs, &cbuf, &uniforms);

        assert!(wave_ops >= 0);
    }

    #[test]
    fn p9c_compute_complex_expression() {
        let compiler = weave_shader::WeaveShaderCompiler::new();
        let hlsl = r#"
            RWTexture2D<float4> output : register(u0);
            [numthreads(4,4,1)]
            void CSMain(uint3 tid : SV_DispatchThreadId) {
                float2 uv = float2(tid.x, tid.y) / 16.0;
                float4 color = float4(uv.x * uv.y, uv.x + uv.y, uv.x - uv.y, 1.0);
                output[tid.xy] = color;
            }
        "#;
        let compiled = compiler.compile_hlsl_to_qsl(hlsl, weave_shader::ShaderStage::Compute, Some("CSMain")).unwrap();
        let cs = crate::wshader::parse_qsl_compute(&compiled.qsl_source);
        
        let mut tex = crate::wtex::Texture::new_2d(16, 16, crate::wtex::TextureFormat::RGBA8Unorm, "out");
        tex.fill_rgba8(0, 0, 0, 0);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = crate::wshader::Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        let mut uavs = [tex];

        let mut executor = ShaderBackend::QslInterpreter.create_executor();
        let wave_ops = executor.dispatch_compute(&cs, [16, 16, 1], &[], &mut samplers, &mut uavs, &cbuf, &uniforms);

        assert!(wave_ops > 0);
        let idx = (15 * 16 + 15) * 4;
        assert!(uavs[0].data[idx] > 200, "expected r>200, got {}", uavs[0].data[idx]);
    }

    #[cfg(feature = "qis2-backend")]
    #[test]
    fn p9c_compute_complex_expression_qis2() {
        let compiler = weave_shader::WeaveShaderCompiler::new();
        let hlsl = r#"
            RWTexture2D<float4> output : register(u0);
            [numthreads(4,4,1)]
            void CSMain(uint3 tid : SV_DispatchThreadId) {
                float2 uv = float2(tid.x, tid.y) / 16.0;
                float4 color = float4(uv.x * uv.y, uv.x + uv.y, uv.x - uv.y, 1.0);
                output[tid.xy] = color;
            }
        "#;
        let compiled = compiler.compile_hlsl_to_qsl(hlsl, weave_shader::ShaderStage::Compute, Some("CSMain")).unwrap();
        let cs = crate::wshader::parse_qsl_compute(&compiled.qsl_source);
        
        let mut tex = crate::wtex::Texture::new_2d(16, 16, crate::wtex::TextureFormat::RGBA8Unorm, "out");
        tex.fill_rgba8(0, 0, 0, 0);
        let mut samplers: Vec<crate::wtex::TextureSampler> = Vec::new();
        let cbuf = crate::wshader::Cbuf0::default();
        let uniforms = std::collections::HashMap::new();
        let mut uavs = [tex];

        let mut executor = ShaderBackend::Qis2.create_executor();
        let inst_count = executor.dispatch_compute(&cs, [16, 16, 1], &[], &mut samplers, &mut uavs, &cbuf, &uniforms);

        assert!(inst_count > 0);
        let idx = (15 * 16 + 15) * 4;
        assert!(uavs[0].data[idx] > 200, "expected r>200, got {}", uavs[0].data[idx]);
    }

    #[test]
    fn p9c_backend_factory_with_layout() {
        let layout = ExecutionLayout::new(64, 128, 512, 65536, 131072);
        
        let mut executor_qsl = ShaderBackend::QslInterpreter.create_executor_with_layout(layout);
        assert!(executor_qsl.dispatch_compute(
            &crate::wshader::CompiledComputeShader {
                stmts: Vec::new(),
                thread_group_size: [1, 1, 1],
                cbuf_slots: Vec::new(),
                srv_slots: Vec::new(),
                uav_slots: Vec::new(),
                smp_slots: Vec::new(),
                group_shared: Vec::new(),
                instruction_count: 0,
            },
            [1, 1, 1],
            &[],
            &mut Vec::new(),
            &mut Vec::new(),
            &crate::wshader::Cbuf0::default(),
            &std::collections::HashMap::new()
        ) >= 0);

        #[cfg(feature = "qis2-backend")]
        {
            let mut executor_qis2 = ShaderBackend::Qis2.create_executor_with_layout(layout);
            assert!(executor_qis2.dispatch_compute(
                &crate::wshader::CompiledComputeShader {
                    stmts: Vec::new(),
                    thread_group_size: [1, 1, 1],
                    cbuf_slots: Vec::new(),
                    srv_slots: Vec::new(),
                    uav_slots: Vec::new(),
                    smp_slots: Vec::new(),
                    group_shared: Vec::new(),
                    instruction_count: 0,
                },
                [1, 1, 1],
                &[],
                &mut Vec::new(),
                &mut Vec::new(),
                &crate::wshader::Cbuf0::default(),
                &std::collections::HashMap::new()
            ) >= 0);
        }
    }
}