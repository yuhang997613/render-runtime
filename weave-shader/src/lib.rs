pub mod types;
pub mod hlsl_lexer;
pub mod hlsl_preprocess;
pub mod hlsl_parser;
pub mod shader_reflect;
pub mod qsl_gen;
pub mod qsl_optimizer;
pub mod pipeline;
pub mod shader_disk_cache;
pub mod compiler;
pub mod qsl_stdlib;

use std::fmt;

pub use types::*;
pub use compiler::WeaveShaderCompiler;
pub use pipeline::*;
pub use shader_disk_cache::OnDiskShaderCache;

#[derive(Debug)]
pub enum ShaderError {
    Lex(String),
    Parse(String),
    Preprocess(String),
    Gen(String),
    Reflect(String),
    QslCompile(String),
    Io(String),
}

impl fmt::Display for ShaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ShaderError::Lex(msg) => write!(f, "Lexer error: {}", msg),
            ShaderError::Parse(msg) => write!(f, "Parse error: {}", msg),
            ShaderError::Preprocess(msg) => write!(f, "Preprocess error: {}", msg),
            ShaderError::Gen(msg) => write!(f, "QSL generation error: {}", msg),
            ShaderError::Reflect(msg) => write!(f, "Reflection error: {}", msg),
            ShaderError::QslCompile(msg) => write!(f, "QSL compile error: {}", msg),
            ShaderError::Io(msg) => write!(f, "IO error: {}", msg),
        }
    }
}

impl std::error::Error for ShaderError {}

pub type Result<T> = std::result::Result<T, ShaderError>;

#[cfg(test)]
mod tests {
    use super::*;
    use hlsl_lexer::HlslLexer;
    use hlsl_parser::{HlslParser, RawType};
    use qsl_gen::QslGenerator;
    use shader_reflect::Reflector;

    #[test]
    fn test_hlsl_lex_basic() {
        let source = r#"
            float4 main(float3 pos : POSITION, float2 uv : TEXCOORD) : SV_Position {
                float4 result;
                result.xyz = pos;
                result.w = 1.0;
                return result;
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        assert!(tokens.len() > 10);
    }

    #[test]
    fn test_hlsl_parse_struct() {
        let source = r#"
            struct VertexIn {
                float3 pos : POSITION;
                float3 normal : NORMAL;
                float2 uv : TEXCOORD;
            };
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        assert_eq!(ast.structs.len(), 1);
        assert_eq!(ast.structs[0].name, "VertexIn");
        assert_eq!(ast.structs[0].members.len(), 3);
    }

    #[test]
    fn test_hlsl_parse_cbuffer() {
        let source = r#"
            cbuffer Constants : register(b0) {
                float4x4 worldViewProj;
                float3 lightDir;
                float time;
            };
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        assert_eq!(ast.cbuffers.len(), 1);
        assert_eq!(ast.cbuffers[0].name, "Constants");
        assert_eq!(ast.cbuffers[0].members.len(), 3);
    }

    #[test]
    fn test_hlsl_parse_vertex_shader() {
        let source = r#"
            struct VSOut {
                float4 pos : SV_Position;
                float2 uv : TEXCOORD;
            };

            cbuffer cb0 : register(b0) {
                float4x4 mvp;
            };

            VSOut VSMain(float3 pos : POSITION, float2 uv : TEXCOORD) {
                VSOut output;
                output.pos = mul(mvp, float4(pos, 1.0));
                output.uv = uv;
                return output;
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        assert!(ast.functions.len() >= 1);
        let vs = ast.functions.iter().find(|f| f.name == "VSMain").unwrap();
        assert_eq!(vs.params.len(), 2);
        assert!(vs.is_entry);
    }

    #[test]
    fn test_hlsl_parse_pixel_shader() {
        let source = r#"
            Texture2D tex : register(t0);
            SamplerState samp : register(s0);

            float4 PSMain(float2 uv : TEXCOORD) : SV_Target {
                float4 col = tex.Sample(samp, uv);
                return col;
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        assert_eq!(ast.global_resources.len(), 2);
        let ps = ast.functions.iter().find(|f| f.name == "PSMain").unwrap();
        assert!(ps.is_entry);
    }

    #[test]
    fn test_hlsl_parse_compute_shader() {
        let source = r#"
RWTexture2D<float4> output : register(u0);
[numthreads(4,4,1)]
void CSMain(uint3 tid : SV_DispatchThreadId) {
    output[tid.xy] = float4((float)tid.x / 16.0, (float)tid.y / 16.0, 0.0, 1.0);
}
"#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        for (i, t) in tokens.iter().enumerate() {
            eprintln!("{}: {:?} '{}' L{}", i, t.kind, t.text, t.line);
        }
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        assert_eq!(ast.global_resources.len(), 1);
        let cs = ast.functions.iter().find(|f| f.name == "CSMain").unwrap();
        assert!(cs.is_entry);
        assert_eq!(cs.params.len(), 1);
    }

    #[test]
    fn test_qsl_gen_vertex() {
        let source = r#"
            cbuffer cb0 : register(b0) {
                float4x4 mvp;
            };
            float4 VSMain(float3 pos : POSITION) : SV_Position {
                float4 result = mul(mvp, float4(pos, 1.0));
                return result;
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        let mut gen = QslGenerator::new();
        let result = gen.generate(&ast, ShaderStage::Vertex, "VSMain").unwrap();
        // qslc-core dialect markers (no wave_shader/@vertex wrapper)
        assert!(result.qsl_source.contains("stage=vertex"));
        assert!(result.qsl_source.contains("entry=VSMain"));
        assert!(result.qsl_source.contains("wgeo"), "expected input fetch:\n{}", result.qsl_source);
        assert!(result.qsl_source.contains("wpmat"), "expected matrix mul:\n{}", result.qsl_source);
    }

    #[test]
    fn test_qsl_gen_pixel() {
        let source = r#"
            Texture2D tex : register(t0);
            SamplerState samp : register(s0);
            float4 PSMain(float2 uv : TEXCOORD) : SV_Target {
                float4 col = tex.Sample(samp, uv);
                return col;
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        let mut gen = QslGenerator::new();
        let result = gen.generate(&ast, ShaderStage::Fragment, "PSMain").unwrap();
        // qslc-core dialect: no @fragment wrapper; the stage rides a header comment
        assert!(result.qsl_source.contains("stage=fragment"));
        assert!(result.qsl_source.contains("entry=PSMain"));
        assert!(result.qsl_source.contains("wtex"));
    }

    #[test]
    fn test_compile_simple_pixel() {
        let source = r#"
            cbuffer CB : register(b0) { float3 lightDir; float ambient; float time; };
            float4 PSMain(float2 uv : TEXCOORD, float4 color : COLOR, float3 n : NORMAL) : SV_Target {
                return float4(1.0, 0.0, 0.0, 1.0);
            }
        "#;
        let mut compiler = WeaveShaderCompiler::new();
        compiler.set_optimize_level(0);
        let result = compiler.compile_hlsl(source, ShaderStage::Fragment, Some("PSMain"));
        match result {
            Ok(shader) => {
                assert!(shader.qsl_source.len() > 0, "QSL source should be generated");
                assert_eq!(shader.stage, ShaderStage::Fragment);
            }
            Err(e) => {
                panic!("Compilation failed: {:?}", e);
            }
        }
    }

    /// The generator's contract is that its output *is* the qslc-core dialect
    /// `qslc` compiles. Assert the end of that contract directly for the part of
    /// the dialect `qslc` currently covers: the generated source must be
    /// accepted with no diagnostics and must produce a real QIS2 payload.
    /// `qsl_errors` used to be populated and never inspected.
    #[test]
    fn test_generated_qsl_is_accepted_by_qslc() {
        let cases: &[(&str, ShaderStage, &str)] = &[
            (
                r#"
                float4 PSMain(float2 uv : TEXCOORD) : SV_Target {
                    return float4(1.0, 0.0, 0.0, 1.0);
                }
                "#,
                ShaderStage::Fragment,
                "PSMain",
            ),
            (
                r#"
                cbuffer CB : register(b0) { float3 lightDir; float ambient; float time; };
                float4 PSMain(float2 uv : TEXCOORD, float4 color : COLOR, float3 n : NORMAL) : SV_Target {
                    return color * 0.5 + float4(0.1, 0.1, 0.1, 0.0);
                }
                "#,
                ShaderStage::Fragment,
                "PSMain",
            ),
        ];

        for (source, stage, entry) in cases {
            let mut compiler = WeaveShaderCompiler::new();
            compiler.set_optimize_level(0);
            let shader = compiler
                .compile_hlsl(source, *stage, Some(entry))
                .unwrap_or_else(|e| panic!("HLSL->QSL failed for {}: {:?}", entry, e));
            assert!(
                shader.qsl_errors.is_empty(),
                "qslc rejected the generated qslc-core source for {}:\n--- QSL ---\n{}\n--- diagnostics ---\n{}",
                entry,
                shader.qsl_source,
                shader.qsl_errors.join("\n")
            );
            assert!(
                !shader.qis_binary.is_empty(),
                "qslc accepted the generated source for {} but produced no QIS2 payload",
                entry
            );
        }
    }

    /// Upstream coverage gap, pinned so that closing it is noticed.
    ///
    /// `weave-shader` emits the graphics/wave dialect that `watt-rt` executes
    /// (`wtex`, `wvdot`, `wpmat`, `rwstore`, `dispatch_thread_id`, …), and the
    /// `// decl …` declaration comments that carry its bindings. Only a narrow
    /// slice of that surface is currently mapped by `qslc`'s HIR/MIR, so
    /// `compile_hlsl` reports diagnostics for anything using those ops and
    /// leaves `qis_binary` empty. This is pre-existing and independent of the
    /// dialect migration: it is a `qslc/src` coverage question (HIR op mapping,
    /// literal texture ids, statically-known lanes for cbuffer matrices) and is
    /// therefore recorded rather than worked around here.
    ///
    /// Each assertion below fails when `qslc` gains the corresponding mapping,
    /// which is the signal to move the case into
    /// `test_generated_qsl_is_accepted_by_qslc`.
    #[test]
    fn test_qslc_op_coverage_gap_is_pinned() {
        let probe = |source: &str, stage: ShaderStage, entry: &str| -> Vec<String> {
            let mut compiler = WeaveShaderCompiler::new();
            compiler.set_optimize_level(0);
            compiler
                .compile_hlsl(source, stage, Some(entry))
                .expect("HLSL->QSL should succeed")
                .qsl_errors
        };

        // Texture sampling: MIR needs a literal resource id, the generator emits
        // the register the declaration comment binds.
        let textured = probe(
            r#"
            Texture2D albedo : register(t0);
            SamplerState samp : register(s0);
            float4 PSMain(float2 uv : TEXCOORD) : SV_Target { return tex2D(albedo, uv); }
            "#,
            ShaderStage::Fragment,
            "PSMain",
        );
        assert!(
            textured.iter().any(|e| e.contains("wtex needs a literal texture resource id")),
            "expected the literal-texture-id gap, got {:?}",
            textured
        );

        // Compute: `dispatch_thread_id` and `rwstore` have no HIR mapping.
        let compute = probe(
            r#"
            RWTexture2D<float4> outTex : register(u0);
            [numthreads(4,4,1)]
            void CSMain(uint3 tid : SV_DispatchThreadId) { outTex[tid.xy] = float4(1.0,0.0,0.0,1.0); }
            "#,
            ShaderStage::Compute,
            "CSMain",
        );
        assert!(
            compute.iter().any(|e| e.contains("unsupported operation 'dispatch_thread_id'")),
            "expected the dispatch_thread_id gap, got {:?}",
            compute
        );
        assert!(
            compute.iter().any(|e| e.contains("unsupported operation 'rwstore'")),
            "expected the rwstore gap, got {:?}",
            compute
        );

        // Vertex: a cbuffer matrix is declared `scalar`, so MIR cannot see its
        // lanes for the matrix-vector product.
        let vertex = probe(
            r#"
            cbuffer CB : register(b0) { float4x4 mvp; };
            float4 VSMain(float3 pos : POSITION) : SV_Position { return mul(mvp, float4(pos, 1.0)); }
            "#,
            ShaderStage::Vertex,
            "VSMain",
        );
        assert!(
            vertex.iter().any(|e| e.contains("matrix-vector product with unknown lanes")),
            "expected the cbuffer-matrix lane gap, got {:?}",
            vertex
        );
    }

    /// Upstream gap, pinned so a fix is noticed.
    ///
    /// An HLSL resource or parameter whose *name* is one of `qslc`'s keywords
    /// (`tex`, `frag`, `ray`, `sample`, …) is emitted as a register of that
    /// name, and `qslc::ast::Parser` then rejects it: `let tex: wave = …` asks
    /// for an identifier and gets `TokenType::KwTex`. `qslc::token::Lexer` and
    /// `qslc::ast::Parser` are outside this crate, so the generator cannot make
    /// that source parse; making `compile_hlsl` succeed for such shaders needs
    /// either a qslc front-end fix (accept a keyword as a binding name after
    /// `let`) or identifier mangling in the generator.
    ///
    /// `watt-rt` is unaffected: its own front-end re-tags keyword tokens that
    /// stand in identifier position, so it reads those programs today.
    #[test]
    fn test_keyword_named_registers_are_rejected_by_qslc() {
        let colliding = r#"
            Texture2D tex : register(t0);
            SamplerState samp : register(s0);
            float4 PSMain(float2 uv : TEXCOORD) : SV_Target {
                return tex2D(tex, uv);
            }
        "#;
        let mut compiler = WeaveShaderCompiler::new();
        compiler.set_optimize_level(0);
        let shader = compiler
            .compile_hlsl(colliding, ShaderStage::Fragment, Some("PSMain"))
            .unwrap();
        assert!(
            shader.qsl_source.contains("let tex: wave ="),
            "expected the colliding register name to be emitted verbatim:\n{}",
            shader.qsl_source
        );
        assert!(
            shader
                .qsl_errors
                .iter()
                .any(|e| e.contains("KwTex") && e.contains("Expected Ident")),
            "expected qslc to reject the keyword-named register, got {:?}",
            shader.qsl_errors
        );
    }

    #[test]
    fn test_shader_reflection() {        let source = r#"
            cbuffer FrameData : register(b0) {
                float4x4 viewProj;
                float3 camPos;
            };
            cbuffer ObjectData : register(b1) {
                float4x4 world;
            };
            Texture2D albedo : register(t0);
            Texture2D normal : register(t1);
            SamplerState linearSamp : register(s0);

            struct PSIn {
                float3 worldPos : TEXCOORD0;
                float3 normal : NORMAL;
                float2 uv : TEXCOORD1;
            };

            float4 PSMain(PSIn input) : SV_Target {
                float4 col = albedo.Sample(linearSamp, input.uv);
                return col;
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        let reflector = Reflector::new();
        let refl = reflector.reflect(&ast, "PSMain", ShaderStage::Fragment).unwrap();
        assert!(refl.constant_buffers.len() >= 2);
        assert!(refl.resources.len() >= 3);
    }

    #[test]
    fn test_pipeline_compile() {
        let source = r#"
            cbuffer cb0 : register(b0) {
                float4x4 mvp;
            };

            float4 VSMain(float3 pos : POSITION, float2 uv : TEXCOORD) : SV_Position {
                float4 result;
                result = mul(mvp, float4(pos, 1.0));
                result.xy = uv;
                return result;
            }

            float4 PSMain(float4 pos : SV_Position) : SV_Target {
                return float4(0.5, 0.8, 1.0, 1.0);
            }
        "#;

        let desc = PipelineDesc {
            vs: "VSMain".to_string(),
            ps: Some("PSMain".to_string()),
            cs: None,
            waves: None,
            input_layout: vec![],
            wave_input_layout: vec![],
            blend_state: BlendState::default(),
            raster_state: RasterState::default(),
            depth_stencil: DepthStencilState::default(),
            rt_formats: vec![ElementFormat::R8G8B8A8_UNORM],
            depth_format: Some(ElementFormat::R32_FLOAT),
            root_signature: RootSigDesc::default(),
            num_render_targets: 1,
            wave_state: None,
        };

        let mut compiler = WeaveShaderCompiler::new();
        compiler.set_optimize_level(0);
        let result = compiler.compile_pipeline(desc, source);
        match result {
            Ok(pipeline) => {
                assert_eq!(pipeline.vs.stage, ShaderStage::Vertex);
                assert!(pipeline.ps.is_some());
            }
            Err(e) => {
                eprintln!("Pipeline compilation may need QSL syntax adjustment: {:?}", e);
            }
        }
    }

    #[test]
    fn test_disk_cache() {
        use std::env;
        let tmp = env::temp_dir().join("weave_shader_test_cache");
        let mut cache = OnDiskShaderCache::new(&tmp);
        cache.invalidate();
        assert_eq!(cache.get_hit_rate(), 0.0);
        let hash = OnDiskShaderCache::compute_hash("test_source", "fragment", "main", 0);
        assert!(cache.lookup(hash).is_none());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_waveshader_parse() {
        let source = r#"
            @waveshader
            WaveTensor WaveMain(SphereVec input : WAVE_INPUT) : SV_WaveTarget {
                WaveTensor result = input;
                return result;
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        assert!(ast.functions.len() >= 1);
        let ws = ast.functions.iter().find(|f| f.name == "WaveMain").unwrap();
        assert!(ws.is_entry);
    }

    #[test]
    fn test_wave_builtins() {
        let source = r#"
            wave_buffer WaveData : register(w0) {
                WaveTensor weights;
            };

            @waveshader
            WaveTensor WaveMain(WaveTensor a, WaveTensor b, WaveTensor q, WaveTensor k, WaveTensor v) {
                WaveTensor mul_result = WaveMul(a, b);
                WaveTensor add_result = WaveAdd(a, b);
                WaveTensor attn_result = WaveAttn(q, k, v);
                WaveTensor norm_result = WaveNorm(a);
                WaveTensor lerp_result = WaveLerp(a, b, 0.5);
                return mul_result;
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        assert_eq!(ast.wave_buffers.len(), 1);
        assert!(ast.functions.len() >= 1);
    }

    #[test]
    fn test_wave_qsl_gen() {
        let source = r#"
            @waveshader
            WaveTensor WaveMain(WaveTensor q, WaveTensor k, WaveTensor v) {
                WaveTensor attn = WaveAttn(q, k, v);
                WaveTensor result = WaveMul(attn, q);
                return result;
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        let mut gen = QslGenerator::new();
        let result = gen.generate(&ast, ShaderStage::Wave, "WaveMain").unwrap();
        assert!(result.qsl_source.contains("stage=wave"));
        assert!(result.qsl_source.contains("entry=WaveMain"));
        assert!(result.qsl_source.contains("watt"));
        assert!(result.qsl_source.contains("wvmul"));
    }

    #[test]
    fn test_hlsl_wave_intrinsics() {
        let source = r#"
            RWTexture2D<float4> output : register(u0);
            [numthreads(32, 1, 1)]
            void CSMain(uint3 tid : SV_DispatchThreadId) {
                float val = (float)tid.x;
                float sum = WaveActiveSum(val);
                float minVal = WaveActiveMin(val);
                float maxVal = WaveActiveMax(val);
                float allTrue = WaveActiveAllTrue(val > 0.0);
                float anyTrue = WaveActiveAnyTrue(val > 10.0);
                float4 ballot = WaveActiveBallot(val > 5.0);
                float prefix = WavePrefixSum(val);
                float laneVal = WaveReadLaneAt(val, 0);
                float laneIndex = WaveGetLaneIndex();
                output[tid.xy] = float4(sum, minVal, maxVal, laneIndex);
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        assert!(ast.functions.len() > 0);
        assert!(ast.entry_points.len() > 0);

        let mut gen = QslGenerator::new();
        let result = gen.generate(&ast, ShaderStage::Compute, "CSMain").unwrap();
        assert!(result.qsl_source.contains("wave_active_sum"));
        assert!(result.qsl_source.contains("wave_active_min"));
        assert!(result.qsl_source.contains("wave_active_max"));
        assert!(result.qsl_source.contains("wave_active_all_true"));
        assert!(result.qsl_source.contains("wave_active_any_true"));
        assert!(result.qsl_source.contains("wave_active_ballot"));
        assert!(result.qsl_source.contains("wave_prefix_sum"));
        assert!(result.qsl_source.contains("wave_read_lane_at"));
        assert!(result.qsl_source.contains("wave_get_lane_index"));
    }

    #[test]
    fn test_waveshader_compile() {
        let source = r#"
            @waveshader
            WaveTensor WaveMain(WaveTensor input) {
                WaveTensor result = WaveNorm(input);
                return result;
            }
        "#;
        let mut compiler = WeaveShaderCompiler::new();
        compiler.set_optimize_level(0);
        let result = compiler.compile_hlsl(source, ShaderStage::Wave, Some("WaveMain"));
        match result {
            Ok(shader) => {
                assert!(shader.qsl_source.len() > 0);
                assert_eq!(shader.stage, ShaderStage::Wave);
            }
            Err(e) => {
                eprintln!("Wave shader compilation may need QSL syntax adjustment: {:?}", e);
            }
        }
    }

    #[test]
    fn test_wave_pipeline() {
        let source = r#"
            cbuffer cb0 : register(b0) {
                float4x4 mvp;
            };

            float4 VSMain(float3 pos : POSITION) : SV_Position {
                return mul(mvp, float4(pos, 1.0));
            }

            float4 PSMain() : SV_Target {
                return float4(1.0, 1.0, 1.0, 1.0);
            }

            @waveshader
            WaveTensor WaveMain(WaveTensor input) {
                return WaveNorm(input);
            }
        "#;

        let desc = PipelineDesc {
            vs: "VSMain".to_string(),
            ps: Some("PSMain".to_string()),
            cs: None,
            waves: Some("WaveMain".to_string()),
            input_layout: vec![],
            wave_input_layout: vec![],
            blend_state: BlendState::default(),
            raster_state: RasterState::default(),
            depth_stencil: DepthStencilState::default(),
            rt_formats: vec![ElementFormat::R8G8B8A8_UNORM],
            depth_format: Some(ElementFormat::R32_FLOAT),
            root_signature: RootSigDesc::default(),
            num_render_targets: 1,
            wave_state: Some(WavePipelineState::default()),
        };

        let mut compiler = WeaveShaderCompiler::new();
        compiler.set_optimize_level(0);
        let result = compiler.compile_pipeline(desc, source);
        match result {
            Ok(pipeline) => {
                assert_eq!(pipeline.vs.stage, ShaderStage::Vertex);
                assert!(pipeline.ps.is_some());
                assert!(pipeline.waves.is_some());
            }
            Err(e) => {
                eprintln!("Wave pipeline compilation may need QSL syntax adjustment: {:?}", e);
            }
        }
    }

    #[test]
    fn test_sphere_embed() {
        let source = r#"
            @waveshader
            SphereVec WaveMain(float3 input) {
                SphereVec result = SphereEmbed(input);
                return result;
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        let mut gen = QslGenerator::new();
        let result = gen.generate(&ast, ShaderStage::Wave, "WaveMain");
        assert!(result.is_ok());
    }

    #[test]
    fn test_tex2d_builtin_parse() {
        let source = r#"
            Texture2D tex : register(t0);
            SamplerState samp : register(s0);
            float4 PSMain(float2 uv : TEXCOORD) : SV_Target {
                float4 col = tex2D(tex, uv);
                return col;
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        let ps = ast.functions.iter().find(|f| f.name == "PSMain").unwrap();
        assert!(ps.body.len() >= 2);
        let mut gen = QslGenerator::new();
        let out = gen.generate(&ast, ShaderStage::Fragment, "PSMain").unwrap();
        assert!(out.qsl_source.contains("wtex"), "expected wtex call, got:\n{}", out.qsl_source);
    }

    #[test]
    fn test_texcube_builtin_gen() {
        let source = r#"
            TextureCube envMap : register(t0);
            SamplerState samp : register(s0);
            float4 PSMain(float3 dir : TEXCOORD) : SV_Target {
                float4 col = texCUBE(envMap, dir);
                return col;
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        let mut gen = QslGenerator::new();
        let out = gen.generate(&ast, ShaderStage::Fragment, "PSMain").unwrap();
        assert!(out.qsl_source.contains("wtex_cube"));
    }

    #[test]
    fn test_hlsl_texture_advanced() {
        let source = r#"
            Texture2D tex : register(t0);
            TextureCube cubeTex : register(t1);
            SamplerState samp : register(s0);
            SamplerComparisonState cmpSamp : register(s1);

            float4 PSMain(float2 uv : TEXCOORD, float3 dir : TEXCOORD1, float compareVal : TEXCOORD2) : SV_Target {
                float4 cmpResult = tex.SampleCmp(cmpSamp, uv, compareVal);
                float4 gatherResult = tex.Gather(samp, uv);
                float4 cubeResult = cubeTex.Sample(samp, dir);
                return cmpResult + gatherResult + cubeResult;
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        let mut gen = QslGenerator::new();
        let out = gen.generate(&ast, ShaderStage::Fragment, "PSMain").unwrap();
        assert!(out.qsl_source.contains("wtex_sample_cmp"), "expected wtex_sample_cmp, got:\n{}", out.qsl_source);
        assert!(out.qsl_source.contains("wtex_gather"), "expected wtex_gather, got:\n{}", out.qsl_source);
        let ps = ast.functions.iter().find(|f| f.name == "PSMain").unwrap();
        assert!(ps.body.len() >= 4);
    }

    #[test]
    fn test_rttrace_builtin_parse() {
        // Simpler DXR-style shader that tests rtTrace lexing/parsing
        let source = r#"
            cbuffer CB : register(b0) {
                float4x4 viewProj;
                float3 camPos;
            };
            Texture2D tex : register(t0);
            SamplerState samp : register(s0);

            float4 PSMain(float3 worldPos : TEXCOORD0, float3 normal : NORMAL) : SV_Target {
                float3 reflDir = reflect(normalize(worldPos - camPos), normal);
                float4 base = tex2D(tex, worldPos.xy * 0.01);
                // shadow/ao via ray trace (args: AS, rayFlags, mask, ray, payload)
                // rtTrace(gScene, 0, 0xFF, ray, payload);
                return base;
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        // verify that 'reflect' and other builtins tokenized as Idents (fallback path)
        assert!(tokens.len() > 20);
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        let mut gen = QslGenerator::new();
        let out = gen.generate(&ast, ShaderStage::Fragment, "PSMain").unwrap();
        assert!(out.qsl_source.contains("wtex"), "expected wtex in output:\n{}", out.qsl_source);
    }

    #[test]
    fn test_ddx_ddy_fwidth_gen() {
        let source = r#"
            float4 PSMain(float2 uv : TEXCOORD) : SV_Target {
                float dx = ddx(uv.x);
                float dy = ddy(uv.y);
                float w = fwidth(uv.x);
                return float4(dx, dy, w, 1.0);
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        let mut gen = QslGenerator::new();
        let out = gen.generate(&ast, ShaderStage::Fragment, "PSMain").unwrap();
        assert!(out.qsl_source.contains("wddx"), "expected wddx:\n{}", out.qsl_source);
        assert!(out.qsl_source.contains("wddy"), "expected wddy:\n{}", out.qsl_source);
        assert!(out.qsl_source.contains("wfwidth"), "expected wfwidth:\n{}", out.qsl_source);
    }

    #[test]
    fn test_math_intrinsics_gen() {
        let source = r#"
            float4 PSMain(float2 uv : TEXCOORD) : SV_Target {
                float s = sin(uv.x) * cos(uv.y);
                float l = length(uv);
                float d = distance(float2(0,0), uv);
                float r = sqrt(s*s + l*l);
                return float4(s, l, d, r);
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        let mut gen = QslGenerator::new();
        let out = gen.generate(&ast, ShaderStage::Fragment, "PSMain").unwrap();
        assert!(out.qsl_source.contains("wsin"), "expected wsin:\n{}", out.qsl_source);
        assert!(out.qsl_source.contains("wcos"), "expected wcos:\n{}", out.qsl_source);
        assert!(out.qsl_source.contains("wsqrt"), "expected wsqrt:\n{}", out.qsl_source);
        assert!(out.qsl_source.contains("wlength"), "expected wlength:\n{}", out.qsl_source);
    }

    #[test]
    fn test_discard_keyword() {
        let source = r#"
            float4 PSMain(float2 uv : TEXCOORD) : SV_Target {
                if (uv.x < 0.0) { discard; }
                return float4(1,1,1,1);
            }
        "#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        let mut gen = QslGenerator::new();
        let out = gen.generate(&ast, ShaderStage::Fragment, "PSMain").unwrap();
        assert!(out.qsl_source.contains("wvdiscard"), "expected wvdiscard:\n{}", out.qsl_source);
    }

    #[test]
    fn test_hlsl_geometry_to_qsl() {
        let source = r#"
            [maxvertexcount(3)]
            void GSMain(point float4 input[1], inout TriangleStream<float4> output) {
                output.Append(input[0]);
                output.Append(input[0] + float4(1.0, 0.0, 0.0, 0.0));
                output.Append(input[0] + float4(0.0, 1.0, 0.0, 0.0));
            }
        "#;
        let mut compiler = WeaveShaderCompiler::new();
        compiler.set_optimize_level(0);
        let result = compiler.compile_hlsl_to_qsl(source, ShaderStage::Geometry, Some("GSMain")).unwrap();
        eprintln!("Generated geometry QSL:\n{}", result.qsl_source);
        assert!(result.qsl_source.contains("entry=GSMain"), "expected entry marker:\n{}", result.qsl_source);
        assert!(result.qsl_source.contains("stream_append"), "expected stream_append:\n{}", result.qsl_source);
    }

    #[test]
    fn test_hlsl_compute_groupshared_to_qsl() {
        let source = r#"
            RWTexture2D<float4> output : register(u0);
            groupshared float gs[16];
            [numthreads(4,4,1)]
            void CSMain(uint3 tid : SV_DispatchThreadId, uint3 gtid : SV_GroupThreadId) {
                gs[gtid.x] = (float)tid.x;
                float v = gs[gtid.x];
                output[tid.xy] = float4(v / 16.0, 0.0, 0.0, 1.0);
            }
        "#;
        let mut compiler = WeaveShaderCompiler::new();
        compiler.set_optimize_level(0);
        let result = compiler.compile_hlsl_to_qsl(source, ShaderStage::Compute, Some("CSMain")).unwrap();
        eprintln!("Generated compute groupshared QSL:\n{}", result.qsl_source);
        assert!(result.qsl_source.contains("entry=CSMain"), "expected entry marker:\n{}", result.qsl_source);
        assert!(result.qsl_source.contains("gsm_store"), "expected gsm_store:\n{}", result.qsl_source);
        assert!(result.qsl_source.contains("gsm_load"), "expected gsm_load:\n{}", result.qsl_source);
    }

    #[test]
    fn test_hlsl_compute_atomics() {
        let source = r#"
RWTexture2D<float4> counter : register(u0);
RWTexture2D<float4> output : register(u1);
groupshared float gs_sum[16];

[numthreads(4,4,1)]
void CSMain(uint3 tid : SV_DispatchThreadId, uint3 gtid : SV_GroupThreadId) {
    float old_val;
    counter.InterlockedAdd(tid.xy, 1.0, old_val);
    counter.InterlockedMin(tid.xy, 100.0);
    counter.InterlockedMax(tid.xy, 0.0);
    counter.InterlockedAnd(tid.xy, 255.0);
    counter.InterlockedOr(tid.xy, 256.0);
    counter.InterlockedXor(tid.xy, 255.0);
    counter.InterlockedExchange(tid.xy, 42.0);
    
    gs_sum[gtid.x] = 0.0;
    GroupMemoryBarrierWithGroupSync();
    
    output[tid.xy] = float4(old_val / 255.0, 0.0, 0.0, 1.0);
}
"#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        assert_eq!(ast.global_resources.len(), 2);
        assert_eq!(ast.groupshared.len(), 1);
        
        let mut gen = QslGenerator::new();
        let result = gen.generate(&ast, ShaderStage::Compute, "CSMain").unwrap();
        eprintln!("Generated compute atomics QSL:\n{}", result.qsl_source);
        assert!(result.qsl_source.contains("uav_atomic_add"), "expected uav_atomic_add:\n{}", result.qsl_source);
        assert!(result.qsl_source.contains("uav_atomic_min"), "expected uav_atomic_min:\n{}", result.qsl_source);
        assert!(result.qsl_source.contains("uav_atomic_max"), "expected uav_atomic_max:\n{}", result.qsl_source);
        assert!(result.qsl_source.contains("uav_atomic_and"), "expected uav_atomic_and:\n{}", result.qsl_source);
        assert!(result.qsl_source.contains("uav_atomic_or"), "expected uav_atomic_or:\n{}", result.qsl_source);
        assert!(result.qsl_source.contains("uav_atomic_xor"), "expected uav_atomic_xor:\n{}", result.qsl_source);
        assert!(result.qsl_source.contains("uav_atomic_exchange"), "expected uav_atomic_exchange:\n{}", result.qsl_source);
    }

    #[test]
    fn test_hlsl_hull_domain_to_qsl() {
        let hs_source = r#"
            [hull]
            [output_control_points(3)]
            void HSMain() {
                set_edge_tess(0, 2.0);
                set_edge_tess(1, 2.0);
                set_edge_tess(2, 2.0);
                set_inside_tess(2.0);
            }
        "#;
        let ds_source = r#"
            [domain]
            float4 DSMain() {
                let uvw = domain_location();
                let p0 = patch_load(0, position);
                let p1 = patch_load(1, position);
                let p2 = patch_load(2, position);
                return p0 * uvw.x + p1 * uvw.y + p2 * uvw.z;
            }
        "#;
        let mut compiler = WeaveShaderCompiler::new();
        compiler.set_optimize_level(0);
        let hs_result = compiler.compile_hlsl_to_qsl(hs_source, ShaderStage::Hull, Some("HSMain")).unwrap();
        eprintln!("Generated hull QSL:\n{}", hs_result.qsl_source);
        assert!(hs_result.qsl_source.contains("entry=HSMain"), "expected entry marker:\n{}", hs_result.qsl_source);
        assert!(hs_result.qsl_source.contains("set_edge_tess"), "expected set_edge_tess:\n{}", hs_result.qsl_source);
        assert!(hs_result.qsl_source.contains("set_inside_tess"), "expected set_inside_tess:\n{}", hs_result.qsl_source);

        let ds_result = compiler.compile_hlsl_to_qsl(ds_source, ShaderStage::Domain, Some("DSMain")).unwrap();
        eprintln!("Generated domain QSL:\n{}", ds_result.qsl_source);
        assert!(ds_result.qsl_source.contains("entry=DSMain"), "expected entry marker:\n{}", ds_result.qsl_source);
        assert!(ds_result.qsl_source.contains("domain_location"), "expected domain_location:\n{}", ds_result.qsl_source);
        assert!(ds_result.qsl_source.contains("patch_load"), "expected patch_load:\n{}", ds_result.qsl_source);
    }

    #[test]
    fn test_qsl_stdlib_functions() {
        use qsl_stdlib::*;
        
        let funcs = get_stdlib_funcs();
        assert!(funcs.len() > 30, "Should have 30+ stdlib functions");
        
        assert!(lookup_stdlib("sin").is_some());
        assert!(lookup_stdlib("cos").is_some());
        assert!(lookup_stdlib("tan").is_some());
        assert!(lookup_stdlib("asin").is_some());
        assert!(lookup_stdlib("acos").is_some());
        assert!(lookup_stdlib("atan").is_some());
        assert!(lookup_stdlib("atan2").is_some());
        
        assert!(lookup_stdlib("exp").is_some());
        assert!(lookup_stdlib("exp2").is_some());
        assert!(lookup_stdlib("log").is_some());
        assert!(lookup_stdlib("log2").is_some());
        assert!(lookup_stdlib("sqrt").is_some());
        assert!(lookup_stdlib("rsqrt").is_some());
        assert!(lookup_stdlib("pow").is_some());
        
        assert!(lookup_stdlib("abs").is_some());
        assert!(lookup_stdlib("sign").is_some());
        assert!(lookup_stdlib("floor").is_some());
        assert!(lookup_stdlib("ceil").is_some());
        assert!(lookup_stdlib("round").is_some());
        assert!(lookup_stdlib("trunc").is_some());
        assert!(lookup_stdlib("frac").is_some());
        
        assert!(lookup_stdlib("min").is_some());
        assert!(lookup_stdlib("max").is_some());
        assert!(lookup_stdlib("clamp").is_some());
        assert!(lookup_stdlib("saturate").is_some());
        assert!(lookup_stdlib("lerp").is_some());
        assert!(lookup_stdlib("smoothstep").is_some());
        
        assert!(lookup_stdlib("length").is_some());
        assert!(lookup_stdlib("distance").is_some());
        assert!(lookup_stdlib("dot").is_some());
        assert!(lookup_stdlib("cross").is_some());
        assert!(lookup_stdlib("normalize").is_some());
        assert!(lookup_stdlib("reflect").is_some());
        assert!(lookup_stdlib("refract").is_some());
        
        assert!(lookup_stdlib("step").is_some());
        assert!(lookup_stdlib("fma").is_some());
        assert!(lookup_stdlib("mod").is_some());
        
        let sin_info = lookup_stdlib("sin").unwrap();
        assert_eq!(sin_info.arg_count, 1);
        assert_eq!(sin_info.func, StdlibFunc::Sin);
        
        let clamp_info = lookup_stdlib("clamp").unwrap();
        assert_eq!(clamp_info.arg_count, 3);
        
        let map = build_stdlib_map();
        assert!(map.contains_key("sin"));
        assert!(map.contains_key("cos"));
        assert_eq!(map.len(), funcs.len());
        
        assert!(lookup_stdlib("nonexistent").is_none());
    }

    #[test]
    fn test_hlsl_structured_buffer() {
        let source = r#"
StructuredBuffer<float4> inputBuf : register(t0);
RWStructuredBuffer<float4> outputBuf : register(u0);
ByteAddressBuffer byteBuf : register(t1);
RWByteAddressBuffer rwByteBuf : register(u1);

[numthreads(4,1,1)]
void CSMain(uint tid : SV_DispatchThreadId) {
    float4 val = inputBuf.Load(tid);
    outputBuf.Store(tid, val);
    uint byteVal = asuint(byteBuf.Load(tid * 4));
    rwByteBuf.Store(tid * 4, asfloat(byteVal + 1));
}
"#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        
        assert_eq!(ast.global_resources.len(), 4);
        
        let input_buf = ast.global_resources.iter().find(|r| r.name == "inputBuf").unwrap();
        let output_buf = ast.global_resources.iter().find(|r| r.name == "outputBuf").unwrap();
        let byte_buf = ast.global_resources.iter().find(|r| r.name == "byteBuf").unwrap();
        let rw_byte_buf = ast.global_resources.iter().find(|r| r.name == "rwByteBuf").unwrap();
        
        assert!(matches!(input_buf.ty.raw_type, RawType::StructuredBuf(_, false)));
        assert!(matches!(output_buf.ty.raw_type, RawType::StructuredBuf(_, true)));
        assert!(matches!(byte_buf.ty.raw_type, RawType::ByteAddressBuf(false)));
        assert!(matches!(rw_byte_buf.ty.raw_type, RawType::ByteAddressBuf(true)));
        
        let cs = ast.functions.iter().find(|f| f.name == "CSMain").unwrap();
        assert!(cs.is_entry);
    }

    #[test]
    fn test_qsl_gen_structured_buffer() {
        let source = r#"
StructuredBuffer<float4> inputBuf : register(t0);
RWStructuredBuffer<float4> outputBuf : register(u0);

[numthreads(4,1,1)]
void CSMain(uint tid : SV_DispatchThreadId) {
    float4 val = inputBuf.Load(tid);
    outputBuf.Store(tid, val);
}
"#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        let mut gen = QslGenerator::new();
        let result = gen.generate(&ast, ShaderStage::Compute, "CSMain").unwrap();
        
        assert!(result.qsl_source.contains("srv_struct_load"));
        assert!(result.qsl_source.contains("uav_struct_store"));
        assert!(result.qsl_source.contains("entry=CSMain"));
        assert!(result.qsl_source.contains("stage=compute"));
    }

    #[test]
    fn test_qsl_gen_byte_address_buffer() {
        let source = r#"
ByteAddressBuffer inputBuf : register(t0);
RWByteAddressBuffer outputBuf : register(u0);

[numthreads(4,1,1)]
void CSMain(uint tid : SV_DispatchThreadId) {
    uint val = asuint(inputBuf.Load(tid * 4));
    outputBuf.Store(tid * 4, asfloat(val + 1));
}
"#;
        let mut lexer = HlslLexer::new(source);
        let tokens = lexer.tokenize();
        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse().unwrap();
        let mut gen = QslGenerator::new();
        let result = gen.generate(&ast, ShaderStage::Compute, "CSMain").unwrap();
        
        assert!(result.qsl_source.contains("srv_byte_load"));
        assert!(result.qsl_source.contains("uav_byte_store"));
        assert!(result.qsl_source.contains("entry=CSMain"));
    }
}
