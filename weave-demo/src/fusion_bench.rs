use watt_rt::fusion_render::{self, FusionMode, FusionQuality, HeatWaveTracer, WaveFieldPattern};
use watt_rt::bayesian_render::AdaptiveRenderer;
use watt_rt::crane_wave::{CraneWaveModel, SphereEmbedding};
use watt_rt::tensor::ComplexWaveTensor;
use watt_rt::wgfx_pipeline::{GraphicsPipeline, RenderMode, SceneObject, builtin_shaders, FragmentIn, ShaderResources};
use watt_rt::wtex::{Texture, TextureFormat, SamplerState};

fn banner() {
    println!("================================================================");
    println!("  Weave Summer - Bayesian Curve + Crane Wave Fusion Benchmark");
    println!("  Integrating: Bayesian confidence maps, Heat-Wave path tracing,");
    println!("               Crane-guided scattering, Wave interference");
    println!("================================================================");
    println!();
}

fn section(title: &str) {
    println!();
    println!("--- {} ---", title);
}

fn bench_micro_kernel() {
    section("1. Micro-kernel: WaveField generation + Gaussian smoothing");
    let sizes = [64usize, 128, 256, 512];
    println!("  {:>10}  {:>10}  {:>10}  {:>12}",
             "Res", "Gen(us)", "Smooth(us)", "MPix/s");
    for &s in &sizes {
        let t0 = std::time::Instant::now();
        let mut wf = WaveFieldPattern::generate(s, s, "sine_wave", 42);
        let gen_us = t0.elapsed().as_secs_f64() * 1e6;
        let t1 = std::time::Instant::now();
        wf.gaussian_smooth(2);
        let smooth_us = t1.elapsed().as_secs_f64() * 1e6;
        let mpix = (s * s) as f64 / 1e6;
        let total_us = gen_us + smooth_us;
        let mpix_s = if total_us > 0.0 { mpix / (total_us / 1e6) } else { 0.0 };
        println!("  {:>10}  {:>10.1}  {:>10.1}  {:>12.2}",
                 format!("{}x{}", s, s), gen_us, smooth_us, mpix_s);
    }
}

fn bench_bayesian_curve() {
    section("2. Bayesian Confidence Curve: observe/predict cycle");
    let w = 64usize;
    let h = 64usize;
    let n = w * h;

    let neural = ComplexWaveTensor::new(&[n]).unwrap();
    let ray = ComplexWaveTensor::new(&[n]).unwrap();
    let config = watt_rt::bayesian_render::AdaptiveRenderConfig::default();
    let mut renderer = AdaptiveRenderer::new(config, w, h);
    let motion = vec![0.5f32; n];

    let t0 = std::time::Instant::now();
    let rounds = 100;
    let mut conf_sum = 0.0f32;
    for r in 0..rounds {
        let obs = 0.3 + 0.4 * ((r as f32) * 0.07).sin();
        renderer.bayesian_map.observe(32, 32, obs, 0.05);
        renderer.bayesian_map.observe(10, 50, 0.8, 0.02);
        renderer.bayesian_map.observe(55, 20, 0.1, 0.08);
        let _ = renderer.blend_neural_raytraced(&neural, &ray).unwrap();
        let _dist = renderer.compute_sample_distribution(r as u32, &motion);
        conf_sum += renderer.bayesian_map.get_confidence(32, 32);
    }
    let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
    println!("  Bayesian map size: {}x{} = {} px", w, h, n);
    println!("  Rounds: {} (3 observes + blend + sample dist each)", rounds);
    println!("  Total time: {:.1} us", elapsed_us);
    println!("  Per round:  {:.2} us", elapsed_us / rounds as f64);
    println!("  Final conf@(32,32): {:.3}",
             renderer.bayesian_map.get_confidence(32, 32));
    println!("  Avg conf over rounds: {:.3}", conf_sum / rounds as f32);
    let upscale = renderer.get_upscale_regions();
    let rt = renderer.get_raytrace_regions();
    println!("  Upscale regions (high conf): {} tiles", upscale.len());
    println!("  Raytrace regions (low conf): {} tiles", rt.len());
}

fn bench_crane_wave() {
    section("3. Crane Sphere Embedding + Wave GRU");
    let emb_dim = 64usize;
    let hidden_dim = 64usize;
    let seq_len = 32usize;
    let model = CraneWaveModel::new(emb_dim, hidden_dim);

    let t0 = std::time::Instant::now();
    let iters = 200;
    for _ in 0..iters {
        let mut hidden = SphereEmbedding::new(hidden_dim, vec![0.0f32; hidden_dim]);
        for t in 0..seq_len {
            let tf = t as f32;
            let mut in_data = vec![0.0f32; emb_dim];
            for i in 0..emb_dim {
                in_data[i] = ((tf + i as f32) * 0.11).cos() * 0.3;
            }
            let emb = SphereEmbedding::new(emb_dim, in_data);
            let _out = model.forward_step(&emb, &mut hidden);
        }
    }
    let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
    let flops_per_step = hidden_dim * emb_dim * 3 + hidden_dim * hidden_dim * 3 + hidden_dim * 6;
    let total_flops = iters * seq_len * flops_per_step;
    let gflops = total_flops as f64 / (elapsed_us / 1e6) / 1e9;
    println!("  Model: emb_dim={}, hidden_dim={}, seq_len={}, iters={}",
             emb_dim, hidden_dim, seq_len, iters);
    println!("  Estimated FLOPs/step: {} (GRU: 6 matvec + biases)", flops_per_step);
    println!("  Total time: {:.1} us ({:.2} ms)", elapsed_us, elapsed_us/1e3);
    println!("  SW emulated: {:.3} GFLOPS (Rust, single-core)", gflops);
    println!("  Projected HW (65536 PCUs @ 2.2GHz, 64 ops/cycle): ~{:.0} TFLOPS",
             2.2 * 64.0 * 65536.0 / 1000.0);
}

fn bench_fusion_modes() {
    section("4. Heat-Wave Fusion Modes (SW emulation, 64x64, draft quality)");
    fusion_render::run_fusion_bench(64, 64);
}

fn bench_quality_scaling() {
    section("5. Quality Scaling (64x64, FullFusion)");
    let wf = WaveFieldPattern::generate(64, 64, "sine_wave", 7);
    let qualities = [
        ("draft",   FusionQuality::draft()),
        ("low",     FusionQuality::low()),
        ("medium",  FusionQuality::medium()),
        ("high",    FusionQuality::high()),
        ("ultra",   FusionQuality::ultra()),
    ];
    println!("  {:12} {:>6} {:>8} {:>10} {:>10} {:>10}",
             "Quality", "SPP", "Depth", "Time(ms)", "kRays", "MRays/s");
    for (name, q) in &qualities {
        let mut tracer = HeatWaveTracer::new(64, 64, FusionMode::FullFusion, *q);
        let mut attn = vec![0.5f32; 64];
        for (i, a) in attn.iter_mut().enumerate() {
            *a = ((i as f32) * 0.15).cos() * 0.5 + 0.5;
        }
        tracer.set_attention_map(attn);
        tracer.render(&wf);
        let ms = tracer.stats.trace_time_us as f64 / 1000.0;
        let krays = tracer.stats.total_rays as f64 / 1000.0;
        let mrays_s = if ms > 0.0 { (tracer.stats.total_rays as f64/1e6) / (ms/1000.0) } else { 0.0 };
        println!("  {:12} {:>6} {:>8} {:>10.2} {:>10.1} {:>10.3}",
                 name, q.spp, q.max_depth, ms, krays, mrays_s);
    }
}

fn bench_patterns() {
    section("6. Wave Field Patterns (64x64, FullFusion, medium)");
    let patterns = ["sine_wave", "checker", "gradient", "noise", "radial"];
    println!("  {:16} {:>10} {:>10} {:>10}",
             "Pattern", "Time(ms)", "kRays", "Interfer.");
    for pat in &patterns {
        let wf = WaveFieldPattern::generate(64, 64, pat, 42);
        let mut tracer = HeatWaveTracer::new(64, 64, FusionMode::FullFusion, FusionQuality::medium());
        tracer.render(&wf);
        let ms = tracer.stats.trace_time_us as f64 / 1000.0;
        let krays = tracer.stats.total_rays as f64 / 1000.0;
        println!("  {:16} {:>10.2} {:>10.1} {:>10}",
                 pat, ms, krays, tracer.stats.interference_events);
    }
}

fn bench_fixed_function_pipeline() {
    section("8. Fixed-Function Graphics Pipeline (WROP/WTEX/WRT/WGEO)");

    let sizes = [64usize, 128, 256];
    println!("  Raster modes (single triangle, flat color):");
    println!("  {:>10}  {:>10}  {:>10}  {:>10}  {:>12}",
             "Res", "Mode", "Frags", "Time(us)", "MPix/s");
    for &s in &sizes {
        for mode in [RenderMode::Flat, RenderMode::Textured, RenderMode::Lit, RenderMode::HybridRT] {
            let mut pipe = GraphicsPipeline::new(s, s);
            pipe.mode = mode;
            pipe.rop.state.depth_stencil.depth_enabled = false;

            let mut textures = Vec::new();
            if mode == RenderMode::Textured || mode == RenderMode::Lit || mode == RenderMode::HybridRT {
                let mut tex = Texture::new_2d(s, s, TextureFormat::RGBA8Unorm, "bench");
                tex.fill_checker_rgba8(8);
                textures.push(tex);
                pipe.samplers[0] = watt_rt::wtex::TextureSampler::new(SamplerState::bilinear_wrap());
            }
            if mode == RenderMode::HybridRT {
                use watt_rt::wrt::Vec3 as WVec3;
                let tris = vec![
                    watt_rt::wrt::Triangle::new(
                        WVec3::new(-5.0,-1.0,-5.0),
                        WVec3::new( 5.0,-1.0,-5.0),
                        WVec3::new( 0.0,-1.0, 5.0),
                    ),
                ];
                pipe.add_rt_mesh(tris).unwrap();
            }

            let use_tex = mode == RenderMode::Textured || mode == RenderMode::Lit || mode == RenderMode::HybridRT;

            let iters = 10;
            let t0 = std::time::Instant::now();
            let mut total_frags = 0u64;
            for _ in 0..iters {
                let obj = if use_tex {
                    SceneObject::new_quad_textured(1.8, 1.8, 0)
                } else {
                    SceneObject::new_triangle_color(
                        watt_rt::wrt::Vec3::new(-0.8,-0.8,0.0),
                        watt_rt::wrt::Vec3::new( 0.8,-0.8,0.0),
                        watt_rt::wrt::Vec3::new( 0.0, 0.8,0.0),
                        [1.0,0.3,0.3])
                };
                pipe.begin_frame();
                pipe.draw_objects(&[obj], &textures);
                total_frags += pipe.stats.fragments;
                let _ = pipe.end_frame();
            }
            let elapsed_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let pix = (s*s) as f64;
            let mpix_s = if elapsed_us > 0.0 { pix / (elapsed_us/1e6) / 1e6 } else { 0.0 };
            let mname = match mode {
                RenderMode::Flat => "flat",
                RenderMode::Textured => "tex",
                RenderMode::Lit => "lit",
                RenderMode::HybridRT => "hybridRT",
                _ => continue,
            };
            println!("  {:>10}  {:>10}  {:>10}  {:>10.1}  {:>12.2}",
                     format!("{}x{}", s, s), mname, total_frags/iters, elapsed_us, mpix_s);
        }
    }

    section("8b. Texture sampling throughput (WTEX)");
    use watt_rt::wtex::{Texture as WTex, TextureSampler as WTexSampler};
    let mut tex = WTex::new_2d(256, 256, TextureFormat::RGBA8Unorm, "perf");
    tex.fill_checker_rgba8(16);
    let mut sampler = WTexSampler::new(SamplerState::bilinear_wrap());
    let samples = 10000usize;
    let t0 = std::time::Instant::now();
    let mut acc = [0.0f32;4];
    for i in 0..samples {
        let u = ((i as f32)*0.137).fract();
        let v = ((i as f32)*0.271).fract();
        let c = sampler.sample(&tex, u, v, 0.001, 0.0, 0.0, 0.001);
        acc[0]+=c[0]; acc[1]+=c[1]; acc[2]+=c[2]; acc[3]+=c[3];
    }
    let elapsed_us = t0.elapsed().as_secs_f64()*1e6;
    let msamples = samples as f64 / elapsed_us;
    println!("  {} bilinear samples in {:.1} us => {:.2} MSamples/s (SW single-core)",
             samples, elapsed_us, msamples);
    println!("  Sum (anti-DCE): [{:.2},{:.2},{:.2},{:.2}]", acc[0], acc[1], acc[2], acc[3]);

    section("8c. BVH ray tracing throughput (WRT)");
    use watt_rt::wrt::{Bvh, Triangle as WTri, Ray, Vec3 as WVec3};
    // Build a small scene of 1024 triangles
    let mut tris = Vec::with_capacity(1024);
    for i in 0..32 {
        for j in 0..32 {
            let x = (i as f32 - 16.0)*0.5;
            let z = (j as f32 - 16.0)*0.5;
            tris.push(WTri::new(
                WVec3::new(x, -1.0, z),
                WVec3::new(x+0.5,-1.0, z),
                WVec3::new(x+0.25,-1.0, z+0.5),
            ));
        }
    }
    let t0 = std::time::Instant::now();
    let bvh = Bvh::build(&tris).unwrap();
    let build_us = t0.elapsed().as_secs_f64()*1e6;
    let rays = 10000usize;
    let t0 = std::time::Instant::now();
    let mut hits = 0u64;
    for i in 0..rays {
        let u = ((i as f32)*0.173).fract()*2.0-1.0;
        let v = ((i as f32)*0.397).fract()*2.0-1.0;
        let ray = Ray::new(WVec3::new(u*8.0, 4.0, v*8.0), WVec3::new(0.0,-1.0,0.0));
        let h = bvh.intersect(&tris, &ray);
        if h.hit { hits += 1; }
    }
    let elapsed_us = t0.elapsed().as_secs_f64()*1e6;
    let mrays = rays as f64 / elapsed_us;
    println!("  BVH build ({} tris): {:.1} us", tris.len(), build_us);
    println!("  {} rays, {} hits: {:.1} us => {:.2} MRays/s (SW single-core)",
             rays, hits, elapsed_us, mrays);

    section("8d. Projected HW performance for fixed-function units");
    let pcu_ghz = 2.2f64;
    let pcu_count = 65536u64;
    let ops_cycle = 64u64;
    let peak_tops = pcu_ghz * 1e9 * ops_cycle as f64 * pcu_count as f64 / 1e12;
    // Raster setup ~40 ops/fragment, texture bilinear ~100 ops/sample, ROP blend ~15 ops/frag, RT BVH traversal ~200 ops/ray
    let ops_per_pixel_full = 200.0f64; // raster+tex+rop (lit, single sample)
    println!("  Peak PCU throughput: {:.0} TOPS (32-bit wave ops)", peak_tops);
    println!("  Per-pixel cost (lit+textured): ~{:.0} ops", ops_per_pixel_full);
    println!();
    println!("  {:>8} {:>10} {:>12} {:>12} {:>12}",
             "Res", "Pixels", "GOps/frame", "Frame(us)", "FPS");
    for (name, pixels) in [("720p",1280*720),("1080p",1920*1080),("1440p",2560*1440),("4K",3840*2160)] {
        let gops = (pixels as f64) * ops_per_pixel_full / 1e9;
        let frame_us = (pixels as f64)*ops_per_pixel_full / (peak_tops*1e12) * 1e6;
        let fps = 1e6 / frame_us;
        println!("  {:>8} {:>10} {:>12.2} {:>12.1} {:>12.0}", name, pixels, gops, frame_us, fps);
    }
    println!();
    println!("  Note: RT hybrid adds ~1 primary ray per pixel (50-200 ops each),");
    println!("  reducing effective FPS but still targeting real-time at 1080p+.");

    section("8e. Programmable fragment shader throughput");
    println!("  Comparing fixed-function vs user-defined shaders at 256x256:");
    println!("  {:>20}  {:>10}  {:>10}  {:>12}",
             "Shader", "Frags", "Time(us)", "MPix/s");
    let s = 256usize;
    let shaders: &[(&str, fn(&FragmentIn, &ShaderResources) -> [f32;4])] = &[
        ("flat (fixed-fn)",  builtin_shaders::flat_shader),
        ("lit (fixed-fn)",   builtin_shaders::textured_lit_shader),
        ("checkerboard",     builtin_shaders::checkerboard_shader),
        ("uv_debug",         builtin_shaders::uv_debug_shader),
        ("normal_debug",     builtin_shaders::normal_debug_shader),
        ("wave (anim)",      builtin_shaders::wave_shader),
    ];
    for (name, fs) in shaders {
        let mut pipe = GraphicsPipeline::new(s, s);
        pipe.set_fragment_shader(*fs);
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let iters = 20;
        let t0 = std::time::Instant::now();
        let mut total_frags = 0u64;
        for i in 0..iters {
            pipe.time = i as f32 * 0.05;
            let tri = SceneObject::new_triangle_color(
                watt_rt::wrt::Vec3::new(-0.8,-0.8,0.0),
                watt_rt::wrt::Vec3::new( 0.8,-0.8,0.0),
                watt_rt::wrt::Vec3::new( 0.0, 0.8,0.0),
                [1.0,0.5,0.5]);
            pipe.begin_frame();
            pipe.draw_objects(&[tri], &[]);
            total_frags += pipe.stats.fragments;
            let _ = pipe.end_frame();
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let pix = (s*s) as f64;
        let mpix_s = if elapsed_us > 0.0 { pix / (elapsed_us/1e6) / 1e6 } else { 0.0 };
        println!("  {:>20}  {:>10}  {:>10.1}  {:>12.2}", name, total_frags/iters, elapsed_us, mpix_s);
    }
    println!();
    println!("  All shaders run at the same call overhead (~1ns/frag on x86),");
    println!("  with per-instruction cost scaling by ALU ops in the body.");
    println!("  Projected ZEUS HW wave-shader unit targets 32-fragment/cycle,");
    println!("  which at 2.2GHz yields ~70 GPix/s for simple programs.");

    section("8f. HLSL -> QSL shader compilation performance");
    println!("  Using weave-shader to compile HLSL fragment shaders to QSL IR:");
    println!("  {:>20}  {:>10}  {:>10}  {:>12}",
             "Shader", "Instrs", "Compile(us)", "Lines");
    let hlsl_shaders: &[(&str, &str)] = &[
        ("flat_color", r#"
            float4 PSMain(float4 col : COLOR) : SV_Target {
                return col;
            }
        "#),
        ("tex2D_basic", r#"
            Texture2D tex : register(t0);
            SamplerState s : register(s0);
            float4 PSMain(float2 uv : TEXCOORD) : SV_Target {
                return tex2D(tex, uv);
            }
        "#),
        ("tex_lit", r#"
            Texture2D tex : register(t0);
            SamplerState s : register(s0);
            cbuffer CB : register(b0) {
                float3 lightDir;
                float ambient;
            };
            float4 PSMain(float2 uv : TEXCOORD, float3 n : NORMAL) : SV_Target {
                float4 c = tex2D(tex, uv);
                float ndl = max(dot(n, lightDir), 0.0);
                float shade = ambient + (1.0 - ambient) * ndl;
                return float4(c.x*shade, c.y*shade, c.z*shade, c.w);
            }
        "#),
        ("checkerboard", r#"
            float4 PSMain(float4 pos : SV_Position, float2 uv : TEXCOORD) : SV_Target {
                float cx = floor(pos.x / 8.0);
                float cy = floor(pos.y / 8.0);
                float v = 0.9;
                return float4(v, v, v, 1.0);
            }
        "#),
        ("wave_anim", r#"
            cbuffer CB : register(b0) { float time; };
            float4 PSMain(float2 uv : TEXCOORD, float4 col : COLOR) : SV_Target {
                float w = sin(uv.x * 10.0 + time) * 0.5 + 0.5;
                float rr = col.x * (0.7 + w * 0.3);
                float gg = col.y * (0.7 + w * 0.3);
                float bb = col.z * (1.0 - w * 0.3);
                return float4(rr, gg, bb, col.w);
            }
        "#),
        ("ddx_ddy", r#"
            Texture2D tex : register(t0);
            SamplerState s : register(s0);
            float4 PSMain(float2 uv : TEXCOORD) : SV_Target {
                float dx = ddx(uv.x);
                float dy = ddy(uv.y);
                float4 c = tex2D(tex, uv);
                float boost = 1.0 + dx*10.0;
                return float4(c.x*boost, c.y*boost, c.z*boost, c.w);
            }
        "#),
    ];
    use weave_shader::*;
    use weave_shader::hlsl_lexer::HlslLexer;
    use weave_shader::hlsl_parser::HlslParser;
    use weave_shader::qsl_gen::QslGenerator;
    for (name, src) in hlsl_shaders {
        let t0 = std::time::Instant::now();
        let mut lex = HlslLexer::new(src);
        let toks = lex.tokenize();
        let mut parser = HlslParser::new(toks);
        let ast = parser.parse().unwrap();
        let mut gen = QslGenerator::new();
        let out = gen.generate(&ast, ShaderStage::Fragment, "PSMain").unwrap();
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        let line_count = out.qsl_source.lines().count();
        println!("  {:>20}  {:>10}  {:>10.1}  {:>12}",
                 name, out.instruction_count, elapsed_us, line_count);
    }
    println!();
    println!("  Compile times are SW frontend (parser+codegen) on a single CPU core.");
    println!("  In ZEUS hardware, QSL is the native ISA; HLSL->QSL is an offline");
    println!("  compile step performed by the driver/pipeline compiler.");

    section("8g. Wave-SIMD compiled shader throughput (wshader)");
    println!("  QSL/HLSL shaders executed through the Wave-SIMD interpreter at 256x256:");
    println!("  {:>20}  {:>10}  {:>12}  {:>12}  {:>12}",
             "Shader", "WaveOps", "Time(us)", "MPix/s", "MOps/s");
    let s = 256usize;
    let qsl_shaders: &[(&str, &str)] = &[
        ("qsl_flat", r#"
// weave-shader qslc-core | stage=fragment entry=FS
let c: vec4 = vec4(color.x, color.y, color.z, color.w);
return c;
"#),
        ("qsl_uv", r#"
// weave-shader qslc-core | stage=fragment entry=FS
let c: vec4 = vec4(uv.x, uv.y, 0.5, 1.0);
return c;
"#),
        ("qsl_math", r#"
// weave-shader qslc-core | stage=fragment entry=FS
let lightDir: scalar = 0; // decl cbuffer CB.lightDir: vec3 slot=0
let ambient: scalar = 0; // decl cbuffer CB.ambient: scalar slot=0
let time: scalar = 0; // decl cbuffer CB.time: scalar slot=0
let n: wave = wgeo(0, 0); // decl input n: vec3 sem=NORMAL
let ndl: scalar = wvdot(n, lightDir);
let shade: scalar = (ambient + ((1 - ambient) * max(ndl, 0)));
let r: scalar = (color.x * shade);
let g: scalar = (color.y * shade);
let b: scalar = (color.z * shade);
let c: vec4 = vec4(r, g, b, color.w);
return c;
"#),
    ];
    for (name, qsl) in qsl_shaders {
        let mut pipe = GraphicsPipeline::new(s, s);
        pipe.set_compiled_shader_qsl(qsl);
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let iters = 10;
        let t0 = std::time::Instant::now();
        let mut total_frags = 0u64;
        let mut total_ops = 0u64;
        for _ in 0..iters {
            let tri = SceneObject::new_triangle_color(
                watt_rt::wrt::Vec3::new(-0.8,-0.8,0.0),
                watt_rt::wrt::Vec3::new( 0.8,-0.8,0.0),
                watt_rt::wrt::Vec3::new(0.0, 0.8, 0.0),
                [1.0,0.3,0.3]);
            pipe.begin_frame();
            pipe.draw_objects(&[tri], &[]);
            total_frags += pipe.stats.fragments;
            total_ops += pipe.stats.wave_ops;
            let _ = pipe.end_frame();
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let avg_ops = if total_frags > 0 { total_ops / total_frags } else { 0 };
        let pix = (s*s) as f64;
        let mpix_s = if elapsed_us > 0.0 { pix / (elapsed_us/1e6) / 1e6 } else { 0.0 };
        let mops_s = if elapsed_us > 0.0 { (total_ops/iters) as f64 / (elapsed_us/1e6) / 1e6 } else { 0.0 };
        println!("  {:>20}  {:>10}  {:>12.1}  {:>12.2}  {:>12.2}",
                 name, avg_ops, elapsed_us, mpix_s, mops_s);
    }

    let hlsl_qsl_shaders: &[(&str, &str)] = &[
        ("hlsl_uv", r#"
            cbuffer CB : register(b0) { float3 lightDir; float ambient; float time; };
            float4 PSMain(float2 uv : TEXCOORD, float4 color : COLOR, float3 n : NORMAL) : SV_Target {
                return float4(uv.x, uv.y, 0.5, 1.0);
            }
        "#),
        ("hlsl_lit", r#"
            cbuffer CB : register(b0) { float3 lightDir; float ambient; float time; };
            float4 PSMain(float2 uv : TEXCOORD, float4 color : COLOR, float3 n : NORMAL) : SV_Target {
                float ndl = max(dot(n, lightDir), 0.0);
                float shade = ambient + (1.0 - ambient) * ndl;
                return float4(color.x*shade, color.y*shade, color.z*shade, color.w);
            }
        "#),
    ];
    for (name, hlsl) in hlsl_qsl_shaders {
        let mut pipe = GraphicsPipeline::new(s, s);
        pipe.set_compiled_shader_hlsl(hlsl, "PSMain").unwrap();
        pipe.rop.state.depth_stencil.depth_enabled = false;
        let iters = 10;
        let t0 = std::time::Instant::now();
        let mut total_frags = 0u64;
        let mut total_ops = 0u64;
        for _ in 0..iters {
            let tri = SceneObject::new_triangle_color(
                watt_rt::wrt::Vec3::new(-0.8,-0.8,0.0),
                watt_rt::wrt::Vec3::new( 0.8,-0.8,0.0),
                watt_rt::wrt::Vec3::new(0.0, 0.8, 0.0),
                [1.0,0.3,0.3]);
            pipe.begin_frame();
            pipe.draw_objects(&[tri], &[]);
            total_frags += pipe.stats.fragments;
            total_ops += pipe.stats.wave_ops;
            let _ = pipe.end_frame();
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let avg_ops = if total_frags > 0 { total_ops / total_frags } else { 0 };
        let pix = (s*s) as f64;
        let mpix_s = if elapsed_us > 0.0 { pix / (elapsed_us/1e6) / 1e6 } else { 0.0 };
        let mops_s = if elapsed_us > 0.0 { (total_ops/iters) as f64 / (elapsed_us/1e6) / 1e6 } else { 0.0 };
        println!("  {:>20}  {:>10}  {:>12.1}  {:>12.2}  {:>12.2}",
                 name, avg_ops, elapsed_us, mpix_s, mops_s);
    }
    println!();
    println!("  Wave-SIMD interpreter overhead vs native Rust closures is");
    println!("  expected to be 5-20x in SW; ZEUS native execution eliminates");
    println!("  this gap by running QSL ops directly on 32-wide wavefronts.");
}

fn projected_hw_perf() {
    section("7. Projected Hardware Performance (ZEUS PC, 65536 PCUs @ 2.2GHz)");
    let pcu_freq_ghz = 2.2f64;
    let ops_per_cycle = 64u64;
    let pcu_count = 65536u64;
    let total_ops = pcu_freq_ghz * 1e9 * ops_per_cycle as f64 * pcu_count as f64;

    let configs = [
        ("720p",   1280*720),
        ("1080p",  1920*1080),
        ("1440p",  2560*1440),
        ("4K",     3840*2160),
        ("8K",     7680*4320),
    ];

    let ops_per_pixel: f64 = 50.0;
    println!("  Assumptions: {} ops/pixel (psi+smooth+bayes+interference+GRU)",
             ops_per_pixel as u32);
    println!("  Peak throughput: {:.1} TOPS (32-bit float wave ops)", total_ops/1e12);
    println!();
    println!("  {:8} {:>10} {:>10} {:>12} {:>12}",
             "Res", "Pixels", "GOps/frame", "Frame(us)", "FPS");
    for (name, pixels) in &configs {
        let gops = (*pixels as f64) * ops_per_pixel / 1e9;
        let frame_us = (*pixels as f64) * ops_per_pixel / total_ops * 1e6;
        let fps = if frame_us > 0.0 { 1e6 / frame_us } else { 0.0 };
        println!("  {:8} {:>10} {:>10.2} {:>12.1} {:>12.0}",
                 name, pixels, gops, frame_us, fps);
    }
    println!();
    println!("  Note: SW emulation (Rust single-core) is ~100,000x slower than");
    println!("        projected HW. Above numbers are for the wave-field pipeline");
    println!("        alone; raster/shader/RT/neural stages add overhead.");
    println!("        Full system performance (with all stages) is modeled in");
    println!("        weave_render_benchmark.py (stage-based pipeline model).");
}

fn main() {
    banner();
    bench_micro_kernel();
    bench_bayesian_curve();
    bench_crane_wave();
    bench_fusion_modes();
    bench_quality_scaling();
    bench_patterns();
    bench_fixed_function_pipeline();
    projected_hw_perf();
    println!();
    println!("================================================================");
    println!("  Benchmark complete. See weave_render_benchmark.py for full");
    println!("  system-level performance comparison vs RTX 4090.");
    println!("================================================================");
}
