use weave_rt::qis_exec::{QisOpcode, QisDecodedInst, QisProgram, ExecutionContext, build_binary};
use weave_shader::{WeaveShaderCompiler, ShaderStage};

const FILL_UAV_HLSL: &str = r#"
RWTexture2D<float4> output : register(u0);
[numthreads(4, 4, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    output[tid.xy] = float4((float)tid.x / 16.0, (float)tid.y / 16.0, 0.0, 1.0);
}
"#;

fn build_simple_qis_program() -> QisProgram {
    let insts = [
        QisDecodedInst { op: QisOpcode::MAC, rd: 1, rs1: 0, rs2: 0, imm: 1 },
        QisDecodedInst { op: QisOpcode::HLT, rd: 0, rs1: 0, rs2: 0, imm: 0 },
    ];
    let binary = build_binary(&insts);
    QisProgram::load(&binary).unwrap()
}

#[test]
fn test_hlsl_to_qis_compilation() {
    let compiler = WeaveShaderCompiler::new();
    let compiled = compiler
        .compile_hlsl_to_qsl(FILL_UAV_HLSL, ShaderStage::Compute, Some("cs_main"))
        .expect("HLSL to QSL compilation should succeed");
    assert!(!compiled.qsl_source.is_empty(), "QSL source should not be empty");

    let cs = watt_rt::wshader::parse_qsl_compute(&compiled.qsl_source);
    assert_eq!(cs.thread_group_size, [4, 4, 1]);
    assert_eq!(cs.uav_slots.len(), 1);

    let mut tex = watt_rt::wtex::Texture::new_2d(16, 16, watt_rt::wtex::TextureFormat::RGBA8Unorm, "out");
    tex.fill_rgba8(0, 0, 0, 0);
    let mut samplers: Vec<watt_rt::wtex::TextureSampler> = Vec::new();
    let cbuf = watt_rt::wshader::Cbuf0::default();
    let uniforms = std::collections::HashMap::new();
    let mut uavs = [tex];

    let mut executor = watt_rt::shader_executor::ShaderBackend::Qis2.create_executor();
    let _ops = executor.dispatch_compute(
        &cs,
        [16, 16, 1],
        &[],
        &mut samplers,
        &mut uavs,
        &cbuf,
        &uniforms,
    );

    let idx = (15 * 16 + 15) * 4;
    eprintln!("UAV data[{}..{}] = {:?}", idx, idx + 4, &uavs[0].data[idx..idx + 4]);
    assert!(uavs[0].data[idx] > 230, "expected r>230, got {}", uavs[0].data[idx]);
    assert!(uavs[0].data[idx + 1] > 230, "expected g>230, got {}", uavs[0].data[idx + 1]);
}

#[test]
fn test_qis_program_execution() {
    let program = build_simple_qis_program();
    assert_eq!(program.insts.len(), 2);
    assert_eq!(program.insts[0].op, QisOpcode::MAC);
    assert_eq!(program.insts[1].op, QisOpcode::HLT);

    let mut ctx = ExecutionContext::new(4096);
    ctx.set_reg(0, 10.0);
    let result = ctx.execute(&program, 1000);

    assert!(result.halted);
    assert_eq!(result.instructions_executed, 2);
}

#[test]
fn test_qis_ld_st_e2e() {
    let insts = [
        QisDecodedInst { op: QisOpcode::ST, rd: 0, rs1: 0, rs2: 1, imm: 0 },
        QisDecodedInst { op: QisOpcode::LD, rd: 2, rs1: 0, rs2: 0, imm: 0 },
        QisDecodedInst { op: QisOpcode::HLT, rd: 0, rs1: 0, rs2: 0, imm: 0 },
    ];
    let binary = build_binary(&insts);
    let program = QisProgram::load(&binary).unwrap();

    let mut ctx = ExecutionContext::new(4096);
    ctx.set_reg(0, 0.0);
    ctx.set_reg(1, 123.0);
    let result = ctx.execute(&program, 1000);

    assert!(result.halted);
    assert!((result.final_regs[2] - 123.0).abs() < 1e-10);
}

#[test]
fn test_qis_program_format() {
    let insts = [
        QisDecodedInst { op: QisOpcode::NOP, rd: 0, rs1: 0, rs2: 0, imm: 0 },
        QisDecodedInst { op: QisOpcode::HLT, rd: 0, rs1: 0, rs2: 0, imm: 0 },
    ];
    let binary = build_binary(&insts);

    assert_eq!(&binary[0..4], b"QIS2");
    assert_eq!(binary.len(), 4 + 2 + 4 + 8 + 3 * 4 + 4 + 4 + 4);

    let program = QisProgram::load(&binary).unwrap();
    assert_eq!(&program.magic, b"QIS2");
    assert_eq!(program.version, 0x0200);
    assert_eq!(program.insts.len(), 2);
}

#[test]
fn test_qis_branch_instructions() {
    let insts = [
        QisDecodedInst { op: QisOpcode::BEQ, rd: 0, rs1: 0, rs2: 1, imm: 2 },
        QisDecodedInst { op: QisOpcode::NOP, rd: 0, rs1: 0, rs2: 0, imm: 0 },
        QisDecodedInst { op: QisOpcode::HLT, rd: 0, rs1: 0, rs2: 0, imm: 0 },
    ];
    let binary = build_binary(&insts);
    let program = QisProgram::load(&binary).unwrap();

    let mut ctx = ExecutionContext::new(4096);
    ctx.set_reg(0, 5.0);
    ctx.set_reg(1, 5.0);
    let result = ctx.execute(&program, 1000);

    assert!(result.halted);
}

#[test]
fn test_qis_wave_ops() {
    let insts = [
        QisDecodedInst { op: QisOpcode::WCONV, rd: 1, rs1: 0, rs2: 0, imm: 256 },
        QisDecodedInst { op: QisOpcode::WATT, rd: 2, rs1: 1, rs2: 1, imm: 1 },
        QisDecodedInst { op: QisOpcode::WPOOL, rd: 3, rs1: 2, rs2: 0, imm: 3 },
        QisDecodedInst { op: QisOpcode::WNORM, rd: 4, rs1: 3, rs2: 0, imm: 0 },
        QisDecodedInst { op: QisOpcode::HLT, rd: 0, rs1: 0, rs2: 0, imm: 0 },
    ];
    let binary = build_binary(&insts);
    let program = QisProgram::load(&binary).unwrap();

    let mut ctx = ExecutionContext::new(4096);
    ctx.set_reg(0, 1.0);
    let result = ctx.execute(&program, 1000);

    assert!(result.halted);
    assert_eq!(result.instructions_executed, 5);
}
