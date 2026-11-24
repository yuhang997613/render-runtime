// wshader — weave-shader CLI: HLSL 着色器 -> QSL/QIS 产物 (多着色编译后端)
use std::env;
use std::fs;
use std::process::ExitCode;

use weave_shader::compiler::WeaveShaderCompiler;
use weave_shader::types::ShaderStage;

fn parse_stage(s: &str) -> Option<ShaderStage> {
    match s {
        "vertex" => Some(ShaderStage::Vertex),
        "fragment" | "pixel" => Some(ShaderStage::Fragment),
        "compute" => Some(ShaderStage::Compute),
        "geometry" => Some(ShaderStage::Geometry),
        _ => None,
    }
}

fn main() -> ExitCode {
    let a: Vec<String> = env::args().collect();
    let mut input: Option<String> = None;
    let mut stage = "vertex".to_string();
    let mut entry = "main".to_string();
    let mut out_qsl: Option<String> = None;
    let mut out_qis: Option<String> = None;
    let mut qsl_only = false;
    let mut i = 1;
    while i < a.len() {
        match a[i].as_str() {
            "--stage" => { i += 1; if i < a.len() { stage = a[i].clone(); } }
            "--entry" => { i += 1; if i < a.len() { entry = a[i].clone(); } }
            "--qsl" => { i += 1; if i < a.len() { out_qsl = Some(a[i].clone()); } }
            "--qis" => { i += 1; if i < a.len() { out_qis = Some(a[i].clone()); } }
            "--qsl-only" => qsl_only = true,
            _ if a[i].starts_with('-') => {}
            _ => input = Some(a[i].clone()),
        }
        i += 1;
    }
    let input = match input {
        Some(p) => p,
        None => {
            eprintln!("usage: wshader <input.hlsl> [--stage vertex|fragment|compute] [--entry VSMain] [--qsl out.qs] [--qis out.qis2]");
            return ExitCode::FAILURE;
        }
    };
    let st = match parse_stage(&stage) {
        Some(s) => s,
        None => { eprintln!("bad stage: {stage}"); return ExitCode::FAILURE; }
    };
    let source = match fs::read_to_string(&input) {
        Ok(s) => s,
        Err(e) => { eprintln!("read {input}: {e}"); return ExitCode::FAILURE; }
    };
    let mut compiler = WeaveShaderCompiler::new();
    compiler.set_optimize_level(1);
    if qsl_only {
        match compiler.compile_hlsl_to_qsl(&source, st, Some(&entry)) {
            Ok(shader) => {
                if let Some(q) = &out_qsl {
                    fs::write(q, &shader.qsl_source).unwrap_or_else(|e| { eprintln!("write qsl: {e}"); });
                }
                println!("WSHADER-QSL-OK stage={stage} entry={entry} qsl_bytes={}", shader.qsl_source.len());
                return ExitCode::SUCCESS;
            }
            Err(e) => { eprintln!("weave-shader qsl error: {e}"); return ExitCode::FAILURE; }
        }
    }
    match compiler.compile_hlsl(&source, st, Some(&entry)) {
        Ok(shader) => {
            if let Some(q) = &out_qsl {
                fs::write(q, &shader.qsl_source).unwrap_or_else(|e| { eprintln!("write qsl: {e}"); });
            }
            if !shader.qsl_errors.is_empty() {
                // Surface the internal QSL -> QIS2 errors (previously dropped,
                // leaving a silent "qis binary empty").
                eprintln!("QSL->QIS compile failed ({} error(s)):", shader.qsl_errors.len());
                for e in &shader.qsl_errors {
                    eprintln!("  {e}");
                }
                return ExitCode::FAILURE;
            }
            if let Some(qi) = &out_qis {
                if shader.qis_binary.is_empty() {
                    eprintln!("qis binary empty (no QSL error detail)");
                    return ExitCode::FAILURE;
                }
                fs::write(qi, &shader.qis_binary).unwrap_or_else(|e| { eprintln!("write qis: {e}"); });
            }
            println!("WSHADER-OK stage={stage} entry={entry} qsl_bytes={} qis_bytes={} ms={:.1}",
                     shader.qsl_source.len(), shader.qis_binary.len(), shader.compile_time_ms);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("weave-shader compile error: {e}");
            ExitCode::FAILURE
        }
    }
}