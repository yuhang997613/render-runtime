use weave_shader::*;
use weave_shader::hlsl_lexer::HlslLexer;
use weave_shader::hlsl_parser::HlslParser;
use weave_shader::qsl_gen::QslGenerator;

#[test]
fn dump_tex2d_qsl() {
    let src = r#"
        Texture2D tex : register(t0);
        SamplerState s : register(s0);
        float4 PSMain(float2 uv : TEXCOORD) : SV_Target {
            float4 c = tex2D(tex, uv);
            return c;
        }
    "#;
    let mut lex = HlslLexer::new(src);
    let toks = lex.tokenize();
    let mut parser = HlslParser::new(toks);
    let ast = parser.parse().unwrap();
    let mut gen = QslGenerator::new();
    let out = gen.generate(&ast, ShaderStage::Fragment, "PSMain").unwrap();
    println!("=== QSL ===");
    println!("{}", out.qsl_source);
    assert!(out.instruction_count > 0);
}

#[test]
fn dump_lit_qsl() {
    let src = r#"
        Texture2D tex : register(t0);
        SamplerState s : register(s0);
        cbuffer CB : register(b0) { float3 lightDir; float ambient; };
        float4 PSMain(float2 uv : TEXCOORD, float3 n : NORMAL) : SV_Target {
            float4 c = tex2D(tex, uv);
            float ndl = max(dot(n, lightDir), 0.0);
            float shade = ambient + (1.0 - ambient) * ndl;
            return float4(c.x*shade, c.y*shade, c.z*shade, c.w);
        }
    "#;
    let mut lex = HlslLexer::new(src);
    let toks = lex.tokenize();
    let mut parser = HlslParser::new(toks);
    let ast = parser.parse().unwrap();
    let mut gen = QslGenerator::new();
    let out = gen.generate(&ast, ShaderStage::Fragment, "PSMain").unwrap();
    println!("=== lit QSL ===");
    println!("{}", out.qsl_source);
}
