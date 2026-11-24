use crate::types::*;
use crate::hlsl_lexer::HlslLexer;
use crate::hlsl_preprocess::Preprocessor;
use crate::hlsl_parser::HlslParser;
use crate::qsl_gen::QslGenerator;
use crate::shader_reflect::Reflector;
use crate::pipeline::{PipelineDesc, CompiledPipeline, PipelineCompiler, ShaderCache};
use crate::ShaderError;
use qslc::QSLCompiler;
use std::collections::HashMap;
use std::time::Instant;

pub struct WeaveShaderCompiler {
    pub default_entry_points: HashMap<ShaderStage, String>,
    pub optimize_level: u8,
    pub include_paths: Vec<String>,
    pub defines: HashMap<String, String>,
    pub debug_info: bool,
}

impl WeaveShaderCompiler {
    pub fn new() -> Self {
        let mut default_entries = HashMap::new();
        default_entries.insert(ShaderStage::Vertex, "VSMain".to_string());
        default_entries.insert(ShaderStage::Fragment, "PSMain".to_string());
        default_entries.insert(ShaderStage::Compute, "CSMain".to_string());
        default_entries.insert(ShaderStage::Wave, "WaveMain".to_string());

        WeaveShaderCompiler {
            default_entry_points: default_entries,
            optimize_level: 2,
            include_paths: Vec::new(),
            defines: HashMap::new(),
            debug_info: false,
        }
    }

    pub fn set_optimize_level(&mut self, level: u8) {
        self.optimize_level = level.min(2);
    }

    pub fn define(&mut self, name: &str, value: &str) {
        self.defines.insert(name.to_string(), value.to_string());
    }

    pub fn add_include_path(&mut self, path: &str) {
        self.include_paths.push(path.to_string());
    }

    pub fn compile_hlsl(&self, source: &str, stage: ShaderStage, entry: Option<&str>) -> Result<CompiledShader, ShaderError> {
        let t_start = Instant::now();
        let entry_point = entry.unwrap_or_else(|| {
            self.default_entry_points.get(&stage).map(|s| s.as_str()).unwrap_or("main")
        }).to_string();

        let mut preprocessor = Preprocessor::new();
        for (k, v) in &self.defines {
            preprocessor.define(k, v);
        }
        for path in &self.include_paths {
            preprocessor.add_include_path(path);
        }
        let preprocessed = preprocessor.preprocess(source)
            .map_err(|e| ShaderError::Preprocess(format!("{:?}", e)))?;

        let mut lexer = HlslLexer::new(&preprocessed.output);
        let tokens = lexer.tokenize();

        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse()?;

        let reflector = Reflector::new();
        let reflection = reflector.reflect(&ast, &entry_point, stage)?;

        let mut gen = QslGenerator::new();
        let gen_result = gen.generate(&ast, stage, &entry_point)?;

        // The QSL core dialect is emitted qslc-parseable as-is; qslc runs its own
        // MIR-level optimizer, so no source-level rewriter is applied here (a
        // textual optimizer previously hoisted/reordered lines and broke
        // declared-before-use chains, silently corrupting the payload).
        let qsl_source = gen_result.qsl_source;

        let qsl_compiler = QSLCompiler::new(self.optimize_level);
        let filename = format!("{}_{}.qis2", stage.as_str(), entry_point);
        let qsl_result = qsl_compiler.compile(&qsl_source, &filename);

        let (qis_binary, qsl_errors) = if qsl_result.success {
            (qsl_result.binary, Vec::new())
        } else {
            // Surface the internal QSL -> QIS2 diagnostics instead of dropping
            // them: qis_binary stays empty and qsl_errors carries the exact
            // compiler errors (HIR undeclared identifiers, LIR unsupported ops).
            (Vec::new(), qsl_result.errors.iter().map(|e| format!("{} at line {}, col {}", e.message, e.line, e.col)).collect::<Vec<_>>())
        };

        let compile_time_ms = t_start.elapsed().as_secs_f32() * 1000.0;

        Ok(CompiledShader {
            stage,
            entry_point,
            qsl_source,
            qis_binary,
            qsl_errors,
            reflection,
            compile_time_ms,
        })
    }

    pub fn compile_hlsl_to_qsl(&self, source: &str, stage: ShaderStage, entry: Option<&str>) -> Result<CompiledShader, ShaderError> {
        let entry_point = entry.unwrap_or_else(|| {
            self.default_entry_points.get(&stage).map(|s| s.as_str()).unwrap_or("main")
        }).to_string();

        let mut preprocessor = Preprocessor::new();
        let preprocessed = preprocessor.preprocess(source)
            .map_err(|e| ShaderError::Preprocess(format!("{:?}", e)))?;

        let mut lexer = HlslLexer::new(&preprocessed.output);
        let tokens = lexer.tokenize();

        let mut parser = HlslParser::new(tokens);
        let ast = parser.parse()?;

        let reflector = Reflector::new();
        let reflection = reflector.reflect(&ast, &entry_point, stage)?;

        let mut gen = QslGenerator::new();
        let gen_result = gen.generate(&ast, stage, &entry_point)?;

        let qsl_source = gen_result.qsl_source;

        Ok(CompiledShader {
            stage,
            entry_point,
            qsl_source,
            qis_binary: Vec::new(),
            qsl_errors: Vec::new(),
            reflection,
            compile_time_ms: 0.0,
        })
    }

    pub fn compile_pipeline(&self, desc: PipelineDesc, source: &str) -> Result<CompiledPipeline, ShaderError> {
        let mut compiler = PipelineCompiler {
            cache: ShaderCache::new(),
            compiler: WeaveShaderCompiler {
                default_entry_points: self.default_entry_points.clone(),
                optimize_level: self.optimize_level,
                include_paths: self.include_paths.clone(),
                defines: self.defines.clone(),
                debug_info: self.debug_info,
            },
        };
        compiler.compile_pipeline(desc, source)
    }
}
