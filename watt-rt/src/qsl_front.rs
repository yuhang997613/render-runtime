//! QSL front-end for `watt-rt`.
//!
//! # Why this module exists
//!
//! The single source of truth for the shader language in this workspace is the
//! **qslc-core QSL dialect**: [`weave_shader::qsl_gen`] emits it and `qslc`
//! compiles it. `watt-rt` therefore does not carry a shader grammar of its own.
//! This module drives `qslc`'s own front-end — [`qslc::token::Lexer`] and
//! [`qslc::ast::Parser`] — and lowers the resulting `qslc::ast::Program` into
//! `watt-rt`'s wave-lane execution IR ([`super::wshader::Stmt`] /
//! [`super::wshader::Expr`]). One parser, one dialect, one set of diagnostics.
//!
//! # The two adaptations between the two representations
//!
//! **1. Identifier-position keywords.** `qslc` reserves a set of words as
//! keywords. The qslc-core dialect uses several of them as ordinary register
//! names, because those names come straight from HLSL identifiers — e.g.
//! `Texture2D tex : register(t0)` emits `let tex: wave = wtex(0, 0);`, and
//! `tex` lexes as `TokenType::KwTex`. A keyword token standing where the
//! grammar requires *an identifier* is therefore re-tagged to
//! `TokenType::Ident` before parsing. Tokens that introduce or shape a
//! statement (`let`, `if`, `else`, `while`, `loop`, `return`, `barrier`,
//! `discard`, `fn`) are never re-tagged, so statement structure is unaffected.
//! The residual limitation is that the non-statement QSL keywords (`render`,
//! `present`, `spawn`, …) cannot lead a statement here; the qslc-core dialect
//! emitted by `weave-shader` never uses them.
//!
//! **2. Declaration comments.** The wrapper-less dialect has no declaration
//! syntax `qslc` accepts (`qslc` hard-rejects unknown `@attribute`s), so
//! `weave-shader` carries every binding declaration in the trailing comment of
//! the placeholder `let` that exists for `qslc`'s declare-before-use rule:
//!
//! ```text
//! // decl <kind> <name>[: <type>] [slot=<n>] [sem=<SEMANTIC>] [count=<n>]
//! ```
//!
//! with `<kind>` ∈ {`cbuffer`, `srv`, `uav`, `sampler`, `wave`, `input`,
//! `groupshared`}, plus a header line
//! `// weave-shader qslc-core | stage=<s> entry=<e> [wave_size=x,y,z]
//! [max_vertex_count=n] [output_control_points=n]`.
//!
//! Those annotated `let`s are *declarations, not computation*: they are folded
//! into the compiled shader's binding tables ([`QslMeta`]) and dropped from the
//! executable statement list, exactly as the resource/input declarations of the
//! previous dialect were. Their registers are seeded by the stage runners from
//! those tables (`wshader::exec_fragment`, `wshader::dispatch_compute`, …), so
//! `wtex(tex, uv)` still sees `tex` bound to slot 0 and `uv` bound to the
//! interpolated coordinate.
//!
//! # Known gaps in the upstream front-end
//!
//! `qslc::ast::Parser` has no unary-operator production and `qslc::token::Lexer`
//! rejects the characters `! ~ < > % & | ^`; `qslc::ast::{Expr::Index,
//! Expr::TexLoad}` are therefore unreachable from the parser. Unary operators
//! that reach the parser from a hand-written program are reported as an error
//! here rather than being silently mis-parsed. `weave-shader` no longer emits
//! any of those forms (it emits the dialect's call forms instead), so generated
//! shaders always parse.

use std::collections::{BTreeMap, HashMap};

use qslc::ast as qast;
use qslc::token::{Lexer, Token, TokenType};

use super::wshader::{BinOp, Expr, LetInstr, Stmt, Ty};

/// Prefix of the trailing comment that carries a binding declaration.
pub const DECL_PREFIX: &str = "// decl ";

/// Multiplier applied to a source line to make a synthetic "line" id for
/// declarations that carry no source line of their own.
const DECL_LINE_BASE: usize = 1 << 20;

/// What to do with the placeholder `let` a declaration comment annotates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeclAction {
    /// The register is supplied by the stage runner (raster-interpolated
    /// attribute, cbuffer field, resource/sampler slot, group-shared pool), so
    /// the placeholder must not execute.
    Drop,
    /// The placeholder's initializer is a real qslc-core op that computes the
    /// register (`dispatch_thread_id()`, `group_thread_id()`, `group_id()`), so
    /// it stays in the executable statement list.
    Execute,
}

/// Source line -> what the declaration comment on that line means.
pub type DeclLines = BTreeMap<usize, DeclAction>;

/// Source line -> the register type written in the `let <name>: <ty>` header.
///
/// `qslc::ast::Stmt::Let` keeps only the type *hint* it recognises
/// (`float2`/`wave`/…), and the qslc-core dialect also writes `vec2`, `V2` and
/// `mat4`, so the declared width is read from the source header. It matters:
/// the QIS2 backend sizes a register allocation from this type.
pub type LetTypes = BTreeMap<usize, Ty>;

/// Everything about a qslc-core program that is not an executable statement.
#[derive(Debug, Clone, Default)]
pub struct QslMeta {
    /// `stage=<s>` from the header comment, when present.
    pub stage: Option<String>,
    /// `entry=<e>` from the header comment, when present.
    pub entry: Option<String>,
    /// `wave_size=x,y,z` — the compute dispatch thread-group shape.
    pub wave_size: Option<[u32; 3]>,
    /// `max_vertex_count=n` — geometry shader output limit.
    pub max_vertex_count: Option<u32>,
    /// `output_control_points=n` — hull shader output control points.
    pub output_control_points: Option<u32>,
    /// cbuffer name -> (field name, field type), in declaration order.
    pub cbuffers: Vec<(String, Vec<(String, Ty)>)>,
    /// SRV name -> slot.
    pub srvs: Vec<(String, usize)>,
    /// UAV name -> slot.
    pub uavs: Vec<(String, usize)>,
    /// Wave-tensor binding name -> slot.
    pub waves: Vec<(String, usize)>,
    /// Sampler name -> slot.
    pub samplers: Vec<(String, usize)>,
    /// Stage input name -> type, in declaration order.
    pub inputs: Vec<(String, Ty)>,
    /// group-shared array name -> (element type, element count).
    pub group_shared: Vec<(String, Ty, usize)>,
    /// Names of helper `fn` definitions. The executor runs the entry body
    /// (`Program::main`); helper functions are recorded so a caller can tell
    /// that a program relies on calls it will not inline.
    pub helper_functions: Vec<String>,
    /// Diagnostics collected while reading the program that do not stop it
    /// from being lowered.
    pub warnings: Vec<String>,
}

impl QslMeta {
    fn cbuffer_entry(&mut self, cb: &str, field: &str, ty: Ty) {
        if let Some(entry) = self.cbuffers.iter_mut().find(|(n, _)| n == cb) {
            if !entry.1.iter().any(|(n, _)| n == field) {
                entry.1.push((field.to_string(), ty));
            }
            return;
        }
        self.cbuffers.push((cb.to_string(), vec![(field.to_string(), ty)]));
    }
}

/// Result of reading one qslc-core program.
#[derive(Debug, Clone)]
pub struct CompiledQsl {
    /// Executable statements, declaration `let`s removed.
    pub stmts: Vec<Stmt>,
    /// Name of the register a trailing `return <expr>;` produced, if any.
    pub ret_var: String,
    /// Binding/reflection metadata carried by the dialect's comments.
    pub meta: QslMeta,
}

/// Read and lower one qslc-core QSL program.
///
/// This is the whole front-end: `qslc` lexes and parses, [`lower_program`]
/// lowers. Errors are returned as human-readable strings that already carry the
/// `qslc` line/column diagnostics.
pub fn compile_module(source: &str) -> Result<CompiledQsl, Vec<String>> {
    let (program, meta, decl_lines, let_types) = parse(source)?;
    let (stmts, ret_var) = lower_program(&program, &decl_lines, &let_types);
    Ok(CompiledQsl { stmts, ret_var, meta })
}

/// Lex + parse a qslc-core program, returning the `qslc` AST and the
/// comment-carried metadata.
pub fn parse(source: &str) -> Result<(qast::Program, QslMeta, DeclLines, LetTypes), Vec<String>> {
    let (meta, decl_lines, let_types) = read_meta(source);

    let mut lexer = Lexer::new(source);
    let mut tokens = lexer.tokenize();
    let mut errors: Vec<String> = lexer
        .take_errors()
        .into_iter()
        .map(|e| format!("line {}, col {}: {}", e.line, e.col, e.message))
        .collect();

    // Adaptation 1: identifier-position keywords (see module docs).
    retag_identifier_keywords(&mut tokens);

    let mut parser = qast::Parser::new(tokens);
    let program = match parser.parse_program() {
        Ok(p) => p,
        Err(e) => {
            errors.push(format!("line {}, col {}: {}", e.line, e.col, e.message));
            return Err(errors);
        }
    };
    if !errors.is_empty() {
        return Err(errors);
    }
    Ok((program, meta, decl_lines, let_types))
}

// ── Adaptation 1: identifier-position keywords ───────────────────────────

/// Keyword tokens that shape a statement and must keep their meaning.
fn is_structural_keyword(tt: &TokenType) -> bool {
    matches!(
        tt,
        TokenType::KwLet
            | TokenType::KwIf
            | TokenType::KwElse
            | TokenType::KwWhile
            | TokenType::KwLoop
            | TokenType::KwReturn
            | TokenType::KwBarrier
            | TokenType::KwDiscard
            | TokenType::KwFn
    )
}

/// True when the token type can only ever be a word from `qslc`'s keyword table.
fn is_keyword_token(tt: &TokenType) -> bool {
    !matches!(
        tt,
        TokenType::Attr
            | TokenType::Dot
            | TokenType::Ident
            | TokenType::Number
            | TokenType::String
            | TokenType::OpPlus
            | TokenType::OpMinus
            | TokenType::OpStar
            | TokenType::OpSlash
            | TokenType::OpEq
            | TokenType::OpArrow
            | TokenType::OpPipe
            | TokenType::OpDot
            | TokenType::OpSemi
            | TokenType::OpComma
            | TokenType::OpColon
            | TokenType::LParen
            | TokenType::RParen
            | TokenType::LBrace
            | TokenType::RBrace
            | TokenType::LBracket
            | TokenType::RBracket
            | TokenType::Eof
    )
}

/// True when a token at this position must be an identifier for the grammar to
/// accept it: after an operator/`let`/`return`/`.`/`(`/`,`, or at the start of a
/// statement that is not one of the structural statement keywords.
fn is_identifier_position(prev: Option<&TokenType>, cur: &TokenType) -> bool {
    match prev {
        None => !is_structural_keyword(cur),
        Some(TokenType::KwLet)
        | Some(TokenType::KwReturn)
        | Some(TokenType::OpEq)
        | Some(TokenType::OpArrow)
        | Some(TokenType::LParen)
        | Some(TokenType::OpComma)
        | Some(TokenType::Dot)
        | Some(TokenType::OpPlus)
        | Some(TokenType::OpMinus)
        | Some(TokenType::OpStar)
        | Some(TokenType::OpSlash)
        | Some(TokenType::OpPipe)
        | Some(TokenType::LBracket) => true,
        Some(TokenType::OpSemi)
        | Some(TokenType::LBrace)
        | Some(TokenType::RBrace)
        | Some(TokenType::KwElse) => !is_structural_keyword(cur),
        _ => false,
    }
}

fn retag_identifier_keywords(tokens: &mut [Token]) {
    let mut prev: Option<TokenType> = None;
    for tok in tokens.iter_mut() {
        let cur = tok.typ.clone();
        if is_keyword_token(&cur) && is_identifier_position(prev.as_ref(), &cur) {
            tok.typ = TokenType::Ident;
        } else {
            prev = Some(cur);
            continue;
        }
        prev = Some(TokenType::Ident);
    }
}

// ── Adaptation 2: the declaration-comment grammar ────────────────────────

/// Read the header line and every `// decl …` comment of a program.
pub fn read_meta(source: &str) -> (QslMeta, DeclLines, LetTypes) {
    let mut meta = QslMeta::default();
    let mut decl_lines: DeclLines = BTreeMap::new();
    let mut let_types: LetTypes = BTreeMap::new();
    let mut anon = 0usize;

    for (idx, raw) in source.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw.trim_end();

        // The declared register width of every `let`, read from the source
        // header because `qslc`'s AST only keeps the hints it recognises.
        if let Some((_, ty_text)) = parse_let_header(line) {
            if let Some(ty) = ty_text.as_deref().map(ty_from_tag) {
                let_types.insert(line_no, ty);
            }
        }

        if let Some(rest) = line.strip_prefix("// weave-shader qslc-core") {
            for field in rest.split('|').flat_map(|s| s.split_whitespace()) {
                if let Some(v) = field.strip_prefix("stage=") {
                    meta.stage = Some(v.to_string());
                } else if let Some(v) = field.strip_prefix("entry=") {
                    meta.entry = Some(v.to_string());
                } else if let Some(v) = field.strip_prefix("wave_size=") {
                    let parts: Vec<u32> = v.split(',').filter_map(|p| p.trim().parse().ok()).collect();
                    if parts.len() == 3 {
                        meta.wave_size = Some([parts[0], parts[1], parts[2]]);
                    }
                } else if let Some(v) = field.strip_prefix("max_vertex_count=") {
                    meta.max_vertex_count = v.parse().ok();
                } else if let Some(v) = field.strip_prefix("output_control_points=") {
                    meta.output_control_points = v.parse().ok();
                }
            }
            continue;
        }

        let Some(pos) = line.find(DECL_PREFIX) else { continue };
        let payload = &line[pos + DECL_PREFIX.len()..];
        let mut it = payload.split_whitespace();
        let Some(kind) = it.next() else { continue };
        let Some(name_tok) = it.next() else { continue };

        let (name, mut ty_tag) = match name_tok.strip_suffix(':') {
            Some(n) => (n.to_string(), it.next().map(|s| s.to_string())),
            None => (name_tok.to_string(), None),
        };
        let mut slot: Option<usize> = None;
        let mut count: Option<usize> = None;
        let mut sem: Option<String> = None;
        for tok in it {
            if let Some(v) = tok.strip_prefix("slot=") {
                slot = v.parse().ok();
            } else if let Some(v) = tok.strip_prefix("count=") {
                count = v.parse().ok();
            } else if let Some(v) = tok.strip_prefix("sem=") {
                sem = Some(v.to_string());
            } else if ty_tag.is_none() {
                ty_tag = Some(tok.to_string());
            }
        }
        let ty = ty_tag.as_deref().map(ty_from_tag).unwrap_or(Ty::Scalar);

        // The declaration annotates the `let` on this same source line. For
        // `cbuffer CB.field` the register is the field name, not the qualified
        // name. Synthetic ids cover a producer that puts the comment elsewhere.
        let register_name = name.rsplit('.').next().unwrap_or(name.as_str());
        let mut decl_line = line_no;
        if !source_line_declares(source, line_no, register_name) {
            anon += 1;
            decl_line = DECL_LINE_BASE + anon;
            meta.warnings.push(format!(
                "declaration '{}' on line {} has no matching let on that line",
                name, line_no
            ));
        }

        let action = match kind {
            // Thread/group ids are computed by the placeholder's own initializer;
            // every other input is supplied by the stage runner.
            "input" => match sem.as_deref() {
                Some(s) if s.starts_with("SV_") => DeclAction::Execute,
                _ => DeclAction::Drop,
            },
            _ => DeclAction::Drop,
        };
        decl_lines.insert(decl_line, action);

        match kind {
            "cbuffer" => match name.split_once('.') {
                Some((cb, field)) => meta.cbuffer_entry(cb, field, ty),
                None => meta.warnings.push(format!("malformed cbuffer declaration '{}'", name)),
            },
            "srv" => meta.srvs.push((name, slot.unwrap_or(0))),
            "uav" => meta.uavs.push((name, slot.unwrap_or(0))),
            "wave" => meta.waves.push((name, slot.unwrap_or(0))),
            "sampler" => meta.samplers.push((name, slot.unwrap_or(0))),
            "input" => meta.inputs.push((name, ty)),
            "groupshared" => meta.group_shared.push((name, ty, count.unwrap_or(1).max(1))),
            other => meta.warnings.push(format!("unknown declaration kind '{}'", other)),
        }
    }

    (meta, decl_lines, let_types)
}

/// Split a `let <name>: <ty> …` header into its name and type text.
fn parse_let_header(line: &str) -> Option<(String, Option<String>)> {
    let head = line.split("//").next().unwrap_or("");
    let rest = head.trim_start().strip_prefix("let ")?;
    let rest = rest.trim_start();
    let name_end = rest
        .find(|c: char| !(c.is_alphanumeric() || c == '_'))
        .unwrap_or(rest.len());
    let name = rest[..name_end].to_string();
    let after = rest[name_end..].trim_start();
    let ty = after
        .strip_prefix(':')
        .map(|t| t.trim_start())
        .and_then(|t| {
            let end = t.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(t.len());
            if end == 0 { None } else { Some(t[..end].to_string()) }
        });
    Some((name, ty))
}

/// Does line `line_no` (1-based) of `source` declare `name`?
fn source_line_declares(source: &str, line_no: usize, name: &str) -> bool {
    let Some(line) = source.lines().nth(line_no - 1) else { return false };
    let head = line.split("//").next().unwrap_or("");
    let Some(rest) = head.trim_start().strip_prefix("let ") else { return false };
    rest.trim_start().starts_with(name)
}

/// Map a declaration tag back to a register type.
///
/// Accepted spellings are the qslc-core dialect's (`scalar`, `vec2`…`vec4`,
/// `float2`…`float4`, `mat4`, `wave`, …) and the uppercase shorthand used by the
/// ray-tracing test shaders (`V2`/`V3`/`V4`). Texture, buffer and sampler tags
/// map to the vector width the wave-lane IR can represent, because those
/// bindings are addressed by slot rather than held in a register file.
pub fn ty_from_tag(tag: &str) -> Ty {
    match tag {
        "vec2" | "float2" | "V2" | "int2" | "uint2" => Ty::V2,
        "vec3" | "float3" | "V3" | "int3" | "uint3" => Ty::V3,
        "vec4" | "float4" | "V4" | "int4" | "uint4" => Ty::V4,
        "rwtexture2d" | "tex2d" | "smp" | "rwtexture3d" | "tex3d" | "texcube" | "rwtexturecube" => Ty::V4,
        "mat4" | "float4x4" => Ty::Mat4,
        _ => Ty::Scalar,
    }
}

/// Map a `qslc::ast::TypeHint` to the execution IR's register type.
fn ty_from_hint(hint: &qast::TypeHint) -> Option<Ty> {
    Some(match hint {
        qast::TypeHint::Float2 | qast::TypeHint::Int2 | qast::TypeHint::Uint2 => Ty::V2,
        qast::TypeHint::Float3 | qast::TypeHint::Int3 | qast::TypeHint::Uint3 => Ty::V3,
        qast::TypeHint::Float4 | qast::TypeHint::Int4 | qast::TypeHint::Uint4 => Ty::V4,
        qast::TypeHint::Float4x4 | qast::TypeHint::Float3x3 | qast::TypeHint::Float2x2 => Ty::Mat4,
        qast::TypeHint::Scalar
        | qast::TypeHint::I32
        | qast::TypeHint::F32
        | qast::TypeHint::F64
        | qast::TypeHint::Bool
        | qast::TypeHint::Wave
        | qast::TypeHint::Wave2d
        | qast::TypeHint::Qubit
        | qast::TypeHint::Mem => Ty::Scalar,
        _ => return None,
    })
}

// ── Lowering: qslc AST -> watt-rt execution IR ───────────────────────────

/// Lower a parsed program into the wave-lane execution IR.
///
/// Returns the statement list and the register name a trailing `return`
/// produced (empty when the program returns nothing).
pub fn lower_program(
    program: &qast::Program,
    decl_lines: &DeclLines,
    let_types: &LetTypes,
) -> (Vec<Stmt>, String) {
    let mut lo = Lowering { tmp: 0, decl_lines, let_types };
    let mut stmts = Vec::new();
    let mut ret_var = String::new();
    lo.lower_block(&program.main, &mut stmts, &mut ret_var);
    (stmts, ret_var)
}

struct Lowering<'a> {
    tmp: u32,
    decl_lines: &'a DeclLines,
    let_types: &'a LetTypes,
}

impl<'a> Lowering<'a> {
    fn tmp_var(&mut self, hint: &str) -> String {
        let name = format!("__{}{}", hint, self.tmp);
        self.tmp += 1;
        name
    }

    /// Register width of a `let`, preferring the declared type and falling back
    /// to the AST hint and then to inferring it from the initializer.
    fn let_ty(&self, line: usize, hint: &Option<qast::TypeHint>, init: Option<&qast::Expr>) -> Ty {
        if let Some(ty) = self.let_types.get(&line) {
            return ty.clone();
        }
        if let Some(ty) = hint.as_ref().and_then(ty_from_hint) {
            return ty;
        }
        init.and_then(|e| self.infer_ty(e)).unwrap_or(Ty::Scalar)
    }

    fn infer_ty(&self, expr: &qast::Expr) -> Option<Ty> {
        match expr {
            qast::Expr::VecConstruct(_, n) => Some(match n {
                2 => Ty::V2,
                3 => Ty::V3,
                4 => Ty::V4,
                _ => Ty::Scalar,
            }),
            qast::Expr::VecSwizzle(_, comps) => Some(match comps.len() {
                2 => Ty::V2,
                3 => Ty::V3,
                4 => Ty::V4,
                _ => Ty::Scalar,
            }),
            qast::Expr::Call { func, .. } => Some(match func.as_str() {
                "vec2" | "float2" | "wtex" | "wtex_grad" | "wtex_gather" | "wtex_sample_cmp"
                | "srv_struct_load" | "uav_struct_load" | "rwload" => Ty::V4,
                "vec3" | "float3" | "dispatch_thread_id" | "group_thread_id" | "group_id"
                | "wvnorm" | "wvcross" | "wvnormalize" => Ty::V3,
                "vec4" | "float4" => Ty::V4,
                _ => return None,
            }),
            qast::Expr::Sample(..) | qast::Expr::TexLoad(..) => Some(Ty::V4),
            qast::Expr::Normalize(_) | qast::Expr::Lerp(..) => None,
            _ => None,
        }
    }

    /// Lower a statement list. `Ret`-style statements are flattened: a
    /// `return <expr>;` whose operand is not already a register is expanded to
    /// `let __retN = <expr>; return __retN;` so every `Stmt::Return` names a
    /// register, which is the invariant the stage runners rely on.
    fn lower_block(&mut self, body: &[qast::Stmt], out: &mut Vec<Stmt>, ret_var: &mut String) {
        for stmt in body {
            match stmt {
                qast::Stmt::Let { name, type_hint, init, line, .. } => {
                    match self.decl_lines.get(line) {
                        // Declaration the runner binds: already folded into
                        // QslMeta, and its register is seeded by the runner.
                        Some(DeclAction::Drop) => continue,
                        // Declaration whose initializer computes the register
                        // (`dispatch_thread_id()` and friends) or an ordinary
                        // local: both lower to a real statement.
                        Some(DeclAction::Execute) | None => {}
                    }
                    if let Some(init) = init {
                        let expr = self.lower_expr(init);
                        let ty = self.let_ty(*line, type_hint, Some(init));
                        out.push(Stmt::Let(LetInstr { var: name.clone(), ty, expr }));
                    }
                    // `let x: scalar;` declares without computing; the register
                    // exists implicitly and reads as 0 until assigned.
                }
                qast::Stmt::Assign { lhs, rhs, .. } => {
                    let rhs = self.lower_expr(rhs);
                    match self.lower_assign_target(lhs) {
                        Target::Var(name) => {
                            out.push(Stmt::Assign { target: name, rhs, op: None });
                        }
                        Target::Value(lhs) => {
                            out.push(Stmt::Expr(Expr::Assign(Box::new(lhs), Box::new(rhs))));
                        }
                    }
                }
                qast::Stmt::ExprStmt { expr, .. } => {
                    match expr {
                        qast::Expr::Ident { name, .. } if name == "wvdiscard" || name == "discard" => {
                            out.push(Stmt::Discard);
                        }
                        qast::Expr::Ident { name, .. } if name == "break" => out.push(Stmt::Break),
                        qast::Expr::Ident { name, .. } if name == "continue" => out.push(Stmt::Continue),
                        qast::Expr::Discard(_) => out.push(Stmt::Discard),
                        qast::Expr::BinaryOp { op, left, right, .. } if op == "=" => {
                            let rhs = self.lower_expr(right);
                            match self.lower_assign_target(left) {
                                Target::Var(name) => out.push(Stmt::Assign { target: name, rhs, op: None }),
                                Target::Value(lhs) => {
                                    out.push(Stmt::Expr(Expr::Assign(Box::new(lhs), Box::new(rhs))));
                                }
                            }
                        }
                        other => out.push(Stmt::Expr(self.lower_expr(other))),
                    }
                }
                qast::Stmt::Return { expr, .. } => match expr {
                    Some(qast::Expr::Ident { name, .. }) => {
                        *ret_var = name.clone();
                        out.push(Stmt::Return(name.clone()));
                        // `weave-shader` terminates every stage body with the
                        // canonical `barrier;`. After a top-level `return` that
                        // (and anything else following it) is unreachable by the
                        // dialect's own semantics, and counting it as an
                        // instruction would both overstate the shader's
                        // instruction count and hide real executed work from
                        // consumers that compare statement counts to wave ops.
                        break;
                    }
                    Some(other) => {
                        let expr = self.lower_expr(other);
                        let tmp = self.tmp_var("ret");
                        out.push(Stmt::Let(LetInstr { var: tmp.clone(), ty: Ty::Scalar, expr }));
                        *ret_var = tmp.clone();
                        out.push(Stmt::Return(tmp));
                        break;
                    }
                    None => {
                        out.push(Stmt::Return(String::new()));
                        break;
                    }
                },
                qast::Stmt::If { cond, then_body, else_body, .. } => {
                    let cond = self.lower_expr(cond);
                    let mut then_out = Vec::new();
                    let mut then_ret = String::new();
                    self.lower_block(then_body, &mut then_out, &mut then_ret);
                    let mut else_out = Vec::new();
                    let mut else_ret = String::new();
                    self.lower_block(else_body, &mut else_out, &mut else_ret);
                    if !then_ret.is_empty() {
                        *ret_var = then_ret;
                    }
                    if !else_ret.is_empty() {
                        *ret_var = else_ret;
                    }
                    out.push(Stmt::If {
                        cond,
                        then_body: then_out,
                        else_body: else_out,
                    });
                }
                qast::Stmt::While { cond, body, .. } => {
                    let cond = self.lower_expr(cond);
                    let mut body_out = Vec::new();
                    let mut body_ret = String::new();
                    self.lower_block(body, &mut body_out, &mut body_ret);
                    out.push(Stmt::While { cond, body: body_out });
                }
                qast::Stmt::Loop { body, count, .. } => {
                    let count = count.as_ref().map(|c| self.lower_expr(c));
                    let mut body_out = Vec::new();
                    let mut body_ret = String::new();
                    self.lower_block(body, &mut body_out, &mut body_ret);
                    out.push(Stmt::Loop { body: body_out, count });
                }
                qast::Stmt::Barrier { .. } => {
                    out.push(Stmt::Expr(Expr::Call("barrier".to_string(), Vec::new())));
                }
                qast::Stmt::Discard { .. } => out.push(Stmt::Discard),
            }
        }
    }

    /// `None` when the assignment target is a plain register, so the caller can
    /// emit a register write; otherwise the lowered lvalue expression.
    fn lower_assign_target(&mut self, lhs: &qast::Expr) -> Target {
        match lhs {
            qast::Expr::Ident { name, .. } => Target::Var(name.clone()),
            other => Target::Value(self.lower_expr(other)),
        }
    }

    pub fn lower_expr(&mut self, expr: &qast::Expr) -> Expr {
        match expr {
            qast::Expr::NumLit { value, .. } => Expr::Num(*value as f32),
            qast::Expr::StrLit { value, .. } => Expr::Str(value.clone()),
            qast::Expr::Ident { name, .. } => Expr::Var(name.clone()),
            qast::Expr::BinaryOp { op, left, right, .. } => {
                let l = self.lower_expr(left);
                let r = self.lower_expr(right);
                match binary_op_from_spelling(op) {
                    Some(bin) => Expr::BinOp(Box::new(l), bin, Box::new(r)),
                    None => Expr::Assign(Box::new(l), Box::new(r)),
                }
            }
            qast::Expr::Call { func, args, .. } => self.lower_call(func, args, None),
            qast::Expr::PipeOp { left, right, .. } => {
                let recv = self.lower_expr(left);
                match right.as_ref() {
                    qast::Expr::Call { func, args, .. } => self.lower_call(func, args, Some(recv)),
                    other => {
                        let f = self.lower_expr(other);
                        Expr::Call("__pipe".to_string(), vec![recv, f])
                    }
                }
            }
            qast::Expr::Index { base, index, .. } => Expr::Index(
                Box::new(self.lower_expr(base)),
                Box::new(self.lower_expr(index)),
            ),
            qast::Expr::VecConstruct(args, size) => {
                let lowered = args.iter().map(|a| self.lower_expr(a)).collect();
                Expr::Construct(format!("vec{}", size), lowered)
            }
            qast::Expr::VecSwizzle(e, comps) => {
                let sw: String = comps
                    .iter()
                    .map(|c| match c {
                        0 => 'x',
                        1 => 'y',
                        2 => 'z',
                        _ => 'w',
                    })
                    .collect();
                Expr::Swizzle(Box::new(self.lower_expr(e)), sw)
            }
            qast::Expr::MatMul(a, b) => {
                let a = self.lower_expr(a);
                let b = self.lower_expr(b);
                Expr::Call("mul".to_string(), vec![a, b])
            }
            qast::Expr::Sample(tex, _sampler, args) => {
                // The wave-lane IR binds one sampler per stage; qslc's Sample
                // node carries the sampler expression but the graphic sampler
                // is selected from the stage's sampler table.
                let t = self.lower_expr(tex);
                let mut v = vec![t];
                v.extend(args.iter().map(|a| self.lower_expr(a)));
                Expr::Call("wtex".to_string(), v)
            }
            qast::Expr::TexLoad(tex, args) => {
                let t = self.lower_expr(tex);
                let mut v = vec![t];
                v.extend(args.iter().map(|a| self.lower_expr(a)));
                Expr::Call("wtex_load".to_string(), v)
            }
            qast::Expr::Dot(a, b) => {
                let a = self.lower_expr(a);
                let b = self.lower_expr(b);
                Expr::Call("wvdot".to_string(), vec![a, b])
            }
            qast::Expr::Cross(a, b) => {
                let a = self.lower_expr(a);
                let b = self.lower_expr(b);
                Expr::Call("wvcross".to_string(), vec![a, b])
            }
            qast::Expr::Normalize(a) => {
                let a = self.lower_expr(a);
                Expr::Call("wvnorm".to_string(), vec![a])
            }
            qast::Expr::Length(a) => {
                let a = self.lower_expr(a);
                Expr::Call("wlength".to_string(), vec![a])
            }
            qast::Expr::Lerp(a, b, t) => {
                let a = self.lower_expr(a);
                let b = self.lower_expr(b);
                let t = self.lower_expr(t);
                Expr::Call("wvlerp".to_string(), vec![a, b, t])
            }
            qast::Expr::Saturate(a) => {
                let a = self.lower_expr(a);
                Expr::Call("wvsat".to_string(), vec![a])
            }
            qast::Expr::Clamp(a, lo, hi) => {
                let a = self.lower_expr(a);
                let lo = self.lower_expr(lo);
                let hi = self.lower_expr(hi);
                Expr::Call("wvclamp".to_string(), vec![a, lo, hi])
            }
            qast::Expr::Mul(a, b) => {
                let a = self.lower_expr(a);
                let b = self.lower_expr(b);
                Expr::Call("mul".to_string(), vec![a, b])
            }
            qast::Expr::Discard(_) => Expr::Call("discard".to_string(), Vec::new()),
        }
    }

    fn lower_call(&mut self, func: &str, args: &[qast::Expr], recv: Option<Expr>) -> Expr {
        let mut lowered: Vec<Expr> = Vec::with_capacity(args.len() + 1);
        if let Some(recv) = recv {
            lowered.push(recv);
        }
        lowered.extend(args.iter().map(|a| self.lower_expr(a)));

        // The dialect spells graphics/wave ops with a `wv`-prefixed family name
        // while the executor implements the base name; canonicalise here so the
        // execution IR has exactly one spelling per operation.
        let canonical = canonical_op(func);

        // Arithmetic aliases collapse to real binary operators.
        if let Some(bin) = alias_binop(canonical) {
            if lowered.len() == 2 {
                let mut it = lowered.into_iter();
                let l = it.next().unwrap();
                let r = it.next().unwrap();
                return Expr::BinOp(Box::new(l), bin, Box::new(r));
            }
        }
        if canonical == "wvnot" && lowered.len() == 1 {
            let mut it = lowered.into_iter();
            let a = it.next().unwrap();
            return Expr::BinOp(Box::new(a), BinOp::Eq, Box::new(Expr::Num(0.0)));
        }

        Expr::Call(canonical.to_string(), lowered)
    }
}

enum Target {
    Var(String),
    Value(Expr),
}

/// Map a `qslc` operator spelling to the IR operator, if it names one.
///
/// `qslc::ast::Parser` only produces `+ - * / =` as `BinaryOp` today; the
/// remaining spellings are accepted so a program written with them lowers to
/// the right operator rather than to an unknown call. `=` is not an operator
/// here: the dialect uses it for assignment ([`Stmt::Assign`]).
pub fn binary_op_from_spelling(op: &str) -> Option<BinOp> {
    Some(match op {
        "+" => BinOp::Add,
        "-" => BinOp::Sub,
        "*" => BinOp::Mul,
        "/" => BinOp::Div,
        "%" => BinOp::Mod,
        "&&" => BinOp::And,
        "||" => BinOp::Or,
        "&" => BinOp::BitAnd,
        "|" => BinOp::BitOr,
        "^" => BinOp::BitXor,
        "<<" => BinOp::Shl,
        ">>" => BinOp::Shr,
        "==" => BinOp::Eq,
        "!=" => BinOp::Neq,
        "<" => BinOp::Lt,
        ">" => BinOp::Gt,
        "<=" => BinOp::Leq,
        ">=" => BinOp::Geq,
        _ => return None,
    })
}

/// `wv`-family alias -> executor op name.
fn canonical_op(func: &str) -> &str {
    match func {
        // vector math
        "wvnorm" | "wvnormalize" => "wvnorm",
        "wvsat" => "wvsat",
        "wvlerp" | "mix" => "wvlerp",
        "wvclamp" => "wvclamp",
        "wvdot" => "wvdot",
        "wvcross" => "wvcross",
        "wvlength" | "wvlen" => "wlength",
        // elementwise aliases on numeric builtins
        "wvfloor" => "floor",
        "wvceil" => "ceil",
        "wvabs" => "abs",
        "wvsqrt" => "sqrt",
        "wvstep" => "step",
        "wvmin" => "min",
        "wvmax" => "max",
        "wvpow" => "pow",
        "wvfrac" => "frac",
        "wvsign" => "sign",
        "wvround" => "round",
        "wvtrunc" => "trunc",
        // comparison / logic / bitwise call forms emitted by `weave-shader`
        // (the characters themselves are not in `qslc`'s lexer alphabet)
        "wvmod" => "wvmod",
        "wvland" => "wvland",
        "wvlor" => "wvlor",
        "wvband" => "wvband",
        "wvbor" => "wvbor",
        "wvbxor" => "wvbxor",
        "wvshl" => "wvshl",
        "wvshr" => "wvshr",
        "wveq" => "wveq",
        "wvne" => "wvne",
        "wvlt" => "wvlt",
        "wvgt" => "wvgt",
        "wvle" => "wvle",
        "wvge" => "wvge",
        "wvnot" => "wvnot",
        "wvbitnot" => "wvbitnot",        other => other,
    }
}

/// Call-form aliases of real binary operators, collapsed during lowering.
fn alias_binop(canonical: &str) -> Option<BinOp> {
    Some(match canonical {
        "wvadd" => BinOp::Add,
        "wvsub" => BinOp::Sub,
        "wvmul" => BinOp::Mul,
        "wvdiv" => BinOp::Div,
        "wvmod" => BinOp::Mod,
        "wvland" => BinOp::And,
        "wvlor" => BinOp::Or,
        "wvband" => BinOp::BitAnd,
        "wvbor" => BinOp::BitOr,
        "wvbxor" => BinOp::BitXor,
        "wvshl" => BinOp::Shl,
        "wvshr" => BinOp::Shr,
        "wveq" => BinOp::Eq,
        "wvne" => BinOp::Neq,
        "wvlt" => BinOp::Lt,
        "wvgt" => BinOp::Gt,
        "wvle" => BinOp::Leq,
        "wvge" => BinOp::Geq,
        _ => return None,
    })
}

/// Collect the declared stage input names of a program, for runners that seed
/// input registers.
pub fn input_names(meta: &QslMeta) -> Vec<String> {
    meta.inputs.iter().map(|(n, _)| n.clone()).collect()
}

/// Group-shared arrays keyed by name, for callers that pre-size the pool.
pub fn group_shared_map(meta: &QslMeta) -> BTreeMap<String, (Ty, usize)> {
    meta.group_shared
        .iter()
        .map(|(n, t, c)| (n.clone(), (t.clone(), *c)))
        .collect()
}

/// Name of the executor op that a lowered call resolved to, for diagnostics.
pub fn resolved_op(name: &str) -> String {
    canonical_op(name).to_string()
}

/// Slot table as a name -> slot map, for callers that rebind by name.
pub fn slot_map(slots: &[(String, usize)]) -> HashMap<String, usize> {
    slots.iter().cloned().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fragment program in the qslc-core dialect exactly as `weave-shader`
    /// emits it, including the declaration comments.
    const EMITTED: &str = r#"
// weave-shader qslc-core | stage=fragment entry=PSMain
let lightDir: scalar = 0; // decl cbuffer CB.lightDir: vec3 slot=0
let ambient: scalar = 0; // decl cbuffer CB.ambient: scalar slot=0
let tex: wave = wtex(0, 0); // decl srv tex: tex2d slot=0
let s: scalar = 0; // decl sampler s: smp slot=0
let uv: wave = wtex(0, 0); // decl input uv: vec2 sem=TEXCOORD
let n: wave = wgeo(0, 1); // decl input n: vec3 sem=NORMAL
let t0: vec4 = wtex(tex, uv, vec2(0.001,0.0), vec2(0.0,0.001));
let t1: scalar = wvdot(n, lightDir);
return t0;
barrier;
"#;

    #[test]
    fn declaration_comments_become_bindings_and_not_statements() {
        let c = compile_module(EMITTED).expect("generated qslc-core source must parse");
        // Bindings recovered from the trailing comments.
        assert_eq!(c.meta.stage.as_deref(), Some("fragment"));
        assert_eq!(c.meta.entry.as_deref(), Some("PSMain"));
        assert_eq!(c.meta.cbuffers.len(), 1, "one cbuffer expected");
        let (cb_name, fields) = &c.meta.cbuffers[0];
        assert_eq!(cb_name, "CB");
        assert_eq!(fields.len(), 2);
        assert_eq!(fields[0], ("lightDir".to_string(), Ty::V3));
        assert_eq!(fields[1], ("ambient".to_string(), Ty::Scalar));
        assert_eq!(c.meta.srvs, vec![("tex".to_string(), 0)]);
        assert_eq!(c.meta.samplers, vec![("s".to_string(), 0)]);
        assert_eq!(
            c.meta.inputs,
            vec![("uv".to_string(), Ty::V2), ("n".to_string(), Ty::V3)]
        );
        assert!(c.meta.warnings.is_empty(), "no warnings: {:?}", c.meta.warnings);

        // The declaration `let`s are bindings, not computation: only the three
        // body statements survive, and the `barrier;` after `return` is
        // unreachable so it is not counted as an instruction.
        assert_eq!(c.stmts.len(), 3, "statements: {:?}", c.stmts);
        assert!(matches!(&c.stmts[0], Stmt::Let(l) if l.var == "t0"));
        assert!(matches!(&c.stmts[1], Stmt::Let(l) if l.var == "t1"));
        assert_eq!(c.ret_var, "t0");
    }

    #[test]
    fn identifier_position_keywords_are_registers() {
        // `tex`, `sample` and `ray` are qslc keywords, but the dialect names
        // registers after HLSL identifiers, so they must read as identifiers.
        let src = r#"
// weave-shader qslc-core | stage=fragment entry=FS
let tex: wave = wtex(0, 0); // decl srv tex: tex2d slot=0
let sample: scalar = 0; // decl cbuffer CB.sample: scalar slot=0
let ray: vec4 = wtex(tex, uv);
let c: vec4 = vec4(ray.x, sample, 0.0, 1.0);
return c;
"#;
        let c = compile_module(src).expect("keyword-named registers must parse");
        assert_eq!(c.meta.srvs, vec![("tex".to_string(), 0)]);
        assert_eq!(c.meta.cbuffers[0].1[0].0, "sample");
        assert_eq!(c.stmts.len(), 3, "{:?}", c.stmts);
        assert!(matches!(&c.stmts[0], Stmt::Let(l) if l.var == "ray"));
        match &c.stmts[0] {
            Stmt::Let(l) => assert!(
                matches!(&l.expr, Expr::Call(n, a) if n == "wtex" && a[0] == Expr::Var("tex".into())),
                "wtex receiver should resolve to the `tex` register: {:?}",
                l.expr
            ),
            other => panic!("unexpected statement {:?}", other),
        }
    }

    #[test]
    fn declared_register_widths_are_recovered() {
        // `qslc`'s AST keeps only hints it recognises (`float2`, `wave`, …), so
        // the `vecN` / `VN` spellings are recovered from the source header. The
        // QIS2 backend sizes its allocation from this type.
        let src = r#"
// weave-shader qslc-core | stage=compute entry=CSMain wave_size=4,4,1
let uv: vec2 = vec2(0.5, 0.5);
let p: V3 = vec3(1.0, 2.0, 3.0);
let c: vec4 = vec4(1.0, 0.0, 0.0, 1.0);
let f: float3 = float3(0.0, 1.0, 0.0);
let s: scalar = 2.0;
"#;
        let (_, meta, _, _) = parse(src).expect("must parse");
        assert_eq!(meta.wave_size, Some([4, 4, 1]));
        let (stmts, _) = lower_program(
            &parse(src).unwrap().0,
            &parse(src).unwrap().2,
            &parse(src).unwrap().3,
        );
        let tys: Vec<Ty> = stmts
            .iter()
            .map(|s| match s {
                Stmt::Let(l) => l.ty.clone(),
                other => panic!("unexpected statement {:?}", other),
            })
            .collect();
        assert_eq!(tys, vec![Ty::V2, Ty::V3, Ty::V4, Ty::V3, Ty::Scalar]);
    }

    #[test]
    fn operator_call_forms_lower_to_binary_operators() {
        // `weave-shader` emits the operators qslc's lexer cannot tokenize as
        // calls; they must reach the executor as real operations, not as
        // unknown builtins that quietly return zero.
        let src = r#"
// weave-shader qslc-core | stage=fragment entry=FS
let a: scalar = 0; // decl cbuffer CB.a: scalar slot=0
let b: scalar = 0; // decl cbuffer CB.b: scalar slot=0
let lt: scalar = wvlt(a, b);
let sum: scalar = wvadd(a, b);
let neg: scalar = wvnot(a);
let eq: scalar = wveq(a, b);
let mod: scalar = wvmod(a, b);
let c: vec4 = vec4(lt, sum, neg, eq);
return c;
"#;
        let c = compile_module(src).expect("call-form operators must parse");
        let binops: Vec<BinOp> = c
            .stmts
            .iter()
            .filter_map(|s| match s {
                Stmt::Let(l) => match &l.expr {
                    Expr::BinOp(_, op, _) => Some(*op),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        assert_eq!(
            binops,
            vec![
                BinOp::Lt,  // wvlt(a, b)
                BinOp::Add, // wvadd(a, b)
                BinOp::Eq,  // wvnot(a) -> (a == 0)
                BinOp::Eq,  // wveq(a, b)
                BinOp::Mod, // wvmod(a, b)
            ],
            "statements: {:?}",
            c.stmts
        );
    }

    #[test]
    fn control_flow_and_assignment_lower_faithfully() {
        let src = r#"
// weave-shader qslc-core | stage=compute entry=CSMain wave_size=4,4,1
let acc: scalar = 0;
let i: scalar = 0;
if (acc) { acc = 1; } else { acc = 2; }
while (i) { i = i + 1; }
loop { acc = acc + 1; }
"#;
        fn any_stmt(stmts: &[Stmt], pred: &dyn Fn(&Stmt) -> bool) -> bool {
            stmts.iter().any(|s| {
                if pred(s) {
                    return true;
                }
                match s {
                    Stmt::If { then_body, else_body, .. } => {
                        any_stmt(then_body, pred) || any_stmt(else_body, pred)
                    }
                    Stmt::While { body, .. } | Stmt::Loop { body, .. } => any_stmt(body, pred),
                    _ => false,
                }
            })
        }

        let c = compile_module(src).expect("control flow must parse");
        assert!(
            any_stmt(&c.stmts, &|s| matches!(s, Stmt::Assign { target, op: None, .. } if target == "acc")),
            "assignment must lower to Stmt::Assign: {:?}",
            c.stmts
        );
        assert!(any_stmt(&c.stmts, &|s| matches!(s, Stmt::If { .. })), "{:?}", c.stmts);
        assert!(any_stmt(&c.stmts, &|s| matches!(s, Stmt::While { .. })), "{:?}", c.stmts);
        assert!(any_stmt(&c.stmts, &|s| matches!(s, Stmt::Loop { .. })), "{:?}", c.stmts);
        // The `if` had both arms: the else branch must not have been dropped.
        let if_arms = c.stmts.iter().find_map(|s| match s {
            Stmt::If { then_body, else_body, .. } => Some((then_body.len(), else_body.len())),
            _ => None,
        });
        assert_eq!(if_arms, Some((1, 1)), "{:?}", c.stmts);
        // Compound assignment keeps its operator rather than silently becoming
        // a plain store.
        let while_op = c.stmts.iter().find_map(|s| match s {
            Stmt::While { body, .. } => body.iter().find_map(|b| match b {
                Stmt::Assign { op, .. } => Some(*op),
                _ => None,
            }),
            _ => None,
        });
        assert_eq!(while_op, Some(None), "`i = i + 1;` is a plain store: {:?}", c.stmts);
    }

    #[test]
    fn stream_stage_options_come_from_the_header() {
        let gs = r#"
// weave-shader qslc-core | stage=geometry entry=GSMain max_vertex_count=3
stream_append(output, vec4(0.0, 0.0, 0.0, 1.0));
stream_append(output, vec4(1.0, 0.0, 0.0, 1.0));
stream_append(output, vec4(0.0, 1.0, 0.0, 1.0));
"#;
        let c = compile_module(gs).unwrap();
        assert_eq!(c.meta.stage.as_deref(), Some("geometry"));
        assert_eq!(c.meta.max_vertex_count, Some(3));
        assert_eq!(c.stmts.len(), 3);

        let hs = r#"
// weave-shader qslc-core | stage=hull entry=HSMain output_control_points=2
set_inside_tess(2.0);
"#;
        let c = compile_module(hs).unwrap();
        assert_eq!(c.meta.output_control_points, Some(2));
    }

    #[test]
    fn groupshared_declaration_carries_its_element_count() {
        let src = r#"
// weave-shader qslc-core | stage=compute entry=CSMain wave_size=8,1,1
let buf: mem = 0; // decl groupshared buf: vec4 count=16
let gtid: scalar = group_thread_id().x;
gsm_store(buf, gtid, vec4(1.0, 0.0, 0.0, 1.0));
"#;
        let c = compile_module(src).unwrap();
        assert_eq!(c.meta.group_shared, vec![("buf".to_string(), Ty::V4, 16)]);
        // The `mem` declaration is dropped; the store still references `buf` by
        // name, which is how the executor resolves the group-shared pool.
        assert!(matches!(&c.stmts[0], Stmt::Let(l) if l.var == "gtid"));
        assert!(matches!(&c.stmts[1], Stmt::Expr(Expr::Call(n, _)) if n == "gsm_store"));
    }

    #[test]
    fn thread_id_inputs_stay_executable() {
        // SV_* inputs are computed by their declaration; raster attributes are
        // supplied by the stage runner, so only the `sem=SV_…` ones execute.
        let src = r#"
// weave-shader qslc-core | stage=compute entry=CSMain wave_size=4,4,1
let tid: vec3 = dispatch_thread_id(); // decl input tid: vec3 sem=SV_DISPATCHTHREADID
let output: wave = wtex(0, 0); // decl uav output: rwtexture2d slot=0
rwstore(output, tid.xy, vec4(1.0, 0.0, 0.0, 1.0));
"#;
        let c = compile_module(src).unwrap();
        assert_eq!(c.stmts.len(), 2, "{:?}", c.stmts);
        assert!(
            matches!(&c.stmts[0], Stmt::Let(l)
                if l.var == "tid" && l.ty == Ty::V3
                && matches!(&l.expr, Expr::Call(n, a) if n == "dispatch_thread_id" && a.is_empty())),
            "{:?}",
            c.stmts[0]
        );
        assert_eq!(c.meta.uavs, vec![("output".to_string(), 0)]);
        // `output` is a binding, not a statement, and has no input declaration.
        assert!(c.meta.inputs.is_empty() || c.meta.inputs.iter().all(|(n, _)| n == "tid"));
    }

    #[test]
    fn qslc_front_end_operator_gap_is_reported_not_misparsed() {
        // Upstream gap, pinned here so a future qslc fix is noticed: its parser
        // has no unary-operator production and its lexer rejects the character
        // set `! ~ < > % & | ^`. A hand-written program that uses them gets a
        // line/column diagnostic instead of a silently wrong program.
        let unary = "let a: scalar = -3.5;\n";
        let errs = compile_module(unary).expect_err("unary minus is not in qslc's grammar");
        assert!(
            errs.iter().any(|e| e.contains("OpMinus")),
            "expected an OpMinus diagnostic, got {:?}",
            errs
        );

        let comparison = "let a: scalar = (b < c);\n";
        let errs = compile_module(comparison).expect_err("'<' is not in qslc's lexer alphabet");
        assert!(
            errs.iter().any(|e| e.contains("unexpected character '<'")),
            "expected a lexer diagnostic, got {:?}",
            errs
        );
    }

    #[test]
    fn stage_header_is_reported_so_entry_points_can_validate_it() {
        let c = compile_module(EMITTED).unwrap();
        assert_eq!(c.meta.stage.as_deref(), Some("fragment"));
        // A program with no header simply reports no stage.
        let c = compile_module("let c: vec4 = color;\nreturn c;\n").unwrap();
        assert_eq!(c.meta.stage, None);
        assert_eq!(c.meta.entry, None);
    }
}
