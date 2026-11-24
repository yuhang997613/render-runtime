use crate::types::*;
use crate::hlsl_lexer::{HlslToken, HlslTokenKind};
use crate::ShaderError;

#[derive(Debug, Clone)]
pub struct HlslAST {
    pub structs: Vec<StructDecl>,
    pub cbuffers: Vec<CbufferDecl>,
    pub wave_buffers: Vec<WaveBufferDecl>,
    pub global_resources: Vec<ResourceDecl>,
    pub groupshared: Vec<VarDecl>,
    pub functions: Vec<FunctionDecl>,
    pub entry_points: Vec<EntryPoint>,
}

#[derive(Debug, Clone)]
pub struct StructDecl {
    pub name: String,
    pub members: Vec<StructMember>,
}

#[derive(Debug, Clone)]
pub struct StructMember {
    pub name: String,
    pub ty: TypeRef,
    pub semantics: Vec<SemanticBinding>,
}

#[derive(Debug, Clone)]
pub struct CbufferDecl {
    pub name: String,
    pub slot: u32,
    pub members: Vec<CbufferMember>,
}

#[derive(Debug, Clone)]
pub struct CbufferMember {
    pub name: String,
    pub ty: TypeRef,
    pub offset: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct WaveBufferDecl {
    pub name: String,
    pub slot: u32,
    pub members: Vec<CbufferMember>,
}

#[derive(Debug, Clone)]
pub struct ResourceDecl {
    pub name: String,
    pub ty: TypeRef,
    pub slot: u32,
    pub space: u32,
}

#[derive(Debug, Clone)]
pub struct FunctionDecl {
    pub name: String,
    pub return_type: TypeRef,
    pub params: Vec<ParamDecl>,
    pub body: Vec<Stmt>,
    pub is_entry: bool,
    pub stage: Option<ShaderStage>,
    pub attributes: Vec<Attribute>,
}

#[derive(Debug, Clone)]
pub struct ParamDecl {
    pub name: String,
    pub ty: TypeRef,
    pub is_in: bool,
    pub is_out: bool,
    pub is_inout: bool,
    pub semantics: Vec<SemanticBinding>,
    pub interpolation: InterpMod,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InterpMod {
    Linear,
    NoPerspective,
    Centroid,
    NoInterpolation,
    Sample,
}

#[derive(Debug, Clone)]
pub struct TypeRef {
    pub raw_type: RawType,
    pub is_array: bool,
    pub array_size: Option<u32>,
}

#[derive(Debug, Clone)]
pub enum RawType {
    Simple(ScalarType),
    Vector(ScalarType, VectorSize),
    Matrix(ScalarType, MatrixSize),
    Struct(String),
    Texture(TextureDim),
    Sampler,
    SamplerCmp,
    Uav(TextureDim),
    StructuredBuf(String, bool),
    ByteAddressBuf(bool),
    RayAs,
    Ray,
    RayPayloadType,
    WaveTensor,
    SphereVec,
    WaveSampler,
    WaveAttentionType,
    Void,
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Block(Vec<Stmt>),
    Return(Option<Expr>),
    If(Expr, Box<Stmt>, Option<Box<Stmt>>),
    For(Option<Expr>, Option<Expr>, Option<Expr>, Box<Stmt>),
    While(Expr, Box<Stmt>),
    DoWhile(Expr, Box<Stmt>),
    VarDecl(VarDecl),
    Assign(Expr, AssignOp, Expr),
    ExprStmt(Expr),
    Discard,
    Break,
    Continue,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AssignOp {
    Eq,
    AddEq,
    SubEq,
    MulEq,
    DivEq,
}

#[derive(Debug, Clone)]
pub struct VarDecl {
    pub name: String,
    pub ty: TypeRef,
    pub init: Option<Expr>,
    pub semantics: Vec<SemanticBinding>,
    pub is_groupshared: bool,
}

#[derive(Debug, Clone)]
pub enum Expr {
    IntLit(i64),
    FloatLit(f64),
    BoolLit(bool),
    Ident(String),
    Member(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    Call(Option<Box<Expr>>, String, Vec<Expr>),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinaryOp, Box<Expr>, Box<Expr>),
    Cast(TypeRef, Box<Expr>),
    Swizzle(Box<Expr>, String),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Construct(TypeRef, Vec<Expr>),
    WaveMul(Box<Expr>, Box<Expr>),
    WaveAdd(Box<Expr>, Box<Expr>),
    WaveAttn(Box<Expr>, Box<Expr>, Box<Expr>),
    WaveConv(Box<Expr>, Box<Expr>, Box<Expr>),
    WaveNorm(Box<Expr>),
    WaveSample(Box<Expr>, Box<Expr>),
    WaveLerp(Box<Expr>, Box<Expr>, Box<Expr>),
    SphereEmbed(Box<Expr>),
    BayesianConfidence(Box<Expr>, Box<Expr>, Box<Expr>),
    WaveRead(Box<Expr>, Box<Expr>),
    WaveWrite(Box<Expr>, Box<Expr>, Box<Expr>),
    // Graphics fixed-function intrinsics
    Tex2DCall(Box<Expr>, Box<Expr>, Option<Box<Expr>>, Option<Box<Expr>>),
    TexCubeCall(Box<Expr>, Box<Expr>),
    Tex3DCall(Box<Expr>, Box<Expr>, Box<Expr>),
    RtTraceCall(Box<Expr>, Box<Expr>, Box<Expr>, Box<Expr>, Box<Expr>),
    DdxCall(Box<Expr>),
    DdyCall(Box<Expr>),
    FwidthCall(Box<Expr>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UnaryOp {
    Neg,
    Not,
    BitNot,
    PreInc,
    PostInc,
    PreDec,
    PostDec,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    And,
    Or,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Neq,
    Lt,
    Gt,
    Leq,
    Geq,
}

#[derive(Debug, Clone)]
pub struct SemanticBinding {
    pub semantic: Semantic,
    pub index: u8,
}

#[derive(Debug, Clone)]
pub struct Attribute {
    pub name: String,
    pub args: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct EntryPoint {
    pub name: String,
    pub stage: ShaderStage,
    pub thread_group: Option<[u32; 3]>,
}

pub struct HlslParser {
    tokens: Vec<HlslToken>,
    pos: usize,
}

impl HlslParser {
    pub fn new(tokens: Vec<HlslToken>) -> Self {
        HlslParser { tokens, pos: 0 }
    }

    pub fn parse(&mut self) -> Result<HlslAST, ShaderError> {
        let mut ast = HlslAST {
            structs: Vec::new(),
            cbuffers: Vec::new(),
            wave_buffers: Vec::new(),
            global_resources: Vec::new(),
            groupshared: Vec::new(),
            functions: Vec::new(),
            entry_points: Vec::new(),
        };

        while !self.at_end() {
            self.skip_comments();
            if self.at_end() { break; }

            let has_attrs = self.check(&HlslTokenKind::LBracket) || self.check_wave_attr();

            if !has_attrs && self.check(&HlslTokenKind::Struct) {
                let s = self.parse_struct()?;
                ast.structs.push(s);
            } else if !has_attrs && self.check(&HlslTokenKind::Cbuffer) {
                let cb = self.parse_cbuffer()?;
                ast.cbuffers.push(cb);
            } else if !has_attrs && self.check(&HlslTokenKind::WaveBuffer) {
                let wb = self.parse_wave_buffer()?;
                ast.wave_buffers.push(wb);
            } else if !has_attrs && self.is_resource_type() {
                let res = self.parse_global_resource()?;
                ast.global_resources.push(res);
            } else if !has_attrs && self.check(&HlslTokenKind::GroupShared) {
                let decl = self.parse_groupshared_decl()?;
                ast.groupshared.push(decl);
            } else {
                let attrs = self.parse_attributes();
                let ty = self.parse_type()?;
                let name = self.expect_ident()?;

                if self.check(&HlslTokenKind::LParen) {
                    let func = self.parse_function(ty, name, attrs)?;
                    if func.is_entry {
                        if let Some(stage) = func.stage {
                            ast.entry_points.push(EntryPoint {
                                name: func.name.clone(),
                                stage,
                                thread_group: None,
                            });
                        }
                    }
                    ast.functions.push(func);
                } else {
                    self.skip_semicolon();
                }
            }
        }

        Ok(ast)
    }

    fn skip_comments(&mut self) {
        while self.pos < self.tokens.len() {
            match &self.tokens[self.pos].kind {
                HlslTokenKind::Comment => { self.pos += 1; }
                _ => break,
            }
        }
    }

    fn at_end(&self) -> bool {
        self.pos >= self.tokens.len() || matches!(self.tokens[self.pos].kind, HlslTokenKind::Eof)
    }

    fn peek(&self) -> &HlslToken {
        &self.tokens[self.pos]
    }

    fn advance(&mut self) -> &HlslToken {
        let tok = &self.tokens[self.pos];
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        tok
    }

    fn check(&self, kind: &HlslTokenKind) -> bool {
        if self.at_end() { return false; }
        std::mem::discriminant(&self.tokens[self.pos].kind) == std::mem::discriminant(kind)
    }

    fn expect(&mut self, kind: HlslTokenKind) -> Result<(), ShaderError> {
        if self.at_end() {
            return Err(ShaderError::Parse("Unexpected end of file".to_string()));
        }
        let actual = &self.tokens[self.pos].kind;
        if std::mem::discriminant(actual) == std::mem::discriminant(&kind) {
            self.advance();
            Ok(())
        } else {
            Err(ShaderError::Parse(format!(
                "Expected token, got {:?} at line {}",
                actual, self.tokens[self.pos].line
            )))
        }
    }

    fn expect_ident(&mut self) -> Result<String, ShaderError> {
        if self.at_end() {
            return Err(ShaderError::Parse("Unexpected end of file".to_string()));
        }
        match &self.tokens[self.pos].kind {
            HlslTokenKind::Ident(name) => {
                let n = name.clone();
                self.advance();
                Ok(n)
            }
            _ => Err(ShaderError::Parse(format!(
                "Expected identifier at line {}", self.tokens[self.pos].line
            )))
        }
    }

    fn parse_method_name(&mut self) -> Result<String, ShaderError> {
        if self.at_end() {
            return Err(ShaderError::Parse("Unexpected end of file".to_string()));
        }
        let tok = self.peek().clone();
        match &tok.kind {
            HlslTokenKind::Ident(name) => {
                let n = name.clone();
                self.advance();
                Ok(n)
            }
            HlslTokenKind::InterlockedAdd => { self.advance(); Ok("InterlockedAdd".to_string()) }
            HlslTokenKind::InterlockedMin => { self.advance(); Ok("InterlockedMin".to_string()) }
            HlslTokenKind::InterlockedMax => { self.advance(); Ok("InterlockedMax".to_string()) }
            HlslTokenKind::InterlockedAnd => { self.advance(); Ok("InterlockedAnd".to_string()) }
            HlslTokenKind::InterlockedOr => { self.advance(); Ok("InterlockedOr".to_string()) }
            HlslTokenKind::InterlockedXor => { self.advance(); Ok("InterlockedXor".to_string()) }
            HlslTokenKind::InterlockedExchange => { self.advance(); Ok("InterlockedExchange".to_string()) }
            HlslTokenKind::SampleCmp => { self.advance(); Ok("SampleCmp".to_string()) }
            HlslTokenKind::Gather => { self.advance(); Ok("Gather".to_string()) }
            _ => Err(ShaderError::Parse(format!(
                "Expected method name at line {}", tok.line
            )))
        }
    }

    fn skip_semicolon(&mut self) {
        self.skip_comments();
        if self.check(&HlslTokenKind::Semicolon) {
            self.advance();
        }
    }

    fn parse_attributes(&mut self) -> Vec<Attribute> {
        let mut attrs = Vec::new();
        while self.check(&HlslTokenKind::LBracket) || self.check_wave_attr() {
            if self.check(&HlslTokenKind::LBracket) {
                self.advance();
                if let Some(name) = self.parse_attr_name() {
                    let mut args = Vec::new();
                    if self.check(&HlslTokenKind::LParen) {
                        self.advance();
                        while !self.check(&HlslTokenKind::RParen) && !self.at_end() {
                            if let HlslTokenKind::IntLit(v) = self.peek().kind {
                                args.push(v.to_string());
                                self.advance();
                            } else if let HlslTokenKind::Ident(s) = &self.peek().kind {
                                args.push(s.clone());
                                self.advance();
                            } else {
                                self.advance();
                            }
                            if self.check(&HlslTokenKind::Comma) {
                                self.advance();
                            }
                        }
                        self.advance();
                    }
                    attrs.push(Attribute { name, args });
                }
                if self.check(&HlslTokenKind::RBracket) {
                    self.advance();
                }
            } else if self.check(&HlslTokenKind::Wave) || self.check(&HlslTokenKind::Waveshader) {
                let name = if self.check(&HlslTokenKind::Waveshader) {
                    self.advance();
                    "waveshader".to_string()
                } else {
                    self.advance();
                    "wave".to_string()
                };
                attrs.push(Attribute { name, args: Vec::new() });
            } else {
                break;
            }
        }
        attrs
    }

    fn check_wave_attr(&self) -> bool {
        self.check(&HlslTokenKind::Wave) || self.check(&HlslTokenKind::Waveshader)
    }

    fn parse_attr_name(&mut self) -> Option<String> {
        if let Ok(name) = self.expect_ident() {
            return Some(name);
        }
        if self.check(&HlslTokenKind::Numthreads) {
            self.advance();
            return Some("numthreads".to_string());
        }
        if self.check(&HlslTokenKind::Raytracing) {
            self.advance();
            return Some("raytracing".to_string());
        }
        if self.check(&HlslTokenKind::Hull) {
            self.advance();
            return Some("hull".to_string());
        }
        if self.check(&HlslTokenKind::Domain) {
            self.advance();
            return Some("domain".to_string());
        }
        if self.check(&HlslTokenKind::OutputControlPoints) {
            self.advance();
            return Some("output_control_points".to_string());
        }
        None
    }

    fn is_resource_type(&self) -> bool {
        matches!(
            self.peek().kind,
            HlslTokenKind::Texture1D | HlslTokenKind::Texture2D | HlslTokenKind::Texture3D |
            HlslTokenKind::TextureCube | HlslTokenKind::SamplerState | HlslTokenKind::SamplerComparisonState |
            HlslTokenKind::RWTexture2D | HlslTokenKind::RWStructuredBuffer | HlslTokenKind::StructuredBuffer |
            HlslTokenKind::ByteAddressBuffer | HlslTokenKind::RWByteAddressBuffer |
            HlslTokenKind::RaytracingAccelerationStructure |
            HlslTokenKind::WaveTensor | HlslTokenKind::WaveSampler
        )
    }

    fn parse_struct(&mut self) -> Result<StructDecl, ShaderError> {
        self.advance();
        let name = self.expect_ident()?;
        self.expect(HlslTokenKind::LBrace)?;
        let mut members = Vec::new();
        while !self.check(&HlslTokenKind::RBrace) && !self.at_end() {
            self.skip_comments();
            if self.check(&HlslTokenKind::RBrace) { break; }
            let ty = self.parse_type()?;
            let mname = self.expect_ident()?;
            let semantics = self.parse_semantics();
            members.push(StructMember { name: mname, ty, semantics });
            self.skip_semicolon();
        }
        self.expect(HlslTokenKind::RBrace)?;
        self.skip_semicolon();
        Ok(StructDecl { name, members })
    }

    fn parse_cbuffer(&mut self) -> Result<CbufferDecl, ShaderError> {
        self.advance();
        let name = self.expect_ident()?;
        let mut slot = 0;
        if self.check(&HlslTokenKind::Colon) {
            self.advance();
            self.parse_register_slot(&mut slot, &['b']);
        }
        self.expect(HlslTokenKind::LBrace)?;
        let mut members = Vec::new();
        while !self.check(&HlslTokenKind::RBrace) && !self.at_end() {
            self.skip_comments();
            if self.check(&HlslTokenKind::RBrace) { break; }
            let ty = self.parse_type()?;
            let mname = self.expect_ident()?;
            members.push(CbufferMember { name: mname, ty, offset: None });
            self.skip_semicolon();
        }
        self.expect(HlslTokenKind::RBrace)?;
        self.skip_semicolon();
        Ok(CbufferDecl { name, slot, members })
    }

    fn parse_wave_buffer(&mut self) -> Result<WaveBufferDecl, ShaderError> {
        self.advance();
        let name = self.expect_ident()?;
        let mut slot = 0;
        if self.check(&HlslTokenKind::Colon) {
            self.advance();
            self.parse_register_slot(&mut slot, &['w']);
        }
        self.expect(HlslTokenKind::LBrace)?;
        let mut members = Vec::new();
        while !self.check(&HlslTokenKind::RBrace) && !self.at_end() {
            self.skip_comments();
            if self.check(&HlslTokenKind::RBrace) { break; }
            let ty = self.parse_type()?;
            let mname = self.expect_ident()?;
            members.push(CbufferMember { name: mname, ty, offset: None });
            self.skip_semicolon();
        }
        self.expect(HlslTokenKind::RBrace)?;
        self.skip_semicolon();
        Ok(WaveBufferDecl { name, slot, members })
    }

    fn parse_groupshared_decl(&mut self) -> Result<VarDecl, ShaderError> {
        self.advance(); // groupshared
        let mut ty = self.parse_type()?;
        let name = self.expect_ident()?;
        // groupshared float gs[16];
        if self.check(&HlslTokenKind::LBracket) {
            self.advance();
            if let HlslTokenKind::IntLit(n) = self.peek().kind {
                ty.is_array = true;
                ty.array_size = Some(n as u32);
                self.advance();
            }
            self.expect(HlslTokenKind::RBracket)?;
        }
        self.skip_semicolon();
        Ok(VarDecl { name, ty, init: None, semantics: Vec::new(), is_groupshared: true })
    }

    fn parse_register_slot(&mut self, slot: &mut u32, prefixes: &[char]) {
        if let HlslTokenKind::Ident(reg) = &self.peek().kind.clone() {
            if reg.starts_with("register") {
                self.advance();
                if self.check(&HlslTokenKind::LParen) {
                    self.advance();
                    if let HlslTokenKind::Ident(s) = &self.peek().kind {
                        let s = s.clone();
                        self.advance();
                        for prefix in prefixes {
                            let prefix_str = prefix.to_string();
                            if let Some(num) = s.strip_prefix(&prefix_str) {
                                *slot = num.parse().unwrap_or(0);
                                break;
                            }
                        }
                    }
                    while !self.check(&HlslTokenKind::RParen) && !self.at_end() {
                        self.advance();
                    }
                    if self.check(&HlslTokenKind::RParen) { self.advance(); }
                }
            }
        }
    }

    fn parse_global_resource(&mut self) -> Result<ResourceDecl, ShaderError> {
        let ty = self.parse_type()?;
        let name = self.expect_ident()?;
        let mut slot = 0;
        let mut space = 0;
        if self.check(&HlslTokenKind::Colon) {
            self.advance();
            self.parse_register(&mut slot, &mut space);
        }
        self.skip_semicolon();
        Ok(ResourceDecl { name, ty, slot, space })
    }

    fn parse_register(&mut self, slot: &mut u32, space: &mut u32) {
        if let HlslTokenKind::Ident(reg) = &self.peek().kind.clone() {
            if reg.starts_with("register") {
                self.advance();
                if self.check(&HlslTokenKind::LParen) {
                    self.advance();
                    if let HlslTokenKind::Ident(s) = &self.peek().kind {
                        let s = s.clone();
                        self.advance();
                        for prefix in &["t", "s", "u", "b", "w"] {
                            if let Some(num) = s.strip_prefix(prefix) {
                                *slot = num.parse().unwrap_or(0);
                                break;
                            }
                        }
                    }
                    while !self.check(&HlslTokenKind::RParen) && !self.at_end() {
                        if let HlslTokenKind::Ident(sp) = &self.peek().kind.clone() {
                            if sp.starts_with("space") {
                                self.advance();
                                if self.check(&HlslTokenKind::Equal) {
                                    self.advance();
                                    if let HlslTokenKind::IntLit(v) = self.peek().kind {
                                        *space = v as u32;
                                        self.advance();
                                    }
                                }
                                continue;
                            }
                        }
                        self.advance();
                    }
                    if self.check(&HlslTokenKind::RParen) { self.advance(); }
                }
            }
        }
    }

    fn parse_semantics(&mut self) -> Vec<SemanticBinding> {
        let mut sem = Vec::new();
        if self.check(&HlslTokenKind::Colon) {
            self.advance();
            let semantic = self.parse_semantic_token();
            let index = 0;
            if self.check(&HlslTokenKind::IntLit(index)) {}
            sem.push(SemanticBinding { semantic, index: index as u8 });
        }
        sem
    }

    fn parse_semantic_token(&mut self) -> Semantic {
        match &self.peek().kind {
            HlslTokenKind::SvPosition => { self.advance(); Semantic::Position }
            HlslTokenKind::SvNormal => { self.advance(); Semantic::Normal }
            HlslTokenKind::SvTexCoord => { self.advance(); Semantic::TexCoord }
            HlslTokenKind::SvVertexId => { self.advance(); Semantic::VertexId }
            HlslTokenKind::SvInstanceId => { self.advance(); Semantic::InstanceId }
            HlslTokenKind::SvPrimitiveId => { self.advance(); Semantic::PrimitiveId }
            HlslTokenKind::SvDispatchThreadId => { self.advance(); Semantic::DispatchThreadId }
            HlslTokenKind::SvGroupId => { self.advance(); Semantic::GroupId }
            HlslTokenKind::SvGroupThreadId => { self.advance(); Semantic::GroupThreadId }
            HlslTokenKind::SvTarget => { self.advance(); Semantic::Custom("SV_Target".to_string()) }
            HlslTokenKind::SvDepth => { self.advance(); Semantic::Custom("SV_Depth".to_string()) }
            HlslTokenKind::Ident(s) => {
                let name = s.clone();
                self.advance();
                Semantic::Custom(name)
            }
            _ => { self.advance(); Semantic::Custom("unknown".to_string()) }
        }
    }

    fn parse_type(&mut self) -> Result<TypeRef, ShaderError> {
        let tok = self.peek().clone();
        let raw = match &tok.kind {
            HlslTokenKind::Float => { self.advance(); RawType::Simple(ScalarType::Float) }
            HlslTokenKind::Float2 => { self.advance(); RawType::Vector(ScalarType::Float, VectorSize::Vec2) }
            HlslTokenKind::Float3 => { self.advance(); RawType::Vector(ScalarType::Float, VectorSize::Vec3) }
            HlslTokenKind::Float4 => { self.advance(); RawType::Vector(ScalarType::Float, VectorSize::Vec4) }
            HlslTokenKind::Float2x2 => { self.advance(); RawType::Matrix(ScalarType::Float, MatrixSize::Mat2x2) }
            HlslTokenKind::Float3x3 => { self.advance(); RawType::Matrix(ScalarType::Float, MatrixSize::Mat3x3) }
            HlslTokenKind::Float4x4 => { self.advance(); RawType::Matrix(ScalarType::Float, MatrixSize::Mat4x4) }
            HlslTokenKind::Float3x4 => { self.advance(); RawType::Matrix(ScalarType::Float, MatrixSize::Mat3x4) }
            HlslTokenKind::Float4x3 => { self.advance(); RawType::Matrix(ScalarType::Float, MatrixSize::Mat4x3) }
            HlslTokenKind::Int => { self.advance(); RawType::Simple(ScalarType::Int) }
            HlslTokenKind::Int2 => { self.advance(); RawType::Vector(ScalarType::Int, VectorSize::Vec2) }
            HlslTokenKind::Int3 => { self.advance(); RawType::Vector(ScalarType::Int, VectorSize::Vec3) }
            HlslTokenKind::Int4 => { self.advance(); RawType::Vector(ScalarType::Int, VectorSize::Vec4) }
            HlslTokenKind::Int2x2 => { self.advance(); RawType::Matrix(ScalarType::Int, MatrixSize::Mat2x2) }
            HlslTokenKind::Int3x3 => { self.advance(); RawType::Matrix(ScalarType::Int, MatrixSize::Mat3x3) }
            HlslTokenKind::Int4x4 => { self.advance(); RawType::Matrix(ScalarType::Int, MatrixSize::Mat4x4) }
            HlslTokenKind::Int3x4 => { self.advance(); RawType::Matrix(ScalarType::Int, MatrixSize::Mat3x4) }
            HlslTokenKind::Int4x3 => { self.advance(); RawType::Matrix(ScalarType::Int, MatrixSize::Mat4x3) }
            HlslTokenKind::Uint => { self.advance(); RawType::Simple(ScalarType::Uint) }
            HlslTokenKind::Uint2 => { self.advance(); RawType::Vector(ScalarType::Uint, VectorSize::Vec2) }
            HlslTokenKind::Uint3 => { self.advance(); RawType::Vector(ScalarType::Uint, VectorSize::Vec3) }
            HlslTokenKind::Uint4 => { self.advance(); RawType::Vector(ScalarType::Uint, VectorSize::Vec4) }
            HlslTokenKind::Uint2x2 => { self.advance(); RawType::Matrix(ScalarType::Uint, MatrixSize::Mat2x2) }
            HlslTokenKind::Uint3x3 => { self.advance(); RawType::Matrix(ScalarType::Uint, MatrixSize::Mat3x3) }
            HlslTokenKind::Uint4x4 => { self.advance(); RawType::Matrix(ScalarType::Uint, MatrixSize::Mat4x4) }
            HlslTokenKind::Uint3x4 => { self.advance(); RawType::Matrix(ScalarType::Uint, MatrixSize::Mat3x4) }
            HlslTokenKind::Uint4x3 => { self.advance(); RawType::Matrix(ScalarType::Uint, MatrixSize::Mat4x3) }
            HlslTokenKind::Bool => { self.advance(); RawType::Simple(ScalarType::Bool) }
            HlslTokenKind::Half => { self.advance(); RawType::Simple(ScalarType::Half) }
            HlslTokenKind::Double => { self.advance(); RawType::Simple(ScalarType::Double) }
            HlslTokenKind::Void => { self.advance(); RawType::Void }
            HlslTokenKind::WaveTensor => { self.advance(); RawType::WaveTensor }
            HlslTokenKind::SphereVec => { self.advance(); RawType::SphereVec }
            HlslTokenKind::WaveSampler => { self.advance(); RawType::WaveSampler }
            HlslTokenKind::WaveAttention => { self.advance(); RawType::WaveAttentionType }
            HlslTokenKind::Texture1D => { self.advance(); RawType::Texture(TextureDim::Dim1D) }
            HlslTokenKind::Texture2D => { self.advance(); RawType::Texture(TextureDim::Dim2D) }
            HlslTokenKind::Texture3D => { self.advance(); RawType::Texture(TextureDim::Dim3D) }
            HlslTokenKind::TextureCube => { self.advance(); RawType::Texture(TextureDim::DimCube) }
            HlslTokenKind::SamplerState => { self.advance(); RawType::Sampler } 
            HlslTokenKind::SamplerComparisonState => { self.advance(); RawType::SamplerCmp }
            HlslTokenKind::RWTexture2D => {
                self.advance();
                // Optionally consume template argument: RWTexture2D<float4>
                if self.check(&HlslTokenKind::Less) {
                    self.advance();
                    while !self.check(&HlslTokenKind::Greater) && !self.at_end() { self.advance(); }
                    if self.check(&HlslTokenKind::Greater) { self.advance(); }
                }
                RawType::Uav(TextureDim::Dim2D)
            }
            HlslTokenKind::StructuredBuffer => {
                self.advance();
                let inner = if self.check(&HlslTokenKind::Less) {
                    self.advance();
                    let ty = self.parse_type()?;
                    if self.check(&HlslTokenKind::Greater) { self.advance(); }
                    format!("{:?}", ty.raw_type)
                } else {
                    String::new()
                };
                RawType::StructuredBuf(inner, false)
            }
            HlslTokenKind::RWStructuredBuffer => {
                self.advance();
                let inner = if self.check(&HlslTokenKind::Less) {
                    self.advance();
                    let ty = self.parse_type()?;
                    if self.check(&HlslTokenKind::Greater) { self.advance(); }
                    format!("{:?}", ty.raw_type)
                } else {
                    String::new()
                };
                RawType::StructuredBuf(inner, true)
            }
            HlslTokenKind::ByteAddressBuffer => {
                self.advance();
                RawType::ByteAddressBuf(false)
            }
            HlslTokenKind::RWByteAddressBuffer => {
                self.advance();
                RawType::ByteAddressBuf(true)
            }
            HlslTokenKind::Ident(name) => {
                let n = name.clone();
                self.advance();
                if self.check(&HlslTokenKind::Less) {
                    while !self.check(&HlslTokenKind::Greater) && !self.at_end() { self.advance(); }
                    self.advance();
                }
                RawType::Struct(n)
            }
            _ => return Err(ShaderError::Parse(format!("Unknown type at line {}", tok.line)))
        };

        let mut is_array = false;
        let mut array_size = None;
        if self.check(&HlslTokenKind::LBracket) {
            self.advance();
            is_array = true;
            if let HlslTokenKind::IntLit(n) = self.peek().kind {
                array_size = Some(n as u32);
                self.advance();
            }
            self.expect(HlslTokenKind::RBracket)?;
        }

        Ok(TypeRef { raw_type: raw, is_array, array_size })
    }

    fn parse_function(&mut self, return_type: TypeRef, name: String, attrs: Vec<Attribute>) -> Result<FunctionDecl, ShaderError> {
        self.expect(HlslTokenKind::LParen)?;
        let mut params = Vec::new();
        while !self.check(&HlslTokenKind::RParen) && !self.at_end() {
            self.skip_comments();
            if self.check(&HlslTokenKind::RParen) { break; }

            let mut is_in = false;
            let mut is_out = false;
            let mut is_inout = false;
            let interp = InterpMod::Linear;

            if let HlslTokenKind::Ident(dir) = &self.peek().kind.clone() {
                match dir.as_str() {
                    "in" => { is_in = true; self.advance(); }
                    "out" => { is_out = true; self.advance(); }
                    "inout" => { is_inout = true; self.advance(); }
                    _ => {}
                }
            }

            // Skip geometry input primitive qualifiers (point/line/triangle/...)
            if let HlslTokenKind::Ident(q) = &self.peek().kind.clone() {
                if matches!(q.as_str(), "point" | "line" | "triangle" | "lineadj" | "triangleadj") {
                    self.advance();
                }
            }

            let mut pty = self.parse_type()?;
            let pname = self.expect_ident().unwrap_or_default();

            // Parse optional array suffix on parameter: float4 input[3]
            if self.check(&HlslTokenKind::LBracket) {
                self.advance();
                if let HlslTokenKind::IntLit(n) = self.peek().kind {
                    pty.is_array = true;
                    pty.array_size = Some(n as u32);
                    self.advance();
                }
                self.expect(HlslTokenKind::RBracket)?;
            }

            let sem = self.parse_semantics();
            params.push(ParamDecl {
                name: pname, ty: pty, is_in, is_out, is_inout,
                semantics: sem, interpolation: interp,
            });
            if self.check(&HlslTokenKind::Comma) { self.advance(); }
        }
        self.expect(HlslTokenKind::RParen)?;

        let semantics = self.parse_semantics();
        let mut is_entry = false;
        let mut stage = None;
        let mut _thread_group = None;

        for attr in &attrs {
            if attr.name == "waveshader" || attr.name == "wave" {
                is_entry = true;
                stage = Some(ShaderStage::Wave);
            }
            if attr.name == "numthreads" && attr.args.len() >= 3 {
                let x = attr.args[0].parse().unwrap_or(1);
                let y = attr.args[1].parse().unwrap_or(1);
                let z = attr.args[2].parse().unwrap_or(1);
                _thread_group = Some([x, y, z]);
                is_entry = true;
                if stage.is_none() { stage = Some(ShaderStage::Compute); }
            }
            if attr.name == "maxvertexcount" && !attr.args.is_empty() {
                is_entry = true;
                if stage.is_none() { stage = Some(ShaderStage::Geometry); }
            }
            if attr.name == "hull" {
                is_entry = true;
                if stage.is_none() { stage = Some(ShaderStage::Hull); }
            }
            if attr.name == "domain" {
                is_entry = true;
                if stage.is_none() { stage = Some(ShaderStage::Domain); }
            }
            if attr.name == "output_control_points" && !attr.args.is_empty() {
                is_entry = true;
                if stage.is_none() { stage = Some(ShaderStage::Hull); }
            }
        }

        for sem_binding in &semantics {
            match sem_binding.semantic {
                Semantic::Position => { is_entry = true; if stage.is_none() { stage = Some(ShaderStage::Vertex); } }
                Semantic::Custom(ref s) if s == "SV_Target" || s == "SV_Depth" => { is_entry = true; if stage.is_none() { stage = Some(ShaderStage::Fragment); } }
                Semantic::DispatchThreadId | Semantic::GroupId | Semantic::GroupThreadId => {
                    is_entry = true;
                    if stage.is_none() { stage = Some(ShaderStage::Compute); }
                }
                _ => {}
            }
        }

        for param in &params {
            for sem_binding in &param.semantics {
                match sem_binding.semantic {
                    Semantic::Position | Semantic::Normal | Semantic::Tangent |
                    Semantic::TexCoord | Semantic::Color | Semantic::VertexId |
                    Semantic::InstanceId | Semantic::PrimitiveId => {
                        if stage.is_none() {
                            is_entry = true;
                            stage = Some(ShaderStage::Vertex);
                        }
                    }
                    Semantic::DispatchThreadId | Semantic::GroupId | Semantic::GroupThreadId => {
                        is_entry = true;
                        if stage.is_none() { stage = Some(ShaderStage::Compute); }
                    }
                    Semantic::Custom(ref s) if s == "SV_Target" || s == "SV_Depth" => {
                        is_entry = true;
                        if stage.is_none() { stage = Some(ShaderStage::Fragment); }
                    }
                    _ => {}
                }
            }
        }

        if self.check(&HlslTokenKind::Semicolon) {
            self.advance();
            return Ok(FunctionDecl {
                name, return_type, params, body: Vec::new(),
                is_entry, stage, attributes: attrs,
            });
        }

        self.expect(HlslTokenKind::LBrace)?;
        let body = self.parse_block()?;

        Ok(FunctionDecl {
            name, return_type, params, body,
            is_entry, stage, attributes: attrs,
        })
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, ShaderError> {
        let mut stmts = Vec::new();
        while !self.check(&HlslTokenKind::RBrace) && !self.at_end() {
            self.skip_comments();
            if self.check(&HlslTokenKind::RBrace) { break; }
            if let Some(stmt) = self.parse_statement()? {
                stmts.push(stmt);
            }
        }
        self.expect(HlslTokenKind::RBrace)?;
        Ok(stmts)
    }

    fn parse_statement(&mut self) -> Result<Option<Stmt>, ShaderError> {
        self.skip_comments();
        if self.at_end() { return Ok(None); }

        if self.check(&HlslTokenKind::LBrace) {
            self.advance();
            let block = self.parse_block()?;
            return Ok(Some(Stmt::Block(block)));
        }

        if self.check(&HlslTokenKind::Return) {
            self.advance();
            let expr = if !self.check(&HlslTokenKind::Semicolon) {
                Some(self.parse_expression()?)
            } else {
                None
            };
            self.skip_semicolon();
            return Ok(Some(Stmt::Return(expr)));
        }

        if self.check(&HlslTokenKind::If) {
            self.advance();
            self.expect(HlslTokenKind::LParen)?;
            let cond = self.parse_expression()?;
            self.expect(HlslTokenKind::RParen)?;
            let then = self.parse_statement()?.unwrap_or(Stmt::Block(Vec::new()));
            let else_ = if self.check(&HlslTokenKind::Else) {
                self.advance();
                Some(Box::new(self.parse_statement()?.unwrap_or(Stmt::Block(Vec::new()))))
            } else {
                None
            };
            return Ok(Some(Stmt::If(cond, Box::new(then), else_)));
        }

        if self.check(&HlslTokenKind::For) {
            self.advance();
            self.expect(HlslTokenKind::LParen)?;
            let init = if !self.check(&HlslTokenKind::Semicolon) {
                Some(self.parse_expression()?)
            } else { None };
            self.skip_semicolon();
            let cond = if !self.check(&HlslTokenKind::Semicolon) {
                Some(self.parse_expression()?)
            } else { None };
            self.skip_semicolon();
            let update = if !self.check(&HlslTokenKind::RParen) {
                Some(self.parse_expression()?)
            } else { None };
            self.expect(HlslTokenKind::RParen)?;
            let body = self.parse_statement()?.unwrap_or(Stmt::Block(Vec::new()));
            return Ok(Some(Stmt::For(init, cond, update, Box::new(body))));
        }

        if self.check(&HlslTokenKind::While) {
            self.advance();
            self.expect(HlslTokenKind::LParen)?;
            let cond = self.parse_expression()?;
            self.expect(HlslTokenKind::RParen)?;
            let body = self.parse_statement()?.unwrap_or(Stmt::Block(Vec::new()));
            return Ok(Some(Stmt::While(cond, Box::new(body))));
        }

        if self.check(&HlslTokenKind::Do) {
            self.advance();
            let body = self.parse_statement()?.unwrap_or(Stmt::Block(Vec::new()));
            self.expect(HlslTokenKind::While)?;
            self.expect(HlslTokenKind::LParen)?;
            let cond = self.parse_expression()?;
            self.expect(HlslTokenKind::RParen)?;
            self.skip_semicolon();
            return Ok(Some(Stmt::DoWhile(cond, Box::new(body))));
        }

        if self.check(&HlslTokenKind::Discard) {
            self.advance();
            self.skip_semicolon();
            return Ok(Some(Stmt::Discard));
        }

        if self.check(&HlslTokenKind::Break) {
            self.advance();
            self.skip_semicolon();
            return Ok(Some(Stmt::Break));
        }

        if self.check(&HlslTokenKind::Continue) {
            self.advance();
            self.skip_semicolon();
            return Ok(Some(Stmt::Continue));
        }

        let is_groupshared = if self.check(&HlslTokenKind::GroupShared) {
            self.advance();
            true
        } else { false };

        if self.is_type_start() {
            let ty = self.parse_type()?;
            let name = self.expect_ident().unwrap_or_default();
            let sem = self.parse_semantics();
            let init = if self.check(&HlslTokenKind::Equal) {
                self.advance();
                Some(self.parse_expression()?)
            } else {
                None
            };
            self.skip_semicolon();
            return Ok(Some(Stmt::VarDecl(VarDecl { name, ty, init, semantics: sem, is_groupshared })));
        }

        let expr = self.parse_expression()?;
        let op = if self.check(&HlslTokenKind::Equal) {
            self.advance(); Some(AssignOp::Eq)
        } else if self.check(&HlslTokenKind::PlusEqual) {
            self.advance(); Some(AssignOp::AddEq)
        } else if self.check(&HlslTokenKind::MinusEqual) {
            self.advance(); Some(AssignOp::SubEq)
        } else if self.check(&HlslTokenKind::StarEqual) {
            self.advance(); Some(AssignOp::MulEq)
        } else if self.check(&HlslTokenKind::SlashEqual) {
            self.advance(); Some(AssignOp::DivEq)
        } else {
            None
        };

        if let Some(op) = op {
            let rhs = self.parse_expression()?;
            self.skip_semicolon();
            return Ok(Some(Stmt::Assign(expr, op, rhs)));
        }

        self.skip_semicolon();
        Ok(Some(Stmt::ExprStmt(expr)))
    }

    fn is_type_start(&self) -> bool {
        matches!(
            self.peek().kind,
            HlslTokenKind::Float | HlslTokenKind::Float2 | HlslTokenKind::Float3 | HlslTokenKind::Float4 |
            HlslTokenKind::Int | HlslTokenKind::Int2 | HlslTokenKind::Int3 | HlslTokenKind::Int4 |
            HlslTokenKind::Uint | HlslTokenKind::Uint2 | HlslTokenKind::Uint3 | HlslTokenKind::Uint4 |
            HlslTokenKind::Bool | HlslTokenKind::Half | HlslTokenKind::Double | HlslTokenKind::Void |
            HlslTokenKind::WaveTensor | HlslTokenKind::SphereVec
        )
    }

    fn parse_expression(&mut self) -> Result<Expr, ShaderError> {
        self.parse_assignment()
    }

    fn parse_assignment(&mut self) -> Result<Expr, ShaderError> {
        self.parse_ternary()
    }

    fn parse_ternary(&mut self) -> Result<Expr, ShaderError> {
        let cond = self.parse_logical_or()?;
        if self.check(&HlslTokenKind::Question) {
            self.advance();
            let then = self.parse_expression()?;
            self.expect(HlslTokenKind::Colon)?;
            let else_ = self.parse_expression()?;
            return Ok(Expr::Ternary(Box::new(cond), Box::new(then), Box::new(else_)));
        }
        Ok(cond)
    }

    fn parse_logical_or(&mut self) -> Result<Expr, ShaderError> {
        let mut left = self.parse_logical_and()?;
        while self.check(&HlslTokenKind::PipePipe) {
            self.advance();
            let right = self.parse_logical_and()?;
            left = Expr::Binary(BinaryOp::Or, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_logical_and(&mut self) -> Result<Expr, ShaderError> {
        let mut left = self.parse_bitwise_or()?;
        while self.check(&HlslTokenKind::AmpAmp) {
            self.advance();
            let right = self.parse_bitwise_or()?;
            left = Expr::Binary(BinaryOp::And, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_bitwise_or(&mut self) -> Result<Expr, ShaderError> {
        let mut left = self.parse_bitwise_xor()?;
        while self.check(&HlslTokenKind::Pipe) {
            self.advance();
            let right = self.parse_bitwise_xor()?;
            left = Expr::Binary(BinaryOp::BitOr, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_bitwise_xor(&mut self) -> Result<Expr, ShaderError> {
        let mut left = self.parse_bitwise_and()?;
        while self.check(&HlslTokenKind::Caret) {
            self.advance();
            let right = self.parse_bitwise_and()?;
            left = Expr::Binary(BinaryOp::BitXor, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_bitwise_and(&mut self) -> Result<Expr, ShaderError> {
        let mut left = self.parse_equality()?;
        while self.check(&HlslTokenKind::Amp) {
            self.advance();
            let right = self.parse_equality()?;
            left = Expr::Binary(BinaryOp::BitAnd, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_equality(&mut self) -> Result<Expr, ShaderError> {
        let mut left = self.parse_comparison()?;
        loop {
            if self.check(&HlslTokenKind::EqualEqual) {
                self.advance();
                let right = self.parse_comparison()?;
                left = Expr::Binary(BinaryOp::Eq, Box::new(left), Box::new(right));
            } else if self.check(&HlslTokenKind::NotEqual) {
                self.advance();
                let right = self.parse_comparison()?;
                left = Expr::Binary(BinaryOp::Neq, Box::new(left), Box::new(right));
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_comparison(&mut self) -> Result<Expr, ShaderError> {
        let mut left = self.parse_shift()?;
        loop {
            if self.check(&HlslTokenKind::Less) {
                self.advance();
                let right = self.parse_shift()?;
                left = Expr::Binary(BinaryOp::Lt, Box::new(left), Box::new(right));
            } else if self.check(&HlslTokenKind::Greater) {
                self.advance();
                let right = self.parse_shift()?;
                left = Expr::Binary(BinaryOp::Gt, Box::new(left), Box::new(right));
            } else if self.check(&HlslTokenKind::LessEqual) {
                self.advance();
                let right = self.parse_shift()?;
                left = Expr::Binary(BinaryOp::Leq, Box::new(left), Box::new(right));
            } else if self.check(&HlslTokenKind::GreaterEqual) {
                self.advance();
                let right = self.parse_shift()?;
                left = Expr::Binary(BinaryOp::Geq, Box::new(left), Box::new(right));
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_shift(&mut self) -> Result<Expr, ShaderError> {
        let mut left = self.parse_addition()?;
        loop {
            if self.check(&HlslTokenKind::LessLess) {
                self.advance();
                let right = self.parse_addition()?;
                left = Expr::Binary(BinaryOp::Shl, Box::new(left), Box::new(right));
            } else if self.check(&HlslTokenKind::GreaterGreater) {
                self.advance();
                let right = self.parse_addition()?;
                left = Expr::Binary(BinaryOp::Shr, Box::new(left), Box::new(right));
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_addition(&mut self) -> Result<Expr, ShaderError> {
        let mut left = self.parse_multiplication()?;
        loop {
            if self.check(&HlslTokenKind::Plus) {
                self.advance();
                let right = self.parse_multiplication()?;
                left = Expr::Binary(BinaryOp::Add, Box::new(left), Box::new(right));
            } else if self.check(&HlslTokenKind::Minus) {
                self.advance();
                let right = self.parse_multiplication()?;
                left = Expr::Binary(BinaryOp::Sub, Box::new(left), Box::new(right));
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_multiplication(&mut self) -> Result<Expr, ShaderError> {
        let mut left = self.parse_unary()?;
        loop {
            if self.check(&HlslTokenKind::Star) {
                self.advance();
                let right = self.parse_unary()?;
                left = Expr::Binary(BinaryOp::Mul, Box::new(left), Box::new(right));
            } else if self.check(&HlslTokenKind::Slash) {
                self.advance();
                let right = self.parse_unary()?;
                left = Expr::Binary(BinaryOp::Div, Box::new(left), Box::new(right));
            } else if self.check(&HlslTokenKind::Percent) {
                self.advance();
                let right = self.parse_unary()?;
                left = Expr::Binary(BinaryOp::Mod, Box::new(left), Box::new(right));
            } else {
                break;
            }
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr, ShaderError> {
        if self.check(&HlslTokenKind::Minus) {
            self.advance();
            let expr = self.parse_unary()?;
            return Ok(Expr::Unary(UnaryOp::Neg, Box::new(expr)));
        }
        if self.check(&HlslTokenKind::Bang) {
            self.advance();
            let expr = self.parse_unary()?;
            return Ok(Expr::Unary(UnaryOp::Not, Box::new(expr)));
        }
        if self.check(&HlslTokenKind::PlusPlus) {
            self.advance();
            let expr = self.parse_unary()?;
            return Ok(Expr::Unary(UnaryOp::PreInc, Box::new(expr)));
        }
        if self.check(&HlslTokenKind::MinusMinus) {
            self.advance();
            let expr = self.parse_unary()?;
            return Ok(Expr::Unary(UnaryOp::PreDec, Box::new(expr)));
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, ShaderError> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.check(&HlslTokenKind::Dot) {
                self.advance();
                let name = self.parse_method_name().unwrap_or_default();
                if self.check(&HlslTokenKind::LParen) {
                    self.advance();
                    let mut args = Vec::new();
                    while !self.check(&HlslTokenKind::RParen) && !self.at_end() {
                        args.push(self.parse_expression()?);
                        if self.check(&HlslTokenKind::Comma) { self.advance(); }
                    }
                    self.expect(HlslTokenKind::RParen)?;
                    expr = Expr::Call(Some(Box::new(expr)), name, args);
                } else {
                    let is_swizzle = name.len() <= 4 && name.chars().all(|c| matches!(c, 'x'|'y'|'z'|'w'|'r'|'g'|'b'|'a'));
                    if is_swizzle && name.len() > 0 {
                        expr = Expr::Swizzle(Box::new(expr), name);
                    } else {
                        expr = Expr::Member(Box::new(expr), name);
                    }
                }
            } else if self.check(&HlslTokenKind::LBracket) {
                self.advance();
                let index = self.parse_expression()?;
                self.expect(HlslTokenKind::RBracket)?;
                expr = Expr::Index(Box::new(expr), Box::new(index));
            } else if self.check(&HlslTokenKind::PlusPlus) {
                self.advance();
                expr = Expr::Unary(UnaryOp::PostInc, Box::new(expr));
            } else if self.check(&HlslTokenKind::MinusMinus) {
                self.advance();
                expr = Expr::Unary(UnaryOp::PostDec, Box::new(expr));
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, ShaderError> {
        let tok = self.peek().clone();
        if self.is_wave_builtin_start() {
            return self.parse_wave_builtin();
        }
        if self.is_graphics_builtin_start() {
            return self.parse_graphics_builtin();
        }
        if self.is_type_construct_start() {
            return self.parse_type_construct();
        }
        match &tok.kind {
            HlslTokenKind::IntLit(n) => { self.advance(); Ok(Expr::IntLit(*n)) }
            HlslTokenKind::FloatLit(f) => { self.advance(); Ok(Expr::FloatLit(*f)) }
            HlslTokenKind::BoolLit(b) => { self.advance(); Ok(Expr::BoolLit(*b)) }
            HlslTokenKind::LParen => {
                self.advance();
                if self.is_type_start() {
                    let ty = self.parse_type()?;
                    self.expect(HlslTokenKind::RParen)?;
                    let expr = self.parse_unary()?;
                    Ok(Expr::Cast(ty, Box::new(expr)))
                } else {
                    let expr = self.parse_expression()?;
                    self.expect(HlslTokenKind::RParen)?;
                    Ok(expr)
                }
            }
            HlslTokenKind::Ident(name) => {
                let n = name.clone();
                self.advance();
                if self.check(&HlslTokenKind::LParen) {
                    self.advance();
                    let mut args = Vec::new();
                    while !self.check(&HlslTokenKind::RParen) && !self.at_end() {
                        args.push(self.parse_expression()?);
                        if self.check(&HlslTokenKind::Comma) { self.advance(); }
                    }
                    self.expect(HlslTokenKind::RParen)?;
                    Ok(Expr::Call(None, n, args))
                } else {
                    Ok(Expr::Ident(n))
                }
            }
            _ => {
                self.advance();
                Ok(Expr::IntLit(0))
            }
        }
    }

    fn is_wave_builtin_start(&self) -> bool {
        matches!(
            self.peek().kind,
            HlslTokenKind::WaveMul | HlslTokenKind::WaveAdd | HlslTokenKind::WaveAttn |
            HlslTokenKind::WaveConv | HlslTokenKind::WaveNorm | HlslTokenKind::WaveSampleBuiltin |
            HlslTokenKind::WaveLerp | HlslTokenKind::SphereEmbed | HlslTokenKind::BayesianConfidence |
            HlslTokenKind::WaveRead | HlslTokenKind::WaveWrite
        )
    }

    fn is_graphics_builtin_start(&self) -> bool {
        matches!(
            self.peek().kind,
            HlslTokenKind::Tex2D | HlslTokenKind::TexCube | HlslTokenKind::Tex3D |
            HlslTokenKind::RtTrace | HlslTokenKind::RtReportHit |
            HlslTokenKind::RtAcceptHitAndEndSearch | HlslTokenKind::RtIgnoreHit |
            HlslTokenKind::Ddx | HlslTokenKind::Ddy | HlslTokenKind::Fwidth |
            HlslTokenKind::GroupMemoryBarrier | HlslTokenKind::DeviceMemoryBarrier | HlslTokenKind::AllMemoryBarrier |
            HlslTokenKind::WaveActiveSum | HlslTokenKind::WaveActiveMin | HlslTokenKind::WaveActiveMax |
            HlslTokenKind::WaveActiveAllTrue | HlslTokenKind::WaveActiveAnyTrue |
            HlslTokenKind::WaveActiveBallot | HlslTokenKind::WavePrefixSum |
            HlslTokenKind::WaveReadLaneAt | HlslTokenKind::WaveGetLaneIndex
        )
    }

    fn parse_graphics_builtin(&mut self) -> Result<Expr, ShaderError> {
        let tok = self.peek().clone();
        self.advance();
        self.expect(HlslTokenKind::LParen)?;
        let mut args = Vec::new();
        while !self.check(&HlslTokenKind::RParen) && !self.at_end() {
            args.push(self.parse_expression()?);
            if self.check(&HlslTokenKind::Comma) { self.advance(); }
        }
        self.expect(HlslTokenKind::RParen)?;

        macro_rules! get_arg {
            ($idx:expr) => {
                args.get($idx).cloned().unwrap_or(Expr::IntLit(0))
            };
        }

        let expr = match &tok.kind {
            HlslTokenKind::Tex2D => {
                let ddx = if args.len() >= 4 { Some(Box::new(get_arg!(2))) } else { None };
                let ddy = if args.len() >= 5 { Some(Box::new(get_arg!(3))) } else { ddx.clone() };
                Expr::Tex2DCall(
                    Box::new(get_arg!(0)), Box::new(get_arg!(1)),
                    ddx, ddy)
            }
            HlslTokenKind::TexCube => Expr::TexCubeCall(Box::new(get_arg!(0)), Box::new(get_arg!(1))),
            HlslTokenKind::Tex3D => Expr::Tex3DCall(Box::new(get_arg!(0)), Box::new(get_arg!(1)), Box::new(get_arg!(2))),
            HlslTokenKind::RtTrace => Expr::RtTraceCall(
                Box::new(get_arg!(0)), Box::new(get_arg!(1)), Box::new(get_arg!(2)),
                Box::new(get_arg!(3)), Box::new(get_arg!(4))),
            HlslTokenKind::Ddx => Expr::DdxCall(Box::new(get_arg!(0))),
            HlslTokenKind::Ddy => Expr::DdyCall(Box::new(get_arg!(0))),
            HlslTokenKind::Fwidth => Expr::FwidthCall(Box::new(get_arg!(0))),
            HlslTokenKind::RtReportHit | HlslTokenKind::RtAcceptHitAndEndSearch | HlslTokenKind::RtIgnoreHit |
            HlslTokenKind::GroupMemoryBarrier | HlslTokenKind::DeviceMemoryBarrier | HlslTokenKind::AllMemoryBarrier |
            HlslTokenKind::WaveActiveSum | HlslTokenKind::WaveActiveMin | HlslTokenKind::WaveActiveMax |
            HlslTokenKind::WaveActiveAllTrue | HlslTokenKind::WaveActiveAnyTrue |
            HlslTokenKind::WaveActiveBallot | HlslTokenKind::WavePrefixSum |
            HlslTokenKind::WaveReadLaneAt | HlslTokenKind::WaveGetLaneIndex => {
                Expr::Call(None, tok.text.clone(), args)
            }
            _ => Expr::IntLit(0),
        };
        Ok(expr)
    }

    fn parse_wave_builtin(&mut self) -> Result<Expr, ShaderError> {
        let tok = self.peek().clone();
        self.advance();
        self.expect(HlslTokenKind::LParen)?;
        let mut args = Vec::new();
        while !self.check(&HlslTokenKind::RParen) && !self.at_end() {
            args.push(self.parse_expression()?);
            if self.check(&HlslTokenKind::Comma) { self.advance(); }
        }
        self.expect(HlslTokenKind::RParen)?;

        macro_rules! get_arg {
            ($idx:expr) => {
                args.get($idx).cloned().unwrap_or(Expr::IntLit(0))
            };
        }

        let expr = match &tok.kind {
            HlslTokenKind::WaveMul => {
                Expr::WaveMul(Box::new(get_arg!(0)), Box::new(get_arg!(1)))
            }
            HlslTokenKind::WaveAdd => {
                Expr::WaveAdd(Box::new(get_arg!(0)), Box::new(get_arg!(1)))
            }
            HlslTokenKind::WaveAttn => {
                Expr::WaveAttn(Box::new(get_arg!(0)), Box::new(get_arg!(1)), Box::new(get_arg!(2)))
            }
            HlslTokenKind::WaveConv => {
                Expr::WaveConv(Box::new(get_arg!(0)), Box::new(get_arg!(1)), Box::new(get_arg!(2)))
            }
            HlslTokenKind::WaveNorm => {
                Expr::WaveNorm(Box::new(get_arg!(0)))
            }
            HlslTokenKind::WaveSampleBuiltin => {
                Expr::WaveSample(Box::new(get_arg!(0)), Box::new(get_arg!(1)))
            }
            HlslTokenKind::WaveLerp => {
                Expr::WaveLerp(Box::new(get_arg!(0)), Box::new(get_arg!(1)), Box::new(get_arg!(2)))
            }
            HlslTokenKind::SphereEmbed => {
                Expr::SphereEmbed(Box::new(get_arg!(0)))
            }
            HlslTokenKind::BayesianConfidence => {
                Expr::BayesianConfidence(Box::new(get_arg!(0)), Box::new(get_arg!(1)), Box::new(get_arg!(2)))
            }
            HlslTokenKind::WaveRead => {
                Expr::WaveRead(Box::new(get_arg!(0)), Box::new(get_arg!(1)))
            }
            HlslTokenKind::WaveWrite => {
                Expr::WaveWrite(Box::new(get_arg!(0)), Box::new(get_arg!(1)), Box::new(get_arg!(2)))
            }
            _ => Expr::IntLit(0),
        };
        Ok(expr)
    }

    fn is_type_construct_start(&self) -> bool {
        let tok = self.peek();
        matches!(tok.kind,
            HlslTokenKind::Float | HlslTokenKind::Float2 | HlslTokenKind::Float3 | HlslTokenKind::Float4 |
            HlslTokenKind::Int | HlslTokenKind::Int2 | HlslTokenKind::Int3 | HlslTokenKind::Int4 |
            HlslTokenKind::Uint | HlslTokenKind::Uint2 | HlslTokenKind::Uint3 | HlslTokenKind::Uint4 |
            HlslTokenKind::Bool | HlslTokenKind::Half | HlslTokenKind::Double
        ) && self.peek_ahead_is(1, |t| matches!(t.kind, HlslTokenKind::LParen))
    }

    fn peek_ahead_is(&self, offset: usize, pred: impl FnOnce(&HlslToken) -> bool) -> bool {
        self.tokens.get(self.pos + offset).map(pred).unwrap_or(false)
    }

    fn parse_type_construct(&mut self) -> Result<Expr, ShaderError> {
        let tok = self.peek().clone();
        let (scalar, vec_size) = match &tok.kind {
            HlslTokenKind::Float => (ScalarType::Float, None),
            HlslTokenKind::Float2 => (ScalarType::Float, Some(VectorSize::Vec2)),
            HlslTokenKind::Float3 => (ScalarType::Float, Some(VectorSize::Vec3)),
            HlslTokenKind::Float4 => (ScalarType::Float, Some(VectorSize::Vec4)),
            HlslTokenKind::Int => (ScalarType::Int, None),
            HlslTokenKind::Int2 => (ScalarType::Int, Some(VectorSize::Vec2)),
            HlslTokenKind::Int3 => (ScalarType::Int, Some(VectorSize::Vec3)),
            HlslTokenKind::Int4 => (ScalarType::Int, Some(VectorSize::Vec4)),
            HlslTokenKind::Uint => (ScalarType::Uint, None),
            HlslTokenKind::Uint2 => (ScalarType::Uint, Some(VectorSize::Vec2)),
            HlslTokenKind::Uint3 => (ScalarType::Uint, Some(VectorSize::Vec3)),
            HlslTokenKind::Uint4 => (ScalarType::Uint, Some(VectorSize::Vec4)),
            HlslTokenKind::Bool => (ScalarType::Bool, None),
            HlslTokenKind::Half => (ScalarType::Half, None),
            HlslTokenKind::Double => (ScalarType::Double, None),
            _ => return Err(ShaderError::Parse(format!("Expected type constructor at line {}", tok.line))),
        };
        self.advance();
        self.expect(HlslTokenKind::LParen)?;
        let mut args = Vec::new();
        while !self.check(&HlslTokenKind::RParen) && !self.at_end() {
            args.push(self.parse_expression()?);
            if self.check(&HlslTokenKind::Comma) { self.advance(); }
        }
        self.expect(HlslTokenKind::RParen)?;
        let ty = if let Some(vs) = vec_size {
            TypeRef { raw_type: RawType::Vector(scalar, vs), is_array: false, array_size: None }
        } else {
            TypeRef { raw_type: RawType::Simple(scalar), is_array: false, array_size: None }
        };
        Ok(Expr::Construct(ty, args))
    }
}
