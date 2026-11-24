#[derive(Debug, Clone, PartialEq)]
pub enum HlslTokenKind {
    Float, Float2, Float3, Float4,
    Float2x2, Float3x3, Float4x4, Float3x4, Float4x3,
    Int, Int2, Int3, Int4,
    Int2x2, Int3x3, Int4x4, Int3x4, Int4x3,
    Uint, Uint2, Uint3, Uint4,
    Uint2x2, Uint3x3, Uint4x4, Uint3x4, Uint4x3,
    Bool, Half, Double, Void,
    Struct, Cbuffer, Tbuffer, WaveBuffer,
    Texture2D, Texture3D, TextureCube, Texture1D,
    SamplerState, SamplerComparisonState,
    RWTexture2D, RWStructuredBuffer, StructuredBuffer,
    ByteAddressBuffer, RWByteAddressBuffer,
    WaveTensor, SphereVec, WaveSampler, WaveAttention,
    If, Else, For, While, Do, Return, Break, Continue, Discard, Clip,
    SvPosition, SvNormal, SvTexCoord, SvVertexId, SvInstanceId,
    SvPrimitiveId, SvDispatchThreadId, SvGroupId, SvGroupThreadId,
    SvTarget, SvDepth,
    Numthreads, GroupShared, Raytracing,
    Hull, Domain, OutputControlPoints,
    RaytracingAccelerationStructure, RayDesc, RayPayload, HitInfo, Attribute,
    Wave, Waveshader,
    WaveMul, WaveAdd, WaveAttn, WaveConv, WaveNorm,
    WaveSampleBuiltin, WaveLerp, SphereEmbed, BayesianConfidence,
    WaveRead, WaveWrite,
    InterlockedAdd, InterlockedMin, InterlockedMax, InterlockedAnd, InterlockedOr, InterlockedXor, InterlockedExchange,
    GroupMemoryBarrier, DeviceMemoryBarrier, AllMemoryBarrier,
    // Wave intrinsics (HLSL SM 6.0+)
    WaveActiveSum, WaveActiveMin, WaveActiveMax, WaveActiveAllTrue, WaveActiveAnyTrue,
    WaveActiveBallot, WavePrefixSum, WaveReadLaneAt, WaveGetLaneIndex,
    // Fixed-function graphics intrinsics (HLSL SM 6.x / DXR free functions)
    Tex2D, TexCube, Tex3D,
    SampleCmp, Gather,
    RtTrace, RtReportHit, RtAcceptHitAndEndSearch, RtIgnoreHit,
    Ddx, Ddy, Fwidth,
    Plus, Minus, Star, Slash, Percent,
    Equal, EqualEqual, NotEqual, Less, Greater, LessEqual, GreaterEqual,
    AmpAmp, PipePipe, Bang, Amp, Pipe, Caret, LessLess, GreaterGreater,
    PlusPlus, MinusMinus,
    PlusEqual, MinusEqual, StarEqual, SlashEqual,
    LParen, RParen, LBracket, RBracket, LBrace, RBrace,
    Semicolon, Colon, Dot, Comma, Question, ColonColon,
    IntLit(i64), FloatLit(f64), StringLit(String), BoolLit(bool),
    Ident(String),
    Whitespace, Newline, Comment,
    Eof,
}

#[derive(Debug, Clone)]
pub struct HlslToken {
    pub kind: HlslTokenKind,
    pub text: String,
    pub line: u32,
    pub col: u32,
}

pub struct HlslLexer<'a> {
    source: &'a str,
    pos: usize,
    line: u32,
    col: u32,
}

impl<'a> HlslLexer<'a> {
    pub fn new(source: &'a str) -> Self {
        HlslLexer {
            source,
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    pub fn tokenize(&mut self) -> Vec<HlslToken> {
        let mut tokens = Vec::new();
        while self.pos < self.source.len() {
            if let Some(tok) = self.next_token() {
                tokens.push(tok);
            }
        }
        tokens.push(HlslToken {
            kind: HlslTokenKind::Eof,
            text: String::new(),
            line: self.line,
            col: self.col,
        });
        tokens
    }

    fn next_token(&mut self) -> Option<HlslToken> {
        self.skip_whitespace();
        if self.pos >= self.source.len() {
            return None;
        }

        let start_line = self.line;
        let start_col = self.col;
        let ch = self.peek()?;

        if ch.is_ascii_digit() {
            return Some(self.lex_number(start_line, start_col));
        }

        if ch == '"' {
            return Some(self.lex_string(start_line, start_col));
        }

        if ch == '/' && self.peek_ahead(1) == Some('/') {
            return Some(self.lex_line_comment(start_line, start_col));
        }

        if ch == '/' && self.peek_ahead(1) == Some('*') {
            return Some(self.lex_block_comment(start_line, start_col));
        }

        if ch == '@' {
            return Some(self.lex_attribute(start_line, start_col));
        }

        if ch.is_ascii_alphabetic() || ch == '_' {
            return Some(self.lex_ident_or_keyword(start_line, start_col));
        }

        Some(self.lex_punctuator(start_line, start_col))
    }

    fn lex_attribute(&mut self, line: u32, col: u32) -> HlslToken {
        self.advance();
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                self.advance();
            } else {
                break;
            }
        }
        let text = self.source[start..self.pos].to_string();
        let kind = match text.as_str() {
            "wave" => HlslTokenKind::Wave,
            "waveshader" => HlslTokenKind::Waveshader,
            "vertex" | "fragment" | "compute" => HlslTokenKind::Ident(format!("@{}", text)),
            _ => HlslTokenKind::Ident(format!("@{}", text)),
        };
        HlslToken { kind, text: format!("@{}", text), line, col }
    }

    fn peek(&self) -> Option<char> {
        self.source[self.pos..].chars().next()
    }

    fn peek_ahead(&self, offset: usize) -> Option<char> {
        self.source[self.pos..].chars().nth(offset)
    }

    fn advance(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn skip_whitespace(&mut self) {
        while let Some(ch) = self.peek() {
            if ch == ' ' || ch == '\t' || ch == '\r' {
                self.advance();
            } else if ch == '\n' {
                self.advance();
            } else {
                break;
            }
        }
    }

    fn lex_number(&mut self, line: u32, col: u32) -> HlslToken {
        let start = self.pos;
        let mut is_float = false;

        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit() {
                self.advance();
            } else if ch == '.' && !is_float {
                is_float = true;
                self.advance();
            } else if ch == 'f' || ch == 'F' || ch == 'h' || ch == 'H' {
                is_float = true;
                self.advance();
                break;
            } else {
                break;
            }
        }

        let text: String = self.source[start..self.pos].to_string();
        let kind = if is_float {
            HlslTokenKind::FloatLit(text.parse().unwrap_or(0.0))
        } else {
            HlslTokenKind::IntLit(text.parse().unwrap_or(0))
        };

        HlslToken { kind, text, line, col }
    }

    fn lex_string(&mut self, line: u32, col: u32) -> HlslToken {
        self.advance();
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if ch == '"' {
                break;
            }
            if ch == '\\' {
                self.advance();
            }
            self.advance();
        }
        let text = self.source[start..self.pos].to_string();
        self.advance();
        HlslToken {
            kind: HlslTokenKind::StringLit(text.clone()),
            text: format!("\"{}\"", text),
            line,
            col,
        }
    }

    fn lex_line_comment(&mut self, line: u32, col: u32) -> HlslToken {
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if ch == '\n' {
                break;
            }
            self.advance();
        }
        let text = self.source[start..self.pos].to_string();
        HlslToken { kind: HlslTokenKind::Comment, text, line, col }
    }

    fn lex_block_comment(&mut self, line: u32, col: u32) -> HlslToken {
        let start = self.pos;
        self.advance();
        self.advance();
        loop {
            match self.peek() {
                None => break,
                Some('*') => {
                    self.advance();
                    if self.peek() == Some('/') {
                        self.advance();
                        break;
                    }
                }
                Some(_) => { self.advance(); }
            }
        }
        let text = self.source[start..self.pos].to_string();
        HlslToken { kind: HlslTokenKind::Comment, text, line, col }
    }

    fn lex_ident_or_keyword(&mut self, line: u32, col: u32) -> HlslToken {
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                self.advance();
            } else {
                break;
            }
        }
        let text = self.source[start..self.pos].to_string();
        let kind = self.keyword_kind(&text);
        HlslToken { kind, text, line, col }
    }

    fn keyword_kind(&self, word: &str) -> HlslTokenKind {
        match word {
            "float" => HlslTokenKind::Float,
            "float2" => HlslTokenKind::Float2,
            "float3" => HlslTokenKind::Float3,
            "float4" => HlslTokenKind::Float4,
            "float2x2" => HlslTokenKind::Float2x2,
            "float3x3" => HlslTokenKind::Float3x3,
            "float4x4" => HlslTokenKind::Float4x4,
            "float3x4" => HlslTokenKind::Float3x4,
            "float4x3" => HlslTokenKind::Float4x3,
            "int" => HlslTokenKind::Int,
            "int2" => HlslTokenKind::Int2,
            "int3" => HlslTokenKind::Int3,
            "int4" => HlslTokenKind::Int4,
            "int2x2" => HlslTokenKind::Int2x2,
            "int3x3" => HlslTokenKind::Int3x3,
            "int4x4" => HlslTokenKind::Int4x4,
            "int3x4" => HlslTokenKind::Int3x4,
            "int4x3" => HlslTokenKind::Int4x3,
            "uint" => HlslTokenKind::Uint,
            "uint2" => HlslTokenKind::Uint2,
            "uint3" => HlslTokenKind::Uint3,
            "uint4" => HlslTokenKind::Uint4,
            "uint2x2" => HlslTokenKind::Uint2x2,
            "uint3x3" => HlslTokenKind::Uint3x3,
            "uint4x4" => HlslTokenKind::Uint4x4,
            "uint3x4" => HlslTokenKind::Uint3x4,
            "uint4x3" => HlslTokenKind::Uint4x3,
            "bool" => HlslTokenKind::Bool,
            "half" => HlslTokenKind::Half,
            "double" => HlslTokenKind::Double,
            "void" => HlslTokenKind::Void,
            "struct" => HlslTokenKind::Struct,
            "cbuffer" => HlslTokenKind::Cbuffer,
            "tbuffer" => HlslTokenKind::Tbuffer,
            "wave_buffer" => HlslTokenKind::WaveBuffer,
            "WaveTensor" => HlslTokenKind::WaveTensor,
            "SphereVec" => HlslTokenKind::SphereVec,
            "WaveSampler" => HlslTokenKind::WaveSampler,
            "WaveAttention" => HlslTokenKind::WaveAttention,
            "WaveMul" => HlslTokenKind::WaveMul,
            "WaveAdd" => HlslTokenKind::WaveAdd,
            "WaveAttn" => HlslTokenKind::WaveAttn,
            "WaveConv" => HlslTokenKind::WaveConv,
            "WaveNorm" => HlslTokenKind::WaveNorm,
            "WaveSample" => HlslTokenKind::WaveSampleBuiltin,
            "WaveLerp" => HlslTokenKind::WaveLerp,
            "SphereEmbed" => HlslTokenKind::SphereEmbed,
            "BayesianConfidence" => HlslTokenKind::BayesianConfidence,
            "WaveRead" => HlslTokenKind::WaveRead,
            "WaveWrite" => HlslTokenKind::WaveWrite,
            "InterlockedAdd" => HlslTokenKind::InterlockedAdd,
            "InterlockedMin" => HlslTokenKind::InterlockedMin,
            "InterlockedMax" => HlslTokenKind::InterlockedMax,
            "InterlockedAnd" => HlslTokenKind::InterlockedAnd,
            "InterlockedOr" => HlslTokenKind::InterlockedOr,
            "InterlockedXor" => HlslTokenKind::InterlockedXor,
            "InterlockedExchange" => HlslTokenKind::InterlockedExchange,
            "GroupMemoryBarrier" => HlslTokenKind::GroupMemoryBarrier,
            "DeviceMemoryBarrier" => HlslTokenKind::DeviceMemoryBarrier,
            "AllMemoryBarrier" => HlslTokenKind::AllMemoryBarrier,
            // Wave intrinsics
            "WaveActiveSum" => HlslTokenKind::WaveActiveSum,
            "WaveActiveMin" => HlslTokenKind::WaveActiveMin,
            "WaveActiveMax" => HlslTokenKind::WaveActiveMax,
            "WaveActiveAllTrue" => HlslTokenKind::WaveActiveAllTrue,
            "WaveActiveAnyTrue" => HlslTokenKind::WaveActiveAnyTrue,
            "WaveActiveBallot" => HlslTokenKind::WaveActiveBallot,
            "WavePrefixSum" => HlslTokenKind::WavePrefixSum,
            "WaveReadLaneAt" => HlslTokenKind::WaveReadLaneAt,
            "WaveGetLaneIndex" => HlslTokenKind::WaveGetLaneIndex,
            // Graphics intrinsics
            "tex2D" => HlslTokenKind::Tex2D,
            "texCUBE" => HlslTokenKind::TexCube,
            "tex3D" => HlslTokenKind::Tex3D,
            "SampleCmp" => HlslTokenKind::SampleCmp,
            "Gather" => HlslTokenKind::Gather,
            "TraceRay" | "rtTrace" => HlslTokenKind::RtTrace,
            "ReportHit" | "rtReportHit" => HlslTokenKind::RtReportHit,
            "AcceptHitAndEndSearch" | "rtAcceptHitAndEndSearch" => HlslTokenKind::RtAcceptHitAndEndSearch,
            "IgnoreHit" | "rtIgnoreHit" => HlslTokenKind::RtIgnoreHit,
            "ddx" => HlslTokenKind::Ddx,
            "ddy" => HlslTokenKind::Ddy,
            "fwidth" => HlslTokenKind::Fwidth,
            "Texture1D" => HlslTokenKind::Texture1D,
            "Texture2D" => HlslTokenKind::Texture2D,
            "Texture3D" => HlslTokenKind::Texture3D,
            "TextureCube" => HlslTokenKind::TextureCube,
            "SamplerState" => HlslTokenKind::SamplerState,
            "SamplerComparisonState" => HlslTokenKind::SamplerComparisonState,
            "RWTexture2D" => HlslTokenKind::RWTexture2D,
            "RWStructuredBuffer" => HlslTokenKind::RWStructuredBuffer,
            "StructuredBuffer" => HlslTokenKind::StructuredBuffer,
            "ByteAddressBuffer" => HlslTokenKind::ByteAddressBuffer,
            "RWByteAddressBuffer" => HlslTokenKind::RWByteAddressBuffer,
            "if" => HlslTokenKind::If,
            "else" => HlslTokenKind::Else,
            "for" => HlslTokenKind::For,
            "while" => HlslTokenKind::While,
            "do" => HlslTokenKind::Do,
            "return" => HlslTokenKind::Return,
            "break" => HlslTokenKind::Break,
            "continue" => HlslTokenKind::Continue,
            "discard" => HlslTokenKind::Discard,
            "clip" => HlslTokenKind::Clip,
            "true" => HlslTokenKind::BoolLit(true),
            "false" => HlslTokenKind::BoolLit(false),
            "SV_Position" | "POSITION" => HlslTokenKind::SvPosition,
            "SV_Normal" | "NORMAL" => HlslTokenKind::SvNormal,
            "SV_TexCoord" | "TEXCOORD" => HlslTokenKind::SvTexCoord,
            "SV_VertexId" | "SV_VertexID" => HlslTokenKind::SvVertexId,
            "SV_InstanceId" | "SV_InstanceID" => HlslTokenKind::SvInstanceId,
            "SV_PrimitiveId" | "SV_PrimitiveID" => HlslTokenKind::SvPrimitiveId,
            "SV_DispatchThreadId" | "SV_DispatchThreadID" => HlslTokenKind::SvDispatchThreadId,
            "SV_GroupId" | "SV_GroupID" => HlslTokenKind::SvGroupId,
            "SV_GroupThreadId" | "SV_GroupThreadID" => HlslTokenKind::SvGroupThreadId,
            "SV_Target" | "SV_Target0" => HlslTokenKind::SvTarget,
            "SV_Depth" => HlslTokenKind::SvDepth,
            "numthreads" => HlslTokenKind::Numthreads,
            "groupshared" => HlslTokenKind::GroupShared,
            "raytracing" => HlslTokenKind::Raytracing,
            "hull" => HlslTokenKind::Hull,
            "domain" => HlslTokenKind::Domain,
            "output_control_points" => HlslTokenKind::OutputControlPoints,
            "RaytracingAccelerationStructure" => HlslTokenKind::RaytracingAccelerationStructure,
            "RayDesc" => HlslTokenKind::RayDesc,
            "RayPayload" => HlslTokenKind::RayPayload,
            "HitInfo" => HlslTokenKind::HitInfo,
            "Attribute" => HlslTokenKind::Attribute,
            _ => HlslTokenKind::Ident(word.to_string()),
        }
    }

    fn lex_punctuator(&mut self, line: u32, col: u32) -> HlslToken {
        let ch = self.peek().unwrap();
        let (kind, len) = match ch {
            '+' => match self.peek_ahead(1) {
                Some('+') => (HlslTokenKind::PlusPlus, 2),
                Some('=') => (HlslTokenKind::PlusEqual, 2),
                _ => (HlslTokenKind::Plus, 1),
            },
            '-' => match self.peek_ahead(1) {
                Some('-') => (HlslTokenKind::MinusMinus, 2),
                Some('=') => (HlslTokenKind::MinusEqual, 2),
                _ => (HlslTokenKind::Minus, 1),
            },
            '*' => match self.peek_ahead(1) {
                Some('=') => (HlslTokenKind::StarEqual, 2),
                _ => (HlslTokenKind::Star, 1),
            },
            '/' => match self.peek_ahead(1) {
                Some('=') => (HlslTokenKind::SlashEqual, 2),
                _ => (HlslTokenKind::Slash, 1),
            },
            '%' => (HlslTokenKind::Percent, 1),
            '=' => match self.peek_ahead(1) {
                Some('=') => (HlslTokenKind::EqualEqual, 2),
                _ => (HlslTokenKind::Equal, 1),
            },
            '!' => match self.peek_ahead(1) {
                Some('=') => (HlslTokenKind::NotEqual, 2),
                _ => (HlslTokenKind::Bang, 1),
            },
            '<' => match self.peek_ahead(1) {
                Some('=') => (HlslTokenKind::LessEqual, 2),
                Some('<') => (HlslTokenKind::LessLess, 2),
                _ => (HlslTokenKind::Less, 1),
            },
            '>' => match self.peek_ahead(1) {
                Some('=') => (HlslTokenKind::GreaterEqual, 2),
                Some('>') => (HlslTokenKind::GreaterGreater, 2),
                _ => (HlslTokenKind::Greater, 1),
            },
            '&' => match self.peek_ahead(1) {
                Some('&') => (HlslTokenKind::AmpAmp, 2),
                _ => (HlslTokenKind::Amp, 1),
            },
            '|' => match self.peek_ahead(1) {
                Some('|') => (HlslTokenKind::PipePipe, 2),
                _ => (HlslTokenKind::Pipe, 1),
            },
            '^' => (HlslTokenKind::Caret, 1),
            '(' => (HlslTokenKind::LParen, 1),
            ')' => (HlslTokenKind::RParen, 1),
            '[' => (HlslTokenKind::LBracket, 1),
            ']' => (HlslTokenKind::RBracket, 1),
            '{' => (HlslTokenKind::LBrace, 1),
            '}' => (HlslTokenKind::RBrace, 1),
            ';' => (HlslTokenKind::Semicolon, 1),
            ':' => match self.peek_ahead(1) {
                Some(':') => (HlslTokenKind::ColonColon, 2),
                _ => (HlslTokenKind::Colon, 1),
            },
            '.' => (HlslTokenKind::Dot, 1),
            ',' => (HlslTokenKind::Comma, 1),
            '?' => (HlslTokenKind::Question, 1),
            _ => {
                self.advance();
                return HlslToken {
                    kind: HlslTokenKind::Whitespace,
                    text: ch.to_string(),
                    line,
                    col,
                };
            }
        };

        let text: String = self.source[self.pos..self.pos + len].to_string();
        for _ in 0..len {
            self.advance();
        }
        HlslToken { kind, text, line, col }
    }
}
