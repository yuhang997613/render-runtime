use crate::ShaderError;
use std::collections::HashMap;

#[derive(Debug, Clone)]
struct IncludeFrame {
    _filename: String,
    source: String,
    pos: usize,
    line: u32,
}

#[derive(Debug, Clone)]
pub struct PreprocessResult {
    pub output: String,
    pub defines_used: Vec<String>,
    pub files_included: Vec<String>,
}

pub struct Preprocessor {
    defines: HashMap<String, String>,
    include_paths: Vec<String>,
    defines_used: Vec<String>,
    files_included: Vec<String>,
    skip_stack: Vec<bool>,
}

impl Preprocessor {
    pub fn new() -> Self {
        let mut defines = HashMap::new();
        defines.insert("__WEAVE__".to_string(), "1".to_string());
        defines.insert("__WOP__".to_string(), "1".to_string());
        defines.insert("__WATT__".to_string(), "1".to_string());

        Preprocessor {
            defines,
            include_paths: Vec::new(),
            defines_used: Vec::new(),
            files_included: Vec::new(),
            skip_stack: Vec::new(),
        }
    }

    pub fn define(&mut self, name: &str, value: &str) {
        self.defines.insert(name.to_string(), value.to_string());
    }

    pub fn add_include_path(&mut self, path: &str) {
        self.include_paths.push(path.to_string());
    }

    pub fn preprocess(&mut self, source: &str) -> Result<PreprocessResult, ShaderError> {
        let mut output = String::new();
        let mut frame = IncludeFrame {
            _filename: "<source>".to_string(),
            source: source.to_string(),
            pos: 0,
            line: 1,
        };

        self.preprocess_frame(&mut frame, &mut output)?;

        Ok(PreprocessResult {
            output,
            defines_used: self.defines_used.clone(),
            files_included: self.files_included.clone(),
        })
    }

    fn should_skip(&self) -> bool {
        self.skip_stack.iter().any(|&s| s)
    }

    fn try_lex_ident(&self, s: &str) -> Option<String> {
        let mut chars = s.chars();
        let first = chars.next()?;
        if !first.is_ascii_alphabetic() && first != '_' {
            return None;
        }
        let mut ident = String::new();
        ident.push(first);
        for ch in chars {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                ident.push(ch);
            } else {
                break;
            }
        }
        Some(ident)
    }

    fn preprocess_frame(&mut self, frame: &mut IncludeFrame, output: &mut String) -> Result<(), ShaderError> {
        while frame.pos < frame.source.len() {
            let ch = frame.source[frame.pos..].chars().next().unwrap();

            if ch == '\n' {
                if !self.should_skip() {
                    output.push('\n');
                }
                frame.pos += 1;
                frame.line += 1;
                continue;
            }

            if ch == ' ' || ch == '\t' || ch == '\r' {
                if !self.should_skip() {
                    output.push(ch);
                }
                frame.pos += ch.len_utf8();
                continue;
            }

            if ch == '#' {
                self.handle_directive(frame, output)?;
                continue;
            }

            if ch == '/' && frame.pos + 1 < frame.source.len() {
                let next = frame.source[frame.pos..].chars().nth(1);
                if next == Some('/') {
                    while frame.pos < frame.source.len() {
                        let c = frame.source[frame.pos..].chars().next().unwrap();
                        frame.pos += c.len_utf8();
                        if c == '\n' {
                            frame.line += 1;
                            if !self.should_skip() { output.push('\n'); }
                            break;
                        }
                    }
                    continue;
                }
            }

            if !self.should_skip() {
                let rest = &frame.source[frame.pos..];
                if let Some(ident) = self.try_lex_ident(rest) {
                    if let Some(replacement) = self.defines.get(&ident) {
                        if !self.defines_used.contains(&ident) {
                            self.defines_used.push(ident.clone());
                        }
                        output.push_str(replacement);
                        frame.pos += ident.len();
                        continue;
                    }
                }

                output.push(ch);
                frame.pos += ch.len_utf8();
            } else {
                frame.pos += ch.len_utf8();
            }
        }
        Ok(())
    }

    fn skip_whitespace_in_frame(&mut self, frame: &mut IncludeFrame) {
        while frame.pos < frame.source.len() {
            let ch = frame.source[frame.pos..].chars().next().unwrap();
            if ch == ' ' || ch == '\t' || ch == '\r' {
                frame.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn read_ident_in_frame(&mut self, frame: &mut IncludeFrame) -> String {
        let start = frame.pos;
        while frame.pos < frame.source.len() {
            let ch = frame.source[frame.pos..].chars().next().unwrap();
            if ch.is_ascii_alphanumeric() || ch == '_' {
                frame.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        frame.source[start..frame.pos].to_string()
    }

    fn skip_line_in_frame(&mut self, frame: &mut IncludeFrame) {
        while frame.pos < frame.source.len() {
            let ch = frame.source[frame.pos..].chars().next().unwrap();
            frame.pos += ch.len_utf8();
            if ch == '\n' {
                frame.line += 1;
                break;
            }
        }
    }

    fn read_rest_of_line(&mut self, frame: &mut IncludeFrame) -> String {
        let start = frame.pos;
        while frame.pos < frame.source.len() {
            let ch = frame.source[frame.pos..].chars().next().unwrap();
            if ch == '\n' {
                break;
            }
            frame.pos += ch.len_utf8();
        }
        frame.source[start..frame.pos].trim().to_string()
    }

    fn handle_directive(&mut self, frame: &mut IncludeFrame, _output: &mut String) -> Result<(), ShaderError> {
        frame.pos += 1;
        self.skip_whitespace_in_frame(frame);

        let directive = self.read_ident_in_frame(frame);
        match directive.as_str() {
            "define" => self.handle_define(frame),
            "ifdef" => self.handle_ifdef(frame, true),
            "ifndef" => self.handle_ifdef(frame, false),
            "endif" => self.handle_endif(frame),
            "if" => self.handle_if(frame),
            "else" => self.handle_else(frame),
            "elif" => self.handle_elif(frame),
            "include" => self.handle_include(frame)?,
            "pragma" => self.skip_line_in_frame(frame),
            _ => {
                self.skip_line_in_frame(frame);
            }
        }
        Ok(())
    }

    fn handle_define(&mut self, frame: &mut IncludeFrame) {
        self.skip_whitespace_in_frame(frame);
        let name = self.read_ident_in_frame(frame);
        self.skip_whitespace_in_frame(frame);
        let value = self.read_rest_of_line(frame);
        if !self.should_skip() {
            self.defines.insert(name, value);
        }
    }

    fn handle_ifdef(&mut self, frame: &mut IncludeFrame, is_ifdef: bool) {
        self.skip_whitespace_in_frame(frame);
        let name = self.read_ident_in_frame(frame);
        self.skip_line_in_frame(frame);
        let defined = self.defines.contains_key(&name);
        let skip = if is_ifdef { !defined } else { defined };
        self.skip_stack.push(skip || self.should_skip());
    }

    fn handle_if(&mut self, frame: &mut IncludeFrame) {
        let expr = self.read_rest_of_line(frame);
        let mut result = false;
        let trimmed = expr.trim();
        if let Ok(val) = trimmed.parse::<i64>() {
            result = val != 0;
        } else if let Some(repl) = self.defines.get(trimmed) {
            if let Ok(val) = repl.parse::<i64>() {
                result = val != 0;
            }
        }
        self.skip_stack.push(!result || self.should_skip());
    }

    fn handle_else(&mut self, frame: &mut IncludeFrame) {
        self.skip_line_in_frame(frame);
        if let Some(skip) = self.skip_stack.last_mut() {
            *skip = !*skip;
        }
    }

    fn handle_elif(&mut self, frame: &mut IncludeFrame) {
        self.handle_else(frame);
        self.handle_if(frame);
    }

    fn handle_endif(&mut self, frame: &mut IncludeFrame) {
        self.skip_line_in_frame(frame);
        self.skip_stack.pop();
    }

    fn handle_include(&mut self, frame: &mut IncludeFrame) -> Result<(), ShaderError> {
        self.skip_whitespace_in_frame(frame);

        let ch = frame.source[frame.pos..].chars().next();
        let filename = if ch == Some('"') {
            frame.pos += 1;
            let start = frame.pos;
            while frame.pos < frame.source.len() {
                let c = frame.source[frame.pos..].chars().next().unwrap();
                if c == '"' {
                    break;
                }
                frame.pos += c.len_utf8();
            }
            let fname = frame.source[start..frame.pos].to_string();
            if frame.pos < frame.source.len() {
                frame.pos += 1;
            }
            fname
        } else if ch == Some('<') {
            frame.pos += 1;
            let start = frame.pos;
            while frame.pos < frame.source.len() {
                let c = frame.source[frame.pos..].chars().next().unwrap();
                if c == '>' {
                    break;
                }
                frame.pos += c.len_utf8();
            }
            let fname = frame.source[start..frame.pos].to_string();
            if frame.pos < frame.source.len() {
                frame.pos += 1;
            }
            fname
        } else {
            let fname = self.read_rest_of_line(frame);
            fname.trim_matches(|c| c == '"' || c == '<' || c == '>').to_string()
        };

        self.skip_line_in_frame(frame);

        if self.should_skip() {
            return Ok(());
        }

        if !self.files_included.contains(&filename) {
            self.files_included.push(filename.clone());
        }

        Ok(())
    }
}
