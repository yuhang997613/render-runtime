#[derive(Debug, Clone, PartialEq)]
pub enum Ty {
    Scalar,
    V2,
    V3,
    V4,
    Mat4,
}

#[derive(Debug, Clone, PartialEq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Num(f32),
    Var(String),
    Swizzle(Box<Expr>, String),
    BinOp(Box<Expr>, BinOp, Box<Expr>),
    UnaryNeg(Box<Expr>),
    Construct(String, Vec<Expr>),
    Call(String, Vec<Expr>),
}

#[derive(Debug, Clone)]
pub struct LetInstr {
    pub var: String,
    pub ty: Ty,
    pub expr: Expr,
}

#[derive(Debug, Clone)]
pub enum Stmt {
    Let(LetInstr),
    Return(String),
    Discard,
    Expr(Expr),
}

pub struct QslOptimizer {
    pub opt_level: u32,
}

impl QslOptimizer {
    pub fn new(opt_level: u32) -> Self {
        QslOptimizer { opt_level }
    }

    pub fn optimize(&self, stmts: Vec<Stmt>) -> Vec<Stmt> {
        let mut result = stmts;
        if self.opt_level >= 1 {
            result = self.constant_folding(result);
            result = self.dead_code_elimination(result);
        }
        if self.opt_level >= 2 {
            let mut prev_len = result.len() + 1;
            while result.len() < prev_len {
                prev_len = result.len();
                result = self.copy_propagation(result);
                result = self.constant_folding(result);
                result = self.dead_code_elimination(result);
            }
            result = self.instruction_reordering(result);
        }
        result
    }

    fn constant_folding(&self, stmts: Vec<Stmt>) -> Vec<Stmt> {
        stmts.into_iter().map(|stmt| self.fold_stmt(stmt)).collect()
    }

    fn fold_stmt(&self, stmt: Stmt) -> Stmt {
        match stmt {
            Stmt::Let(LetInstr { var, ty, expr }) => {
                Stmt::Let(LetInstr {
                    var,
                    ty,
                    expr: self.fold_expr(expr),
                })
            }
            Stmt::Expr(expr) => Stmt::Expr(self.fold_expr(expr)),
            other => other,
        }
    }

    fn fold_expr(&self, expr: Expr) -> Expr {
        match expr {
            Expr::BinOp(left, op, right) => {
                let left_folded = self.fold_expr(*left);
                let right_folded = self.fold_expr(*right);
                if let (Expr::Num(l), Expr::Num(r)) = (&left_folded, &right_folded) {
                    let result = match op {
                        BinOp::Add => l + r,
                        BinOp::Sub => l - r,
                        BinOp::Mul => l * r,
                        BinOp::Div => {
                            if r.abs() < 1e-10 {
                                return Expr::BinOp(Box::new(left_folded), op, Box::new(right_folded));
                            }
                            l / r
                        }
                    };
                    return Expr::Num(result);
                }
                Expr::BinOp(Box::new(left_folded), op, Box::new(right_folded))
            }
            Expr::UnaryNeg(inner) => {
                let inner_folded = self.fold_expr(*inner);
                if let Expr::Num(n) = inner_folded {
                    Expr::Num(-n)
                } else {
                    Expr::UnaryNeg(Box::new(inner_folded))
                }
            }
            Expr::Swizzle(inner, sw) => {
                Expr::Swizzle(Box::new(self.fold_expr(*inner)), sw)
            }
            Expr::Construct(name, args) => {
                let folded_args: Vec<Expr> = args.into_iter().map(|a| self.fold_expr(a)).collect();
                Expr::Construct(name, folded_args)
            }
            Expr::Call(name, args) => {
                let folded_args: Vec<Expr> = args.into_iter().map(|a| self.fold_expr(a)).collect();
                Expr::Call(name, folded_args)
            }
            other => other,
        }
    }

    fn dead_code_elimination(&self, stmts: Vec<Stmt>) -> Vec<Stmt> {
        let mut used_vars = std::collections::HashSet::new();

        for stmt in stmts.iter() {
            match stmt {
                Stmt::Return(var) => {
                    used_vars.insert(var.clone());
                }
                Stmt::Expr(expr) => {
                    self.collect_vars(expr, &mut used_vars);
                }
                Stmt::Let(_) | Stmt::Discard => {}
            }
        }

        let mut changed = true;

        while changed {
            changed = false;
            let mut new_used = used_vars.clone();
            for stmt in stmts.iter() {
                if let Stmt::Let(LetInstr { var, expr, .. }) = stmt {
                    if new_used.contains(var) {
                        self.collect_vars(expr, &mut new_used);
                    }
                }
            }
            if new_used.len() != used_vars.len() {
                used_vars = new_used;
                changed = true;
            }
        }

        stmts.into_iter().filter(|stmt| {
            match stmt {
                Stmt::Let(LetInstr { var, .. }) => used_vars.contains(var),
                _ => true,
            }
        }).collect()
    }

    fn collect_vars(&self, expr: &Expr, vars: &mut std::collections::HashSet<String>) {
        match expr {
            Expr::Var(name) => {
                vars.insert(name.clone());
            }
            Expr::BinOp(left, _, right) => {
                self.collect_vars(left, vars);
                self.collect_vars(right, vars);
            }
            Expr::UnaryNeg(inner) => {
                self.collect_vars(inner, vars);
            }
            Expr::Swizzle(inner, _) => {
                self.collect_vars(inner, vars);
            }
            Expr::Construct(_, args) => {
                for arg in args {
                    self.collect_vars(arg, vars);
                }
            }
            Expr::Call(_, args) => {
                for arg in args {
                    self.collect_vars(arg, vars);
                }
            }
            Expr::Num(_) => {}
        }
    }

    fn copy_propagation(&self, stmts: Vec<Stmt>) -> Vec<Stmt> {
        let mut const_map: std::collections::HashMap<String, f32> = std::collections::HashMap::new();
        let mut result = Vec::with_capacity(stmts.len());

        for stmt in stmts {
            match stmt {
                Stmt::Let(LetInstr { var, ty, expr }) => {
                    let propagated = self.propagate_expr(expr, &const_map);
                    if let Expr::Num(n) = &propagated {
                        const_map.insert(var.clone(), *n);
                    }
                    result.push(Stmt::Let(LetInstr { var, ty, expr: propagated }));
                }
                Stmt::Expr(expr) => {
                    result.push(Stmt::Expr(self.propagate_expr(expr, &const_map)));
                }
                Stmt::Return(var_name) => {
                    result.push(Stmt::Return(var_name));
                }
                other => result.push(other),
            }
        }

        result
    }

    fn propagate_expr(&self, expr: Expr, const_map: &std::collections::HashMap<String, f32>) -> Expr {
        match expr {
            Expr::Var(name) => {
                if let Some(val) = const_map.get(&name) {
                    Expr::Num(*val)
                } else {
                    Expr::Var(name)
                }
            }
            Expr::BinOp(left, op, right) => {
                let left_prop = self.propagate_expr(*left, const_map);
                let right_prop = self.propagate_expr(*right, const_map);
                Expr::BinOp(Box::new(left_prop), op, Box::new(right_prop))
            }
            Expr::UnaryNeg(inner) => {
                Expr::UnaryNeg(Box::new(self.propagate_expr(*inner, const_map)))
            }
            Expr::Swizzle(inner, sw) => {
                Expr::Swizzle(Box::new(self.propagate_expr(*inner, const_map)), sw)
            }
            Expr::Construct(name, args) => {
                let prop_args: Vec<Expr> = args.into_iter().map(|a| self.propagate_expr(a, const_map)).collect();
                Expr::Construct(name, prop_args)
            }
            Expr::Call(name, args) => {
                let prop_args: Vec<Expr> = args.into_iter().map(|a| self.propagate_expr(a, const_map)).collect();
                Expr::Call(name, prop_args)
            }
            other => other,
        }
    }

    fn instruction_reordering(&self, stmts: Vec<Stmt>) -> Vec<Stmt> {
        let mut independents: Vec<Stmt> = Vec::new();
        let mut dependents: Vec<Stmt> = Vec::new();
        let mut defined_vars: std::collections::HashSet<String> = std::collections::HashSet::new();

        for stmt in stmts {
            let is_independent = match &stmt {
                Stmt::Let(LetInstr { var, expr, .. }) => {
                    let uses_vars = self.expr_uses_vars(expr, &defined_vars);
                    defined_vars.insert(var.clone());
                    !uses_vars
                }
                Stmt::Expr(expr) => {
                    !self.expr_uses_vars(expr, &defined_vars)
                }
                _ => false,
            };
            if is_independent {
                independents.push(stmt);
            } else {
                dependents.push(stmt);
            }
        }

        let mut result = Vec::with_capacity(independents.len() + dependents.len());
        let mut ind_iter = independents.into_iter();
        let mut dep_iter = dependents.into_iter();

        loop {
            match (ind_iter.next(), dep_iter.next()) {
                (Some(ind), Some(dep)) => {
                    result.push(ind);
                    result.push(dep);
                }
                (Some(ind), None) => {
                    result.push(ind);
                }
                (None, Some(dep)) => {
                    result.push(dep);
                }
                (None, None) => break,
            }
        }

        result
    }

    fn expr_uses_vars(&self, expr: &Expr, vars: &std::collections::HashSet<String>) -> bool {
        match expr {
            Expr::Var(name) => vars.contains(name),
            Expr::BinOp(left, _, right) => {
                self.expr_uses_vars(left, vars) || self.expr_uses_vars(right, vars)
            }
            Expr::UnaryNeg(inner) => self.expr_uses_vars(inner, vars),
            Expr::Swizzle(inner, _) => self.expr_uses_vars(inner, vars),
            Expr::Construct(_, args) => args.iter().any(|a| self.expr_uses_vars(a, vars)),
            Expr::Call(_, args) => args.iter().any(|a| self.expr_uses_vars(a, vars)),
            Expr::Num(_) => false,
        }
    }

    pub fn emit_qsl(&self, stmts: &[Stmt]) -> String {
        let mut output = String::new();
        for stmt in stmts {
            match stmt {
                Stmt::Let(LetInstr { var, ty, expr }) => {
                    let ty_str = Self::ty_to_str(ty);
                    let expr_str = Self::emit_expr(expr);
                    output.push_str(&format!("let {}: {} = {};\n", var, ty_str, expr_str));
                }
                Stmt::Return(var) => {
                    output.push_str(&format!("return {};\n", var));
                }
                Stmt::Discard => {
                    output.push_str("discard;\n");
                }
                Stmt::Expr(expr) => {
                    output.push_str(&format!("{};\n", Self::emit_expr(expr)));
                }
            }
        }
        output
    }

    fn ty_to_str(ty: &Ty) -> &'static str {
        match ty {
            Ty::Scalar => "scalar",
            Ty::V2 => "vec2",
            Ty::V3 => "vec3",
            Ty::V4 => "vec4",
            Ty::Mat4 => "mat4",
        }
    }

    fn emit_expr(expr: &Expr) -> String {
        match expr {
            Expr::Num(n) => {
                if n.fract() == 0.0 {
                    format!("{}.0", n)
                } else {
                    format!("{}", n)
                }
            }
            Expr::Var(name) => name.clone(),
            Expr::Swizzle(inner, sw) => format!("{}.{}", Self::emit_expr(inner), sw),
            Expr::BinOp(left, op, right) => {
                let op_str = match op {
                    BinOp::Add => "+",
                    BinOp::Sub => "-",
                    BinOp::Mul => "*",
                    BinOp::Div => "/",
                };
                format!("({} {} {})", Self::emit_expr(left), op_str, Self::emit_expr(right))
            }
            Expr::UnaryNeg(inner) => format!("-{}", Self::emit_expr(inner)),
            Expr::Construct(name, args) => {
                let args_str: Vec<String> = args.iter().map(|a| Self::emit_expr(a)).collect();
                format!("{}({})", name, args_str.join(", "))
            }
            Expr::Call(name, args) => {
                let args_str: Vec<String> = args.iter().map(|a| Self::emit_expr(a)).collect();
                format!("{}({})", name, args_str.join(", "))
            }
        }
    }

    pub fn optimize_qsl_source(&self, source: &str) -> String {
        let lines: Vec<&str> = source.lines().collect();
        let mut stmts: Vec<Stmt> = Vec::new();
        let mut raw_lines: Vec<(usize, String)> = Vec::new();
        let mut stmt_to_line: Vec<usize> = Vec::new();

        for (i, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('@') || trimmed.starts_with("wave_shader")
                || trimmed.starts_with('{') || trimmed.starts_with('}')
                || trimmed.starts_with("//") || trimmed.starts_with("/*")
                || trimmed.starts_with("cbuffer") || trimmed.starts_with("@constant")
                || trimmed.starts_with("@input") || trimmed.starts_with("@output")
                || trimmed.starts_with("@srv") || trimmed.starts_with("@uav")
                || trimmed.starts_with("@smp") || trimmed.starts_with("@groupshared")
                || trimmed.starts_with("if ") || trimmed.starts_with("if(")
                || trimmed == "break;" || trimmed == "continue;"
                || trimmed.contains("+=") || trimmed.contains("-=")
                || trimmed.contains("*=") || trimmed.contains("/=")
                || (trimmed.contains('=') && !trimmed.starts_with("let ")) {
                raw_lines.push((i, line.to_string()));
                continue;
            }

            if let Some(stmt) = Self::parse_line(trimmed) {
                stmts.push(stmt);
                stmt_to_line.push(i);
            } else {
                raw_lines.push((i, line.to_string()));
            }
        }

        if stmts.is_empty() {
            return source.to_string();
        }

        let optimized = self.optimize(stmts);

        let mut result_lines: Vec<String> = lines.iter().map(|s| s.to_string()).collect();

        for &line_idx in stmt_to_line.iter().rev() {
            result_lines[line_idx] = String::new();
        }

        let optimized_text = self.emit_qsl(&optimized);
        let optimized_lines: Vec<&str> = optimized_text.lines().collect();

        if !stmt_to_line.is_empty() {
            let first_line = stmt_to_line[0];
            let mut new_lines: Vec<String> = Vec::with_capacity(result_lines.len() + optimized_lines.len());
            for i in 0..first_line {
                if !result_lines[i].is_empty() {
                    new_lines.push(result_lines[i].clone());
                }
            }
            for opt_line in &optimized_lines {
                if !opt_line.is_empty() {
                    new_lines.push(opt_line.to_string());
                }
            }
            if first_line < result_lines.len() {
                for i in first_line..result_lines.len() {
                    if !result_lines[i].is_empty() {
                        new_lines.push(result_lines[i].clone());
                    }
                }
            }
            new_lines.join("\n")
        } else {
            result_lines.join("\n")
        }
    }

    fn parse_line(line: &str) -> Option<Stmt> {
        let line = line.trim_end_matches(';').trim();

        if let Some(rest) = line.strip_prefix("let ") {
            let parts: Vec<&str> = rest.splitn(2, ':').collect();
            if parts.len() != 2 {
                return None;
            }
            let var_name = parts[0].trim().to_string();
            let rest = parts[1].trim();
            let type_and_expr: Vec<&str> = rest.splitn(2, '=').collect();
            if type_and_expr.len() != 2 {
                return None;
            }
            let ty_str = type_and_expr[0].trim();
            let expr_str = type_and_expr[1].trim();
            let ty = Self::parse_ty(ty_str)?;
            let expr = Self::parse_expr(expr_str)?;
            Some(Stmt::Let(LetInstr { var: var_name, ty, expr }))
        } else if let Some(rest) = line.strip_prefix("return ") {
            let var_name = rest.trim().to_string();
            Some(Stmt::Return(var_name))
        } else if line == "discard" || line == "wvdiscard" {
            Some(Stmt::Discard)
        } else if !line.is_empty() && (line.contains('(') || line.contains('.')) {
            if let Some(expr) = Self::parse_expr(line) {
                Some(Stmt::Expr(expr))
            } else {
                None
            }
        } else {
            None
        }
    }

    fn parse_ty(s: &str) -> Option<Ty> {
        match s {
            "scalar" | "float" | "int" | "uint" => Some(Ty::Scalar),
            "vec2" | "float2" | "int2" | "uint2" => Some(Ty::V2),
            "vec3" | "float3" | "int3" | "uint3" => Some(Ty::V3),
            "vec4" | "float4" | "int4" | "uint4" => Some(Ty::V4),
            "mat4" | "float4x4" => Some(Ty::Mat4),
            _ => None,
        }
    }

    fn parse_expr(s: &str) -> Option<Expr> {
        let s = s.trim();
        if s.is_empty() {
            return None;
        }

        if s.starts_with('(') && s.ends_with(')') {
            let inner = &s[1..s.len()-1];
            return Self::parse_binop(inner);
        }

        if let Some(rest) = s.strip_prefix('-') {
            if let Some(inner) = Self::parse_expr(rest) {
                return Some(Expr::UnaryNeg(Box::new(inner)));
            }
        }

        if let Some(paren_pos) = s.find('(') {
            if s.ends_with(')') {
                let name = &s[..paren_pos];
                let args_str = &s[paren_pos+1..s.len()-1];
                let args = Self::parse_args(args_str);
                if Self::is_constructor(name) {
                    return Some(Expr::Construct(name.to_string(), args));
                } else {
                    return Some(Expr::Call(name.to_string(), args));
                }
            }
        }

        if let Some(dot_pos) = s.find('.') {
            let left = &s[..dot_pos];
            let sw = &s[dot_pos+1..];
            if !left.is_empty() && !sw.is_empty() && sw.chars().all(|c| "xyzwrgba".contains(c)) {
                if let Some(lhs) = Self::parse_expr(left) {
                    return Some(Expr::Swizzle(Box::new(lhs), sw.to_string()));
                }
            }
        }

        if let Ok(n) = s.parse::<f32>() {
            return Some(Expr::Num(n));
        }

        if Self::is_identifier(s) {
            return Some(Expr::Var(s.to_string()));
        }

        None
    }

    fn parse_binop(s: &str) -> Option<Expr> {
        let s = s.trim();
        let op_chars = ['+', '-', '*', '/'];
        let mut paren_depth = 0;
        let mut op_pos = None;
        let mut op_char = ' ';

        for (i, c) in s.char_indices() {
            match c {
                '(' => paren_depth += 1,
                ')' => paren_depth -= 1,
                _ if paren_depth == 0 && op_chars.contains(&c) => {
                    if i > 0 {
                        let prev = s[..i].chars().last().unwrap();
                        if prev != ' ' && op_pos.is_none() {
                            continue;
                        }
                    }
                    op_pos = Some(i);
                    op_char = c;
                }
                _ => {}
            }
        }

        if let Some(pos) = op_pos {
            let left = &s[..pos].trim();
            let right = &s[pos+1..].trim();
            let op = match op_char {
                '+' => BinOp::Add,
                '-' => BinOp::Sub,
                '*' => BinOp::Mul,
                '/' => BinOp::Div,
                _ => return None,
            };
            let left_expr = Self::parse_expr(left)?;
            let right_expr = Self::parse_expr(right)?;
            Some(Expr::BinOp(Box::new(left_expr), op, Box::new(right_expr)))
        } else {
            Self::parse_expr(s)
        }
    }

    fn parse_args(s: &str) -> Vec<Expr> {
        let mut args = Vec::new();
        let mut current = String::new();
        let mut paren_depth = 0;

        for c in s.chars() {
            match c {
                '(' => {
                    paren_depth += 1;
                    current.push(c);
                }
                ')' => {
                    paren_depth -= 1;
                    current.push(c);
                }
                ',' if paren_depth == 0 => {
                    if let Some(expr) = Self::parse_expr(&current) {
                        args.push(expr);
                    }
                    current.clear();
                }
                _ => {
                    current.push(c);
                }
            }
        }

        if !current.trim().is_empty() {
            if let Some(expr) = Self::parse_expr(&current) {
                args.push(expr);
            }
        }

        args
    }

    fn is_constructor(name: &str) -> bool {
        matches!(name, "vec2" | "vec3" | "vec4" | "float2" | "float3" | "float4" | "mat4" | "float4x4" | "int2" | "int3" | "int4" | "uint2" | "uint3" | "uint4")
    }

    fn is_identifier(s: &str) -> bool {
        if s.is_empty() {
            return false;
        }
        let first = s.chars().next().unwrap();
        first.is_alphabetic() || first == '_'
            && s.chars().all(|c| c.is_alphanumeric() || c == '_')
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_let(var: &str, ty: Ty, expr: Expr) -> Stmt {
        Stmt::Let(LetInstr {
            var: var.to_string(),
            ty,
            expr,
        })
    }

    fn num(n: f32) -> Expr {
        Expr::Num(n)
    }

    fn v(name: &str) -> Expr {
        Expr::Var(name.to_string())
    }

    fn add(l: Expr, r: Expr) -> Expr {
        Expr::BinOp(Box::new(l), BinOp::Add, Box::new(r))
    }

    fn sub(l: Expr, r: Expr) -> Expr {
        Expr::BinOp(Box::new(l), BinOp::Sub, Box::new(r))
    }

    fn mul(l: Expr, r: Expr) -> Expr {
        Expr::BinOp(Box::new(l), BinOp::Mul, Box::new(r))
    }

    fn neg(inner: Expr) -> Expr {
        Expr::UnaryNeg(Box::new(inner))
    }

    #[test]
    fn test_constant_folding_simple() {
        let opt = QslOptimizer::new(1);
        let stmts = vec![
            mk_let("x", Ty::Scalar, add(num(2.0), num(3.0))),
            Stmt::Return("x".to_string()),
        ];
        let result = opt.constant_folding(stmts);
        assert_eq!(result.len(), 2);
        match &result[0] {
            Stmt::Let(li) => {
                assert_eq!(li.var, "x");
                match &li.expr {
                    Expr::Num(n) => assert!((n - 5.0).abs() < 1e-6),
                    _ => panic!("got non-num expr"),
                }
            }
            _ => panic!("got non-let stmt"),
        }
    }

    #[test]
    fn test_constant_folding_nested() {
        let opt = QslOptimizer::new(1);
        let stmts = vec![
            mk_let("x", Ty::Scalar, add(mul(num(2.0), num(3.0)), sub(num(10.0), num(4.0)))),
            Stmt::Return("x".to_string()),
        ];
        let result = opt.constant_folding(stmts);
        match &result[0] {
            Stmt::Let(li) => {
                match &li.expr {
                    Expr::Num(n) => assert!((n - 12.0).abs() < 1e-6, "val={}", n),
                    _ => panic!("got non-num expr"),
                }
            }
            _ => panic!("got non-let stmt"),
        }
    }

    #[test]
    fn test_constant_folding_unary_neg() {
        let opt = QslOptimizer::new(1);
        let stmts = vec![
            mk_let("x", Ty::Scalar, neg(num(5.0))),
            Stmt::Return("x".to_string()),
        ];
        let result = opt.constant_folding(stmts);
        match &result[0] {
            Stmt::Let(li) => {
                match &li.expr {
                    Expr::Num(n) => assert!((n - (-5.0)).abs() < 1e-6),
                    _ => panic!("got non-num expr"),
                }
            }
            _ => {}
        }
    }

    #[test]
    fn test_constant_folding_partial() {
        let opt = QslOptimizer::new(1);
        let stmts = vec![
            mk_let("x", Ty::Scalar, add(v("y"), num(3.0))),
            Stmt::Return("x".to_string()),
        ];
        let result = opt.constant_folding(stmts);
        match &result[0] {
            Stmt::Let(li) => {
                match &li.expr {
                    Expr::BinOp(left, BinOp::Add, right) => {
                        assert!(matches!(&**left, Expr::Var(_)));
                        match &**right {
                            Expr::Num(n) => assert!((n - 3.0).abs() < 1e-6),
                            _ => panic!("right not num"),
                        }
                    }
                    _ => panic!("got non-binop expr"),
                }
            }
            _ => {}
        }
    }

    #[test]
    fn test_dead_code_elimination() {
        let opt = QslOptimizer::new(1);
        let stmts = vec![
            mk_let("unused", Ty::Scalar, num(1.0)),
            mk_let("used", Ty::Scalar, num(2.0)),
            mk_let("result", Ty::Scalar, add(v("used"), num(3.0))),
            Stmt::Return("result".to_string()),
        ];
        let result = opt.dead_code_elimination(stmts);
        let names: Vec<&str> = result.iter().filter_map(|s| {
            if let Stmt::Let(li) = s { Some(li.var.as_str()) } else { None }
        }).collect();
        assert!(!names.contains(&"unused"), "unused var still present");
        assert!(names.contains(&"used"), "used var missing");
        assert!(names.contains(&"result"), "result var missing");
    }

    #[test]
    fn test_dead_code_elimination_chain() {
        let opt = QslOptimizer::new(1);
        let stmts = vec![
            mk_let("a", Ty::Scalar, num(1.0)),
            mk_let("b", Ty::Scalar, add(v("a"), num(2.0))),
            mk_let("c", Ty::Scalar, num(3.0)),
            mk_let("d", Ty::Scalar, add(v("c"), num(4.0))),
            Stmt::Return("b".to_string()),
        ];
        let result = opt.dead_code_elimination(stmts);
        let names: Vec<&str> = result.iter().filter_map(|s| {
            if let Stmt::Let(li) = s { Some(li.var.as_str()) } else { None }
        }).collect();
        assert!(names.contains(&"a"), "a is needed");
        assert!(names.contains(&"b"), "b is returned");
        assert!(!names.contains(&"c"), "c is unused");
        assert!(!names.contains(&"d"), "d is unused");
    }

    #[test]
    fn test_dead_code_elimination_keeps_side_effects() {
        let opt = QslOptimizer::new(1);
        let stmts = vec![
            mk_let("x", Ty::Scalar, num(1.0)),
            Stmt::Expr(Expr::Call("do_something".to_string(), vec![])),
            Stmt::Return("x".to_string()),
        ];
        let result = opt.dead_code_elimination(stmts);
        let has_expr = result.iter().any(|s| matches!(s, Stmt::Expr(_)));
        assert!(has_expr, "expr stmt was removed");
    }

    #[test]
    fn test_copy_propagation() {
        let opt = QslOptimizer::new(2);
        let stmts = vec![
            mk_let("a", Ty::Scalar, num(5.0)),
            mk_let("b", Ty::Scalar, add(v("a"), num(3.0))),
            Stmt::Return("b".to_string()),
        ];
        let result = opt.copy_propagation(stmts);
        match &result[1] {
            Stmt::Let(li) => {
                assert_eq!(li.var, "b");
                match &li.expr {
                    Expr::BinOp(left, _, _) => {
                        match &**left {
                            Expr::Num(n) => assert!((n - 5.0).abs() < 1e-6, "val={}", n),
                            _ => panic!("left not num"),
                        }
                    }
                    _ => panic!("got non-binop"),
                }
            }
            _ => panic!("got non-let for b"),
        }
    }

    #[test]
    fn test_copy_propagation_chain() {
        let opt = QslOptimizer::new(2);
        let stmts = vec![
            mk_let("a", Ty::Scalar, num(2.0)),
            mk_let("b", Ty::Scalar, v("a")),
            mk_let("c", Ty::Scalar, mul(v("b"), num(3.0))),
            Stmt::Return("c".to_string()),
        ];
        let result = opt.copy_propagation(stmts);
        match &result[2] {
            Stmt::Let(li) => {
                assert_eq!(li.var, "c");
                match &li.expr {
                    Expr::BinOp(left, _, _) => {
                        assert!(matches!(&**left, Expr::Num(_)), "left should be num");
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    #[test]
    fn test_optimize_preserves_result() {
        let opt = QslOptimizer::new(2);
        let stmts = vec![
            mk_let("a", Ty::Scalar, num(10.0)),
            mk_let("b", Ty::Scalar, num(5.0)),
            mk_let("c", Ty::Scalar, add(v("a"), v("b"))),
            mk_let("d", Ty::Scalar, mul(v("c"), num(2.0))),
            Stmt::Return("d".to_string()),
        ];
        let optimized = opt.optimize(stmts);
        assert_eq!(optimized.len(), 2);
        match &optimized[0] {
            Stmt::Let(li) => {
                match &li.expr {
                    Expr::Num(n) => assert!((n - 30.0).abs() < 1e-6, "val={}", n),
                    _ => panic!("got non-num"),
                }
            }
            _ => {}
        }
    }

    #[test]
    fn test_optimize_reduces_instructions() {
        let opt = QslOptimizer::new(2);
        let stmts = vec![
            mk_let("a", Ty::Scalar, num(2.0)),
            mk_let("b", Ty::Scalar, num(3.0)),
            mk_let("c", Ty::Scalar, add(v("a"), v("b"))),
            mk_let("d", Ty::Scalar, num(4.0)),
            mk_let("e", Ty::Scalar, mul(v("c"), v("d"))),
            mk_let("f", Ty::Scalar, num(100.0)),
            Stmt::Return("e".to_string()),
        ];
        let orig = stmts.len();
        let optimized = opt.optimize(stmts);
        let opt_count = optimized.len();
        assert!(opt_count < orig, "count: {} -> {}", orig, opt_count);
    }

    #[test]
    fn test_opt_level_zero_no_change() {
        let opt = QslOptimizer::new(0);
        let stmts = vec![
            mk_let("unused", Ty::Scalar, add(num(2.0), num(3.0))),
            Stmt::Return("unused".to_string()),
        ];
        let result = opt.optimize(stmts.clone());
        assert_eq!(result.len(), stmts.len());
    }

    #[test]
    fn test_instruction_reordering() {
        let opt = QslOptimizer::new(2);
        let stmts = vec![
            mk_let("a", Ty::Scalar, num(1.0)),
            mk_let("b", Ty::Scalar, num(2.0)),
            mk_let("c", Ty::Scalar, add(v("a"), num(3.0))),
            mk_let("d", Ty::Scalar, num(4.0)),
            Stmt::Return("c".to_string()),
        ];
        let result = opt.instruction_reordering(stmts);
        assert_eq!(result.len(), 5);
    }

    #[test]
    fn test_full_optimization_pipeline() {
        let opt = QslOptimizer::new(2);
        let stmts = vec![
            mk_let("unused1", Ty::Scalar, num(999.0)),
            mk_let("x", Ty::Scalar, add(num(10.0), num(20.0))),
            mk_let("unused2", Ty::Scalar, v("unused1")),
            mk_let("y", Ty::Scalar, mul(v("x"), num(2.0))),
            mk_let("z", Ty::Scalar, sub(v("y"), num(5.0))),
            Stmt::Return("z".to_string()),
        ];
        let result = opt.optimize(stmts);
        let let_count = result.iter().filter(|s| matches!(s, Stmt::Let(_))).count();
        assert!(let_count <= 2, "let count = {}", let_count);
        if let Some(Stmt::Let(li)) = result.first() {
            if let Expr::Num(n) = &li.expr {
                assert!((n - 55.0).abs() < 1e-6, "val={}", n);
            }
        }
    }

    #[test]
    fn test_emit_qsl_basic() {
        let opt = QslOptimizer::new(1);
        let stmts = vec![
            mk_let("x", Ty::Scalar, add(num(2.0), num(3.0))),
            Stmt::Return("x".to_string()),
        ];
        let output = opt.emit_qsl(&stmts);
        assert!(output.contains("let x:"));
        assert!(output.contains("return x"));
    }

    #[test]
    fn test_optimize_qsl_source_simple() {
        let opt = QslOptimizer::new(2);
        let source = r#"wave_shader test {
@vertex
    let a: scalar = 10.0;
    let b: scalar = 5.0;
    let c: scalar = (a + b);
    let d: scalar = (c * 2.0);
    return d;
}"#;
        let result = opt.optimize_qsl_source(source);
        assert!(result.contains("wave_shader"));
        assert!(result.contains("@vertex"));
        let let_count = result.matches("let ").count();
        assert!(let_count < 4, "let count = {}", let_count);
    }

    #[test]
    fn test_parse_let_stmt() {
        let line = "let x: scalar = (2.0 + 3.0);";
        let stmt = QslOptimizer::parse_line(line);
        assert!(stmt.is_some());
        if let Some(Stmt::Let(li)) = stmt {
            assert_eq!(li.var, "x");
            assert_eq!(li.ty, Ty::Scalar);
            match &li.expr {
                Expr::BinOp(_, BinOp::Add, _) => {}
                _ => panic!("expected binop add"),
            }
        }
    }

    #[test]
    fn test_parse_return_stmt() {
        let line = "return result;";
        let stmt = QslOptimizer::parse_line(line);
        assert!(stmt.is_some());
        match stmt {
            Some(Stmt::Return(v)) => assert_eq!(v, "result"),
            _ => panic!("expected return"),
        }
    }

    #[test]
    fn test_parse_vec4_construct() {
        let line = "let col: vec4 = vec4(1.0, 0.0, 0.0, 1.0);";
        let stmt = QslOptimizer::parse_line(line);
        assert!(stmt.is_some());
    }

    #[test]
    fn test_parse_func_call() {
        let line = "let val: scalar = sin(3.14);";
        let stmt = QslOptimizer::parse_line(line);
        assert!(stmt.is_some());
    }
}
