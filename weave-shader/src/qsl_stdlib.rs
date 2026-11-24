use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StdlibFunc {
    Sin, Cos, Tan,
    Asin, Acos, Atan, Atan2,
    Exp, Exp2, Log, Log2, Sqrt, Rsqrt, Pow,
    Abs, Sign, Floor, Ceil, Round, Trunc, Frac,
    Min, Max, Clamp, Saturate, Lerp, Smoothstep,
    Length, Distance, Dot, Cross, Normalize, Reflect, Refract,
    Mul, Transpose, Determinant, Inverse,
    Float, Int, Uint, Bool,
    Step, Fma, Mod, Remainder,
}

#[derive(Debug, Clone)]
pub struct StdlibFuncInfo {
    pub name: &'static str,
    pub func: StdlibFunc,
    pub arg_count: usize,
    pub return_type: &'static str,
    pub arg_types: &'static [&'static str],
}

pub fn get_stdlib_funcs() -> Vec<StdlibFuncInfo> {
    vec![
        StdlibFuncInfo { name: "sin", func: StdlibFunc::Sin, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "cos", func: StdlibFunc::Cos, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "tan", func: StdlibFunc::Tan, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "asin", func: StdlibFunc::Asin, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "acos", func: StdlibFunc::Acos, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "atan", func: StdlibFunc::Atan, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "atan2", func: StdlibFunc::Atan2, arg_count: 2, return_type: "scalar", arg_types: &["scalar", "scalar"] },
        StdlibFuncInfo { name: "exp", func: StdlibFunc::Exp, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "exp2", func: StdlibFunc::Exp2, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "log", func: StdlibFunc::Log, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "log2", func: StdlibFunc::Log2, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "sqrt", func: StdlibFunc::Sqrt, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "rsqrt", func: StdlibFunc::Rsqrt, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "pow", func: StdlibFunc::Pow, arg_count: 2, return_type: "scalar", arg_types: &["scalar", "scalar"] },
        StdlibFuncInfo { name: "abs", func: StdlibFunc::Abs, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "sign", func: StdlibFunc::Sign, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "floor", func: StdlibFunc::Floor, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "ceil", func: StdlibFunc::Ceil, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "round", func: StdlibFunc::Round, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "trunc", func: StdlibFunc::Trunc, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "frac", func: StdlibFunc::Frac, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "min", func: StdlibFunc::Min, arg_count: 2, return_type: "scalar", arg_types: &["scalar", "scalar"] },
        StdlibFuncInfo { name: "max", func: StdlibFunc::Max, arg_count: 2, return_type: "scalar", arg_types: &["scalar", "scalar"] },
        StdlibFuncInfo { name: "clamp", func: StdlibFunc::Clamp, arg_count: 3, return_type: "scalar", arg_types: &["scalar", "scalar", "scalar"] },
        StdlibFuncInfo { name: "saturate", func: StdlibFunc::Saturate, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "lerp", func: StdlibFunc::Lerp, arg_count: 3, return_type: "scalar", arg_types: &["scalar", "scalar", "scalar"] },
        StdlibFuncInfo { name: "smoothstep", func: StdlibFunc::Smoothstep, arg_count: 3, return_type: "scalar", arg_types: &["scalar", "scalar", "scalar"] },
        StdlibFuncInfo { name: "length", func: StdlibFunc::Length, arg_count: 1, return_type: "scalar", arg_types: &["vec3"] },
        StdlibFuncInfo { name: "distance", func: StdlibFunc::Distance, arg_count: 2, return_type: "scalar", arg_types: &["vec3", "vec3"] },
        StdlibFuncInfo { name: "dot", func: StdlibFunc::Dot, arg_count: 2, return_type: "scalar", arg_types: &["vec3", "vec3"] },
        StdlibFuncInfo { name: "cross", func: StdlibFunc::Cross, arg_count: 2, return_type: "vec3", arg_types: &["vec3", "vec3"] },
        StdlibFuncInfo { name: "normalize", func: StdlibFunc::Normalize, arg_count: 1, return_type: "vec3", arg_types: &["vec3"] },
        StdlibFuncInfo { name: "reflect", func: StdlibFunc::Reflect, arg_count: 2, return_type: "vec3", arg_types: &["vec3", "vec3"] },
        StdlibFuncInfo { name: "refract", func: StdlibFunc::Refract, arg_count: 3, return_type: "vec3", arg_types: &["vec3", "vec3", "scalar"] },
        StdlibFuncInfo { name: "mul", func: StdlibFunc::Mul, arg_count: 2, return_type: "vec4", arg_types: &["mat4", "vec4"] },
        StdlibFuncInfo { name: "transpose", func: StdlibFunc::Transpose, arg_count: 1, return_type: "mat4", arg_types: &["mat4"] },
        StdlibFuncInfo { name: "determinant", func: StdlibFunc::Determinant, arg_count: 1, return_type: "scalar", arg_types: &["mat4"] },
        StdlibFuncInfo { name: "inverse", func: StdlibFunc::Inverse, arg_count: 1, return_type: "mat4", arg_types: &["mat4"] },
        StdlibFuncInfo { name: "float", func: StdlibFunc::Float, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "int", func: StdlibFunc::Int, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "uint", func: StdlibFunc::Uint, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "bool", func: StdlibFunc::Bool, arg_count: 1, return_type: "scalar", arg_types: &["scalar"] },
        StdlibFuncInfo { name: "step", func: StdlibFunc::Step, arg_count: 2, return_type: "scalar", arg_types: &["scalar", "scalar"] },
        StdlibFuncInfo { name: "fma", func: StdlibFunc::Fma, arg_count: 3, return_type: "scalar", arg_types: &["scalar", "scalar", "scalar"] },
        StdlibFuncInfo { name: "mod", func: StdlibFunc::Mod, arg_count: 2, return_type: "scalar", arg_types: &["scalar", "scalar"] },
        StdlibFuncInfo { name: "remainder", func: StdlibFunc::Remainder, arg_count: 2, return_type: "scalar", arg_types: &["scalar", "scalar"] },
    ]
}

pub fn lookup_stdlib(name: &str) -> Option<StdlibFuncInfo> {
    let funcs = get_stdlib_funcs();
    funcs.into_iter().find(|f| f.name == name)
}

pub fn build_stdlib_map() -> HashMap<String, StdlibFuncInfo> {
    let mut map = HashMap::new();
    for f in get_stdlib_funcs() {
        map.insert(f.name.to_string(), f);
    }
    map
}
