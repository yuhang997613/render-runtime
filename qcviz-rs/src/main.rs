// qcviz-rs - quantum circuit visualization renderer (Rust, zero-dep SVG)
use std::env;
use std::fs;
use std::process::ExitCode;
const BG: &str = "#0b0f1a";
const GRID: &str = "#16203a";
const LANE: &str = "#2c3e5f";
const INK: &str = "#e8eefc";
const CYAN: &str = "#7dd3fc";
const GOLD: &str = "#fbbf24";
const VIOLET: &str = "#a78bfa";
const ROSE: &str = "#fb7185";
const MUT: &str = "#64748b";
struct Op { name: String, q: i32, ctrl: i32, imm: i64, kind: String }
struct Spec { title: String, qubits: i32, results: Vec<String>, ops: Vec<Op> }
fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}
fn parse_spec(text: &str) -> Spec {
    let mut sp = Spec { title: "quantum circuit".into(), qubits: 2, results: vec![], ops: vec![] };
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() { continue; }
        let mut it = line.splitn(2, char::is_whitespace);
        let tag = it.next().unwrap_or("");
        let rest = it.next().unwrap_or("").trim();
        match tag {
            "title" => sp.title = rest.to_string(),
            "qubits" => sp.qubits = rest.parse().unwrap_or(2),
            "result" => sp.results.push(rest.to_string()),
            "op" => {
                let p: Vec<&str> = rest.split_whitespace().collect();
                if p.len() >= 6 {
                    sp.ops.push(Op { name: p[0].to_string(), q: p[1].parse().unwrap_or(0),
                                     ctrl: p[3].parse().unwrap_or(-1), imm: p[4].parse().unwrap_or(0),
                                     kind: p[5].to_string() });
                }
            }
            _ => {}
        }
    }
    sp
}
fn lane_y(q: i32, qubits: i32) -> f64 { 90.0 + (q as f64 - (qubits as f64 - 1.0) / 2.0) * 66.0 }
fn op_color(op: &Op) -> &'static str {
    match op.kind.as_str() { "gate" => CYAN, "wave" => VIOLET, "sys" => GOLD, "meas" => ROSE, _ => "#2dd4bf" }
}
fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 { eprintln!("usage: qcviz-render <spec.txt> <out.svg>"); return ExitCode::FAILURE; }
    let text = match fs::read_to_string(&args[1]) {
        Ok(t) => t,
        Err(e) => { eprintln!("read spec: {e}"); return ExitCode::FAILURE; }
    };
    let sp = parse_spec(&text);
    let width = 940.0f64;
    let n_ops = sp.ops.len().max(1);
    let x0 = 150.0f64;
    let step = ((width - x0 - 60.0) / n_ops as f64).min(150.0).max(72.0);
    let top = lane_y(0, sp.qubits);
    let bottom = lane_y(sp.qubits - 1, sp.qubits);
    let height = (bottom + 120.0).max(380.0);
    let mut s = String::with_capacity(16 * 1024);
    s.push_str(&format!("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height:.0}\" viewBox=\"0 0 {width} {height:.0}\">\n"));
    s.push_str(&format!("<rect width=\"100%\" height=\"100%\" fill=\"{BG}\" rx=\"14\"/>\n"));
    for q in 0..sp.qubits {
        let y = lane_y(q, sp.qubits);
        s.push_str(&format!("<line x1=\"{x0}\" y1=\"{y:.1}\" x2=\"{:.1}\" y2=\"{y:.1}\" stroke=\"{LANE}\" stroke-width=\"2\"/>\n", width - 40.0));
        s.push_str(&format!("<text x=\"{:.1}\" y=\"{y:.1}\" fill=\"{INK}\" font-size=\"15\" text-anchor=\"end\" dominant-baseline=\"central\" font-family=\"monospace\">q{q}</text>\n", x0 - 14.0));
    }
    let mut ci = 0usize;
    for op in &sp.ops {
        let x = x0 + ci as f64 * step + step / 2.0;
        let y = lane_y(op.q, sp.qubits);
        let color = op_color(op);
        match op.kind.as_str() {
            "sys" => {
                s.push_str(&format!("<line x1=\"{x:.1}\" y1=\"{top:.1}\" x2=\"{x:.1}\" y2=\"{bottom:.1}\" stroke=\"{color}\" stroke-width=\"2\" stroke-dasharray=\"5 5\" opacity=\"0.85\"/>\n"));
                s.push_str(&format!("<text x=\"{x:.1}\" y=\"{top:.1}\" fill=\"{color}\" font-size=\"11\" text-anchor=\"middle\" font-family=\"monospace\">BARRIER</text>\n"));
            }
            "meas" => {
                s.push_str(&format!("<rect x=\"{:.1}\" y=\"{:.1}\" width=\"34\" height=\"26\" rx=\"6\" fill=\"none\" stroke=\"{color}\" stroke-width=\"2\"/>\n", x - 17.0, y - 13.0));
                s.push_str(&format!("<text x=\"{x:.1}\" y=\"{y:.1}\" fill=\"{color}\" font-size=\"13\" text-anchor=\"middle\" dominant-baseline=\"central\" font-family=\"monospace\">M</text>\n"));
            }
            "gate" | "wave" => {
                let label = if op.name.len() <= 4 { op.name.clone() } else { op.name[..4].to_string() };
                if op.name == "CNOT" {
                    let cy = lane_y(op.ctrl, sp.qubits);
                    s.push_str(&format!("<line x1=\"{x:.1}\" y1=\"{cy:.1}\" x2=\"{x:.1}\" y2=\"{y:.1}\" stroke=\"{color}\" stroke-width=\"2\"/>\n"));
                    s.push_str(&format!("<circle cx=\"{x:.1}\" cy=\"{cy:.1}\" r=\"5\" fill=\"{color}\"/>\n"));
                    s.push_str(&format!("<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"13\" fill=\"none\" stroke=\"{color}\" stroke-width=\"2\"/>\n"));
                } else {
                    let w = if op.kind == "wave" { 46.0 } else { 40.0 };
                    let h = 30.0f64;
                    let rx = if op.kind == "wave" { 15.0 } else { 8.0 };
                    s.push_str(&format!("<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{w}\" height=\"{h}\" rx=\"{rx}\" fill=\"{color}\" opacity=\"0.15\"/>\n", x - w / 2.0, y - h / 2.0));
                    s.push_str(&format!("<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{w}\" height=\"{h}\" rx=\"{rx}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"2\"/>\n", x - w / 2.0, y - h / 2.0));
                    s.push_str(&format!("<text x=\"{x:.1}\" y=\"{y:.1}\" fill=\"{color}\" font-size=\"12\" text-anchor=\"middle\" dominant-baseline=\"central\" font-family=\"monospace\">{label}</text>\n"));
                    if op.imm != 0 {
                        s.push_str(&format!("<text x=\"{x:.1}\" y=\"{:.1}\" fill=\"{MUT}\" font-size=\"10\" text-anchor=\"middle\" font-family=\"monospace\">imm={}</text>\n", y + 22.0, op.imm));
                    }
                }
            }
            _ => {}
        }
        ci += 1;
    }
    s.push_str(&format!("<text x=\"36\" y=\"44\" fill=\"{INK}\" font-size=\"21\" font-family=\"monospace\">{}</text>\n", esc(&sp.title)));
    s.push_str(&format!("<text x=\"{width}\" y=\"44\" fill=\"{MUT}\" font-size=\"13\" text-anchor=\"end\" font-family=\"monospace\">qcviz-rs (Rust renderer)</text>\n"));
    if !sp.results.is_empty() {
        let ry = height - 72.0;
        s.push_str(&format!("<line x1=\"36\" y1=\"{ry:.1}\" x2=\"{:.1}\" y2=\"{ry:.1}\" stroke=\"{GRID}\" stroke-width=\"1\"/>\n", width - 36.0));
        let mut rx = 40.0;
        for r in &sp.results {
            let (k, v) = match r.split_once('=') { Some((a, b)) => (a, b), None => (r.as_str(), "") };
            s.push_str(&format!("<text x=\"{rx:.1}\" y=\"{:.1}\" font-size=\"13\" font-family=\"monospace\">", ry + 24.0));
            s.push_str(&format!("<tspan fill=\"{GOLD}\">{}</tspan>", esc(k)));
            s.push_str("<tspan fill=\"#8899bb\"> = </tspan>");
            s.push_str(&format!("<tspan fill=\"{INK}\">{}</tspan>", esc(v)));
            s.push_str("</text>\n");
            rx += 210.0;
        }
    }
    s.push_str("</svg>\n");
    if let Err(e) = fs::write(&args[2], &s) { eprintln!("write svg: {e}"); return ExitCode::FAILURE; }
    println!("SVG-OK bytes={} ops={} qubits={} title={}", s.len(), sp.ops.len(), sp.qubits, esc(&sp.title));
    ExitCode::SUCCESS
}