use std::collections::HashMap;

#[derive(Debug, Clone)]
pub enum ProfilerEvent {
    BeginRange { name: String, timestamp_ns: u64 },
    EndRange { name: String, timestamp_ns: u64 },
    Marker { name: String, timestamp_ns: u64 },
    Counter { name: String, value: u64, timestamp_ns: u64 },
}

#[derive(Debug, Clone, Default)]
pub struct RangeStats {
    pub name: String,
    pub call_count: u64,
    pub total_time_ns: u64,
    pub min_time_ns: u64,
    pub max_time_ns: u64,
    pub total_wave_ops: u64,
}

impl RangeStats {
    pub fn avg_time_ns(&self) -> u64 {
        if self.call_count == 0 { 0 } else { self.total_time_ns / self.call_count }
    }

    pub fn total_time_ms(&self) -> f64 {
        self.total_time_ns as f64 / 1_000_000.0
    }
}

#[derive(Debug, Clone)]
pub struct Profiler {
    events: Vec<ProfilerEvent>,
    range_stack: Vec<(String, u64)>,
    stats: HashMap<String, RangeStats>,
    counters: HashMap<String, u64>,
    enabled: bool,
    wave_ops_counter: u64,
    start_time: std::time::Instant,
}

impl Profiler {
    pub fn new() -> Self {
        Self {
            events: Vec::new(),
            range_stack: Vec::new(),
            stats: HashMap::new(),
            counters: HashMap::new(),
            enabled: true,
            wave_ops_counter: 0,
            start_time: std::time::Instant::now(),
        }
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    pub fn begin_range(&mut self, name: &str) {
        if !self.enabled {
            return;
        }
        let timestamp_ns = self.start_time.elapsed().as_nanos() as u64;
        let name = name.to_string();
        self.events.push(ProfilerEvent::BeginRange {
            name: name.clone(),
            timestamp_ns,
        });
        self.range_stack.push((name, timestamp_ns));
    }

    pub fn end_range(&mut self, name: &str) {
        if !self.enabled {
            return;
        }
        let timestamp_ns = self.start_time.elapsed().as_nanos() as u64;
        let name = name.to_string();
        self.events.push(ProfilerEvent::EndRange {
            name: name.clone(),
            timestamp_ns,
        });

        if let Some(pos) = self.range_stack.iter().rposition(|(n, _)| n == &name) {
            let (_, start_ns) = self.range_stack.remove(pos);
            let duration = timestamp_ns.saturating_sub(start_ns);

            let stats = self.stats.entry(name.clone()).or_insert_with(|| RangeStats {
                name: name.clone(),
                min_time_ns: u64::MAX,
                ..Default::default()
            });
            stats.call_count += 1;
            stats.total_time_ns += duration;
            stats.min_time_ns = stats.min_time_ns.min(duration);
            stats.max_time_ns = stats.max_time_ns.max(duration);
            stats.total_wave_ops += self.wave_ops_counter;
        }
    }

    pub fn mark(&mut self, name: &str) {
        if !self.enabled {
            return;
        }
        let timestamp_ns = self.start_time.elapsed().as_nanos() as u64;
        self.events.push(ProfilerEvent::Marker {
            name: name.to_string(),
            timestamp_ns,
        });
    }

    pub fn set_counter(&mut self, name: &str, value: u64) {
        if !self.enabled {
            return;
        }
        let timestamp_ns = self.start_time.elapsed().as_nanos() as u64;
        self.counters.insert(name.to_string(), value);
        self.events.push(ProfilerEvent::Counter {
            name: name.to_string(),
            value,
            timestamp_ns,
        });
    }

    pub fn add_counter(&mut self, name: &str, delta: u64) {
        if !self.enabled {
            return;
        }
        let current = self.counters.get(name).copied().unwrap_or(0);
        let new_value = current + delta;
        self.set_counter(name, new_value);
    }

    pub fn add_wave_ops(&mut self, ops: u64) {
        if !self.enabled {
            return;
        }
        self.wave_ops_counter += ops;
    }

    pub fn compute_stats(&mut self) {
        for event in &self.events.clone() {
            if let ProfilerEvent::EndRange { name, timestamp_ns } = event {
                if let Some(pos) = self.find_begin_range(name, *timestamp_ns) {
                    if let ProfilerEvent::BeginRange { timestamp_ns: start_ns, .. } = &self.events[pos] {
                        let duration = timestamp_ns.saturating_sub(*start_ns);
                        let stats = self.stats.entry(name.clone()).or_insert_with(|| RangeStats {
                            name: name.clone(),
                            min_time_ns: u64::MAX,
                            ..Default::default()
                        });
                        if stats.call_count == 0 {
                            stats.call_count = 1;
                            stats.total_time_ns = duration;
                            stats.min_time_ns = duration;
                            stats.max_time_ns = duration;
                        }
                    }
                }
            }
        }
    }

    fn find_begin_range(&self, name: &str, before_ns: u64) -> Option<usize> {
        let mut depth = 0;
        for (i, event) in self.events.iter().enumerate().rev() {
            match event {
                ProfilerEvent::EndRange { name: n, timestamp_ns: ts } if n == name && *ts < before_ns => {
                    depth += 1;
                }
                ProfilerEvent::BeginRange { name: n, timestamp_ns: ts } if n == name && *ts < before_ns => {
                    if depth == 0 {
                        return Some(i);
                    }
                    depth -= 1;
                }
                _ => {}
            }
        }
        None
    }

    pub fn get_stats(&self) -> &HashMap<String, RangeStats> {
        &self.stats
    }

    pub fn total_time_ns(&self) -> u64 {
        0
    }

    pub fn reset(&mut self) {
        self.events.clear();
        self.range_stack.clear();
        self.stats.clear();
        self.counters.clear();
        self.wave_ops_counter = 0;
    }

    pub fn generate_report(&self) -> String {
        let mut report = String::new();
        report.push_str("========================================\n");
        report.push_str("  P8d Profiler Performance Report\n");
        report.push_str("========================================\n\n");

        let total_time_ms: f64 = self.stats.values().map(|s| s.total_time_ns as f64).sum::<f64>() / 1_000_000.0;
        report.push_str(&format!("Total Time: {:.3} ms\n", total_time_ms));
        report.push_str(&format!("Total Wave Ops: {}\n\n", self.wave_ops_counter));

        if self.stats.is_empty() {
            report.push_str("No range statistics available.\n");
        } else {
            let mut sorted_stats: Vec<&RangeStats> = self.stats.values().collect();
            sorted_stats.sort_by(|a, b| b.total_time_ns.cmp(&a.total_time_ns));

            report.push_str(&format!("{:<25} {:>8} {:>12} {:>12} {:>12} {:>12} {:>14}\n",
                "Name", "Calls", "Total(ms)", "Avg(us)", "Min(us)", "Max(us)", "Wave Ops"));
            report.push_str(&format!("{:-<25}-{:->8}-{:->12}-{:->12}-{:->12}-{:->12}-{:->14}\n",
                "", "", "", "", "", "", ""));

            for stats in &sorted_stats {
                report.push_str(&format!("{:<25} {:>8} {:>12.3} {:>12.3} {:>12.3} {:>12.3} {:>14}\n",
                    stats.name,
                    stats.call_count,
                    stats.total_time_ms(),
                    stats.avg_time_ns() as f64 / 1_000.0,
                    if stats.min_time_ns == u64::MAX { 0.0 } else { stats.min_time_ns as f64 / 1_000.0 },
                    stats.max_time_ns as f64 / 1_000.0,
                    stats.total_wave_ops,
                ));
            }
        }

        if !self.counters.is_empty() {
            report.push_str("\n--- Counters ---\n");
            let mut sorted_counters: Vec<(&String, &u64)> = self.counters.iter().collect();
            sorted_counters.sort_by(|a, b| a.0.cmp(b.0));
            for (name, value) in &sorted_counters {
                report.push_str(&format!("  {}: {}\n", name, value));
            }
        }

        report.push_str("\n========================================\n");
        report
    }

    pub fn generate_flame_graph(&self, max_width: usize) -> String {
        let mut graph = String::new();
        graph.push_str("Flame Graph (by total time)\n");
        graph.push_str(&format!("{:-<width$}\n", "", width = max_width + 30));

        if self.stats.is_empty() {
            graph.push_str("No data available.\n");
            return graph;
        }

        let total_time: u64 = self.stats.values().map(|s| s.total_time_ns).sum::<u64>().max(1);
        let mut sorted_stats: Vec<&RangeStats> = self.stats.values().collect();
        sorted_stats.sort_by(|a, b| b.total_time_ns.cmp(&a.total_time_ns));

        for stats in &sorted_stats {
            let ratio = stats.total_time_ns as f64 / total_time as f64;
            let bar_width = (ratio * max_width as f64) as usize;
            let bar = "#".repeat(bar_width.max(1).min(max_width));
            let pct = ratio * 100.0;
            graph.push_str(&format!("{:<25} [{:<width$}] {:>6.2}%\n",
                stats.name, bar, pct, width = max_width));
        }

        graph.push_str(&format!("{:-<width$}\n", "", width = max_width + 30));
        graph
    }

    pub fn generate_timeline(&self, width: usize) -> String {
        let mut timeline = String::new();
        timeline.push_str("Timeline View\n");
        timeline.push_str(&format!("{:-<width$}\n", "", width = width + 30));

        if self.events.is_empty() {
            timeline.push_str("No events recorded.\n");
            return timeline;
        }

        let max_ts: u64 = self.events.iter().map(|e| match e {
            ProfilerEvent::BeginRange { timestamp_ns, .. } => *timestamp_ns,
            ProfilerEvent::EndRange { timestamp_ns, .. } => *timestamp_ns,
            ProfilerEvent::Marker { timestamp_ns, .. } => *timestamp_ns,
            ProfilerEvent::Counter { timestamp_ns, .. } => *timestamp_ns,
        }).max().unwrap_or(1);
        let total_ns = max_ts.max(1);
        let mut active_ranges: Vec<(String, u64)> = Vec::new();
        let mut timeline_rows: Vec<(String, Vec<(u64, u64)>)> = Vec::new();

        for event in &self.events {
            match event {
                ProfilerEvent::BeginRange { name, timestamp_ns } => {
                    active_ranges.push((name.clone(), *timestamp_ns));
                }
                ProfilerEvent::EndRange { name, timestamp_ns } => {
                    if let Some(pos) = active_ranges.iter().rposition(|(n, _)| n == name) {
                        let (range_name, start_ns) = active_ranges.remove(pos);
                        let row = timeline_rows.iter_mut().find(|(n, _)| n == &range_name);
                        match row {
                            Some((_, intervals)) => intervals.push((start_ns, *timestamp_ns)),
                            None => timeline_rows.push((range_name, vec![(start_ns, *timestamp_ns)])),
                        }
                    }
                }
                _ => {}
            }
        }

        for (name, intervals) in &timeline_rows {
            let mut line = vec![' '; width];
            for (start, end) in intervals {
                let start_col = (*start as f64 / total_ns as f64 * width as f64) as usize;
                let end_col = ((*end as f64 / total_ns as f64 * width as f64) as usize).min(width);
                let start_col = start_col.min(width.saturating_sub(1));
                for i in start_col..end_col {
                    line[i] = '█';
                }
            }
            timeline.push_str(&format!("{:<25} |{}|\n", name, line.iter().collect::<String>()));
        }

        let markers: Vec<(&str, u64)> = self.events.iter()
            .filter_map(|e| match e {
                ProfilerEvent::Marker { name, timestamp_ns } => Some((name.as_str(), *timestamp_ns)),
                _ => None,
            })
            .collect();

        if !markers.is_empty() {
            let mut marker_line = vec![' '; width];
            for (_, ts) in &markers {
                let col = (*ts as f64 / total_ns as f64 * width as f64) as usize;
                let col = col.min(width.saturating_sub(1));
                marker_line[col] = '▲';
            }
            timeline.push_str(&format!("{:<25} |{}|\n", "Markers", marker_line.iter().collect::<String>()));
        }

        timeline.push_str(&format!("{:-<width$}\n", "", width = width + 30));
        timeline.push_str(&format!("  0%{:>width$}100%\n", "", width = width - 4));
        timeline
    }
}

impl Default for Profiler {
    fn default() -> Self {
        Self::new()
    }
}

pub mod render_regions {
    pub const FRAME: &str = "Frame";
    pub const CULLING: &str = "Culling";
    pub const VERTEX_SHADER: &str = "VertexShader";
    pub const HULL_SHADER: &str = "HullShader";
    pub const DOMAIN_SHADER: &str = "DomainShader";
    pub const GEOMETRY_SHADER: &str = "GeometryShader";
    pub const RASTERIZATION: &str = "Rasterization";
    pub const FRAGMENT_SHADER: &str = "FragmentShader";
    pub const OUTPUT_MERGER: &str = "OutputMerger";
}

pub mod compute_regions {
    pub const DISPATCH: &str = "Dispatch";
    pub const KERNEL_EXECUTION: &str = "KernelExecution";
    pub const MEMORY_BARRIER: &str = "MemoryBarrier";
}

pub mod nn_regions {
    pub const INFERENCE: &str = "Inference";
    pub const LINEAR: &str = "Linear";
    pub const CONV2D: &str = "Conv2D";
    pub const ACTIVATION: &str = "Activation";
    pub const POOLING: &str = "Pooling";
    pub const NORMALIZATION: &str = "Normalization";
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Instant, Duration};

    fn busy_wait_ns(ns: u64) {
        let start = Instant::now();
        let dur = Duration::from_nanos(ns);
        while start.elapsed() < dur {}
    }

    #[test]
    fn test_profiler_basic() {
        let mut profiler = Profiler::new();
        profiler.begin_range("test_range");
        busy_wait_ns(100_000);
        profiler.end_range("test_range");

        let stats = profiler.get_stats();
        assert!(stats.contains_key("test_range"));
        let test_stats = stats.get("test_range").unwrap();
        assert_eq!(test_stats.call_count, 1);
        assert!(test_stats.total_time_ns > 0);
    }

    #[test]
    fn test_profiler_nested() {
        let mut profiler = Profiler::new();
        profiler.begin_range("outer");
        busy_wait_ns(50_000);
        profiler.begin_range("inner");
        busy_wait_ns(50_000);
        profiler.end_range("inner");
        profiler.end_range("outer");

        let stats = profiler.get_stats();
        assert!(stats.contains_key("outer"));
        assert!(stats.contains_key("inner"));
        let outer = stats.get("outer").unwrap();
        let inner = stats.get("inner").unwrap();
        assert!(outer.total_time_ns >= inner.total_time_ns);
    }

    #[test]
    fn test_profiler_stats() {
        let mut profiler = Profiler::new();
        for _ in 0..3 {
            profiler.begin_range("repeat");
            busy_wait_ns(10_000);
            profiler.end_range("repeat");
        }

        let stats = profiler.get_stats();
        let repeat = stats.get("repeat").unwrap();
        assert_eq!(repeat.call_count, 3);
        assert!(repeat.avg_time_ns() > 0);
        assert!(repeat.max_time_ns >= repeat.min_time_ns);
        assert!(repeat.total_time_ms() > 0.0);
    }

    #[test]
    fn test_profiler_counter() {
        let mut profiler = Profiler::new();
        profiler.set_counter("frames", 100);
        profiler.add_counter("frames", 50);

        let report = profiler.generate_report();
        assert!(report.contains("frames"));
        assert!(report.contains("150"));
    }

    #[test]
    fn test_profiler_marker() {
        let mut profiler = Profiler::new();
        profiler.mark("start_render");
        busy_wait_ns(10_000);
        profiler.mark("end_render");

        let timeline = profiler.generate_timeline(50);
        assert!(timeline.contains("Markers"));
    }

    #[test]
    fn test_profiler_wave_ops() {
        let mut profiler = Profiler::new();
        profiler.begin_range("kernel");
        profiler.add_wave_ops(1000);
        profiler.add_wave_ops(500);
        profiler.end_range("kernel");

        let stats = profiler.get_stats();
        let kernel = stats.get("kernel").unwrap();
        assert_eq!(kernel.total_wave_ops, 1500);
    }

    #[test]
    fn test_profiler_report() {
        let mut profiler = Profiler::new();
        profiler.begin_range("task_a");
        busy_wait_ns(50_000);
        profiler.end_range("task_a");
        profiler.begin_range("task_b");
        busy_wait_ns(100_000);
        profiler.end_range("task_b");

        let report = profiler.generate_report();
        assert!(report.contains("P8d Profiler"));
        assert!(report.contains("task_a"));
        assert!(report.contains("task_b"));
        assert!(report.contains("Calls"));
        assert!(report.contains("Total"));
    }

    #[test]
    fn test_profiler_flame_graph() {
        let mut profiler = Profiler::new();
        profiler.begin_range("hot");
        busy_wait_ns(100_000);
        profiler.end_range("hot");
        profiler.begin_range("cold");
        busy_wait_ns(20_000);
        profiler.end_range("cold");

        let graph = profiler.generate_flame_graph(40);
        assert!(graph.contains("Flame Graph"));
        assert!(graph.contains("hot"));
        assert!(graph.contains("cold"));
        assert!(graph.contains('#'));
    }

    #[test]
    fn test_profiler_timeline() {
        let mut profiler = Profiler::new();
        profiler.begin_range("phase1");
        busy_wait_ns(50_000);
        profiler.end_range("phase1");
        profiler.begin_range("phase2");
        busy_wait_ns(50_000);
        profiler.end_range("phase2");

        let timeline = profiler.generate_timeline(50);
        assert!(timeline.contains("Timeline"));
        assert!(timeline.contains("phase1"));
        assert!(timeline.contains("phase2"));
    }

    #[test]
    fn test_profiler_reset() {
        let mut profiler = Profiler::new();
        profiler.begin_range("test");
        busy_wait_ns(10_000);
        profiler.end_range("test");
        profiler.set_counter("cnt", 42);
        profiler.add_wave_ops(100);

        assert!(!profiler.get_stats().is_empty());

        profiler.reset();
        assert!(profiler.get_stats().is_empty());
    }

    #[test]
    fn test_profiler_disabled() {
        let mut profiler = Profiler::new();
        profiler.set_enabled(false);
        profiler.begin_range("disabled_test");
        busy_wait_ns(10_000);
        profiler.end_range("disabled_test");
        profiler.set_counter("cnt", 100);
        profiler.add_wave_ops(50);
        profiler.mark("test_marker");

        assert!(profiler.get_stats().is_empty());
    }

    #[test]
    fn test_multiple_calls() {
        let mut profiler = Profiler::new();
        for i in 0..10 {
            profiler.begin_range("loop_item");
            busy_wait_ns(1000 * (i % 3 + 1));
            profiler.end_range("loop_item");
        }

        let stats = profiler.get_stats();
        let item = stats.get("loop_item").unwrap();
        assert_eq!(item.call_count, 10);
        assert!(item.max_time_ns >= item.min_time_ns);
        assert_eq!(item.total_time_ns / item.call_count, item.avg_time_ns());
    }

    #[test]
    fn test_render_regions() {
        assert_eq!(render_regions::FRAME, "Frame");
        assert_eq!(render_regions::CULLING, "Culling");
        assert_eq!(render_regions::VERTEX_SHADER, "VertexShader");
        assert_eq!(render_regions::HULL_SHADER, "HullShader");
        assert_eq!(render_regions::DOMAIN_SHADER, "DomainShader");
        assert_eq!(render_regions::GEOMETRY_SHADER, "GeometryShader");
        assert_eq!(render_regions::RASTERIZATION, "Rasterization");
        assert_eq!(render_regions::FRAGMENT_SHADER, "FragmentShader");
        assert_eq!(render_regions::OUTPUT_MERGER, "OutputMerger");
    }

    #[test]
    fn test_compute_regions() {
        assert_eq!(compute_regions::DISPATCH, "Dispatch");
        assert_eq!(compute_regions::KERNEL_EXECUTION, "KernelExecution");
        assert_eq!(compute_regions::MEMORY_BARRIER, "MemoryBarrier");
    }

    #[test]
    fn test_range_stats_default() {
        let stats = RangeStats::default();
        assert_eq!(stats.call_count, 0);
        assert_eq!(stats.total_time_ns, 0);
        assert_eq!(stats.avg_time_ns(), 0);
        assert_eq!(stats.total_time_ms(), 0.0);
    }

    #[test]
    fn test_profiler_default() {
        let profiler = Profiler::default();
        assert!(profiler.get_stats().is_empty());
    }
}
