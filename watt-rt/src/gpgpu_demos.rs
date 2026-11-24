// ============ 图像处理 Demo ============

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImageFilter {
    GaussianBlur { radius: u32, sigma: f32 },
    SobelEdge,
    Sharpen,
    Grayscale,
    Invert,
    BrightnessContrast { brightness: f32, contrast: f32 },
}

#[derive(Debug, Clone)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub data: Vec<[f32; 4]>,
}

impl Image {
    pub fn new(w: u32, h: u32) -> Self {
        Self {
            width: w,
            height: h,
            data: vec![[0.0f32; 4]; (w * h) as usize],
        }
    }

    pub fn from_fn(w: u32, h: u32, f: impl Fn(u32, u32) -> [f32; 4]) -> Self {
        let mut data = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                data.push(f(x, y));
            }
        }
        Self {
            width: w,
            height: h,
            data,
        }
    }

    pub fn test_pattern(w: u32, h: u32) -> Self {
        Self::from_fn(w, h, |x, y| {
            let fx = x as f32 / w as f32;
            let fy = y as f32 / h as f32;
            let cx = w as f32 * 0.5;
            let cy = h as f32 * 0.5;
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            let radius = (w.min(h) as f32) * 0.3;
            let circle = if dist < radius { 1.0 } else { 0.0 };
            [
                fx * (1.0 - circle) + circle,
                fy * (1.0 - circle),
                (1.0 - fx) * (1.0 - circle) + circle * 0.5,
                1.0,
            ]
        })
    }

    pub fn checkerboard(w: u32, h: u32, tile_size: u32) -> Self {
        Self::from_fn(w, h, |x, y| {
            let tile_x = x / tile_size;
            let tile_y = y / tile_size;
            let is_white = (tile_x + tile_y) % 2 == 0;
            let v = if is_white { 1.0 } else { 0.0 };
            [v, v, v, 1.0]
        })
    }

    pub fn get_pixel(&self, x: u32, y: u32) -> [f32; 4] {
        let x = x.min(self.width - 1);
        let y = y.min(self.height - 1);
        self.data[(y * self.width + x) as usize]
    }

    pub fn set_pixel(&mut self, x: u32, y: u32, pixel: [f32; 4]) {
        if x < self.width && y < self.height {
            self.data[(y * self.width + x) as usize] = pixel;
        }
    }
}

pub struct ImageProcessor {
    pub wave_ops: u64,
}

impl ImageProcessor {
    pub fn new() -> Self {
        Self { wave_ops: 0 }
    }

    pub fn apply(&mut self, image: &Image, filter: ImageFilter) -> Image {
        match filter {
            ImageFilter::GaussianBlur { radius, sigma } => self.gaussian_blur(image, radius, sigma),
            ImageFilter::SobelEdge => self.sobel_edge(image),
            ImageFilter::Sharpen => self.sharpen(image),
            ImageFilter::Grayscale => self.grayscale(image),
            ImageFilter::Invert => self.invert(image),
            ImageFilter::BrightnessContrast { brightness, contrast } => {
                self.brightness_contrast(image, brightness, contrast)
            }
        }
    }

    fn gaussian_blur(&mut self, image: &Image, radius: u32, sigma: f32) -> Image {
        let kernel_size = (radius * 2 + 1) as usize;
        let mut kernel = vec![0.0f32; kernel_size];
        let sigma_sq = sigma * sigma;
        let mut sum = 0.0;
        for i in 0..kernel_size {
            let offset = (i as i32 - radius as i32) as f32;
            let val = (-offset * offset / (2.0 * sigma_sq)).exp();
            kernel[i] = val;
            sum += val;
        }
        for k in &mut kernel {
            *k /= sum;
        }

        let mut temp = Image::new(image.width, image.height);
        for y in 0..image.height {
            for x in 0..image.width {
                let mut acc = [0.0f32; 4];
                for i in 0..kernel_size {
                    let ox = (x as i32 + i as i32 - radius as i32).max(0).min(image.width as i32 - 1) as u32;
                    let p = image.get_pixel(ox, y);
                    for c in 0..4 {
                        acc[c] += p[c] * kernel[i];
                    }
                }
                temp.set_pixel(x, y, acc);
            }
        }

        let mut result = Image::new(image.width, image.height);
        for y in 0..image.height {
            for x in 0..image.width {
                let mut acc = [0.0f32; 4];
                for i in 0..kernel_size {
                    let oy = (y as i32 + i as i32 - radius as i32).max(0).min(image.height as i32 - 1) as u32;
                    let p = temp.get_pixel(x, oy);
                    for c in 0..4 {
                        acc[c] += p[c] * kernel[i];
                    }
                }
                result.set_pixel(x, y, acc);
            }
        }

        let pixel_count = (image.width * image.height) as u64;
        self.wave_ops += pixel_count * 2 * kernel_size as u64;
        result
    }

    fn sobel_edge(&mut self, image: &Image) -> Image {
        let mut result = Image::new(image.width, image.height);
        let gx_kernel = [-1.0f32, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0];
        let gy_kernel = [-1.0f32, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0];

        for y in 0..image.height {
            for x in 0..image.width {
                let mut gx = [0.0f32; 3];
                let mut gy = [0.0f32; 3];
                for ky in 0..3 {
                    for kx in 0..3 {
                        let px = (x as i32 + kx as i32 - 1).max(0).min(image.width as i32 - 1) as u32;
                        let py = (y as i32 + ky as i32 - 1).max(0).min(image.height as i32 - 1) as u32;
                        let p = image.get_pixel(px, py);
                        let gray = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
                        let kidx = ky * 3 + kx;
                        for c in 0..3 {
                            gx[c] += gray * gx_kernel[kidx];
                            gy[c] += gray * gy_kernel[kidx];
                        }
                    }
                }
                let mut magnitude = [0.0f32; 4];
                for c in 0..3 {
                    magnitude[c] = (gx[c] * gx[c] + gy[c] * gy[c]).sqrt().min(1.0);
                }
                magnitude[3] = 1.0;
                result.set_pixel(x, y, magnitude);
            }
        }

        let pixel_count = (image.width * image.height) as u64;
        self.wave_ops += pixel_count * 9;
        result
    }

    fn sharpen(&mut self, image: &Image) -> Image {
        let mut result = Image::new(image.width, image.height);
        let kernel = [0.0f32, -1.0, 0.0, -1.0, 5.0, -1.0, 0.0, -1.0, 0.0];

        for y in 0..image.height {
            for x in 0..image.width {
                let mut acc = [0.0f32; 4];
                for ky in 0..3 {
                    for kx in 0..3 {
                        let px = (x as i32 + kx as i32 - 1).max(0).min(image.width as i32 - 1) as u32;
                        let py = (y as i32 + ky as i32 - 1).max(0).min(image.height as i32 - 1) as u32;
                        let p = image.get_pixel(px, py);
                        let k = kernel[ky * 3 + kx];
                        for c in 0..4 {
                            acc[c] += p[c] * k;
                        }
                    }
                }
                for c in 0..3 {
                    acc[c] = acc[c].max(0.0).min(1.0);
                }
                acc[3] = 1.0;
                result.set_pixel(x, y, acc);
            }
        }

        let pixel_count = (image.width * image.height) as u64;
        self.wave_ops += pixel_count * 9;
        result
    }

    fn grayscale(&mut self, image: &Image) -> Image {
        let mut result = Image::new(image.width, image.height);
        for i in 0..image.data.len() {
            let p = image.data[i];
            let gray = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
            result.data[i] = [gray, gray, gray, p[3]];
        }
        let pixel_count = (image.width * image.height) as u64;
        self.wave_ops += pixel_count;
        result
    }

    fn invert(&mut self, image: &Image) -> Image {
        let mut result = Image::new(image.width, image.height);
        for i in 0..image.data.len() {
            let p = image.data[i];
            result.data[i] = [1.0 - p[0], 1.0 - p[1], 1.0 - p[2], p[3]];
        }
        let pixel_count = (image.width * image.height) as u64;
        self.wave_ops += pixel_count;
        result
    }

    fn brightness_contrast(&mut self, image: &Image, brightness: f32, contrast: f32) -> Image {
        let mut result = Image::new(image.width, image.height);
        let factor = (259.0 * (contrast * 255.0 + 255.0)) / (255.0 * (259.0 - contrast * 255.0));
        for i in 0..image.data.len() {
            let p = image.data[i];
            let mut out = [0.0f32; 4];
            for c in 0..3 {
                out[c] = (factor * (p[c] * 255.0 - 128.0) + 128.0 + brightness * 255.0) / 255.0;
                out[c] = out[c].max(0.0).min(1.0);
            }
            out[3] = p[3];
            result.data[i] = out;
        }
        let pixel_count = (image.width * image.height) as u64;
        self.wave_ops += pixel_count;
        result
    }

    pub fn reset_stats(&mut self) {
        self.wave_ops = 0;
    }
}

impl Default for ImageProcessor {
    fn default() -> Self {
        Self::new()
    }
}

// ============ 粒子系统 Demo ============

#[derive(Debug, Clone, Copy)]
pub struct Particle {
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub color: [f32; 4],
    pub life: f32,
    pub max_life: f32,
    pub size: f32,
}

#[derive(Debug, Clone)]
pub struct ParticleEmitter {
    pub position: [f32; 3],
    pub velocity_range: ([f32; 3], [f32; 3]),
    pub emission_rate: f32,
    pub life_range: (f32, f32),
    pub size_range: (f32, f32),
    pub color_start: [f32; 4],
    pub color_end: [f32; 4],
}

pub struct ParticleSystem {
    pub particles: Vec<Particle>,
    pub emitters: Vec<ParticleEmitter>,
    pub gravity: [f32; 3],
    pub damping: f32,
    pub wave_ops: u64,
    emission_accumulator: f32,
    rng: crate::tensor::XorShift64,
}

impl ParticleSystem {
    pub fn new(max_particles: usize) -> Self {
        Self {
            particles: Vec::with_capacity(max_particles),
            emitters: Vec::new(),
            gravity: [0.0, -9.8, 0.0],
            damping: 0.99,
            wave_ops: 0,
            emission_accumulator: 0.0,
            rng: crate::tensor::XorShift64::new(12345),
        }
    }

    pub fn add_emitter(&mut self, emitter: ParticleEmitter) {
        self.emitters.push(emitter);
    }

    pub fn update(&mut self, dt: f32) {
        self.emit_particles(dt);
        self.integrate(dt);
        self.collide_ground(0.0);
    }

    fn emit_particles(&mut self, dt: f32) {
        self.emission_accumulator += dt;
        let max_particles = self.particles.capacity();

        for emitter in &self.emitters.clone() {
            let total_to_emit = emitter.emission_rate * self.emission_accumulator;
            let num_to_emit = total_to_emit.floor() as usize;

            for _ in 0..num_to_emit {
                if self.particles.len() >= max_particles {
                    break;
                }

                let t = self.rng.next_f32();
                let life = emitter.life_range.0 + t * (emitter.life_range.1 - emitter.life_range.0);
                let size = emitter.size_range.0 + self.rng.next_f32() * (emitter.size_range.1 - emitter.size_range.0);

                let mut velocity = [0.0f32; 3];
                for c in 0..3 {
                    velocity[c] = emitter.velocity_range.0[c]
                        + self.rng.next_f32() * (emitter.velocity_range.1[c] - emitter.velocity_range.0[c]);
                }

                let mut color = [0.0f32; 4];
                for c in 0..4 {
                    color[c] = emitter.color_start[c];
                }

                self.particles.push(Particle {
                    position: emitter.position,
                    velocity,
                    color,
                    life,
                    max_life: life,
                    size,
                });
            }
        }

        self.emission_accumulator = self.emission_accumulator.fract();
        self.wave_ops += self.particles.len() as u64;
    }

    fn integrate(&mut self, dt: f32) {
        let mut i = 0;
        while i < self.particles.len() {
            let p = &mut self.particles[i];
            p.life -= dt;

            if p.life <= 0.0 {
                self.particles.swap_remove(i);
                continue;
            }

            for c in 0..3 {
                p.velocity[c] += self.gravity[c] * dt;
                p.velocity[c] *= self.damping;
                p.position[c] += p.velocity[c] * dt;
            }

            let life_ratio = p.life / p.max_life;
            for emitter in &self.emitters {
                for c in 0..4 {
                    p.color[c] = emitter.color_start[c] * life_ratio + emitter.color_end[c] * (1.0 - life_ratio);
                }
                break;
            }

            i += 1;
        }

        self.wave_ops += self.particles.len() as u64;
    }

    fn collide_ground(&mut self, ground_y: f32) {
        for p in &mut self.particles {
            if p.position[1] < ground_y {
                p.position[1] = ground_y;
                if p.velocity[1] < 0.0 {
                    p.velocity[1] = -p.velocity[1] * 0.6;
                    p.velocity[0] *= 0.8;
                    p.velocity[2] *= 0.8;
                }
            }
        }
        self.wave_ops += self.particles.len() as u64;
    }

    pub fn reset_stats(&mut self) {
        self.wave_ops = 0;
    }
}

// ============ N 体问题 Demo ============

pub struct NBodySystem {
    pub positions: Vec<[f32; 3]>,
    pub velocities: Vec<[f32; 3]>,
    pub masses: Vec<f32>,
    pub softening: f32,
    pub wave_ops: u64,
    rng: crate::tensor::XorShift64,
}

impl NBodySystem {
    pub fn new(n: usize) -> Self {
        Self {
            positions: vec![[0.0f32; 3]; n],
            velocities: vec![[0.0f32; 3]; n],
            masses: vec![1.0f32; n],
            softening: 0.01,
            wave_ops: 0,
            rng: crate::tensor::XorShift64::new(42),
        }
    }

    pub fn init_disk(&mut self, radius: f32, total_mass: f32, seed: u64) {
        self.rng = crate::tensor::XorShift64::new(seed);
        let n = self.positions.len();
        let mass_per_particle = total_mass / n as f32;

        for i in 0..n {
            let r = radius * self.rng.next_f32().sqrt();
            let theta = self.rng.next_f32() * std::f32::consts::TAU;
            let z = (self.rng.next_f32() - 0.5) * radius * 0.1;

            self.positions[i] = [r * theta.cos(), r * theta.sin(), z];
            self.masses[i] = mass_per_particle;

            let speed = (total_mass * r / (r * r + self.softening * self.softening).sqrt()).sqrt() * 0.5;
            self.velocities[i] = [-speed * theta.sin(), speed * theta.cos(), 0.0];
        }
    }

    pub fn update(&mut self, dt: f32) {
        let accelerations = self.compute_accelerations();
        let n = self.positions.len();

        for i in 0..n {
            for c in 0..3 {
                self.velocities[i][c] += accelerations[i][c] * dt;
                self.positions[i][c] += self.velocities[i][c] * dt;
            }
        }

        self.wave_ops += (n * n) as u64;
    }

    fn compute_accelerations(&self) -> Vec<[f32; 3]> {
        let n = self.positions.len();
        let mut accelerations = vec![[0.0f32; 3]; n];

        for i in 0..n {
            for j in (i + 1)..n {
                let mut dx = [0.0f32; 3];
                for c in 0..3 {
                    dx[c] = self.positions[j][c] - self.positions[i][c];
                }
                let dist_sq = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2] + self.softening * self.softening;
                let inv_dist = 1.0 / dist_sq.sqrt();
                let inv_dist_cubed = inv_dist * inv_dist * inv_dist;

                let force_i = self.masses[j] * inv_dist_cubed;
                let force_j = self.masses[i] * inv_dist_cubed;

                for c in 0..3 {
                    accelerations[i][c] += dx[c] * force_i;
                    accelerations[j][c] -= dx[c] * force_j;
                }
            }
        }

        accelerations
    }

    pub fn reset_stats(&mut self) {
        self.wave_ops = 0;
    }
}

// ============ Demo 运行器 ============

#[derive(Debug, Clone)]
pub struct GpgpuDemoResult {
    pub name: String,
    pub wave_ops: u64,
    pub data_size: String,
    pub time_ms: f32,
}

pub fn run_all_gpgpu_demos() -> Vec<GpgpuDemoResult> {
    let mut results = Vec::new();

    let img_w = 256;
    let img_h = 256;
    let image = Image::test_pattern(img_w, img_h);
    let mut processor = ImageProcessor::new();

    processor.reset_stats();
    let start = std::time::Instant::now();
    processor.apply(&image, ImageFilter::Grayscale);
    let elapsed = start.elapsed();
    results.push(GpgpuDemoResult {
        name: "Image Grayscale".to_string(),
        wave_ops: processor.wave_ops,
        data_size: format!("{}x{}", img_w, img_h),
        time_ms: elapsed.as_secs_f32() * 1000.0,
    });

    processor.reset_stats();
    let start = std::time::Instant::now();
    processor.apply(&image, ImageFilter::GaussianBlur { radius: 5, sigma: 2.0 });
    let elapsed = start.elapsed();
    results.push(GpgpuDemoResult {
        name: "Image Gaussian Blur".to_string(),
        wave_ops: processor.wave_ops,
        data_size: format!("{}x{}", img_w, img_h),
        time_ms: elapsed.as_secs_f32() * 1000.0,
    });

    processor.reset_stats();
    let start = std::time::Instant::now();
    processor.apply(&image, ImageFilter::SobelEdge);
    let elapsed = start.elapsed();
    results.push(GpgpuDemoResult {
        name: "Image Sobel Edge".to_string(),
        wave_ops: processor.wave_ops,
        data_size: format!("{}x{}", img_w, img_h),
        time_ms: elapsed.as_secs_f32() * 1000.0,
    });

    processor.reset_stats();
    let start = std::time::Instant::now();
    processor.apply(&image, ImageFilter::Sharpen);
    let elapsed = start.elapsed();
    results.push(GpgpuDemoResult {
        name: "Image Sharpen".to_string(),
        wave_ops: processor.wave_ops,
        data_size: format!("{}x{}", img_w, img_h),
        time_ms: elapsed.as_secs_f32() * 1000.0,
    });

    processor.reset_stats();
    let start = std::time::Instant::now();
    processor.apply(&image, ImageFilter::Invert);
    let elapsed = start.elapsed();
    results.push(GpgpuDemoResult {
        name: "Image Invert".to_string(),
        wave_ops: processor.wave_ops,
        data_size: format!("{}x{}", img_w, img_h),
        time_ms: elapsed.as_secs_f32() * 1000.0,
    });

    processor.reset_stats();
    let start = std::time::Instant::now();
    processor.apply(&image, ImageFilter::BrightnessContrast { brightness: 0.1, contrast: 0.2 });
    let elapsed = start.elapsed();
    results.push(GpgpuDemoResult {
        name: "Image Brightness/Contrast".to_string(),
        wave_ops: processor.wave_ops,
        data_size: format!("{}x{}", img_w, img_h),
        time_ms: elapsed.as_secs_f32() * 1000.0,
    });

    let mut particle_system = ParticleSystem::new(1000);
    particle_system.add_emitter(ParticleEmitter {
        position: [0.0, 5.0, 0.0],
        velocity_range: ([-2.0, 1.0, -2.0], [2.0, 5.0, 2.0]),
        emission_rate: 100.0,
        life_range: (1.0, 3.0),
        size_range: (0.1, 0.3),
        color_start: [1.0, 0.5, 0.0, 1.0],
        color_end: [1.0, 0.0, 0.0, 0.0],
    });

    particle_system.reset_stats();
    let start = std::time::Instant::now();
    for _ in 0..60 {
        particle_system.update(1.0 / 60.0);
    }
    let elapsed = start.elapsed();
    results.push(GpgpuDemoResult {
        name: "Particle System (60 frames)".to_string(),
        wave_ops: particle_system.wave_ops,
        data_size: format!("{} particles", particle_system.particles.len()),
        time_ms: elapsed.as_secs_f32() * 1000.0,
    });

    let mut nbody = NBodySystem::new(128);
    nbody.init_disk(10.0, 100.0, 42);

    nbody.reset_stats();
    let start = std::time::Instant::now();
    for _ in 0..10 {
        nbody.update(0.01);
    }
    let elapsed = start.elapsed();
    results.push(GpgpuDemoResult {
        name: "N-Body Simulation (10 steps)".to_string(),
        wave_ops: nbody.wave_ops,
        data_size: format!("{} bodies", nbody.positions.len()),
        time_ms: elapsed.as_secs_f32() * 1000.0,
    });

    results
}

pub fn generate_gpgpu_report(results: &[GpgpuDemoResult]) -> String {
    let mut report = String::new();
    report.push_str("=== GPGPU Demo Performance Report ===\n");
    report.push_str(&format!("Total Demos: {}\n\n", results.len()));

    report.push_str(&format!(
        "{:<35} {:<15} {:<15} {:<15}\n",
        "Demo Name", "Wave Ops", "Data Size", "Time (ms)"
    ));
    report.push_str(&"-".repeat(80));
    report.push('\n');

    let mut total_ops = 0u64;
    let mut total_time = 0.0f32;

    for r in results {
        report.push_str(&format!(
            "{:<35} {:<15} {:<15} {:<15.2}\n",
            r.name, r.wave_ops, r.data_size, r.time_ms
        ));
        total_ops += r.wave_ops;
        total_time += r.time_ms;
    }

    report.push_str(&"-".repeat(80));
    report.push('\n');
    report.push_str(&format!(
        "{:<35} {:<15} {:<15} {:<15.2}\n",
        "TOTAL", total_ops, "-", total_time
    ));

    if total_time > 0.0 {
        let ops_per_sec = total_ops as f64 / (total_time as f64 / 1000.0);
        report.push_str(&format!("\nEstimated Throughput: {:.2} M wave-ops/sec\n", ops_per_sec / 1_000_000.0));
    }

    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_image_create() {
        let img = Image::new(16, 16);
        assert_eq!(img.width, 16);
        assert_eq!(img.height, 16);
        assert_eq!(img.data.len(), 256);
        for p in &img.data {
            assert_eq!(*p, [0.0, 0.0, 0.0, 0.0]);
        }
    }

    #[test]
    fn test_image_test_pattern() {
        let img = Image::test_pattern(64, 64);
        assert_eq!(img.width, 64);
        assert_eq!(img.height, 64);
        assert_eq!(img.data.len(), 64 * 64);
        let center = img.get_pixel(32, 32);
        assert!(center[0] > 0.5);
        assert!(center[3] == 1.0);
    }

    #[test]
    fn test_image_checkerboard() {
        let img = Image::checkerboard(8, 8, 2);
        assert_eq!(img.get_pixel(0, 0), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(img.get_pixel(2, 0), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(img.get_pixel(0, 2), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(img.get_pixel(2, 2), [1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn test_filter_grayscale() {
        let img = Image::test_pattern(32, 32);
        let mut proc = ImageProcessor::new();
        let result = proc.apply(&img, ImageFilter::Grayscale);
        assert_eq!(result.width, 32);
        assert_eq!(result.height, 32);
        for p in &result.data {
            assert!((p[0] - p[1]).abs() < 1e-6);
            assert!((p[1] - p[2]).abs() < 1e-6);
        }
        assert!(proc.wave_ops > 0);
    }

    #[test]
    fn test_filter_invert() {
        let mut img = Image::new(4, 4);
        img.set_pixel(0, 0, [0.2, 0.4, 0.6, 1.0]);
        let mut proc = ImageProcessor::new();
        let result = proc.apply(&img, ImageFilter::Invert);
        let p = result.get_pixel(0, 0);
        assert!((p[0] - 0.8).abs() < 1e-6);
        assert!((p[1] - 0.6).abs() < 1e-6);
        assert!((p[2] - 0.4).abs() < 1e-6);
        assert!((p[3] - 1.0).abs() < 1e-6);
        assert!(proc.wave_ops > 0);
    }

    #[test]
    fn test_filter_gaussian() {
        let img = Image::test_pattern(32, 32);
        let mut proc = ImageProcessor::new();
        let result = proc.apply(&img, ImageFilter::GaussianBlur { radius: 3, sigma: 1.5 });
        assert_eq!(result.width, 32);
        assert_eq!(result.height, 32);
        assert!(proc.wave_ops > 0);
    }

    #[test]
    fn test_filter_sobel() {
        let img = Image::checkerboard(32, 32, 4);
        let mut proc = ImageProcessor::new();
        let result = proc.apply(&img, ImageFilter::SobelEdge);
        assert_eq!(result.width, 32);
        assert_eq!(result.height, 32);
        assert!(proc.wave_ops > 0);
    }

    #[test]
    fn test_filter_sharpen() {
        let img = Image::test_pattern(32, 32);
        let mut proc = ImageProcessor::new();
        let result = proc.apply(&img, ImageFilter::Sharpen);
        assert_eq!(result.width, 32);
        assert_eq!(result.height, 32);
        for p in &result.data {
            assert!(p[0] >= 0.0 && p[0] <= 1.0);
            assert!(p[1] >= 0.0 && p[1] <= 1.0);
            assert!(p[2] >= 0.0 && p[2] <= 1.0);
        }
        assert!(proc.wave_ops > 0);
    }

    #[test]
    fn test_filter_brightness_contrast() {
        let img = Image::test_pattern(32, 32);
        let mut proc = ImageProcessor::new();
        let result = proc.apply(&img, ImageFilter::BrightnessContrast { brightness: 0.2, contrast: 0.1 });
        assert_eq!(result.width, 32);
        assert_eq!(result.height, 32);
        for p in &result.data {
            assert!(p[0] >= 0.0 && p[0] <= 1.0);
            assert!(p[1] >= 0.0 && p[1] <= 1.0);
            assert!(p[2] >= 0.0 && p[2] <= 1.0);
        }
        assert!(proc.wave_ops > 0);
    }

    #[test]
    fn test_particle_system_creation() {
        let ps = ParticleSystem::new(100);
        assert_eq!(ps.particles.capacity(), 100);
        assert_eq!(ps.emitters.len(), 0);
        assert_eq!(ps.wave_ops, 0);
    }

    #[test]
    fn test_particle_emission() {
        let mut ps = ParticleSystem::new(1000);
        ps.add_emitter(ParticleEmitter {
            position: [0.0, 5.0, 0.0],
            velocity_range: ([-1.0, 1.0, -1.0], [1.0, 3.0, 1.0]),
            emission_rate: 100.0,
            life_range: (1.0, 2.0),
            size_range: (0.1, 0.2),
            color_start: [1.0, 0.0, 0.0, 1.0],
            color_end: [0.0, 0.0, 1.0, 0.0],
        });
        ps.update(0.1);
        assert!(ps.particles.len() > 0);
        assert!(ps.wave_ops > 0);
    }

    #[test]
    fn test_particle_integration() {
        let mut ps = ParticleSystem::new(100);
        ps.add_emitter(ParticleEmitter {
            position: [0.0, 10.0, 0.0],
            velocity_range: ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            emission_rate: 10.0,
            life_range: (5.0, 5.0),
            size_range: (0.1, 0.1),
            color_start: [1.0, 1.0, 1.0, 1.0],
            color_end: [1.0, 1.0, 1.0, 1.0],
        });
        ps.update(0.1);
        let initial_y = ps.particles[0].position[1];
        ps.update(1.0);
        assert!(ps.particles[0].position[1] < initial_y);
        assert!(ps.wave_ops > 0);
    }

    #[test]
    fn test_particle_collision() {
        let mut ps = ParticleSystem::new(100);
        ps.add_emitter(ParticleEmitter {
            position: [0.0, 5.0, 0.0],
            velocity_range: ([0.0, -10.0, 0.0], [0.0, -10.0, 0.0]),
            emission_rate: 10.0,
            life_range: (10.0, 10.0),
            size_range: (0.1, 0.1),
            color_start: [1.0, 1.0, 1.0, 1.0],
            color_end: [1.0, 1.0, 1.0, 1.0],
        });
        ps.update(0.1);
        for _ in 0..20 {
            ps.update(0.1);
        }
        for p in &ps.particles {
            assert!(p.position[1] >= -0.01);
        }
    }

    #[test]
    fn test_nbody_creation() {
        let nb = NBodySystem::new(32);
        assert_eq!(nb.positions.len(), 32);
        assert_eq!(nb.velocities.len(), 32);
        assert_eq!(nb.masses.len(), 32);
        assert_eq!(nb.wave_ops, 0);
    }

    #[test]
    fn test_nbody_init_disk() {
        let mut nb = NBodySystem::new(64);
        nb.init_disk(10.0, 100.0, 42);
        let mut has_motion = false;
        for v in &nb.velocities {
            if v[0].abs() > 0.01 || v[1].abs() > 0.01 {
                has_motion = true;
                break;
            }
        }
        assert!(has_motion);
    }

    #[test]
    fn test_nbody_update() {
        let mut nb = NBodySystem::new(16);
        nb.init_disk(5.0, 50.0, 123);
        let initial_positions: Vec<[f32; 3]> = nb.positions.clone();
        nb.update(0.01);
        let mut moved = false;
        for i in 0..nb.positions.len() {
            for c in 0..3 {
                if (nb.positions[i][c] - initial_positions[i][c]).abs() > 1e-6 {
                    moved = true;
                }
            }
        }
        assert!(moved);
        assert!(nb.wave_ops > 0);
    }

    #[test]
    fn test_run_all_demos() {
        let results = run_all_gpgpu_demos();
        assert!(results.len() >= 8);
        for r in &results {
            assert!(r.wave_ops > 0);
            assert!(r.time_ms >= 0.0);
            assert!(!r.name.is_empty());
            assert!(!r.data_size.is_empty());
        }
    }

    #[test]
    fn test_generate_report() {
        let results = run_all_gpgpu_demos();
        let report = generate_gpgpu_report(&results);
        assert!(report.contains("GPGPU Demo Performance Report"));
        assert!(report.contains("TOTAL"));
        assert!(report.len() > 100);
    }
}
