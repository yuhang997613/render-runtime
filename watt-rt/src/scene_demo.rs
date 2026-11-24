use crate::wgfx_pipeline::{GraphicsPipeline, SceneObject};
use crate::wgeo::{Vertex, Vec4, Mat4};
use crate::wrt::Vec3;
use crate::wtex::{Texture, TextureFormat};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DemoScene {
    BasicTriangle,
    Cube,
    Sphere { subdivisions: u32 },
    CubeGrid { size: u32 },
    Teapot,
    InteriorRoom,
    Terrain { size: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DemoShaderType {
    SolidColor,
    Textured,
    Phong,
    NormalViz,
    Checkerboard,
}

#[derive(Debug, Clone)]
pub struct DemoResult {
    pub name: String,
    pub num_triangles: u32,
    pub num_vertices: u32,
    pub wave_ops: u64,
    pub fragments: u64,
    pub frame_time_ms: f32,
}

pub struct SceneGenerator;

impl SceneGenerator {
    pub fn generate(scene: DemoScene) -> Vec<SceneObject> {
        match scene {
            DemoScene::BasicTriangle => {
                vec![Self::make_triangle(
                    Vec3::new(-0.8, -0.8, 0.0),
                    Vec3::new(0.8, -0.8, 0.0),
                    Vec3::new(0.0, 0.8, 0.0),
                    [1.0, 0.0, 0.0],
                )]
            }
            DemoScene::Cube => {
                vec![Self::make_cube(Vec3::new(0.0, 0.0, 0.0), 1.0, [0.8, 0.2, 0.2])]
            }
            DemoScene::Sphere { subdivisions } => {
                vec![Self::make_sphere(Vec3::new(0.0, 0.0, 0.0), 1.0, subdivisions)]
            }
            DemoScene::CubeGrid { size } => {
                let mut objects = Vec::new();
                let half = (size as f32 - 1.0) * 0.5;
                for x in 0..size {
                    for y in 0..size {
                        for z in 0..size {
                            let px = (x as f32 - half) * 1.5;
                            let py = (y as f32 - half) * 1.5;
                            let pz = (z as f32 - half) * 1.5;
                            let hue = (x + y + z) as f32 / (size * 3) as f32;
                            let color = hsv_to_rgb(hue, 0.8, 0.9);
                            objects.push(Self::make_cube(
                                Vec3::new(px, py, pz),
                                0.8,
                                color,
                            ));
                        }
                    }
                }
                objects
            }
            DemoScene::Teapot => {
                let mut objects = Vec::new();
                objects.push(Self::make_sphere(Vec3::new(0.0, 0.3, 0.0), 0.6, 3));
                objects.push(Self::make_sphere(Vec3::new(0.0, -0.2, 0.0), 0.5, 3));
                objects.push(Self::make_cube(Vec3::new(0.0, -0.8, 0.0), 0.3, [0.6, 0.3, 0.1]));
                let mut spout = Self::make_cube(Vec3::new(0.7, 0.2, 0.0), 0.25, [0.9, 0.7, 0.5]);
                spout.transform = Mat4::identity();
                objects.push(spout);
                let handle = Self::make_torus(Vec3::new(-0.6, 0.2, 0.0), 0.25, 0.08, 16, 8);
                objects.push(handle);
                objects
            }
            DemoScene::InteriorRoom => {
                let mut objects = Vec::new();
                objects.push(Self::make_plane(Vec3::new(0.0, -1.0, 0.0), 5.0, [0.6, 0.5, 0.4]));
                objects.push(Self::make_plane(Vec3::new(0.0, 1.0, 0.0), 5.0, [0.9, 0.9, 0.95]));
                let mut back_wall = Self::make_plane(Vec3::new(0.0, 0.0, -2.5), 5.0, [0.8, 0.7, 0.6]);
                back_wall.transform = Mat4::identity();
                objects.push(back_wall);
                objects.push(Self::make_cube(Vec3::new(-1.5, -0.5, -1.5), 0.8, [0.5, 0.35, 0.2]));
                objects.push(Self::make_cube(Vec3::new(1.5, -0.3, -1.0), 1.0, [0.3, 0.5, 0.7]));
                objects.push(Self::make_sphere(Vec3::new(0.0, 0.0, -1.0), 0.4, 3));
                objects.push(Self::make_pyramid(Vec3::new(-0.5, -1.0, 0.5), 0.6, 0.8, [0.9, 0.8, 0.3]));
                objects
            }
            DemoScene::Terrain { size } => {
                vec![Self::make_terrain(size)]
            }
        }
    }

    fn make_triangle(v0: Vec3, v1: Vec3, v2: Vec3, color: [f32; 3]) -> SceneObject {
        SceneObject::new_triangle_color(v0, v1, v2, color)
    }

    pub fn make_cube(position: Vec3, size: f32, color: [f32; 3]) -> SceneObject {
        let hs = size * 0.5;
        let p = position;
        
        let vertices = vec![
            Vertex { pos: Vec4::new(p.x - hs, p.y - hs, p.z + hs, 1.0), normal: Vec3::new(0.0, 0.0, 1.0), uv: [0.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x + hs, p.y - hs, p.z + hs, 1.0), normal: Vec3::new(0.0, 0.0, 1.0), uv: [1.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x + hs, p.y + hs, p.z + hs, 1.0), normal: Vec3::new(0.0, 0.0, 1.0), uv: [1.0, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x - hs, p.y + hs, p.z + hs, 1.0), normal: Vec3::new(0.0, 0.0, 1.0), uv: [0.0, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x + hs, p.y - hs, p.z - hs, 1.0), normal: Vec3::new(0.0, 0.0, -1.0), uv: [0.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x - hs, p.y - hs, p.z - hs, 1.0), normal: Vec3::new(0.0, 0.0, -1.0), uv: [1.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x - hs, p.y + hs, p.z - hs, 1.0), normal: Vec3::new(0.0, 0.0, -1.0), uv: [1.0, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x + hs, p.y + hs, p.z - hs, 1.0), normal: Vec3::new(0.0, 0.0, -1.0), uv: [0.0, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x - hs, p.y - hs, p.z - hs, 1.0), normal: Vec3::new(-1.0, 0.0, 0.0), uv: [0.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x - hs, p.y - hs, p.z + hs, 1.0), normal: Vec3::new(-1.0, 0.0, 0.0), uv: [1.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x - hs, p.y + hs, p.z + hs, 1.0), normal: Vec3::new(-1.0, 0.0, 0.0), uv: [1.0, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x - hs, p.y + hs, p.z - hs, 1.0), normal: Vec3::new(-1.0, 0.0, 0.0), uv: [0.0, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x + hs, p.y - hs, p.z + hs, 1.0), normal: Vec3::new(1.0, 0.0, 0.0), uv: [0.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x + hs, p.y - hs, p.z - hs, 1.0), normal: Vec3::new(1.0, 0.0, 0.0), uv: [1.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x + hs, p.y + hs, p.z - hs, 1.0), normal: Vec3::new(1.0, 0.0, 0.0), uv: [1.0, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x + hs, p.y + hs, p.z + hs, 1.0), normal: Vec3::new(1.0, 0.0, 0.0), uv: [0.0, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x - hs, p.y + hs, p.z + hs, 1.0), normal: Vec3::new(0.0, 1.0, 0.0), uv: [0.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x + hs, p.y + hs, p.z + hs, 1.0), normal: Vec3::new(0.0, 1.0, 0.0), uv: [1.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x + hs, p.y + hs, p.z - hs, 1.0), normal: Vec3::new(0.0, 1.0, 0.0), uv: [1.0, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x - hs, p.y + hs, p.z - hs, 1.0), normal: Vec3::new(0.0, 1.0, 0.0), uv: [0.0, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x - hs, p.y - hs, p.z - hs, 1.0), normal: Vec3::new(0.0, -1.0, 0.0), uv: [0.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x + hs, p.y - hs, p.z - hs, 1.0), normal: Vec3::new(0.0, -1.0, 0.0), uv: [1.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x + hs, p.y - hs, p.z + hs, 1.0), normal: Vec3::new(0.0, -1.0, 0.0), uv: [1.0, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(p.x - hs, p.y - hs, p.z + hs, 1.0), normal: Vec3::new(0.0, -1.0, 0.0), uv: [0.0, 1.0], color: [color[0], color[1], color[2], 1.0] },
        ];

        let mut indices = Vec::new();
        for face in 0..6 {
            let base = face * 4;
            indices.push(base as u32);
            indices.push((base + 1) as u32);
            indices.push((base + 2) as u32);
            indices.push(base as u32);
            indices.push((base + 2) as u32);
            indices.push((base + 3) as u32);
        }

        SceneObject {
            vertices,
            indices,
            texture_id: None,
            albedo: color,
            metallic: 0.0,
            roughness: 0.7,
            transform: Mat4::identity(),
        }
    }

    pub fn make_sphere(center: Vec3, radius: f32, subdivisions: u32) -> SceneObject {
        let lat_bands = (subdivisions * 4).max(4);
        let lon_bands = (subdivisions * 6).max(6);
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        for lat in 0..=lat_bands {
            let theta = (lat as f32) * std::f32::consts::PI / lat_bands as f32;
            let sin_theta = theta.sin();
            let cos_theta = theta.cos();

            for lon in 0..=lon_bands {
                let phi = (lon as f32) * 2.0 * std::f32::consts::PI / lon_bands as f32;
                let sin_phi = phi.sin();
                let cos_phi = phi.cos();

                let nx = cos_phi * sin_theta;
                let ny = cos_theta;
                let nz = sin_phi * sin_theta;

                let u = (lon as f32) / lon_bands as f32;
                let v = (lat as f32) / lat_bands as f32;

                vertices.push(Vertex {
                    pos: Vec4::new(
                        center.x + nx * radius,
                        center.y + ny * radius,
                        center.z + nz * radius,
                        1.0,
                    ),
                    normal: Vec3::new(nx, ny, nz),
                    uv: [u, v],
                    color: [0.9, 0.9, 0.9, 1.0],
                });
            }
        }

        for lat in 0..lat_bands {
            for lon in 0..lon_bands {
                let first = lat * (lon_bands + 1) + lon;
                let second = first + lon_bands + 1;

                indices.push(first as u32);
                indices.push(second as u32);
                indices.push((first + 1) as u32);

                indices.push((second) as u32);
                indices.push((second + 1) as u32);
                indices.push((first + 1) as u32);
            }
        }

        SceneObject {
            vertices,
            indices,
            texture_id: None,
            albedo: [0.9, 0.9, 0.9],
            metallic: 0.3,
            roughness: 0.4,
            transform: Mat4::identity(),
        }
    }

    pub fn make_plane(center: Vec3, size: f32, color: [f32; 3]) -> SceneObject {
        let hs = size * 0.5;
        let n = Vec3::new(0.0, 1.0, 0.0);
        
        let vertices = vec![
            Vertex { pos: Vec4::new(center.x - hs, center.y, center.z - hs, 1.0), normal: n, uv: [0.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(center.x + hs, center.y, center.z - hs, 1.0), normal: n, uv: [1.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(center.x + hs, center.y, center.z + hs, 1.0), normal: n, uv: [1.0, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::new(center.x - hs, center.y, center.z + hs, 1.0), normal: n, uv: [0.0, 1.0], color: [color[0], color[1], color[2], 1.0] },
        ];

        let indices = vec![0, 1, 2, 0, 2, 3];

        SceneObject {
            vertices,
            indices,
            texture_id: None,
            albedo: color,
            metallic: 0.0,
            roughness: 0.9,
            transform: Mat4::identity(),
        }
    }

    pub fn make_pyramid(base: Vec3, size: f32, height: f32, color: [f32; 3]) -> SceneObject {
        let hs = size * 0.5;
        let apex = Vec3::new(base.x, base.y + height, base.z);
        
        let p0 = Vec3::new(base.x - hs, base.y, base.z - hs);
        let p1 = Vec3::new(base.x + hs, base.y, base.z - hs);
        let p2 = Vec3::new(base.x + hs, base.y, base.z + hs);
        let p3 = Vec3::new(base.x - hs, base.y, base.z + hs);

        let n_front = (p1.sub(p0)).cross(apex.sub(p0)).normalize();
        let n_right = (p2.sub(p1)).cross(apex.sub(p1)).normalize();
        let n_back = (p3.sub(p2)).cross(apex.sub(p2)).normalize();
        let n_left = (p0.sub(p3)).cross(apex.sub(p3)).normalize();
        let n_bottom = Vec3::new(0.0, -1.0, 0.0);

        let vertices = vec![
            Vertex { pos: Vec4::from_vec3(p0, 1.0), normal: n_front, uv: [0.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::from_vec3(p1, 1.0), normal: n_front, uv: [1.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::from_vec3(apex, 1.0), normal: n_front, uv: [0.5, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::from_vec3(p1, 1.0), normal: n_right, uv: [0.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::from_vec3(p2, 1.0), normal: n_right, uv: [1.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::from_vec3(apex, 1.0), normal: n_right, uv: [0.5, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::from_vec3(p2, 1.0), normal: n_back, uv: [0.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::from_vec3(p3, 1.0), normal: n_back, uv: [1.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::from_vec3(apex, 1.0), normal: n_back, uv: [0.5, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::from_vec3(p3, 1.0), normal: n_left, uv: [0.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::from_vec3(p0, 1.0), normal: n_left, uv: [1.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::from_vec3(apex, 1.0), normal: n_left, uv: [0.5, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::from_vec3(p0, 1.0), normal: n_bottom, uv: [0.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::from_vec3(p3, 1.0), normal: n_bottom, uv: [1.0, 0.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::from_vec3(p2, 1.0), normal: n_bottom, uv: [1.0, 1.0], color: [color[0], color[1], color[2], 1.0] },
            Vertex { pos: Vec4::from_vec3(p1, 1.0), normal: n_bottom, uv: [0.0, 1.0], color: [color[0], color[1], color[2], 1.0] },
        ];

        let mut indices = Vec::new();
        for face in 0..4 {
            let base_idx = face * 3;
            indices.push(base_idx as u32);
            indices.push((base_idx + 1) as u32);
            indices.push((base_idx + 2) as u32);
        }
        indices.push(12);
        indices.push(13);
        indices.push(14);
        indices.push(12);
        indices.push(14);
        indices.push(15);

        SceneObject {
            vertices,
            indices,
            texture_id: None,
            albedo: color,
            metallic: 0.0,
            roughness: 0.8,
            transform: Mat4::identity(),
        }
    }

    pub fn make_torus(center: Vec3, major_r: f32, minor_r: f32, 
                     segments: u32, rings: u32) -> SceneObject {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();

        for i in 0..=segments {
            let u = (i as f32) * 2.0 * std::f32::consts::PI / segments as f32;
            let cos_u = u.cos();
            let sin_u = u.sin();

            for j in 0..=rings {
                let v = (j as f32) * 2.0 * std::f32::consts::PI / rings as f32;
                let cos_v = v.cos();
                let sin_v = v.sin();

                let x = (major_r + minor_r * cos_v) * cos_u;
                let y = minor_r * sin_v;
                let z = (major_r + minor_r * cos_v) * sin_u;

                let nx = cos_v * cos_u;
                let ny = sin_v;
                let nz = cos_v * sin_u;

                vertices.push(Vertex {
                    pos: Vec4::new(center.x + x, center.y + y, center.z + z, 1.0),
                    normal: Vec3::new(nx, ny, nz).normalize(),
                    uv: [i as f32 / segments as f32, j as f32 / rings as f32],
                    color: [0.8, 0.6, 0.4, 1.0],
                });
            }
        }

        for i in 0..segments {
            for j in 0..rings {
                let a = i * (rings + 1) + j;
                let b = a + rings + 1;
                indices.push(a as u32);
                indices.push(b as u32);
                indices.push((a + 1) as u32);
                indices.push(b as u32);
                indices.push((b + 1) as u32);
                indices.push((a + 1) as u32);
            }
        }

        SceneObject {
            vertices,
            indices,
            texture_id: None,
            albedo: [0.8, 0.6, 0.4],
            metallic: 0.5,
            roughness: 0.3,
            transform: Mat4::identity(),
        }
    }

    fn make_terrain(size: u32) -> SceneObject {
        let grid_size = size.max(4);
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let scale = 4.0;

        for z in 0..=grid_size {
            for x in 0..=grid_size {
                let fx = (x as f32 - grid_size as f32 / 2.0) * scale / grid_size as f32;
                let fz = (z as f32 - grid_size as f32 / 2.0) * scale / grid_size as f32;
                
                let height = (fx * 0.8).sin() * (fz * 0.6).cos() * 0.3
                    + (fx * 1.5 + fz * 1.2).sin() * 0.15;
                
                let u = x as f32 / grid_size as f32;
                let v = z as f32 / grid_size as f32;

                let color_t = (height + 0.5).clamp(0.0, 1.0);
                let color = [
                    0.3 + color_t * 0.3,
                    0.5 + color_t * 0.2,
                    0.2 + color_t * 0.1,
                ];

                vertices.push(Vertex {
                    pos: Vec4::new(fx, height, fz, 1.0),
                    normal: Vec3::new(0.0, 1.0, 0.0),
                    uv: [u, v],
                    color: [color[0], color[1], color[2], 1.0],
                });
            }
        }

        let stride = grid_size + 1;
        for z in 0..grid_size {
            for x in 0..grid_size {
                let i = z * stride + x;
                indices.push(i as u32);
                indices.push((i + stride) as u32);
                indices.push((i + 1) as u32);
                indices.push((i + stride) as u32);
                indices.push((i + stride + 1) as u32);
                indices.push((i + 1) as u32);
            }
        }

        SceneObject {
            vertices,
            indices,
            texture_id: None,
            albedo: [0.4, 0.6, 0.3],
            metallic: 0.0,
            roughness: 0.95,
            transform: Mat4::identity(),
        }
    }
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h = h.rem_euclid(1.0);
    let i = (h * 6.0).floor() as i32;
    let f = h * 6.0 - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);

    match i % 6 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

pub struct DemoShaders;

impl DemoShaders {
    pub fn solid_color_qsl(color: [f32; 4]) -> (String, String) {
        let vs = format!(r#"
// weave-shader qslc-core | stage=vertex entry=VSMain
let mvp: scalar = 0; // decl cbuffer CB.mvp: mat4 slot=0
let position: wave = wgeo(0, 0); // decl input position: vec3 sem=POSITION
let uv: wave = wtex(0, 0); // decl input uv: vec2 sem=TEXCOORD
let color: wave = wgeo(0, 1); // decl input color: vec4 sem=COLOR
let normal: wave = wgeo(0, 2); // decl input normal: vec3 sem=NORMAL
let p: vec4 = mul(mvp, vec4(position, 1.0));
let out_uv: vec2 = uv;
let out_color: vec4 = vec4({r}, {g}, {b}, {a});
let out_normal: vec3 = normal;
return p;
"#, r = color[0], g = color[1], b = color[2], a = color[3]);

        let fs = format!(r#"
// weave-shader qslc-core | stage=fragment entry=FS
let c: vec4 = vec4({r}, {g}, {b}, {a});
return c;
"#, r = color[0], g = color[1], b = color[2], a = color[3]);

        (vs, fs)
    }

    pub fn textured_qsl() -> (String, String) {
        let vs = r#"
// weave-shader qslc-core | stage=vertex entry=VSMain
let mvp: scalar = 0; // decl cbuffer CB.mvp: mat4 slot=0
let position: wave = wgeo(0, 0); // decl input position: vec3 sem=POSITION
let uv: wave = wtex(0, 0); // decl input uv: vec2 sem=TEXCOORD
let color: wave = wgeo(0, 1); // decl input color: vec4 sem=COLOR
let normal: wave = wgeo(0, 2); // decl input normal: vec3 sem=NORMAL
let p: vec4 = mul(mvp, vec4(position, 1.0));
let out_uv: vec2 = uv;
let out_color: vec4 = color;
let out_normal: vec3 = normal;
return p;
"#.to_string();

        let fs = r#"
// weave-shader qslc-core | stage=fragment entry=FS
let tex: wave = wtex(0, 0); // decl srv tex: tex2d slot=0
let s: scalar = 0; // decl sampler s: smp slot=0
let uv: wave = wtex(0, 0); // decl input uv: vec2 sem=TEXCOORD
let c: vec4 = wtex(tex, uv, vec2(0.001,0.0), vec2(0.0,0.001));
return c;
"#.to_string();

        (vs, fs)
    }

    pub fn phong_qsl() -> (String, String) {
        let vs = r#"
// weave-shader qslc-core | stage=vertex entry=VSMain
let mvp: scalar = 0; // decl cbuffer CB.mvp: mat4 slot=0
let position: wave = wgeo(0, 0); // decl input position: vec3 sem=POSITION
let uv: wave = wtex(0, 0); // decl input uv: vec2 sem=TEXCOORD
let color: wave = wgeo(0, 1); // decl input color: vec4 sem=COLOR
let normal: wave = wgeo(0, 2); // decl input normal: vec3 sem=NORMAL
let p: vec4 = mul(mvp, vec4(position, 1.0));
let out_uv: vec2 = uv;
let out_color: vec4 = color;
let out_normal: vec3 = normal;
return p;
"#.to_string();

        let fs = r#"
// weave-shader qslc-core | stage=fragment entry=FS
let lightDir: scalar = 0; // decl cbuffer CB.lightDir: vec3 slot=0
let lightColor: scalar = 0; // decl cbuffer CB.lightColor: vec3 slot=0
let ambient: scalar = 0; // decl cbuffer CB.ambient: scalar slot=0
let n: wave = wgeo(0, 0); // decl input n: vec3 sem=NORMAL
let nrm: vec3 = normalize(n);
let l: vec3 = normalize(lightDir);
let v: vec3 = normalize(vec3(0.0, 0.0, 1.0));
let h: vec3 = normalize(vec3((l.x + v.x), (l.y + v.y), (l.z + v.z)));

let ndl: scalar = dot(nrm, l);
let diff: scalar = max(ndl, 0.0);

let ndh: scalar = dot(nrm, h);
let spec: scalar = max(ndh, 0.0);
let spec_pow: scalar = spec * spec;
let spec_pow2: scalar = spec_pow * spec_pow;
let spec_pow4: scalar = spec_pow2 * spec_pow2;
let spec_pow8: scalar = spec_pow4 * spec_pow4;
let spec_pow16: scalar = spec_pow8 * spec_pow8;
let spec_final: scalar = spec_pow16 * 0.5;

let ambient_c: vec3 = vec3((color.x * ambient), (color.y * ambient), (color.z * ambient));
let diffuse_c: vec3 = vec3((color.x * diff * lightColor.x), (color.y * diff * lightColor.y), (color.z * diff * lightColor.z));
let specular_c: vec3 = vec3((lightColor.x * spec_final), (lightColor.y * spec_final), (lightColor.z * spec_final));

let result: vec4 = vec4(
    (ambient_c.x + diffuse_c.x + specular_c.x),
    (ambient_c.y + diffuse_c.y + specular_c.y),
    (ambient_c.z + diffuse_c.z + specular_c.z),
    color.w
);
return result;
"#.to_string();

        (vs, fs)
    }

    pub fn normal_visualization_qsl() -> (String, String) {
        let vs = r#"
// weave-shader qslc-core | stage=vertex entry=VSMain
let mvp: scalar = 0; // decl cbuffer CB.mvp: mat4 slot=0
let position: wave = wgeo(0, 0); // decl input position: vec3 sem=POSITION
let uv: wave = wtex(0, 0); // decl input uv: vec2 sem=TEXCOORD
let color: wave = wgeo(0, 1); // decl input color: vec4 sem=COLOR
let normal: wave = wgeo(0, 2); // decl input normal: vec3 sem=NORMAL
let p: vec4 = mul(mvp, vec4(position, 1.0));
let out_uv: vec2 = uv;
let out_color: vec4 = color;
let out_normal: vec3 = normal;
return p;
"#.to_string();

        let fs = r#"
// weave-shader qslc-core | stage=fragment entry=FS
let n: wave = wgeo(0, 0); // decl input n: vec3 sem=NORMAL
let c: vec4 = vec4(((n.x + 1.0) * 0.5), ((n.y + 1.0) * 0.5), ((n.z + 1.0) * 0.5), 1.0);
return c;
"#.to_string();

        (vs, fs)
    }

    pub fn checkerboard_qsl(size: f32) -> (String, String) {
        let vs = r#"
// weave-shader qslc-core | stage=vertex entry=VSMain
let mvp: scalar = 0; // decl cbuffer CB.mvp: mat4 slot=0
let position: wave = wgeo(0, 0); // decl input position: vec3 sem=POSITION
let uv: wave = wtex(0, 0); // decl input uv: vec2 sem=TEXCOORD
let color: wave = wgeo(0, 1); // decl input color: vec4 sem=COLOR
let normal: wave = wgeo(0, 2); // decl input normal: vec3 sem=NORMAL
let p: vec4 = mul(mvp, vec4(position, 1.0));
let out_uv: vec2 = uv;
let out_color: vec4 = color;
let out_normal: vec3 = normal;
return p;
"#.to_string();

        let fs = format!(r#"
// weave-shader qslc-core | stage=fragment entry=FS
let uv: wave = wtex(0, 0); // decl input uv: vec2 sem=TEXCOORD
let u2: scalar = uv.x * {size};
let v2: scalar = uv.y * {size};
let u_check: scalar = u2 - floor(u2);
let v_check: scalar = v2 - floor(v2);
let u_tile: scalar = step(0.5, u_check);
let v_tile: scalar = step(0.5, v_check);
let check: scalar = u_tile + v_tile;
let tile: scalar = check - (2 * u_tile * v_tile);
let c: vec4 = vec4(tile, tile, tile, 1.0);
return c;
"#, size = size);

        (vs, fs)
    }
}

pub struct DemoRunner {
    pub pipeline: GraphicsPipeline,
    pub frame_count: u32,
    pub total_wave_ops: u64,
    pub total_fragments: u64,
}

impl DemoRunner {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            pipeline: GraphicsPipeline::new(width as usize, height as usize),
            frame_count: 0,
            total_wave_ops: 0,
            total_fragments: 0,
        }
    }

    pub fn run_demo(&mut self, scene: DemoScene, shader_type: DemoShaderType) -> DemoResult {
        let objects = SceneGenerator::generate(scene);
        let name = format!("{:?} + {:?}", scene, shader_type);
        
        let num_vertices: u32 = objects.iter().map(|o| o.vertices.len() as u32).sum();
        let num_triangles: u32 = objects.iter().map(|o| (o.indices.len() / 3) as u32).sum();

        let textures = self.setup_shader(shader_type, &objects);

        self.pipeline.begin_frame();
        self.pipeline.draw_objects(&objects, &textures);
        let _pixels = self.pipeline.end_frame();

        let wave_ops = self.pipeline.stats.wave_ops;
        let fragments = self.pipeline.stats.fragments;

        self.frame_count += 1;
        self.total_wave_ops += wave_ops;
        self.total_fragments += fragments;

        let pcu_count = 256;
        let frequency_ghz = 2.0;
        let frame_time_ms = if wave_ops > 0 {
            (wave_ops as f32) / (pcu_count as f32 * frequency_ghz * 1e6) * 1000.0
        } else {
            0.0
        };

        DemoResult {
            name,
            num_triangles,
            num_vertices,
            wave_ops,
            fragments,
            frame_time_ms,
        }
    }

    fn setup_shader(&mut self, shader_type: DemoShaderType, _objects: &[SceneObject]) -> Vec<Texture> {
        match shader_type {
            DemoShaderType::SolidColor => {
                let (vs, fs) = DemoShaders::solid_color_qsl([0.8, 0.3, 0.3, 1.0]);
                self.pipeline.set_compiled_vertex_shader_qsl(&vs);
                self.pipeline.set_compiled_shader_qsl(&fs);
                Vec::new()
            }
            DemoShaderType::Textured => {
                let (vs, fs) = DemoShaders::textured_qsl();
                self.pipeline.set_compiled_vertex_shader_qsl(&vs);
                self.pipeline.set_compiled_shader_qsl(&fs);
                let mut tex = Texture::new_2d(64, 64, TextureFormat::RGBA8Unorm, "demo_tex");
                tex.fill_checker_rgba8(8);
                vec![tex]
            }
            DemoShaderType::Phong => {
                let (vs, fs) = DemoShaders::phong_qsl();
                self.pipeline.set_compiled_vertex_shader_qsl(&vs);
                self.pipeline.set_compiled_shader_qsl(&fs);
                self.pipeline.resources.light_dir = [-0.3, 0.7, 0.5];
                self.pipeline.resources.light_color = [1.0, 0.95, 0.9];
                self.pipeline.resources.ambient = 0.15;
                Vec::new()
            }
            DemoShaderType::NormalViz => {
                let (vs, fs) = DemoShaders::normal_visualization_qsl();
                self.pipeline.set_compiled_vertex_shader_qsl(&vs);
                self.pipeline.set_compiled_shader_qsl(&fs);
                Vec::new()
            }
            DemoShaderType::Checkerboard => {
                let (vs, fs) = DemoShaders::checkerboard_qsl(8.0);
                self.pipeline.set_compiled_vertex_shader_qsl(&vs);
                self.pipeline.set_compiled_shader_qsl(&fs);
                Vec::new()
            }
        }
    }

    pub fn run_all(&mut self) -> Vec<DemoResult> {
        let scenes = [
            (DemoScene::BasicTriangle, "BasicTriangle"),
            (DemoScene::Cube, "Cube"),
            (DemoScene::Sphere { subdivisions: 2 }, "Sphere"),
            (DemoScene::CubeGrid { size: 2 }, "CubeGrid"),
            (DemoScene::Teapot, "Teapot"),
            (DemoScene::InteriorRoom, "InteriorRoom"),
            (DemoScene::Terrain { size: 8 }, "Terrain"),
        ];

        let shaders = [
            (DemoShaderType::SolidColor, "SolidColor"),
            (DemoShaderType::Phong, "Phong"),
            (DemoShaderType::NormalViz, "NormalViz"),
            (DemoShaderType::Checkerboard, "Checkerboard"),
        ];

        let mut results = Vec::new();
        for (scene, _scene_name) in &scenes {
            for (shader, _shader_name) in &shaders {
                let result = self.run_demo(*scene, *shader);
                results.push(result);
            }
        }
        results
    }
}

pub fn generate_demo_report(results: &[DemoResult]) -> String {
    let mut report = String::new();
    report.push_str("=== WeaveSummer P8b Render Demo Report ===\n\n");
    report.push_str(&format!("Total demos: {}\n\n", results.len()));

    let total_triangles: u64 = results.iter().map(|r| r.num_triangles as u64).sum();
    let total_vertices: u64 = results.iter().map(|r| r.num_vertices as u64).sum();
    let total_wave_ops: u64 = results.iter().map(|r| r.wave_ops).sum();
    let total_fragments: u64 = results.iter().map(|r| r.fragments).sum();
    let total_time: f32 = results.iter().map(|r| r.frame_time_ms).sum();

    report.push_str("--- Summary ---\n");
    report.push_str(&format!("Total triangles across all demos: {}\n", total_triangles));
    report.push_str(&format!("Total vertices across all demos: {}\n", total_vertices));
    report.push_str(&format!("Total wave ops: {}\n", total_wave_ops));
    report.push_str(&format!("Total fragments: {}\n", total_fragments));
    report.push_str(&format!("Total estimated frame time: {:.2} ms\n\n", total_time));

    report.push_str("--- Per-Demo Details ---\n\n");
    for (i, result) in results.iter().enumerate() {
        report.push_str(&format!("[{}] {}\n", i + 1, result.name));
        report.push_str(&format!("  Triangles: {}\n", result.num_triangles));
        report.push_str(&format!("  Vertices: {}\n", result.num_vertices));
        report.push_str(&format!("  Wave ops: {}\n", result.wave_ops));
        report.push_str(&format!("  Fragments: {}\n", result.fragments));
        report.push_str(&format!("  Frame time: {:.4} ms\n\n", result.frame_time_ms));
    }

    report.push_str("=== End of Report ===\n");
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_triangle() {
        let scene = SceneGenerator::generate(DemoScene::BasicTriangle);
        assert_eq!(scene.len(), 1);
        assert_eq!(scene[0].vertices.len(), 3);
        assert_eq!(scene[0].indices.len(), 3);
    }

    #[test]
    fn test_cube_geometry() {
        let cube = SceneGenerator::make_cube(Vec3::new(0.0, 0.0, 0.0), 1.0, [1.0, 0.0, 0.0]);
        assert_eq!(cube.vertices.len(), 24);
        assert_eq!(cube.indices.len(), 36);
        assert_eq!(cube.indices.len() / 3, 12);
    }

    #[test]
    fn test_sphere_subdivision() {
        let sphere1 = SceneGenerator::make_sphere(Vec3::zero(), 1.0, 1);
        let sphere2 = SceneGenerator::make_sphere(Vec3::zero(), 1.0, 3);
        assert!(sphere2.vertices.len() > sphere1.vertices.len());
        assert!(sphere2.indices.len() > sphere1.indices.len());
        assert_eq!(sphere1.indices.len() % 3, 0);
        assert_eq!(sphere2.indices.len() % 3, 0);
    }

    #[test]
    fn test_cube_grid() {
        let grid = SceneGenerator::generate(DemoScene::CubeGrid { size: 2 });
        assert_eq!(grid.len(), 8);
        for obj in &grid {
            assert_eq!(obj.vertices.len(), 24);
        }
    }

    #[test]
    fn test_plane() {
        let plane = SceneGenerator::make_plane(Vec3::zero(), 2.0, [0.5, 0.5, 0.5]);
        assert_eq!(plane.vertices.len(), 4);
        assert_eq!(plane.indices.len(), 6);
    }

    #[test]
    fn test_pyramid() {
        let pyramid = SceneGenerator::make_pyramid(Vec3::zero(), 1.0, 1.5, [1.0, 1.0, 0.0]);
        assert_eq!(pyramid.vertices.len(), 16);
        assert_eq!(pyramid.indices.len(), 18);
    }

    #[test]
    fn test_torus() {
        let torus = SceneGenerator::make_torus(Vec3::zero(), 1.0, 0.3, 16, 8);
        assert_eq!(torus.indices.len() % 3, 0);
        assert!(torus.vertices.len() > 100);
    }

    #[test]
    fn test_demo_shaders_solid() {
        let (vs, fs) = DemoShaders::solid_color_qsl([1.0, 0.0, 0.0, 1.0]);
        // qslc-core dialect: the stage rides the header comment, there is no
        // `wave_shader` wrapper and no `@vertex`/`@fragment` attribute.
        assert!(vs.contains("stage=vertex"));
        assert!(vs.contains("entry=VSMain"));
        assert!(!vs.contains("wave_shader"));
        assert!(fs.contains("stage=fragment"));
        assert!(fs.contains("entry=FS"));
        assert!(!fs.contains("wave_shader"));
    }

    #[test]
    fn test_demo_shaders_phong() {
        let (vs, fs) = DemoShaders::phong_qsl();
        assert!(vs.contains("stage=vertex"));
        assert!(fs.contains("lightDir"));
        assert!(fs.contains("ambient"));
    }

    #[test]
    fn test_runner_basic() {
        let mut runner = DemoRunner::new(32, 32);
        let result = runner.run_demo(DemoScene::BasicTriangle, DemoShaderType::SolidColor);
        assert!(result.num_triangles > 0);
        assert!(result.num_vertices > 0);
        assert!(runner.frame_count == 1);
    }

    #[test]
    fn test_generate_report() {
        let results = vec![
            DemoResult {
                name: "Test1".to_string(),
                num_triangles: 10,
                num_vertices: 30,
                wave_ops: 1000,
                fragments: 500,
                frame_time_ms: 1.5,
            },
            DemoResult {
                name: "Test2".to_string(),
                num_triangles: 20,
                num_vertices: 60,
                wave_ops: 2000,
                fragments: 1000,
                frame_time_ms: 3.0,
            },
        ];
        let report = generate_demo_report(&results);
        assert!(report.contains("Test1"));
        assert!(report.contains("Test2"));
        assert!(report.contains("Summary"));
    }

    #[test]
    fn test_all_demos_run() {
        let mut runner = DemoRunner::new(32, 32);
        let results = runner.run_all();
        assert!(!results.is_empty());
        for result in &results {
            assert!(result.num_triangles > 0 || result.name.contains("BasicTriangle"));
        }
        assert!(runner.frame_count > 0);
    }
}
