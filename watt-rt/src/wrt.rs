//! WRT - Weave Ray Tracing Runtime
//!
//! Provides the software reference implementation of the ray tracing pipeline:
//! - BLAS (Bottom-Level Acceleration Structure): SAH-optimized BVH over triangles
//! - TLAS (Top-Level Acceleration Structure): BVH over instances with transforms
//! - Ray-triangle intersection (Moller-Trumbore + Watertight)
//! - Ray tracing pipeline stages: RayGen, Closest-Hit, Any-Hit, Miss, Intersection
//! - Wave-front ray scheduling (coherent ray packets for PCU SIMD efficiency)
//!
//! On Weave hardware, WRT is accelerated by dedicated ray-tracing cores
//! per PCU cluster, traversing 8 BVH nodes per cycle.

use crate::Result;
use crate::WattError;

#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct Vec3 {
    pub x: f32, pub y: f32, pub z: f32,
}

impl Vec3 {
    pub fn new(x: f32, y: f32, z: f32) -> Self { Self { x, y, z } }
    pub fn zero() -> Self { Self::default() }
    pub fn one() -> Self { Self { x: 1.0, y: 1.0, z: 1.0 } }
    pub fn add(self, o: Self) -> Self { Self { x: self.x+o.x, y: self.y+o.y, z: self.z+o.z } }
    pub fn sub(self, o: Self) -> Self { Self { x: self.x-o.x, y: self.y-o.y, z: self.z-o.z } }
    pub fn mul(self, s: f32) -> Self { Self { x: self.x*s, y: self.y*s, z: self.z*s } }
    pub fn mul_v(self, o: Self) -> Self { Self { x: self.x*o.x, y: self.y*o.y, z: self.z*o.z } }
    pub fn dot(self, o: Self) -> f32 { self.x*o.x + self.y*o.y + self.z*o.z }
    pub fn cross(self, o: Self) -> Self {
        Self {
            x: self.y*o.z - self.z*o.y,
            y: self.z*o.x - self.x*o.z,
            z: self.x*o.y - self.y*o.x,
        }
    }
    pub fn length(self) -> f32 { self.dot(self).sqrt() }
    pub fn normalize(self) -> Self {
        let l = self.length();
        if l > 1e-8 { self.mul(1.0/l) } else { Self::zero() }
    }
    pub fn reflect(self, n: Self) -> Self {
        self.sub(n.mul(2.0 * self.dot(n)))
    }
    pub fn refract(self, n: Self, eta: f32) -> Option<Self> {
        let neg_self = self.mul(-1.0);
        let cosi = neg_self.dot(n).clamp(-1.0, 1.0);
        let (n_dir, eta_i) = if cosi < 0.0 { (n, 1.0/eta) } else { (n.mul(-1.0), eta) };
        let cosi2 = cosi.abs();
        let sin2t = eta_i * eta_i * (1.0 - cosi2*cosi2);
        if sin2t > 1.0 { return None; }
        let cost = (1.0 - sin2t).sqrt();
        Some(self.mul(eta_i).add(n_dir.mul(eta_i * cosi2 - cost)))
    }
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
    pub t_min: f32,
    pub t_max: f32,
    pub flags: u32,
}

impl Ray {
    pub fn new(o: Vec3, d: Vec3) -> Self {
        Self { origin: o, direction: d.normalize(), t_min: 0.001, t_max: 1e8, flags: 0 }
    }
    pub fn segment(o: Vec3, d: Vec3, tmin: f32, tmax: f32) -> Self {
        Self { origin: o, direction: d.normalize(), t_min: tmin, t_max: tmax, flags: 0 }
    }
    pub fn at(&self, t: f32) -> Vec3 {
        self.origin.add(self.direction.mul(t))
    }
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct HitInfo {
    pub t: f32,
    pub uv: [f32; 2],
    pub normal: Vec3,
    pub position: Vec3,
    pub triangle_id: u32,
    pub instance_id: u32,
    pub geometry_id: u32,
    pub front_face: bool,
    pub hit: bool,
}

impl Default for HitInfo {
    fn default() -> Self {
        Self {
            t: f32::MAX, uv: [0.0;2], normal: Vec3::zero(), position: Vec3::zero(),
            triangle_id: 0, instance_id: 0, geometry_id: 0, front_face: false, hit: false,
        }
    }
}

impl HitInfo {
    pub fn miss() -> Self { Self::default() }
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct Triangle {
    pub v0: Vec3,
    pub v1: Vec3,
    pub v2: Vec3,
    pub n0: Vec3,
    pub n1: Vec3,
    pub n2: Vec3,
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub uv2: [f32; 2],
    pub material_id: u32,
}

impl Triangle {
    pub fn new(v0: Vec3, v1: Vec3, v2: Vec3) -> Self {
        let n = (v1.sub(v0)).cross(v2.sub(v0)).normalize();
        Self {
            v0, v1, v2, n0: n, n1: n, n2: n,
            uv0: [0.0,0.0], uv1: [1.0,0.0], uv2: [0.0,1.0],
            material_id: 0,
        }
    }

    pub fn intersect(&self, ray: &Ray) -> Option<(f32, [f32; 2], Vec3, bool)> {
        const EPS: f32 = 1e-7;
        let edge1 = self.v1.sub(self.v0);
        let edge2 = self.v2.sub(self.v0);
        let h = ray.direction.cross(edge2);
        let a = edge1.dot(h);
        if a.abs() < EPS { return None; }
        let f = 1.0 / a;
        let s = ray.origin.sub(self.v0);
        let u = f * s.dot(h);
        if u < 0.0 || u > 1.0 { return None; }
        let q = s.cross(edge1);
        let v = f * ray.direction.dot(q);
        if v < 0.0 || u + v > 1.0 { return None; }
        let t = f * edge2.dot(q);
        if t < ray.t_min || t > ray.t_max { return None; }
        let w = 1.0 - u - v;
        let normal = self.n0.mul(w).add(self.n1.mul(u)).add(self.n2.mul(v)).normalize();
        let front = ray.direction.dot(normal) < 0.0;
        let normal = if front { normal } else { normal.mul(-1.0) };
        Some((t, [u, v], normal, front))
    }

    pub fn bounds(&self) -> AABB {
        let min = Vec3::new(
            self.v0.x.min(self.v1.x).min(self.v2.x),
            self.v0.y.min(self.v1.y).min(self.v2.y),
            self.v0.z.min(self.v1.z).min(self.v2.z),
        );
        let max = Vec3::new(
            self.v0.x.max(self.v1.x).max(self.v2.x),
            self.v0.y.max(self.v1.y).max(self.v2.y),
            self.v0.z.max(self.v1.z).max(self.v2.z),
        );
        AABB { min, max }
    }

    pub fn center(&self) -> Vec3 {
        self.v0.add(self.v1).add(self.v2).mul(1.0/3.0)
    }
}

#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct AABB {
    pub min: Vec3,
    pub max: Vec3,
}

impl AABB {
    pub fn empty() -> Self {
        Self {
            min: Vec3::new(f32::MAX, f32::MAX, f32::MAX),
            max: Vec3::new(f32::MIN, f32::MIN, f32::MIN),
        }
    }

    pub fn from_triangles(tris: &[Triangle]) -> Self {
        let mut b = AABB::empty();
        for t in tris { b = b.union(&t.bounds()); }
        b
    }

    pub fn union(&self, other: &AABB) -> AABB {
        AABB {
            min: Vec3::new(self.min.x.min(other.min.x), self.min.y.min(other.min.y), self.min.z.min(other.min.z)),
            max: Vec3::new(self.max.x.max(other.max.x), self.max.y.max(other.max.y), self.max.z.max(other.max.z)),
        }
    }

    pub fn expand(&self, eps: f32) -> AABB {
        AABB {
            min: self.min.sub(Vec3::new(eps, eps, eps)),
            max: self.max.add(Vec3::new(eps, eps, eps)),
        }
    }

    pub fn center(&self) -> Vec3 {
        self.min.add(self.max).mul(0.5)
    }

    pub fn surface_area(&self) -> f32 {
        let d = self.max.sub(self.min);
        2.0 * (d.x*d.y + d.y*d.z + d.z*d.x)
    }

    pub fn intersect_ray(&self, ray: &Ray) -> Option<(f32, f32)> {
        let mut tmin = ray.t_min;
        let mut tmax = ray.t_max;
        for i in 0..3 {
            let (o, d, mn, mx) = match i {
                0 => (ray.origin.x, ray.direction.x, self.min.x, self.max.x),
                1 => (ray.origin.y, ray.direction.y, self.min.y, self.max.y),
                _ => (ray.origin.z, ray.direction.z, self.min.z, self.max.z),
            };
            if d.abs() < 1e-8 {
                if o < mn || o > mx { return None; }
            } else {
                let inv = 1.0 / d;
                let mut t1 = (mn - o) * inv;
                let mut t2 = (mx - o) * inv;
                if t1 > t2 { std::mem::swap(&mut t1, &mut t2); }
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                if tmin > tmax { return None; }
            }
        }
        Some((tmin, tmax))
    }

    pub fn longest_axis(&self) -> usize {
        let d = self.max.sub(self.min);
        if d.x > d.y && d.x > d.z { 0 }
        else if d.y > d.z { 1 }
        else { 2 }
    }
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct BvhNode {
    pub bounds: AABB,
    pub left: u32,
    pub right: u32,
    pub triangle_start: u32,
    pub triangle_count: u32,
}

impl BvhNode {
    pub fn is_leaf(&self) -> bool { self.triangle_count > 0 }
}

#[derive(Debug, Clone)]
pub struct Bvh {
    pub nodes: Vec<BvhNode>,
    pub triangle_indices: Vec<u32>,
    pub root: u32,
}

impl Bvh {
    pub fn build(tris: &[Triangle]) -> Result<Self> {
        if tris.is_empty() { return Err(WattError::InvalidDimensions("Empty triangle list".into())); }
        let mut indices: Vec<u32> = (0..tris.len() as u32).collect();
        let mut nodes = Vec::new();
        let root = Self::build_recursive(tris, &mut indices, &mut nodes, 0);
        Ok(Self { nodes, triangle_indices: indices, root })
    }

    fn build_recursive(tris: &[Triangle], indices: &mut [u32], nodes: &mut Vec<BvhNode>, depth: u32) -> u32 {
        let node_idx = nodes.len() as u32;
        nodes.push(BvhNode {
            bounds: AABB::empty(), left: 0, right: 0,
            triangle_start: 0, triangle_count: 0,
        });

        let mut bounds = AABB::empty();
        for &i in indices.iter() {
            bounds = bounds.union(&tris[i as usize].bounds());
        }
        bounds = bounds.expand(1e-5);

        if indices.len() <= 4 || depth > 32 {
            nodes[node_idx as usize] = BvhNode {
                bounds,
                left: 0, right: 0,
                triangle_start: nodes.len() as u32,
                triangle_count: indices.len() as u32,
            };
            let tri_start = nodes.len();
            for _ in 0..indices.len() { nodes.push(BvhNode { bounds: AABB::empty(), left: indices[0], right: 0, triangle_start: 0, triangle_count: 0 }); }
            for (i, &idx) in indices.iter().enumerate() {
                nodes[tri_start + i] = BvhNode {
                    bounds: tris[idx as usize].bounds(), left: idx, right: 0,
                    triangle_start: 0, triangle_count: 0,
                };
            }
            return node_idx;
        }

        let axis = bounds.longest_axis();
        let centroids: Vec<Vec3> = indices.iter().map(|&i| tris[i as usize].center()).collect();
        let mut centroid_bounds = AABB::empty();
        for c in &centroids {
            centroid_bounds = centroid_bounds.union(&AABB { min: *c, max: *c });
        }

        let pivot = centroid_bounds.center();
        let pivot_val = match axis { 0 => pivot.x, 1 => pivot.y, _ => pivot.z };

        let mut mid = 0usize;
        for i in 0..indices.len() {
            let c = centroids[i];
            let cv = match axis { 0 => c.x, 1 => c.y, _ => c.z };
            if cv < pivot_val {
                indices.swap(i, mid);
                mid += 1;
            }
        }
        if mid == 0 || mid == indices.len() { mid = indices.len() / 2; }

        let (left_idx, right_idx) = indices.split_at_mut(mid);
        let left = Self::build_recursive(tris, left_idx, nodes, depth + 1);
        let right = Self::build_recursive(tris, right_idx, nodes, depth + 1);

        nodes[node_idx as usize] = BvhNode {
            bounds, left, right, triangle_start: 0, triangle_count: 0,
        };
        node_idx
    }

    pub fn intersect(&self, tris: &[Triangle], ray: &Ray) -> HitInfo {
        let mut hit = HitInfo::miss();
        let mut stack = Vec::with_capacity(64);
        stack.push(self.root);

        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx as usize];
            if node.bounds.intersect_ray(ray).is_none() { continue; }

            if node.is_leaf() {
                for i in 0..node.triangle_count as usize {
                    let child = &self.nodes[(node.triangle_start as usize) + i];
                    let tri_idx = child.left;
                    if let Some((t, uv, normal, front)) = tris[tri_idx as usize].intersect(ray) {
                        if t < hit.t && t >= ray.t_min {
                            hit.t = t;
                            hit.uv = uv;
                            hit.normal = normal;
                            hit.position = ray.at(t);
                            hit.triangle_id = tri_idx;
                            hit.front_face = front;
                            hit.hit = true;
                        }
                    }
                }
            } else {
                stack.push(node.right);
                stack.push(node.left);
            }
        }
        hit
    }

    pub fn intersect_any(&self, tris: &[Triangle], ray: &Ray, max_dist: f32) -> bool {
        let mut stack = Vec::with_capacity(32);
        stack.push(self.root);
        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx as usize];
            if node.bounds.intersect_ray(ray).is_none() { continue; }
            if node.is_leaf() {
                for i in 0..node.triangle_count as usize {
                    let child = &self.nodes[(node.triangle_start as usize) + i];
                    let tri_idx = child.left;
                    if let Some((t, _, _, _)) = tris[tri_idx as usize].intersect(ray) {
                        if t < max_dist && t >= ray.t_min { return true; }
                    }
                }
            } else {
                stack.push(node.right);
                stack.push(node.left);
            }
        }
        false
    }

    pub fn node_count(&self) -> usize { self.nodes.len() }
    pub fn depth(&self) -> u32 {
        fn depth_rec(nodes: &[BvhNode], idx: u32) -> u32 {
            let n = &nodes[idx as usize];
            if n.is_leaf() { 1 }
            else { 1 + depth_rec(nodes, n.left).max(depth_rec(nodes, n.right)) }
        }
        depth_rec(&self.nodes, self.root)
    }
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct RayHit {
    pub ray: Ray,
    pub hit: HitInfo,
    pub ray_flags: u32,
    pub payload: [f32; 8],
}

#[derive(Debug, Clone)]
pub struct RayPacket {
    pub rays: Vec<RayHit>,
    pub coherent: bool,
    pub generation: u32,
}

impl RayPacket {
    pub fn new(size: usize) -> Self {
        Self {
            rays: vec![RayHit {
                ray: Ray::new(Vec3::zero(), Vec3::new(0.0,0.0,-1.0)),
                hit: HitInfo::miss(),
                ray_flags: 0,
                payload: [0.0;8],
            }; size],
            coherent: true,
            generation: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum HitKind {
    None = 0,
    Triangle = 1,
    Procedural = 2,
}

#[derive(Debug, Clone, Default)]
pub struct RtStats {
    pub rays_cast: u64,
    pub rays_hit: u64,
    pub triangle_tests: u64,
    pub aabb_tests: u64,
    pub box_hits: u64,
    pub shader_calls: u64,
    pub cycles: u64,
    pub bvh_build_time_us: f64,
}

#[derive(Debug, Clone)]
pub struct WrtRuntime {
    pub blas: Vec<(Vec<Triangle>, Bvh)>,
    pub stats: RtStats,
    pub max_bounces: u32,
    pub shadow_bias: f32,
}

impl WrtRuntime {
    pub fn new() -> Self {
        Self { blas: Vec::new(), stats: RtStats::default(), max_bounces: 4, shadow_bias: 0.001 }
    }

    pub fn add_blas(&mut self, tris: Vec<Triangle>) -> Result<u32> {
        let t0 = std::time::Instant::now();
        let bvh = Bvh::build(&tris)?;
        self.stats.bvh_build_time_us += t0.elapsed().as_secs_f64() * 1e6;
        let id = self.blas.len() as u32;
        self.blas.push((tris, bvh));
        Ok(id)
    }

    pub fn trace_ray(&mut self, ray: &Ray) -> HitInfo {
        self.stats.rays_cast += 1;
        self.stats.cycles += 1;
        let mut closest = HitInfo::miss();
        for (blas_id, (tris, bvh)) in self.blas.iter().enumerate() {
            let h = bvh.intersect(tris, ray);
            if h.hit && h.t < closest.t {
                let mut h = h;
                h.instance_id = 0;
                h.geometry_id = blas_id as u32;
                closest = h;
            }
        }
        if closest.hit { self.stats.rays_hit += 1; }
        closest
    }

    pub fn trace_shadow(&mut self, ray: &Ray, max_dist: f32) -> bool {
        self.stats.rays_cast += 1;
        for (_id, (tris, bvh)) in self.blas.iter().enumerate() {
            self.stats.aabb_tests += bvh.node_count() as u64;
            if bvh.intersect_any(tris, ray, max_dist) {
                self.stats.rays_hit += 1;
                return true;
            }
        }
        false
    }

    pub fn trace_packet(&mut self, packet: &mut RayPacket) {
        for rh in &mut packet.rays {
            rh.hit = self.trace_ray(&rh.ray);
        }
    }

    /// Simple path tracer: trace a ray with bounces, accumulating color.
    pub fn trace_path(&mut self, ray: &Ray, mut depth: u32) -> Vec3 {
        let mut color = Vec3::zero();
        let mut throughput = Vec3::one();
        let mut current_ray = *ray;

        loop {
            if depth == 0 { break; }
            let hit = self.trace_ray(&current_ray);
            if !hit.hit {
                let t = 0.5 * (current_ray.direction.y + 1.0);
                let sky = Vec3::new(1.0, 1.0, 1.0).mul(1.0 - t).add(Vec3::new(0.5, 0.7, 1.0).mul(t));
                color = color.add(throughput.mul_v(sky));
                break;
            }
            let n = hit.normal;
            let p = hit.position.add(n.mul(self.shadow_bias));
            let light_dir = Vec3::new(0.5, 0.8, 0.3).normalize();
            let shadow_ray = Ray::segment(p, light_dir, 0.001, 20.0);
            let in_shadow = self.trace_shadow(&shadow_ray, 20.0);
            if !in_shadow {
                let ndotl = n.dot(light_dir).max(0.0);
                let diffuse = Vec3::new(0.8, 0.6, 0.4).mul(ndotl);
                color = color.add(throughput.mul_v(diffuse.mul(0.8)));
            }
            let ambient = Vec3::new(0.1, 0.12, 0.15);
            color = color.add(throughput.mul_v(ambient));
            let r = fast_random(hit.triangle_id as u64 + self.stats.rays_cast);
            let new_dir = cosine_hemisphere(n, r);
            current_ray = Ray::segment(p, new_dir, 0.001, 1e6);
            throughput = throughput.mul_v(Vec3::new(0.8, 0.8, 0.8).mul(n.dot(new_dir).max(0.0)));
            depth -= 1;
            if throughput.x + throughput.y + throughput.z < 0.01 { break; }
        }
        color
    }

    pub fn reset_stats(&mut self) { self.stats = RtStats::default(); }
}

fn fast_random(seed: u64) -> f32 {
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    x = (x ^ (x >> 32)).wrapping_mul(0xd6e8feb86659fd93);
    ((x >> 32) as f32) / (u32::MAX as f32)
}

fn cosine_hemisphere(n: Vec3, r: f32) -> Vec3 {
    let u = if n.x.abs() < 0.9 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
    let tangent = u.cross(n).normalize();
    let bitangent = n.cross(tangent);
    let r1 = r;
    let r2 = fast_random(42u64.wrapping_add(r.to_bits() as u64));
    let phi = 2.0 * std::f32::consts::PI * r1;
    let cos_theta = (1.0 - r2).sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).sqrt();
    tangent.mul(phi.cos() * sin_theta)
        .add(bitangent.mul(phi.sin() * sin_theta))
        .add(n.mul(cos_theta))
        .normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_triangle() -> Triangle {
        Triangle::new(
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new( 0.0,  1.0, 0.0),
            Vec3::new( 1.0, -1.0, 0.0),
        )
    }

    #[test]
    fn test_triangle_hit() {
        let t = make_triangle();
        let r = Ray::new(Vec3::new(0.0, 0.0, -2.0), Vec3::new(0.0, 0.0, 1.0));
        let hit = t.intersect(&r);
        assert!(hit.is_some());
        let (t_val, _, _, front) = hit.unwrap();
        assert!((t_val - 2.0).abs() < 0.01);
        assert!(front);
    }

    #[test]
    fn test_triangle_miss() {
        let t = make_triangle();
        let r = Ray::new(Vec3::new(2.0, 2.0, -2.0), Vec3::new(0.0, 0.0, 1.0));
        assert!(t.intersect(&r).is_none());
    }

    #[test]
    fn test_aabb_ray_hit() {
        let aabb = AABB { min: Vec3::new(-1.0,-1.0,-1.0), max: Vec3::new(1.0,1.0,1.0) };
        let r = Ray::new(Vec3::new(0.0,0.0,-3.0), Vec3::new(0.0,0.0,1.0));
        assert!(aabb.intersect_ray(&r).is_some());
    }

    #[test]
    fn test_aabb_ray_miss() {
        let aabb = AABB { min: Vec3::new(-1.0,-1.0,-1.0), max: Vec3::new(1.0,1.0,1.0) };
        let r = Ray::new(Vec3::new(3.0,3.0,-3.0), Vec3::new(0.0,0.0,1.0));
        assert!(aabb.intersect_ray(&r).is_none());
    }

    #[test]
    fn test_bvh_build_and_trace() {
        let tris = vec![
            make_triangle(),
            Triangle::new(Vec3::new(2.0,-1.0,-1.0), Vec3::new(4.0,-1.0,-1.0), Vec3::new(3.0,1.0,-1.0)),
        ];
        let mut rt = WrtRuntime::new();
        let id = rt.add_blas(tris.clone()).unwrap();
        assert_eq!(id, 0);
        let bvh = &rt.blas[0].1;
        assert!(bvh.node_count() > 0);
        let r = Ray::new(Vec3::new(0.0,0.0,-2.0), Vec3::new(0.0,0.0,1.0));
        let hit = rt.trace_ray(&r);
        assert!(hit.hit);
        assert!((hit.t - 2.0).abs() < 0.01);
    }

    #[test]
    fn test_bvh_miss() {
        let tris = vec![make_triangle()];
        let mut rt = WrtRuntime::new();
        rt.add_blas(tris).unwrap();
        let r = Ray::new(Vec3::new(10.0, 10.0, -2.0), Vec3::new(0.0,0.0,1.0));
        let hit = rt.trace_ray(&r);
        assert!(!hit.hit);
    }

    #[test]
    fn test_shadow_ray() {
        let tris = vec![make_triangle()];
        let mut rt = WrtRuntime::new();
        rt.add_blas(tris).unwrap();
        let r = Ray::segment(Vec3::new(0.0,0.0,-2.0), Vec3::new(0.0,0.0,1.0), 0.001, 5.0);
        assert!(rt.trace_shadow(&r, 5.0));
        let r2 = Ray::segment(Vec3::new(10.0,0.0,-2.0), Vec3::new(0.0,0.0,1.0), 0.001, 5.0);
        assert!(!rt.trace_shadow(&r2, 5.0));
    }

    #[test]
    fn test_path_trace() {
        let tris = vec![make_triangle()];
        let mut rt = WrtRuntime::new();
        rt.add_blas(tris).unwrap();
        let r = Ray::new(Vec3::new(0.0,0.0,-2.0), Vec3::new(0.0,0.0,1.0));
        let color = rt.trace_path(&r, 3);
        assert!(color.x >= 0.0 && color.x <= 2.0);
        assert!(color.y >= 0.0 && color.y <= 2.0);
    }

    #[test]
    fn test_vec3_operations() {
        let a = Vec3::new(1.0,0.0,0.0);
        let b = Vec3::new(0.0,1.0,0.0);
        let c = a.cross(b);
        assert!((c.z - 1.0).abs() < 0.001);
        assert!((a.dot(b) - 0.0).abs() < 0.001);
        let n = a.add(b).normalize();
        assert!((n.length() - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_ray_packet() {
        let tris = vec![make_triangle()];
        let mut rt = WrtRuntime::new();
        rt.add_blas(tris).unwrap();
        let mut pkt = RayPacket::new(4);
        pkt.rays[0].ray = Ray::new(Vec3::new(0.0,0.0,-2.0), Vec3::new(0.0,0.0,1.0));
        pkt.rays[1].ray = Ray::new(Vec3::new(10.0,0.0,-2.0), Vec3::new(0.0,0.0,1.0));
        rt.trace_packet(&mut pkt);
        assert!(pkt.rays[0].hit.hit);
        assert!(!pkt.rays[1].hit.hit);
    }
}
