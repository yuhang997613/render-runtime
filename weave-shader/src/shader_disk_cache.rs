use crate::types::CompiledShader;
use std::collections::hash_map::DefaultHasher;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

pub struct OnDiskShaderCache {
    cache_dir: PathBuf,
    hits: u64,
    misses: u64,
}

impl OnDiskShaderCache {
    pub fn new(cache_dir: impl AsRef<Path>) -> Self {
        let dir = cache_dir.as_ref().to_path_buf();
        let _ = fs::create_dir_all(&dir);
        OnDiskShaderCache {
            cache_dir: dir,
            hits: 0,
            misses: 0,
        }
    }

    pub fn lookup(&mut self, hash: u64) -> Option<CompiledShader> {
        let path = self.cache_path(hash);
        if path.exists() {
            if let Ok(data) = fs::read(&path) {
                if let Some(shader) = self.deserialize(&data) {
                    self.hits += 1;
                    return Some(shader);
                }
            }
        }
        self.misses += 1;
        None
    }

    pub fn store(&mut self, hash: u64, shader: &CompiledShader) {
        let path = self.cache_path(hash);
        if let Some(data) = self.serialize(shader) {
            let _ = fs::write(&path, &data);
        }
    }

    pub fn invalidate(&mut self) {
        let _ = fs::remove_dir_all(&self.cache_dir);
        let _ = fs::create_dir_all(&self.cache_dir);
        self.hits = 0;
        self.misses = 0;
    }

    pub fn get_hit_rate(&self) -> f32 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f32 / total as f32
        }
    }

    pub fn compute_hash(source: &str, stage_name: &str, entry: &str, opt_level: u8) -> u64 {
        let mut hasher = DefaultHasher::new();
        source.hash(&mut hasher);
        stage_name.hash(&mut hasher);
        entry.hash(&mut hasher);
        opt_level.hash(&mut hasher);
        hasher.finish()
    }

    fn cache_path(&self, hash: u64) -> PathBuf {
        self.cache_dir.join(format!("{:016x}.wsc", hash))
    }

    fn serialize(&self, shader: &CompiledShader) -> Option<Vec<u8>> {
        let mut data = Vec::new();
        data.extend_from_slice(&shader.qis_binary);
        data.extend_from_slice(shader.qsl_source.as_bytes());
        Some(data)
    }

    fn deserialize(&self, _data: &[u8]) -> Option<CompiledShader> {
        None
    }
}
