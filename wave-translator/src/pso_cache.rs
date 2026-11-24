use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct CachedPsoEntry {
    pub hash: u64,
    pub qsl_source: String,
    pub qis_binary: Vec<u8>,
    pub compile_time_ms: f32,
    pub last_used: u64,
    pub hit_count: u64,
}

#[derive(Debug)]
pub struct DiskPsoCache {
    pub cache_dir: String,
    pub entries: HashMap<u64, CachedPsoEntry>,
    pub dirty: bool,
    pub total_lookups: u64,
    pub total_hits: u64,
    next_timestamp: u64,
}

impl DiskPsoCache {
    pub fn new(cache_dir: &str) -> Self {
        Self {
            cache_dir: cache_dir.to_string(),
            entries: HashMap::new(),
            dirty: false,
            total_lookups: 0,
            total_hits: 0,
            next_timestamp: 1,
        }
    }

    pub fn load_from_disk(&mut self) -> std::io::Result<()> {
        let path = std::path::Path::new(&self.cache_dir).join("pso_cache.bin");
        if !path.exists() {
            return Ok(());
        }
        let data = std::fs::read(&path)?;
        if data.len() < 8 {
            return Ok(());
        }
        let count = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        let mut offset = 8;
        for _ in 0..count {
            if offset + 8 > data.len() { break; }
            let hash = u64::from_le_bytes(data[offset..offset+8].try_into().unwrap());
            offset += 8;
            if offset + 4 > data.len() { break; }
            let qsl_len = u32::from_le_bytes(data[offset..offset+4].try_into().unwrap()) as usize;
            offset += 4;
            if offset + qsl_len > data.len() { break; }
            let qsl_source = String::from_utf8_lossy(&data[offset..offset+qsl_len]).to_string();
            offset += qsl_len;
            if offset + 4 > data.len() { break; }
            let qis_len = u32::from_le_bytes(data[offset..offset+4].try_into().unwrap()) as usize;
            offset += 4;
            if offset + qis_len > data.len() { break; }
            let qis_binary = data[offset..offset+qis_len].to_vec();
            offset += qis_len;
            if offset + 16 > data.len() { break; }
            let compile_time_ms = f32::from_le_bytes(data[offset..offset+4].try_into().unwrap());
            offset += 4;
            let last_used = u64::from_le_bytes(data[offset..offset+8].try_into().unwrap());
            offset += 8;
            let hit_count = u64::from_le_bytes(data[offset..offset+8].try_into().unwrap());
            offset += 8;
            self.entries.insert(hash, CachedPsoEntry {
                hash,
                qsl_source,
                qis_binary,
                compile_time_ms,
                last_used,
                hit_count,
            });
            if last_used >= self.next_timestamp {
                self.next_timestamp = last_used + 1;
            }
        }
        Ok(())
    }

    pub fn save_to_disk(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.cache_dir)?;
        let path = std::path::Path::new(&self.cache_dir).join("pso_cache.bin");
        let mut data = Vec::new();
        data.extend_from_slice(&(self.entries.len() as u64).to_le_bytes());
        for entry in self.entries.values() {
            data.extend_from_slice(&entry.hash.to_le_bytes());
            let qsl_bytes = entry.qsl_source.as_bytes();
            data.extend_from_slice(&(qsl_bytes.len() as u32).to_le_bytes());
            data.extend_from_slice(qsl_bytes);
            data.extend_from_slice(&(entry.qis_binary.len() as u32).to_le_bytes());
            data.extend_from_slice(&entry.qis_binary);
            data.extend_from_slice(&entry.compile_time_ms.to_le_bytes());
            data.extend_from_slice(&entry.last_used.to_le_bytes());
            data.extend_from_slice(&entry.hit_count.to_le_bytes());
        }
        std::fs::write(&path, &data)?;
        Ok(())
    }

    pub fn lookup(&mut self, hash: u64) -> Option<CachedPsoEntry> {
        self.total_lookups += 1;
        if let Some(entry) = self.entries.get_mut(&hash) {
            self.total_hits += 1;
            entry.hit_count += 1;
            entry.last_used = self.next_timestamp;
            self.next_timestamp += 1;
            Some(entry.clone())
        } else {
            None
        }
    }

    pub fn insert(&mut self, hash: u64, mut entry: CachedPsoEntry) {
        entry.hash = hash;
        entry.last_used = self.next_timestamp;
        self.next_timestamp += 1;
        self.entries.insert(hash, entry);
        self.dirty = true;
    }

    pub fn evict_lru(&mut self, max_entries: usize) {
        while self.entries.len() > max_entries {
            let mut oldest_hash = 0u64;
            let mut oldest_ts = u64::MAX;
            for (hash, entry) in &self.entries {
                if entry.last_used < oldest_ts {
                    oldest_ts = entry.last_used;
                    oldest_hash = *hash;
                }
            }
            self.entries.remove(&oldest_hash);
            self.dirty = true;
        }
    }

    pub fn get_hit_rate(&self) -> f32 {
        if self.total_lookups == 0 {
            0.0
        } else {
            self.total_hits as f32 / self.total_lookups as f32
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
