use crate::cuda::DeviceBuffer;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

/// Immutable GPU snapshot of a shared prefix (Block 0) after prefill.
/// Read-only during suffix evaluation so arbitrary concurrent branches share it with ZERO copies.
pub struct PrefixState {
    pub prefix_len: usize,
    pub rope_delta: i32,
    /// Per full-attention layer (8 for elephant-1): `[num_kv_heads, P, head_dim]` bf16
    pub full_k: Vec<DeviceBuffer>,
    pub full_v: Vec<DeviceBuffer>,
    /// Per GDN linear-attention layer (24 for elephant-1): `[num_v_heads, 128, 128]` fp32
    pub gdn_recurrent: Vec<DeviceBuffer>,
    /// Per GDN linear-attention layer (24 for elephant-1): `[conv_dim, 3]` bf16
    pub gdn_conv: Vec<DeviceBuffer>,
    pub vram_bytes: usize,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub entries: usize,
    pub used_bytes: usize,
    pub max_bytes: usize,
}

pub struct PrefixCache {
    max_bytes: usize,
    used_bytes: usize,
    entries: HashMap<[u8; 32], Arc<PrefixState>>,
    lru: VecDeque<[u8; 32]>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl PrefixCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            entries: HashMap::new(),
            lru: VecDeque::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    pub fn compute_key(prefix_ids: &[u32], image_hashes: &[[u8; 32]]) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&(prefix_ids.len() as u64).to_le_bytes());
        let tok_bytes = unsafe {
            std::slice::from_raw_parts(
                prefix_ids.as_ptr() as *const u8,
                std::mem::size_of_val(prefix_ids),
            )
        };
        hasher.update(tok_bytes);
        hasher.update(&(image_hashes.len() as u64).to_le_bytes());
        for h in image_hashes {
            hasher.update(h);
        }
        *hasher.finalize().as_bytes()
    }

    pub fn get(&mut self, key: &[u8; 32]) -> Option<Arc<PrefixState>> {
        if let Some(state) = self.entries.get(key).cloned() {
            self.hits += 1;
            // Touch LRU
            if let Some(pos) = self.lru.iter().position(|k| k == key) {
                self.lru.remove(pos);
            }
            self.lru.push_back(*key);
            Some(state)
        } else {
            self.misses += 1;
            None
        }
    }

    /// Whether `key` is cached, without touching hit/miss stats or LRU order.
    pub fn contains(&self, key: &[u8; 32]) -> bool {
        self.entries.contains_key(key)
    }

    pub fn insert(&mut self, key: [u8; 32], state: Arc<PrefixState>) {
        if self.max_bytes == 0 || state.vram_bytes > self.max_bytes {
            return;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.vram_bytes);
            if let Some(pos) = self.lru.iter().position(|k| k == &key) {
                self.lru.remove(pos);
            }
        }
        while self.used_bytes + state.vram_bytes > self.max_bytes {
            let Some(oldest) = self.lru.pop_front() else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&oldest) {
                self.used_bytes = self.used_bytes.saturating_sub(evicted.vram_bytes);
                self.evictions += 1;
            }
        }
        self.used_bytes += state.vram_bytes;
        self.entries.insert(key, state);
        self.lru.push_back(key);
    }

    /// Drops every entry and zeroes the statistics.
    pub fn reset(&mut self) {
        *self = Self::new(self.max_bytes);
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.used_bytes = 0;
    }

    pub fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            entries: self.entries.len(),
            used_bytes: self.used_bytes,
            max_bytes: self.max_bytes,
        }
    }
}
