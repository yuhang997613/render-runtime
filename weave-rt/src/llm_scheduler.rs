use crate::qis_exec::{QisProgram, ExecResult, ExecutionContext};
use crate::memory::MemoryManager;
use crate::pcu::PcuArray;
use crate::noc::NocScheduler;
use crate::Result;
use std::collections::VecDeque;

pub struct KVCache {
    pub k_cache: Vec<Vec<f32>>,
    pub v_cache: Vec<Vec<f32>>,
    pub max_tokens: usize,
    pub dim: usize,
    pub offset: usize,
}

impl KVCache {
    pub fn new(max_tokens: usize, dim: usize) -> Self {
        Self {
            k_cache: vec![vec![0.0; dim]; max_tokens],
            v_cache: vec![vec![0.0; dim]; max_tokens],
            max_tokens,
            dim,
            offset: 0,
        }
    }

    pub fn store(&mut self, token_idx: usize, k: &[f32], v: &[f32]) {
        let idx = (self.offset + token_idx) % self.max_tokens;
        if k.len() <= self.dim {
            self.k_cache[idx][..k.len()].copy_from_slice(k);
        }
        if v.len() <= self.dim {
            self.v_cache[idx][..v.len()].copy_from_slice(v);
        }
    }

    pub fn get(&self, token_idx: usize) -> (&[f32], &[f32]) {
        let idx = (self.offset + token_idx) % self.max_tokens;
        (&self.k_cache[idx], &self.v_cache[idx])
    }

    pub fn reset(&mut self) {
        self.offset = 0;
    }

    pub fn rotate(&mut self, shift: usize) {
        self.offset = (self.offset + shift) % self.max_tokens;
    }
}

pub struct LlmConfig {
    pub vocab_size: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub max_seq_len: usize,
    pub rope_freq_base: f64,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            vocab_size: 32000,
            dim: 1024,
            n_layers: 20,
            n_heads: 16,
            max_seq_len: 8192,
            rope_freq_base: 10000.0,
        }
    }
}

pub struct LlmInput {
    pub tokens: Vec<u32>,
    pub input_positions: Vec<u32>,
}

pub struct LlmOutput {
    pub logits: Vec<f32>,
    pub tokens: Vec<u32>,
    pub kv_cache_updated: bool,
}

pub struct LlmScheduler {
    config: LlmConfig,
    kv_caches: Vec<KVCache>,
    memory_manager: MemoryManager,
    pcu_array: PcuArray,
    noc: NocScheduler,
    embedding_program: Option<QisProgram>,
    attention_program: Option<QisProgram>,
    mlp_program: Option<QisProgram>,
    lm_head_program: Option<QisProgram>,
}

impl LlmScheduler {
    pub fn new(config: LlmConfig, memory_manager: MemoryManager, pcu_array: PcuArray, noc: NocScheduler) -> Self {
        let kv_caches = (0..config.n_layers)
            .map(|_| KVCache::new(config.max_seq_len, config.dim))
            .collect();

        Self {
            config,
            kv_caches,
            memory_manager,
            pcu_array,
            noc,
            embedding_program: None,
            attention_program: None,
            mlp_program: None,
            lm_head_program: None,
        }
    }

    pub fn load_programs(
        &mut self,
        embedding_bin: &[u8],
        attention_bin: &[u8],
        mlp_bin: &[u8],
        lm_head_bin: &[u8],
    ) -> Result<()> {
        self.embedding_program = Some(QisProgram::load(embedding_bin)?);
        self.attention_program = Some(QisProgram::load(attention_bin)?);
        self.mlp_program = Some(QisProgram::load(mlp_bin)?);
        self.lm_head_program = Some(QisProgram::load(lm_head_bin)?);
        Ok(())
    }

    pub fn prefill(&mut self, input: &LlmInput) -> Result<LlmOutput> {
        let batch_size = 1;
        let seq_len = input.tokens.len();
        let dim = self.config.dim;

        let mut hidden_states = vec![vec![0.0; dim]; seq_len];

        for (pos, &token) in input.tokens.iter().enumerate() {
            let emb = self.run_embedding(token);
            hidden_states[pos].copy_from_slice(&emb);
        }

        for layer_idx in 0..self.config.n_layers {
            let mut new_hidden = vec![vec![0.0; dim]; seq_len];

            for pos in 0..seq_len {
                let attn_output = self.run_attention(
                    layer_idx,
                    &hidden_states[pos],
                    pos,
                    seq_len,
                );

                let mlp_output = self.run_mlp(&attn_output);

                for i in 0..dim {
                    new_hidden[pos][i] = mlp_output[i] + hidden_states[pos][i];
                }
            }

            hidden_states = new_hidden;
        }

        let final_hidden = &hidden_states[seq_len - 1];
        let logits = self.run_lm_head(final_hidden);

        Ok(LlmOutput {
            logits,
            tokens: input.tokens.clone(),
            kv_cache_updated: true,
        })
    }

    pub fn decode(&mut self, prev_token: u32, position: usize) -> Result<LlmOutput> {
        let dim = self.config.dim;

        let emb = self.run_embedding(prev_token);
        let mut hidden = emb;

        for layer_idx in 0..self.config.n_layers {
            let attn_output = self.run_attention(
                layer_idx,
                &hidden,
                position,
                position + 1,
            );

            let mlp_output = self.run_mlp(&attn_output);

            for i in 0..dim {
                hidden[i] = mlp_output[i] + hidden[i];
            }
        }

        let logits = self.run_lm_head(&hidden);

        Ok(LlmOutput {
            logits,
            tokens: vec![prev_token],
            kv_cache_updated: true,
        })
    }

    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        temperature: f32,
    ) -> Result<Vec<u32>> {
        let mut result = prompt.to_vec();

        self.prefill(&LlmInput {
            tokens: prompt.to_vec(),
            input_positions: (0..prompt.len() as u32).collect(),
        })?;

        let mut current_pos = prompt.len();

        for _ in 0..max_new_tokens {
            let output = self.decode(result[current_pos - 1], current_pos)?;

            let next_token = if temperature > 0.0 {
                self.sample_logits(&output.logits, temperature)
            } else {
                self.argmax_logits(&output.logits)
            };

            result.push(next_token);
            current_pos += 1;

            if next_token == 0 || next_token == 2 {
                break;
            }
        }

        Ok(result)
    }

    fn run_embedding(&self, token: u32) -> Vec<f32> {
        if let Some(program) = &self.embedding_program {
            let emram_size = (self.pcu_array.grid_width * self.pcu_array.grid_height * 256) as usize;
            let mut ctx = ExecutionContext::new(emram_size);
            ctx.registers.s_regs[0] = token as f64;
            let _result = ctx.execute(program, u64::MAX);
            let mut output = Vec::with_capacity(self.config.dim);
            for i in 0..(self.config.dim / 4).min(16) {
                for j in 0..4 {
                    output.push(ctx.registers.v_regs[i][j]);
                }
            }
            output.resize(self.config.dim, 0.0);
            return output;
        }

        vec![(token as f32 + 1.0) / (self.config.vocab_size as f32 + 1.0); self.config.dim]
    }

    fn run_attention(&mut self, layer_idx: usize, hidden: &[f32], pos: usize, seq_len: usize) -> Vec<f32> {
        if let Some(program) = &self.attention_program {
            let emram_size = (self.pcu_array.grid_width * self.pcu_array.grid_height * 256) as usize;
            let mut ctx = ExecutionContext::new(emram_size);

            for i in 0..(self.config.dim / 4).min(32) {
                for j in 0..4 {
                    let idx = i * 4 + j;
                    if idx < hidden.len() {
                        ctx.registers.v_regs[i][j] = hidden[idx];
                    }
                }
            }

            ctx.registers.s_regs[0] = pos as f64;
            ctx.registers.s_regs[1] = seq_len as f64;

            let _result = ctx.execute(program, u64::MAX);

            let k_out = vec![0.0; self.config.dim];
            let v_out = vec![0.0; self.config.dim];

            if layer_idx < self.kv_caches.len() {
                for i in 0..seq_len {
                    if i <= pos {
                        self.kv_caches[layer_idx].store(i, &k_out, &v_out);
                    }
                }
            }

            let mut output = Vec::with_capacity(self.config.dim);
            for i in 0..(self.config.dim / 4).min(32) {
                for j in 0..4 {
                    output.push(ctx.registers.v_regs[i][j]);
                }
            }
            output.resize(self.config.dim, 0.0);
            return output;
        }

        hidden.to_vec()
    }

    fn run_mlp(&self, input: &[f32]) -> Vec<f32> {
        if let Some(program) = &self.mlp_program {
            let emram_size = (self.pcu_array.grid_width * self.pcu_array.grid_height * 256) as usize;
            let mut ctx = ExecutionContext::new(emram_size);

            for i in 0..(self.config.dim / 4).min(32) {
                for j in 0..4 {
                    let idx = i * 4 + j;
                    if idx < input.len() {
                        ctx.registers.v_regs[i][j] = input[idx];
                    }
                }
            }

            let _result = ctx.execute(program, u64::MAX);

            let mut output = Vec::with_capacity(self.config.dim);
            for i in 0..(self.config.dim / 4).min(32) {
                for j in 0..4 {
                    output.push(ctx.registers.v_regs[i][j]);
                }
            }
            output.resize(self.config.dim, 0.0);
            return output;
        }

        input.to_vec()
    }

    fn run_lm_head(&self, input: &[f32]) -> Vec<f32> {
        if let Some(program) = &self.lm_head_program {
            let emram_size = (self.pcu_array.grid_width * self.pcu_array.grid_height * 256) as usize;
            let mut ctx = ExecutionContext::new(emram_size);

            for i in 0..(self.config.dim / 4).min(32) {
                for j in 0..4 {
                    let idx = i * 4 + j;
                    if idx < input.len() {
                        ctx.registers.v_regs[i][j] = input[idx];
                    }
                }
            }

            let _result = ctx.execute(program, u64::MAX);

            let vocab_size = self.config.vocab_size;
            let mut logits = Vec::with_capacity(vocab_size);
            for i in 0..(vocab_size / 4).min(32) {
                for j in 0..4 {
                    logits.push(ctx.registers.v_regs[i][j]);
                }
            }
            logits.resize(vocab_size, 0.0);
            return logits;
        }

        vec![0.0; self.config.vocab_size]
    }

    fn sample_logits(&self, logits: &[f32], temperature: f32) -> u32 {
        let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_logits: Vec<f32> = logits.iter().map(|&x| ((x - max_logit) / temperature).exp()).collect();
        let sum: f32 = exp_logits.iter().sum();
        let probs: Vec<f32> = exp_logits.iter().map(|&x| x / sum).collect();

        let mut rng = rand::thread_rng();
        let mut r: f32 = rand::Rng::gen(&mut rng);

        for (i, &p) in probs.iter().enumerate() {
            r -= p;
            if r <= 0.0 {
                return i as u32;
            }
        }

        self.argmax_logits(logits)
    }

    fn argmax_logits(&self, logits: &[f32]) -> u32 {
        logits.iter().enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    }

    pub fn get_kv_cache_stats(&self) -> Vec<(usize, usize)> {
        self.kv_caches.iter()
            .enumerate()
            .map(|(i, cache)| (i, cache.offset))
            .collect()
    }
}