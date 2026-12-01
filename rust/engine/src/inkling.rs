//! Single-pass Inkling-2-Mini forward.
//!
//! The decoder is a stack of layers whose attention and MLP inputs are block
//! attention residuals over the inputs of the block-boundary layers. The stack
//! is one token wide: each position's rows are computed from that position's
//! layer inputs, so only the attention caches and the four convolution states
//! per layer carry across tokens. Those belong to the execution plan, keyed by
//! `(layer, visit)`; the single-pass model uses one visit.

use mantle_ops::{
    DynamicConvStepGeometry, block_attention_residual_multi, exact_sigmoid, l2_clip_headwise,
    log_scale_positions, rms_norm, rms0, scaled_l2_clip_headwise, short_conv_dynamic_step,
    short_conv_static_step, softcap,
};

use crate::forward::{MoeScratch, embed_row, matvec, moe_block, moe_scratch_widths};
use crate::generate;
use crate::kv::{AttnCache, KvDtype};
use crate::runtime::{DepthwiseConv, Instance, Layer, Weight};
use mcf::DType;

/// The block-attention residual's unweighted RMS epsilon, the class default
/// rather than the config's `rms_norm_eps`.
const BLOCK_RESIDUAL_EPS: f32 = 1e-6;

/// One layer's attention cache and four convolution states for one visit.
struct VisitState {
    cache: AttnCache,
    /// Key, value, post-attention and post-FFN convolution states, each
    /// `(kernel - 1) * channels`, oldest first.
    conv: [Vec<f32>; 4],
}

/// Per-generation state: one entry per layer and visit, plus the decoded
/// relative-bias projections.
struct ExecutionPlan {
    states: Vec<Vec<VisitState>>,
    rel_proj: Vec<Option<Vec<f32>>>,
}

impl ExecutionPlan {
    fn new(instance: &Instance) -> Result<Self, String> {
        let visits = 1usize;
        let states = instance
            .layers
            .iter()
            .map(|layer| {
                (0..visits)
                    .map(|_| VisitState {
                        cache: AttnCache::new(
                            KvDtype::F32,
                            layer.kv_stride(),
                            instance.max_context,
                        ),
                        conv: [
                            vec![0.0; conv_state_len(&layer.key_conv)],
                            vec![0.0; conv_state_len(&layer.value_conv)],
                            vec![0.0; conv_state_len(&layer.post_attn_conv)],
                            vec![0.0; conv_state_len(&layer.post_ffn_conv)],
                        ],
                    })
                    .collect()
            })
            .collect();
        let rel_proj = instance
            .layers
            .iter()
            .map(|layer| {
                layer
                    .relative_bias
                    .as_ref()
                    .map(|bias| weight_f32(&bias.proj))
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { states, rel_proj })
    }

    fn reset(&mut self, instance: &Instance) {
        for (layer, visits) in instance.layers.iter().zip(&mut self.states) {
            for state in visits {
                state.cache = AttnCache::new(KvDtype::F32, layer.kv_stride(), instance.max_context);
                for (slot, len) in [
                    (0, conv_state_len(&layer.key_conv)),
                    (1, conv_state_len(&layer.value_conv)),
                    (2, conv_state_len(&layer.post_attn_conv)),
                    (3, conv_state_len(&layer.post_ffn_conv)),
                ] {
                    state.conv[slot].clear();
                    state.conv[slot].resize(len, 0.0);
                }
            }
        }
    }
}

fn conv_state_len(conv: &Option<DepthwiseConv>) -> usize {
    conv.as_ref()
        .map_or(0, |conv| (conv.kernel() - 1) * conv.channels())
}

/// A block-attention decoder with one visit per layer.
pub struct InklingModel {
    instance: Instance,
    plan: ExecutionPlan,
    position: usize,
}

/// One layer's input and output for the current token, in execution order.
pub struct LayerCapture {
    pub layer: usize,
    pub input: Vec<f32>,
    pub output: Vec<f32>,
}

impl InklingModel {
    pub fn new(instance: Instance) -> Result<Self, String> {
        if instance.config.arch != "inkling2_loop" {
            return Err(format!(
                "InklingModel needs the inkling2_loop architecture, got {}",
                instance.config.arch
            ));
        }
        let plan = ExecutionPlan::new(&instance)?;
        Ok(Self {
            instance,
            plan,
            position: 0,
        })
    }

    pub fn instance(&self) -> &Instance {
        &self.instance
    }

    /// Runs one token through the whole stack, optionally recording each
    /// layer's input and output for a layer-by-layer comparison.
    pub fn forward_captured(
        &mut self,
        token: usize,
        mut capture: Option<&mut Vec<LayerCapture>>,
    ) -> Result<Vec<f32>, String> {
        let hidden = self.instance.config.embedding_length;
        if hidden == 0 {
            return Err("model has no embedding width".into());
        }
        let mut x = vec![0.0f32; hidden];
        embed_row(&self.instance.embeddings, token, &mut x).map_err(|err| err.to_string())?;
        if let Some(norm) = &self.instance.embedding_norm {
            x = rms_norm_vec(&x, &norm.values, self.instance.rms_epsilon);
        }

        let position = self.position;
        let mut block_states: Vec<Vec<f32>> = Vec::new();
        for index in 0..self.instance.layers.len() {
            let input = x.clone();
            x = self.run_layer(index, &input, &mut block_states, position)?;
            if let Some(capture) = capture.as_deref_mut() {
                capture.push(LayerCapture {
                    layer: index,
                    input,
                    output: x.clone(),
                });
            }
        }

        let mut rows: Vec<&[f32]> = block_states.iter().map(|row| row.as_slice()).collect();
        rows.push(&x);
        let query = self
            .instance
            .attention_residual_output_query
            .as_ref()
            .ok_or("model has no final block-attention query")?;
        let final_input = block_residual(&rows, &query.values, hidden)?;
        let normed = rms_norm_vec(
            &final_input,
            &self.instance.output_norm.values,
            self.instance.rms_epsilon,
        );
        let mut logits = matvec_vec(&self.instance.output, &normed)?;
        let cap = self.instance.config.final_logit_softcap;
        if cap != 0.0 {
            for value in &mut logits {
                *value = softcap(*value, cap);
            }
        }
        let trim = self.instance.config.unpadded_vocab_size;
        if trim > 0 && trim < logits.len() {
            logits.truncate(trim);
        }
        self.position += 1;
        Ok(logits)
    }

    fn run_layer(
        &mut self,
        index: usize,
        input: &[f32],
        block_states: &mut Vec<Vec<f32>>,
        position: usize,
    ) -> Result<Vec<f32>, String> {
        let instance = &self.instance;
        let layer = &instance.layers[index];
        let hidden = instance.config.embedding_length;
        let head_dim = layer.head_dim;
        let heads = layer.head_count;
        let kv_heads = layer.head_kv;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let full = layer.attn_type == "full_attention";
        let eps = instance.rms_epsilon;
        let config = &instance.config;

        if layer.head_count == 0 || layer.head_kv == 0 || head_dim == 0 {
            return Err(format!("layer {index}: zero attention geometry"));
        }
        if !heads.is_multiple_of(kv_heads) {
            return Err(format!(
                "layer {index}: query heads are not a multiple of kv heads"
            ));
        }
        let groups = heads / kv_heads;

        // 1. Attention inputs: one block residual on sliding layers and three
        // on full layers. Layer 0 has no attention query and uses the step
        // input for all three.
        let (q_input, k_input, v_input) = match &layer.block_residual {
            Some(queries) => match &queries.attn {
                None => (input.to_vec(), input.to_vec(), input.to_vec()),
                Some(attn) => {
                    let mut rows: Vec<&[f32]> =
                        block_states.iter().map(|row| row.as_slice()).collect();
                    rows.push(input);
                    let mut query_views: Vec<&[f32]> = Vec::with_capacity(queries.attn_rows);
                    for row in 0..queries.attn_rows {
                        query_views.push(&attn.values[row * hidden..(row + 1) * hidden]);
                    }
                    let outs = block_residual_multi(&rows, &query_views, hidden)?;
                    if queries.attn_rows == 1 {
                        (outs[0].clone(), outs[0].clone(), outs[0].clone())
                    } else {
                        (outs[0].clone(), outs[1].clone(), outs[2].clone())
                    }
                }
            },
            None => return Err(format!("layer {index}: missing block residual queries")),
        };

        // 2. Input norms: full layers have one per query, sliding layers one.
        let q_normed = rms_norm_vec(&q_input, &layer.attn_norm.values, eps);
        let (k_normed, v_normed) = if full {
            let k_norm = layer
                .key_input_norm
                .as_ref()
                .ok_or_else(|| format!("layer {index}: missing key input norm"))?;
            let v_norm = layer
                .value_input_norm
                .as_ref()
                .ok_or_else(|| format!("layer {index}: missing value input norm"))?;
            (
                rms_norm_vec(&k_input, &k_norm.values, eps),
                rms_norm_vec(&v_input, &v_norm.values, eps),
            )
        } else {
            (q_normed.clone(), q_normed.clone())
        };

        // 3. Projections.
        let wq = layer
            .wq
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing wq"))?;
        let wk = layer
            .wk
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing wk"))?;
        let wv = layer
            .wv
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing wv"))?;
        let wo = layer
            .wo
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing wo"))?;
        let mut q = matvec_vec(wq, &q_normed)?;
        let mut k = matvec_vec(wk, &k_normed)?;
        let mut v = matvec_vec(wv, &v_normed)?;
        if q.len() != q_dim || k.len() != kv_dim || v.len() != kv_dim {
            return Err(format!("layer {index}: projection width mismatch"));
        }

        // 4. Key and value convolutions, then their norms.
        let (states, rel_proj) = (&mut self.plan.states, &self.plan.rel_proj);
        let state = &mut states[index][0];
        k = depthwise_step(
            &layer.key_conv,
            &k,
            &k_normed,
            &mut state.conv[0],
            kv_heads,
            head_dim,
        )?;
        let mut clipped = vec![0.0f32; kv_dim];
        l2_clip_headwise(&mut clipped, &k, head_dim, config.qk_l2_clip_threshold)
            .map_err(|err| err.to_string())?;
        k = clipped;
        v = depthwise_step(
            &layer.value_conv,
            &v,
            &v_normed,
            &mut state.conv[1],
            kv_heads,
            head_dim,
        )?;
        let mut v_normed_out = vec![0.0f32; kv_dim];
        for head in 0..kv_heads {
            let range = head * head_dim..(head + 1) * head_dim;
            rms0(&mut v_normed_out[range.clone()], &v[range], eps);
        }
        v = v_normed_out;

        // 5. Query clip and the full-layer log scale.
        let q_scale = layer
            .q_l2_clip
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing query clip scale"))?;
        let mut q_clipped = vec![0.0f32; q_dim];
        scaled_l2_clip_headwise(
            &mut q_clipped,
            &q,
            &q_scale.values,
            head_dim,
            config.qk_l2_clip_threshold,
        )
        .map_err(|err| err.to_string())?;
        q = q_clipped;
        if full {
            let mut scaled = vec![0.0f32; q_dim];
            log_scale_positions(
                &mut scaled,
                &q,
                q_dim,
                &[position],
                config.log_scaling_alpha,
                config.log_scaling_n_floor,
            )
            .map_err(|err| err.to_string())?;
            q = scaled;
        }

        // 6. Relative states: the bias reads the q input.
        let bias = layer
            .relative_bias
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing relative bias"))?;
        let d_rel = config.d_rel;
        if d_rel == 0 {
            return Err(format!("layer {index}: zero relative width"));
        }
        let mut rel = matvec_vec(&bias.w, &q_normed)?;
        let mut rel_clipped = vec![0.0f32; heads * d_rel];
        scaled_l2_clip_headwise(
            &mut rel_clipped,
            &rel,
            &bias.clip_scale.values,
            d_rel,
            config.rel_l2_clip_threshold,
        )
        .map_err(|err| err.to_string())?;
        rel = rel_clipped;
        if full {
            let mut scaled = vec![0.0f32; heads * d_rel];
            log_scale_positions(
                &mut scaled,
                &rel,
                heads * d_rel,
                &[position],
                config.log_scaling_alpha,
                config.log_scaling_n_floor,
            )
            .map_err(|err| err.to_string())?;
            rel = scaled;
        }
        let proj = rel_proj[index]
            .as_deref()
            .ok_or_else(|| format!("layer {index}: missing relative projection"))?;
        let extent = bias.extent;

        // 7. Attention sink.
        let sink_weight = layer
            .attn_sink
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing attention sink"))?;
        let sinks = matvec_vec(sink_weight, &q_normed)?;

        // 8. Store the keys and values, then the causal attention.
        state.cache.ensure_pos(position);
        state.cache.store(position, &k, &v);
        let k_all = state
            .cache
            .k_f32()
            .ok_or_else(|| format!("layer {index}: attention cache is not f32"))?;
        let v_all = state
            .cache
            .v_f32()
            .ok_or_else(|| format!("layer {index}: attention cache is not f32"))?;
        let stride = state.cache.kv_stride();
        let window = if full { usize::MAX } else { layer.attn_window };
        let mut attn_out = vec![0.0f32; q_dim];
        let scale = layer.attn_scale;
        let mut scores = vec![f32::NEG_INFINITY; position + 1];
        for head in 0..heads {
            let kv_head = head / groups;
            let q_head = &q[head * head_dim..(head + 1) * head_dim];
            let rel_head = &rel[head * d_rel..(head + 1) * d_rel];
            let mut max = sinks[head];
            for (key, score) in scores.iter_mut().enumerate() {
                *score = f32::NEG_INFINITY;
                let distance = position - key;
                if distance >= window {
                    continue;
                }
                let key_head = &k_all
                    [key * stride + kv_head * head_dim..key * stride + (kv_head + 1) * head_dim];
                let dot: f32 = q_head.iter().zip(key_head).map(|(a, b)| a * b).sum();
                let mut value = dot * scale;
                if distance < extent {
                    let bias: f32 = rel_head
                        .iter()
                        .enumerate()
                        .map(|(row, state)| state * proj[row * extent + distance])
                        .sum();
                    value += bias;
                }
                *score = value;
                max = max.max(value);
            }
            let mut denom = (sinks[head] - max).exp();
            for &score in &scores {
                denom += (score - max).exp();
            }
            if denom == 0.0 || !denom.is_finite() {
                return Err(format!("layer {index}: attention softmax is not finite"));
            }
            let inv = 1.0 / denom;
            let out_head = &mut attn_out[head * head_dim..(head + 1) * head_dim];
            for (key, &score) in scores.iter().enumerate() {
                let weight = (score - max).exp() * inv;
                if weight == 0.0 {
                    continue;
                }
                let value_head = &v_all
                    [key * stride + kv_head * head_dim..key * stride + (kv_head + 1) * head_dim];
                for (slot, value) in out_head.iter_mut().zip(value_head) {
                    *slot += weight * value;
                }
            }
        }

        // 9. Sigmoid output gate and the output projection.
        let gate_weight = layer
            .attn_gate
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing attention gate"))?;
        let gate = matvec_vec(gate_weight, &q_normed)?;
        for (value, gate) in attn_out.iter_mut().zip(&gate) {
            *value *= exact_sigmoid(*gate);
        }
        let mut attn_hidden = matvec_vec(wo, &attn_out)?;

        // 10. Post-attention convolution and the residual rule.
        attn_hidden = depthwise_step(
            &layer.post_attn_conv,
            &attn_hidden,
            &attn_hidden,
            &mut state.conv[2],
            1,
            hidden,
        )?;
        let block_layers = config.block_residual_layers.max(1);
        let boundary = index.is_multiple_of(block_layers);
        let residual = if boundary {
            block_states.push(input.to_vec());
            attn_hidden
        } else {
            let mut sum = input.to_vec();
            for (value, attn) in sum.iter_mut().zip(&attn_hidden) {
                *value += attn;
            }
            sum
        };

        // 11. The MLP input block residual, the routed block and its conv.
        let queries = layer
            .block_residual
            .as_ref()
            .ok_or_else(|| format!("layer {index}: missing block residual queries"))?;
        let mut rows: Vec<&[f32]> = block_states.iter().map(|row| row.as_slice()).collect();
        rows.push(&residual);
        let mlp_input = block_residual(&rows, &queries.ffn.values, hidden)?;
        let mlp_normed = rms_norm_vec(&mlp_input, &layer.ffn_norm.values, eps);
        let block = layer
            .moe
            .as_ref()
            .ok_or_else(|| format!("layer {index}: no routed block"))?;
        let (intermediate, gate_up_len) = moe_scratch_widths(block);
        let experts = block.experts.len().max(1);
        let top_k = block.top_k.max(1);
        let mut logits = vec![0.0f32; experts];
        let mut indices = vec![0usize; top_k];
        let mut weights = vec![0.0f32; top_k];
        let mut out = vec![0.0f32; hidden];
        let mut gate_up = vec![0.0f32; gate_up_len.max(1)];
        let mut act = vec![0.0f32; intermediate.max(1)];
        let mut expert_out = vec![0.0f32; hidden];
        let mut up = vec![0.0f32; intermediate.max(1)];
        let mut gate = vec![0.0f32; intermediate.max(1)];
        let mut scratch = MoeScratch {
            logits: &mut logits,
            indices: &mut indices,
            weights: &mut weights,
            out: &mut out,
            gate_up: &mut gate_up,
            act: &mut act,
            expert_out: &mut expert_out,
            up: &mut up,
            gate: &mut gate,
        };
        let mut q16: Vec<i16> = Vec::new();
        let mut q_scales: Vec<f32> = Vec::new();
        moe_block(
            block,
            hidden,
            &mlp_normed,
            &mut q16,
            &mut q_scales,
            &mut scratch,
        )
        .map_err(|err| err.to_string())?;
        let moe_out = depthwise_step(
            &layer.post_ffn_conv,
            &out,
            &out,
            &mut state.conv[3],
            1,
            hidden,
        )?;
        let mut output = residual;
        for (value, ffn) in output.iter_mut().zip(&moe_out) {
            *value += ffn;
        }
        Ok(output)
    }
}

impl generate::Model for InklingModel {
    fn forward_token(&mut self, id: i32) -> Result<Vec<f32>, String> {
        if id < 0 || id as usize >= self.instance.config.vocab_size {
            return Err(format!("token {id} is outside the vocabulary"));
        }
        self.forward_captured(id as usize, None)
    }

    fn reset(&mut self) {
        self.position = 0;
        self.plan.reset(&self.instance);
    }

    fn prefill(&mut self, ids: &[i32]) -> Result<Vec<f32>, String> {
        let mut logits = Vec::new();
        for &id in ids {
            logits = self.forward_token(id)?;
        }
        Ok(logits)
    }
}

/// One depthwise convolution step over `channels`, with the state carried in
/// the plan.
fn depthwise_step(
    conv: &Option<DepthwiseConv>,
    x: &[f32],
    dynamic_input: &[f32],
    state: &mut [f32],
    heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>, String> {
    let Some(conv) = conv else {
        return Ok(x.to_vec());
    };
    let channels = conv.channels();
    if channels != x.len() {
        return Err(format!(
            "depthwise convolution has {channels} channels for {} values",
            x.len()
        ));
    }
    let mut out = vec![0.0f32; channels];
    match conv {
        DepthwiseConv::Static(kernel) => {
            short_conv_static_step(&mut out, x, &kernel.data, state, channels, kernel.cols)
        }
        DepthwiseConv::Dynamic(dynamic) => {
            let dynamic_row = matvec_vec(&dynamic.weight_proj, dynamic_input)?;
            if dynamic_row.len() != dynamic.heads * dynamic.kernel {
                return Err("dynamic convolution projection width mismatch".into());
            }
            short_conv_dynamic_step(
                &mut out,
                x,
                &dynamic.static_w,
                &dynamic_row,
                state,
                DynamicConvStepGeometry {
                    heads: dynamic.heads,
                    head_dim: dynamic.head_dim,
                    kernel: dynamic.kernel,
                },
            )
        }
    }
    .map_err(|err| err.to_string())?;
    let _ = (heads, head_dim);
    Ok(out)
}

fn matvec_vec(weight: &Weight, x: &[f32]) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0f32; weight.rows()];
    let mut q16: Vec<i16> = Vec::new();
    let mut scales: Vec<f32> = Vec::new();
    matvec(&mut out, weight, x, &mut q16, &mut scales).map_err(|err| err.to_string())?;
    Ok(out)
}

fn rms_norm_vec(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    rms_norm(&mut out, x, weight, eps);
    out
}

fn block_residual(rows: &[&[f32]], query: &[f32], hidden: usize) -> Result<Vec<f32>, String> {
    let mut outs = block_residual_multi(rows, &[query], hidden)?;
    Ok(outs.remove(0))
}

fn block_residual_multi(
    rows: &[&[f32]],
    queries: &[&[f32]],
    hidden: usize,
) -> Result<Vec<Vec<f32>>, String> {
    let flat: Vec<f32> = rows.iter().flat_map(|row| row.iter().copied()).collect();
    let mut normalised = vec![0.0f32; flat.len()];
    let mut outs: Vec<Vec<f32>> = queries.iter().map(|_| vec![0.0f32; hidden]).collect();
    {
        let mut views: Vec<&mut [f32]> = outs.iter_mut().map(|out| out.as_mut_slice()).collect();
        block_attention_residual_multi(
            &flat,
            rows.len(),
            queries,
            BLOCK_RESIDUAL_EPS,
            &mut normalised,
            &mut views,
        )
        .map_err(|err| err.to_string())?;
    }
    Ok(outs)
}

/// Decodes a dense control tensor to f32. The relative-bias projection is a
/// small lookup table, not a model weight, so a copy is cheaper than a
/// transposed matvec over the mapping.
fn weight_f32(weight: &Weight) -> Result<Vec<f32>, String> {
    let Weight::Dense { mat, .. } = weight else {
        return Err("relative projection must be dense".into());
    };
    let raw = mat.raw();
    let count = mat.rows * mat.cols;
    Ok(match mat.dtype {
        DType::F32 => {
            let (chunks, _) = raw.as_chunks::<4>();
            chunks
                .iter()
                .take(count)
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect()
        }
        DType::BF16 => {
            let (chunks, _) = raw.as_chunks::<2>();
            chunks
                .iter()
                .take(count)
                .map(|chunk| mcf::bf16_to_f32(u16::from_le_bytes(*chunk)))
                .collect()
        }
        DType::F16 => {
            let (chunks, _) = raw.as_chunks::<2>();
            chunks
                .iter()
                .take(count)
                .map(|chunk| mcf::fp16_to_f32(u16::from_le_bytes(*chunk)))
                .collect()
        }
        other => return Err(format!("relative projection dtype {other} is not dense")),
    })
}

// The layer argument exists to document which block each state belongs to.
#[allow(dead_code)]
fn _layer_kind(layer: &Layer) -> &str {
    &layer.attn_type
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn tiny_path(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../oracle/inkling")
            .join(name)
    }

    fn flatten(value: &serde_json::Value) -> Vec<f32> {
        fn walk(value: &serde_json::Value, out: &mut Vec<f32>) {
            match value {
                serde_json::Value::Array(items) => {
                    items.iter().for_each(|item| walk(item, out));
                }
                serde_json::Value::Number(number) => {
                    out.push(number.as_f64().unwrap_or_else(|| panic!("{number}")) as f32);
                }
                other => panic!("unexpected JSON leaf {other}"),
            }
        }
        let mut out = Vec::new();
        walk(value, &mut out);
        out
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn tiny_pass_one_matches_the_layer_oracle() {
        let container = tiny_path("tiny-model/tiny.mcf");
        assert!(
            container.exists(),
            "fixture missing: {}",
            container.display()
        );
        let reference = tiny_path("tiny.json");
        let raw = std::fs::read(&reference)
            .unwrap_or_else(|error| panic!("{}: {error}", reference.display()));
        let doc: serde_json::Value = serde_json::from_slice(&raw).expect("tiny.json");
        let pass = &doc["passes"][0];
        let ids: Vec<i64> = doc["input_ids"][0]
            .as_array()
            .expect("input_ids")
            .iter()
            .map(|value| value.as_i64().expect("token"))
            .collect();
        let hidden = 64usize;
        let seq = ids.len();

        let mut model = InklingModel::new(
            crate::loader::load_model(&container, 0, &crate::loader::LoadOptions::default())
                .expect("load tiny"),
        )
        .expect("model");
        let layers = model.instance().layers.len();
        let mut inputs = vec![vec![0.0f32; seq * hidden]; layers];
        let mut outputs = vec![vec![0.0f32; seq * hidden]; layers];
        let mut logits = Vec::new();
        for (position, &id) in ids.iter().enumerate() {
            let mut capture = Vec::new();
            logits = model
                .forward_captured(id as usize, Some(&mut capture))
                .expect("forward");
            assert_eq!(capture.len(), layers);
            for entry in capture {
                let range = position * hidden..(position + 1) * hidden;
                inputs[entry.layer][range.clone()].copy_from_slice(&entry.input);
                outputs[entry.layer][range].copy_from_slice(&entry.output);
            }
        }

        for layer in 0..layers {
            let step = &pass["steps"][layer];
            let want_input = flatten(&step["input"]);
            let want_output = flatten(&step["output"]);
            let input_diff = max_abs(&inputs[layer], &want_input);
            let output_diff = max_abs(&outputs[layer], &want_output);
            println!("layer {layer}: input {input_diff:.3e}, output {output_diff:.3e}");
            assert!(
                input_diff < 1e-5,
                "layer {layer} input differs by {input_diff:.3e}"
            );
            assert!(
                output_diff < 1e-5,
                "layer {layer} output differs by {output_diff:.3e}"
            );
        }

        let want_logits = flatten(&pass["logits"]);
        let vocab = want_logits.len() / seq;
        let last = &want_logits[(seq - 1) * vocab..seq * vocab];
        let diff = max_abs(&logits, last);
        println!("logits: {diff:.3e}");
        assert!(diff < 1e-5, "logits differ by {diff:.3e}");
        let argmax = |values: &[f32]| {
            values
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(index, _)| index)
        };
        assert_eq!(argmax(&logits), argmax(last), "greedy token differs");

        // Dropping the first layer's attention input weight must move the
        // logits far above the gate.
        let mut broken =
            crate::loader::load_model(&container, 0, &crate::loader::LoadOptions::default())
                .expect("load tiny");
        broken.layers[0].attn_norm.values.fill(0.0);
        let mut broken_model = InklingModel::new(broken).expect("model");
        let mut broken_logits = Vec::new();
        for &id in &ids {
            broken_logits = broken_model
                .forward_captured(id as usize, None)
                .expect("forward");
        }
        let broken_diff = max_abs(&broken_logits, last);
        println!("dropped layer 0 norm weight: {broken_diff:.3e}");
        assert!(
            broken_diff > 1e-5,
            "dropped norm weight moved the logits by only {broken_diff:.3e}"
        );
    }
}
