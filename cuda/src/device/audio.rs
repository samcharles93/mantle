use mantle_engine::audio::{AudioConfig, AudioTower, PROJECTOR_LAYER_NORM_EPS};
use mantle_engine::multimodal::{ExpandedPrompt, MediaInput};

use super::prefill::{Gemm, GemmScratch};
use super::*;
use crate::{
    PrefillBias, add_bias_rows, apply_rope_rows, attention_prefill_f16, check, dim, ffi,
    gelu_exact_bias, layer_norm_rows, rmsnorm_rows, shortconv_depthwise_batch, silu_f32_in_place_n,
    silu_mul_n,
};

struct Weights<M, V> {
    conv: [(V, V); 3],
    pointwise: [(M, V); 2],
    lin_out: (M, V),
    layers: Vec<LayerWeights<M, V>>,
    embedding_norm: V,
    norm: (V, V),
    linear1: (M, V),
    linear2: (M, V),
}

struct LayerWeights<M, V> {
    operator_norm: V,
    operator: Operator<M, V>,
    ffn_norm: V,
    w1: M,
    w2: M,
    w3: M,
}

enum Operator<M, V> {
    Attention {
        q: M,
        k: M,
        v: M,
        o: M,
        q_norm: V,
        k_norm: V,
    },
    Conv {
        input: M,
        output: M,
        kernel: V,
    },
}

fn map_weights<M, V>(
    tower: &AudioTower,
    mut matrix: impl FnMut(&Weight) -> Result<M, DeviceError>,
    mut vector: impl FnMut(&[f32]) -> Result<V, DeviceError>,
) -> Result<Weights<M, V>, DeviceError> {
    if !tower.is_lfm3() {
        return Err(unsupported(
            "MiniCPM-o Whisper audio tower uses the host fallback",
        ));
    }
    let d = tower.downsampler();
    let p = tower.projector();
    let mut layers = Vec::with_capacity(tower.layers().len());
    for layer in tower.layers() {
        let operator = match (&layer.attention, &layer.short_conv) {
            (Some(a), None) => Operator::Attention {
                q: matrix(&a.q)?,
                k: matrix(&a.k)?,
                v: matrix(&a.v)?,
                o: matrix(&a.o)?,
                q_norm: vector(&a.q_norm.values)?,
                k_norm: vector(&a.k_norm.values)?,
            },
            (None, Some(c)) => Operator::Conv {
                input: matrix(&c.in_proj)?,
                output: matrix(&c.out_proj)?,
                kernel: vector(&c.kernel.data)?,
            },
            _ => return Err(shape("audio", "expected exactly one operator per layer")),
        };
        layers.push(LayerWeights {
            operator_norm: vector(&layer.operator_norm.values)?,
            operator,
            ffn_norm: vector(&layer.ffn_norm.values)?,
            w1: matrix(&layer.w1)?,
            w2: matrix(&layer.w2)?,
            w3: matrix(&layer.w3)?,
        });
    }
    Ok(Weights {
        conv: [
            (vector(&d.conv_in.weight)?, vector(&d.conv_in.bias)?),
            (vector(&d.conv_mid.weight)?, vector(&d.conv_mid.bias)?),
            (vector(&d.conv_end.weight)?, vector(&d.conv_end.bias)?),
        ],
        pointwise: [
            (matrix(&d.lin_mid)?, vector(&d.lin_mid_bias.values)?),
            (matrix(&d.lin_end)?, vector(&d.lin_end_bias.values)?),
        ],
        lin_out: (matrix(&d.lin_out)?, vector(&d.lin_out_bias.values)?),
        layers,
        embedding_norm: vector(tower.embedding_norm())?,
        norm: (vector(&p.norm_w.values)?, vector(&p.norm_b.values)?),
        linear1: (matrix(&p.linear1)?, vector(&p.linear1_bias.values)?),
        linear2: (matrix(&p.linear2)?, vector(&p.linear2_bias.values)?),
    })
}

pub(super) fn account(
    tower: &AudioTower,
    seen: &mut WeightSeen,
    total: &mut usize,
) -> Result<(), DeviceError> {
    let mut aux = std::mem::size_of_val(tower.inv_freq());
    map_weights(
        tower,
        |w| account_weight(w, seen, total),
        |v| {
            aux = aux
                .checked_add(std::mem::size_of_val(v))
                .ok_or_else(|| shape("audio", "vector bytes overflow"))?;
            Ok(())
        },
    )?;
    *total = total
        .checked_add(aux)
        .ok_or_else(|| shape("audio", "weight bytes overflow"))?;
    Ok(())
}

pub(super) struct DeviceAudioTower {
    cfg: AudioConfig,
    weights: Weights<Resident, DeviceBuffer>,
    inv_freq: DeviceBuffer,
    pub(super) aux_bytes: usize,
    pub(super) aux_count: usize,
}

impl DeviceAudioTower {
    pub(super) fn config(&self) -> &AudioConfig {
        &self.cfg
    }

    pub(super) fn upload(
        cuda: &Cuda,
        tower: &AudioTower,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        let cfg = tower.config();
        if !cfg.num_mel_bins.is_multiple_of(8)
            || cfg.feature_extractor.encoder_stride != 8
            || !cfg.num_heads.is_multiple_of(cfg.num_kv_heads)
        {
            return Err(unsupported(
                "audio tower needs stride 8, whole mel groups and integral GQA",
            ));
        }
        let inv_freq = cuda.alloc_from_f64(tower.inv_freq())?;
        let mut aux_bytes = inv_freq.byte_len();
        let mut aux_count = 1;
        let weights = map_weights(
            tower,
            |w| upload_weight(cuda, w, cache),
            |v| {
                let buffer = cuda.alloc_from(v)?;
                aux_bytes += buffer.byte_len();
                aux_count += 1;
                Ok(buffer)
            },
        )?;
        Ok(Self {
            cfg: cfg.clone(),
            weights,
            inv_freq,
            aux_bytes,
            aux_count,
        })
    }

    pub(super) fn encode(
        &self,
        gemm: &Gemm<'_>,
        mel: &[Vec<f64>],
    ) -> Result<Vec<Vec<f32>>, DeviceError> {
        let cfg = &self.cfg;
        let frames = mel.first().map_or(0, Vec::len);
        if frames == 0 || mel.len() != cfg.num_mel_bins || mel.iter().any(|r| r.len() != frames) {
            return Err(shape("audio", "empty or invalid log-mel matrix"));
        }
        let cuda = gemm.cuda;
        let n = cfg.num_encoder_tokens(frames);
        let h = cfg.hidden_size;
        let d = cfg.head_dim;
        let q_width = extent("audio", cfg.num_heads, d)?;
        let kv_width = extent("audio", cfg.num_kv_heads, d)?;
        let hidden = extent("audio", n, h)?;
        let ffn = extent("audio", n, cfg.ffn_dim)?;
        let text = extent("audio", n, cfg.text_hidden_size)?;
        let q_len = extent("audio", n, q_width)?;
        let kv_len = extent("audio", n, kv_width)?;
        let widest = h.max(cfg.ffn_dim).max(cfg.text_hidden_size).max(q_width);
        let blocks = extent("audio", n, widest.div_ceil(32))?;
        let pointwise = extent(
            "audio",
            extent("audio", cfg.num_mel_bins / 4, frames.div_ceil(4))?,
            cfg.conv_channels,
        )?;
        let staging = extent("audio", n, widest.max(self.weights.lin_out.0.cols))?.max(pointwise);
        let mut scratch = GemmScratch {
            bf16: vec![cuda.alloc_bf16(staging)?],
            xq: cuda.alloc_i8(blocks * 32)?,
            xsc: cuda.alloc_f32(blocks)?,
            xq2: cuda.alloc_i8(blocks * 32)?,
            xsc2: cuda.alloc_f32(blocks)?,
            reuse: Default::default(),
        };
        let mut x = self.downsample(gemm, &mut scratch, mel, frames, hidden)?;
        let mut normed = cuda.alloc_f32(hidden)?;
        let mut projected = cuda.alloc_f32(hidden)?;
        let mut a = cuda.alloc_f32(ffn.max(q_len).max(extent("audio", 3, hidden)?).max(text))?;
        let mut b = cuda.alloc_f32(ffn.max(kv_len).max(hidden).max(text))?;
        let mut c = cuda.alloc_f32(ffn.max(kv_len))?;
        let mut query = cuda.alloc_f32(q_len)?;
        let mut key = cuda.alloc_f32(kv_len)?;
        let mut attended = cuda.alloc_f32(q_len)?;
        let empty_cache = cuda.alloc_f16(kv_len)?;
        let zeros = cuda.alloc_from(&vec![
            0.;
            extent(
                "audio",
                h,
                cfg.conv_kernel_size.saturating_sub(1).max(1)
            )?
        ])?;
        let w = &self.weights;
        for layer in &w.layers {
            rmsnorm_rows(
                cuda,
                &mut normed,
                &x,
                &layer.operator_norm,
                cfg.norm_eps,
                h,
                n,
            )?;
            match &layer.operator {
                Operator::Conv {
                    input,
                    output,
                    kernel,
                } => {
                    gemm.project(Op::RecurrentProj, &mut scratch, input, &normed, &mut a, n)?;
                    shortconv_depthwise_batch(
                        cuda,
                        &a,
                        kernel,
                        &zeros,
                        &mut b,
                        None,
                        n,
                        h,
                        cfg.conv_kernel_size,
                    )?;
                    gemm.project(
                        Op::RecurrentProj,
                        &mut scratch,
                        output,
                        &b,
                        &mut projected,
                        n,
                    )?;
                }
                Operator::Attention {
                    q,
                    k,
                    v,
                    o,
                    q_norm,
                    k_norm,
                } => {
                    gemm.project(Op::QkvProj, &mut scratch, q, &normed, &mut a, n)?;
                    gemm.project_again(Op::QkvProj, &mut scratch, k, &normed, &mut b, n)?;
                    gemm.project_again(Op::QkvProj, &mut scratch, v, &normed, &mut c, n)?;
                    for (src, dst, norm, heads) in [
                        (&a, &mut query, q_norm, cfg.num_heads),
                        (&b, &mut key, k_norm, cfg.num_kv_heads),
                    ] {
                        rmsnorm_rows(cuda, dst, src, norm, cfg.norm_eps, d, n * heads)?;
                        apply_rope_rows(cuda, dst, &self.inv_freq, 0, 1., d, d / 2, heads, n)?;
                    }
                    // A whole clip begins at position zero. Every key/value is in the new rows.
                    attention_prefill_f16(
                        cuda,
                        &query,
                        Some(&key),
                        Some(&c),
                        &empty_cache,
                        &empty_cache,
                        &mut attended,
                        n,
                        0,
                        kv_width,
                        d,
                        cfg.num_heads,
                        cfg.num_kv_heads,
                        n,
                        1. / (d as f32).sqrt(),
                        0.,
                        cfg.sliding_window.min(n),
                        PrefillBias::default(),
                    )?;
                    gemm.project(Op::OProj, &mut scratch, o, &attended, &mut projected, n)?;
                }
            }
            add_vectors_n(cuda, &mut x, &projected, hidden)?;
            rmsnorm_rows(cuda, &mut normed, &x, &layer.ffn_norm, cfg.norm_eps, h, n)?;
            gemm.project(Op::GateUp, &mut scratch, &layer.w1, &normed, &mut a, n)?;
            gemm.project_again(Op::GateUp, &mut scratch, &layer.w3, &normed, &mut b, n)?;
            silu_mul_n(cuda, &mut c, &a, &b, ffn)?;
            gemm.project(Op::Down, &mut scratch, &layer.w2, &c, &mut projected, n)?;
            add_vectors_n(cuda, &mut x, &projected, hidden)?;
        }
        rmsnorm_rows(cuda, &mut normed, &x, &w.embedding_norm, cfg.norm_eps, h, n)?;
        layer_norm_rows(
            cuda,
            &mut x,
            &normed,
            &w.norm.0,
            Some(&w.norm.1),
            PROJECTOR_LAYER_NORM_EPS,
            n,
            h,
        )?;
        gemm.project(Op::Embed, &mut scratch, &w.linear1.0, &x, &mut a, n)?;
        gelu_exact_bias(cuda, &mut a, Some(&w.linear1.1), n, cfg.text_hidden_size)?;
        gemm.project(Op::Embed, &mut scratch, &w.linear2.0, &a, &mut b, n)?;
        add_bias_rows(cuda, &mut b, &w.linear2.1, n, cfg.text_hidden_size)?;
        let mut result = vec![0.; text];
        b.download_f32_prefix(cuda, &mut result)?;
        Ok(result
            .chunks_exact(cfg.text_hidden_size)
            .map(<[f32]>::to_vec)
            .collect())
    }

    fn downsample(
        &self,
        gemm: &Gemm<'_>,
        scratch: &mut GemmScratch,
        mel: &[Vec<f64>],
        frames: usize,
        hidden: usize,
    ) -> Result<DeviceBuffer, DeviceError> {
        let cuda = gemm.cuda;
        let channels = self.cfg.conv_channels;
        let mut height = mel.len();
        let mut width = frames;
        let mut plane =
            cuda.alloc_from(&mel.iter().flatten().map(|&x| x as f32).collect::<Vec<_>>())?;
        let mut stage = cuda.alloc_f32(extent(
            "audio",
            extent("audio", height.div_ceil(2), width.div_ceil(2))?,
            channels,
        )?)?;
        for (index, (taps, bias)) in self.weights.conv.iter().enumerate() {
            stride2(
                cuda,
                &plane,
                taps,
                bias,
                &mut stage,
                [height, width, channels],
                index == 0,
            )?;
            height = height.div_ceil(2);
            width = width.div_ceil(2);
            let pixels = extent("audio", height, width)?;
            if index == 0 {
                plane = stage;
                stage = cuda.alloc_f32(extent(
                    "audio",
                    extent("audio", height.div_ceil(2), width.div_ceil(2))?,
                    channels,
                )?)?;
            } else {
                let (weight, bias) = &self.weights.pointwise[index - 1];
                gemm.project(Op::Embed, scratch, weight, &stage, &mut plane, pixels)?;
                add_bias_rows(cuda, &mut plane, bias, pixels, channels)?;
            }
            silu_f32_in_place_n(cuda, &mut plane, pixels * channels)?;
        }
        flatten(cuda, &plane, &mut stage, [height, width, channels])?;
        let mut sequence = cuda.alloc_f32(hidden)?;
        let (weight, bias) = &self.weights.lin_out;
        gemm.project(Op::Embed, scratch, weight, &stage, &mut sequence, width)?;
        add_bias_rows(cuda, &mut sequence, bias, width, self.cfg.hidden_size)?;
        Ok(sequence)
    }
}

pub(super) enum DeviceAudio {
    Gpu(Box<DeviceAudioTower>),
    Host(Box<AudioTower>),
}

impl DeviceAudio {
    pub(super) fn config(&self) -> &AudioConfig {
        match self {
            Self::Gpu(tower) => tower.config(),
            Self::Host(tower) => tower.config(),
        }
    }

    pub(super) fn upload(
        cuda: &Cuda,
        tower: &AudioTower,
        cache: &mut WeightCache,
    ) -> Result<Self, DeviceError> {
        DeviceAudioTower::upload(cuda, tower, cache).map(|tower| Self::Gpu(Box::new(tower)))
    }

    pub(super) fn host(tower: AudioTower) -> Self {
        Self::Host(Box::new(tower))
    }

    fn gpu(&self) -> Option<&DeviceAudioTower> {
        match self {
            Self::Gpu(tower) => Some(tower),
            Self::Host(_) => None,
        }
    }

    pub(super) fn aux_bytes(&self) -> usize {
        self.gpu().map_or(0, |tower| tower.aux_bytes)
    }

    pub(super) fn aux_count(&self) -> usize {
        self.gpu().map_or(0, |tower| tower.aux_count)
    }

    pub(super) fn encode(
        &self,
        gemm: &Gemm<'_>,
        mel: &[Vec<f64>],
    ) -> Result<Vec<Vec<f32>>, String> {
        match self {
            Self::Gpu(tower) => tower.encode(gemm, mel).map_err(|err| err.to_string()),
            Self::Host(tower) => {
                let mut clips = tower
                    .encode(std::slice::from_ref(&mel.to_vec()))
                    .map_err(|err| err.to_string())?;
                clips
                    .pop()
                    .ok_or_else(|| "audio: host tower returned no clips".to_string())
            }
        }
    }
}

pub(super) fn extent(what: &str, rows: usize, cols: usize) -> Result<usize, DeviceError> {
    rows.checked_mul(cols)
        .filter(|&n| n > 0 && n <= i32::MAX as usize)
        .ok_or_else(|| shape(what, format!("invalid device extent {rows} x {cols}")))
}

fn stride2(
    cuda: &Cuda,
    input: &DeviceBuffer,
    taps: &DeviceBuffer,
    bias: &DeviceBuffer,
    out: &mut DeviceBuffer,
    [h, w, c]: [usize; 3],
    first: bool,
) -> Result<(), DeviceError> {
    const OP: &str = "mantleCudaAudioStride2";
    input.require_len(
        extent("audio", extent("audio", h, w)?, if first { 1 } else { c })?,
        OP,
    )?;
    taps.require_len(extent("audio", c, 9)?, OP)?;
    bias.require_len(c, OP)?;
    out.require_len(
        extent("audio", extent("audio", h.div_ceil(2), w.div_ceil(2))?, c)?,
        OP,
    )?;
    // SAFETY: the checked extents cover one input plane or c depthwise planes and c 3x3 filters.
    check(
        unsafe {
            ffi::mantleCudaAudioStride2(
                input.f32_const(OP)?,
                taps.f32_const(OP)?,
                bias.f32_const(OP)?,
                out.f32_ptr(OP)?,
                dim(OP, "height", h)?,
                dim(OP, "width", w)?,
                dim(OP, "channels", c)?,
                i32::from(first),
                cuda.stream,
            )
        },
        OP,
    )?;
    Ok(())
}

fn flatten(
    cuda: &Cuda,
    input: &DeviceBuffer,
    out: &mut DeviceBuffer,
    [h, w, c]: [usize; 3],
) -> Result<(), DeviceError> {
    const OP: &str = "mantleCudaAudioFlatten";
    let len = extent("audio", extent("audio", h, w)?, c)?;
    input.require_len(len, OP)?;
    out.require_len(len, OP)?;
    // SAFETY: both buffers cover all elements of the HWC to WCH permutation.
    check(
        unsafe {
            ffi::mantleCudaAudioFlatten(
                input.f32_const(OP)?,
                out.f32_ptr(OP)?,
                dim(OP, "height", h)?,
                dim(OP, "width", w)?,
                dim(OP, "channels", c)?,
                cuda.stream,
            )
        },
        OP,
    )?;
    Ok(())
}

impl DeviceModel {
    pub fn expand_audio_prompt(
        &self,
        media: &MediaInput,
        tokens: &[i32],
    ) -> Result<ExpandedPrompt, String> {
        if self.audio.is_none() {
            return Err(format!("{}: no audio tower", self.arch));
        }
        self.expand_media_prompt(media, tokens, &mut |_| {
            Err("CUDA audio prompts cannot include video".into())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device() -> Option<Cuda> {
        match Cuda::new() {
            Ok(cuda) => Some(cuda),
            Err(e) if e.is_unavailable() => {
                mantle_testkit::skip!("no CUDA device: {e}");
                None
            }
            Err(e) => panic!("CUDA: {e}"),
        }
    }

    #[test]
    fn stride_padding_depthwise_channels_and_frame_order() {
        let _guard = mantle_testkit::gpu_lock();
        let Some(cuda) = device() else { return };
        let input = cuda
            .alloc_from(&(1..=15).map(|x| x as f32).collect::<Vec<_>>())
            .unwrap();
        let mut filter = [0.; 18];
        filter[4] = 1.;
        filter[9] = 2.;
        let taps = cuda.alloc_from(&filter).unwrap();
        let bias = cuda.alloc_from(&[1., -1.]).unwrap();
        let mut plane = cuda.alloc_f32(12).unwrap();
        let mut frames = cuda.alloc_f32(12).unwrap();
        stride2(&cuda, &input, &taps, &bias, &mut plane, [3, 5, 2], true).unwrap();
        flatten(&cuda, &plane, &mut frames, [2, 3, 2]).unwrap();
        let mut got = [0.; 12];
        frames.download(&cuda, &mut got).unwrap();
        assert_eq!(
            got,
            [2., 12., -1., -1., 4., 14., -1., 13., 6., 16., -1., 17.]
        );
        filter[9] = 0.;
        filter[13] = 2.;
        let taps = cuda.alloc_from(&filter).unwrap();
        stride2(&cuda, &plane, &taps, &bias, &mut frames, [2, 3, 2], false).unwrap();
        let mut got = [0.; 4];
        frames.download_f32_prefix(&cuda, &mut got).unwrap();
        assert_eq!(got, [3., -3., 7., -3.]);
        assert!(stride2(&cuda, &plane, &taps, &bias, &mut frames, [3, 3, 2], false).is_err());
    }

    #[cfg(feature = "full-parity")]
    #[test]
    fn omni_wav_projects_reference_rows_and_changes_decoder_logits() {
        use mantle_engine::generate::Model;
        use mantle_testkit::{max_abs_diff, model_dir, read_f32};
        let _guard = mantle_testkit::gpu_lock();
        let path = model_dir().join("LFM3-Omni-2B.mcf");
        if !path.is_file() {
            mantle_testkit::skip!("missing {}", path.display());
            return;
        }
        let Some(cuda) = device() else { return };
        let opts = DeviceOptions {
            max_context: 256,
            graph_replay: false,
            ..DeviceOptions::default()
        };
        let mut model = DeviceModel::load(cuda, path, &opts).unwrap();
        let cfg = model.audio.as_ref().unwrap().config();
        let token = cfg.audio_token_id;
        let width = cfg.text_hidden_size;
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/audio");
        let media = MediaInput {
            audio: vec![std::fs::read(dir.join("lfm3omni_test.wav")).unwrap()],
            ..Default::default()
        };
        let prompt = model.expand_audio_prompt(&media, &[token]).unwrap();
        let got: Vec<f32> = prompt.embeds.iter().flatten().flatten().copied().collect();
        let want = read_f32(&dir.join("lfm3omni_feats.f32"));
        assert_eq!(got.len(), want.len());
        let relative = |rows: &[f32]| {
            let square = rows
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>();
            (square / want.iter().map(|x| x * x).sum::<f32>()).sqrt()
        };
        let error = relative(&got);
        let mut shifted = got.clone();
        shifted.rotate_left(width);
        let wrong = relative(&shifted);
        eprintln!("audio relative L2 {error}, shifted by one frame {wrong}");
        assert!(error < 0.1 && error * 3. < wrong);
        let logits = model
            .prefill_embeds(&prompt.tokens, &prompt.embeds)
            .unwrap();
        model.reset().unwrap();
        let plain = Model::prefill(&mut model, &prompt.tokens).unwrap();
        assert!(logits.iter().all(|x| x.is_finite()) && max_abs_diff(&logits, &plain) > 0.1);
    }
}
