use std::sync::MutexGuard;

use mantle_engine::audio::PROJECTOR_LAYER_NORM_EPS;
use mantle_engine::vision::{VisionTower, bilinear_pos_embed_taps};

use super::super::{CommandRecorder, DeviceBuffer, PipelineRegistry, VulkanDevice};
use super::*;
use crate::ops::{elementwise, grid_2d, matmul, norm_rope, recurrent};
use crate::{as_bytes, as_bytes_mut};

fn extent(rows: usize, cols: usize) -> Result<usize> {
    rows.checked_mul(cols)
        .filter(|&n| n != 0 && n <= u32::MAX as usize / 4)
        .ok_or_else(|| shape(format!("invalid encoder extent {rows} x {cols}")))
}

#[derive(Clone, Copy)]
enum Sequence {
    Frame {
        cos: BufferSlice,
        sin: BufferSlice,
        height: usize,
        width: usize,
        merge: usize,
    },
    Clip {
        freq: BufferSlice,
        window: usize,
    },
}

struct Geometry {
    n: usize,
    h: usize,
    heads: usize,
    kv_heads: usize,
    d: usize,
    eps: f32,
    kernel: usize,
    ffn: usize,
    projector: usize,
    text: usize,
    seq: Sequence,
}

/// The QKV, MLP, gated conv and projector temporaries have disjoint lifetimes.
struct Work {
    x: BufferSlice,
    norm: BufferSlice,
    wide: BufferSlice,
    q: BufferSlice,
    k: BufferSlice,
    v: BufferSlice,
    attended: BufferSlice,
}

struct Run<'a> {
    dev: &'a VulkanDevice,
    reg: &'a PipelineRegistry,
    media: &'a Media,
    cmd: CommandRecorder,
    buffers: Vec<DeviceBuffer>,
    _lock: MutexGuard<'a, ()>,
}

impl Drop for Run<'_> {
    fn drop(&mut self) {
        self.cmd.destroy(self.dev);
        for buf in &mut self.buffers {
            buf.destroy(self.dev);
        }
    }
}

impl<'a> Run<'a> {
    fn new(model: &'a VulkanModel) -> Result<Self> {
        let lock = model
            .media
            .encode_lock
            .lock()
            .map_err(|_| shape("encoder lock poisoned"))?;
        Ok(Self {
            dev: &model.dev,
            reg: &model.reg,
            media: &model.media,
            cmd: CommandRecorder::new(&model.dev, false)?,
            buffers: Vec::new(),
            _lock: lock,
        })
    }

    fn buffer(&mut self, rows: usize, cols: usize) -> Result<BufferSlice> {
        let len = extent(rows, cols)?;
        if len * 4 > self.dev.caps.max_storage_buffer_range as usize {
            return Err(shape("encoder scratch exceeds Vulkan storage buffer range"));
        }
        let buf = DeviceBuffer::new_device_local(self.dev, len as u64 * 4)?;
        let slice = buf.as_slice();
        self.buffers.push(buf);
        Ok(slice)
    }

    fn upload(&mut self, bytes: &[u8]) -> Result<BufferSlice> {
        let buffer = self.mapped(bytes.len() / 4)?;
        self.buffers[buffer].write_host(0, bytes)?;
        Ok(self.buffers[buffer].as_slice())
    }

    fn mapped(&mut self, words: usize) -> Result<usize> {
        let bytes = extent(1, words)? as u64 * 4;
        if bytes > u64::from(self.dev.caps.max_storage_buffer_range) {
            return Err(shape("encoder I/O exceeds Vulkan storage buffer range"));
        }
        self.buffers
            .push(DeviceBuffer::new_host_visible(self.dev, bytes, true)?);
        Ok(self.buffers.len() - 1)
    }

    fn work(&mut self, g: &Geometry) -> Result<Work> {
        if g.n > 65535 || g.heads > 65535 {
            return Err(shape("frame or clip exceeds Vulkan tower dispatch limits"));
        }
        let q = extent(g.heads, g.d)?;
        let kv = extent(g.kv_heads, g.d)?;
        let merged = g.merged();
        let wide = extent(g.n, extent(3, g.h)?.max(g.ffn))?.max(extent(merged, g.projector)?);
        Ok(Work {
            x: self.buffer(g.n, g.h)?,
            norm: self.buffer(g.n, g.h)?,
            wide: self.buffer(1, wide)?,
            q: self.buffer(g.n, q.max(g.h).max(g.ffn))?,
            k: self.buffer(g.n, kv)?,
            v: self.buffer(g.n, kv)?,
            attended: self.buffer(g.n, q)?,
        })
    }

    fn vector(&self, id: Vector) -> BufferSlice {
        self.media.vectors[id.0]
    }

    fn dispatch(
        &mut self,
        shader: &'static str,
        buffers: &[BufferSlice],
        params: &[u32],
        grid: [u32; 3],
    ) -> Result<()> {
        self.cmd.dispatch(
            self.dev,
            self.reg.get(shader)?,
            buffers,
            as_bytes(params),
            grid,
            Some(shader),
        )?;
        self.cmd.barrier(self.dev);
        Ok(())
    }

    fn elements(
        &mut self,
        shader: &'static str,
        buffers: &[BufferSlice],
        params: &[u32],
    ) -> Result<()> {
        self.dispatch(shader, buffers, params, grid_2d(params[0].div_ceil(128)))
    }

    fn project(
        &mut self,
        layer: Linear,
        x: BufferSlice,
        dst: BufferSlice,
        rows: usize,
    ) -> Result<()> {
        let w = &self.media.matrices[layer.weight];
        let input = extent(rows, w.meta.cols as usize)?;
        let output = extent(rows, w.meta.rows as usize)?;
        if input as u64 * 4 > x.size
            || output as u64 * 4 > dst.size
            || (rows > 65535
                && (w.meta.dtype.is_tc() || w.meta.dtype.is_aq() || w.meta.dtype.is_tq()))
            || rows.div_ceil(64) > 65535
        {
            return Err(shape("tower projection exceeds buffer or dispatch limits"));
        }
        matmul::dispatch_gemm(
            self.dev,
            self.reg,
            &mut self.cmd,
            w.slice,
            &w.meta,
            x,
            dst,
            rows as u32,
            false,
            Some("tower_gemm"),
        )?;
        self.cmd.barrier(self.dev);
        if let Some(b) = layer.bias {
            let bias = self.vector(b);
            elementwise::add_bias(
                self.dev,
                self.reg,
                &mut self.cmd,
                dst,
                bias,
                output as u32,
                w.meta.rows,
                Some("tower_bias"),
            )?;
            self.cmd.barrier(self.dev);
        }
        Ok(())
    }

    fn rms(
        &mut self,
        x: BufferSlice,
        dst: BufferSlice,
        w: Vector,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        let weight = self.vector(w);
        norm_rope::rmsnorm(
            self.dev,
            self.reg,
            &mut self.cmd,
            x,
            Some(weight),
            dst,
            rows as u32,
            cols as u32,
            eps,
            Some("tower_rms"),
        )?;
        self.cmd.barrier(self.dev);
        Ok(())
    }

    fn norm(&mut self, g: &Geometry, b: &Work, norm: Norm, eps: f32) -> Result<()> {
        let weight = self.vector(norm.weight);
        let bias = norm.bias.map_or(weight, |id| self.vector(id));
        self.dispatch(
            "tower_norm",
            &[b.x, weight, bias, b.norm],
            &[g.h as u32, eps.to_bits(), u32::from(norm.bias.is_some())],
            [g.n as u32, 1, 1],
        )
    }

    fn residual(&mut self, g: &Geometry, b: &Work) -> Result<()> {
        elementwise::add(
            self.dev,
            self.reg,
            &mut self.cmd,
            b.x,
            b.norm,
            b.x,
            (g.n * g.h) as u32,
            Some("tower_residual"),
        )?;
        self.cmd.barrier(self.dev);
        Ok(())
    }

    fn attend(&mut self, g: &Geometry, b: &Work, output: Linear) -> Result<()> {
        for (data, heads) in [(b.q, g.heads), (b.k, g.kv_heads)] {
            match g.seq {
                Sequence::Frame { cos, sin, .. } => self.elements(
                    "vision_axial",
                    &[data, cos, sin],
                    &[(g.n * heads * g.d / 2) as u32, heads as u32, g.d as u32],
                )?,
                Sequence::Clip { freq, .. } => {
                    norm_rope::rope(
                        self.dev,
                        self.reg,
                        &mut self.cmd,
                        data,
                        freq,
                        g.n as u32,
                        heads as u32,
                        g.d as u32,
                        (g.d / 2) as u32,
                        0,
                        1.,
                        Some("audio_rope"),
                    )?;
                    self.cmd.barrier(self.dev);
                }
            }
        }
        let window = match g.seq {
            Sequence::Frame { .. } => 0,
            Sequence::Clip { window, .. } => window.min(g.n),
        };
        let scale = (g.d as f32).sqrt().recip();
        self.dispatch(
            "tower_attention",
            &[b.q, b.k, b.v, b.attended],
            &[
                g.d as u32,
                g.kv_heads as u32,
                window as u32,
                scale.to_bits(),
            ],
            [g.heads as u32, g.n as u32, 1],
        )?;
        self.project(output, b.attended, b.norm, g.n)
    }

    fn conv(&mut self, g: &Geometry, b: &Work, taps: Vector) -> Result<()> {
        let weights = self.vector(taps);
        match g.seq {
            Sequence::Frame {
                height,
                width,
                merge,
                ..
            } => self.elements(
                "vision_conv",
                &[b.wide, weights, b.q],
                &[
                    (g.n * g.h) as u32,
                    g.h as u32,
                    height as u32,
                    width as u32,
                    merge as u32,
                    g.kernel as u32,
                ],
            )?,
            Sequence::Clip { .. } => {
                let state = self.buffer(g.kernel.saturating_sub(1).max(1), g.h)?;
                self.cmd.fill_buffer(self.dev, state, 0);
                self.cmd.transfer_to_compute_barrier(self.dev);
                recurrent::shortconv(
                    self.dev,
                    self.reg,
                    &mut self.cmd,
                    b.wide,
                    weights,
                    state,
                    b.q,
                    g.n as u32,
                    g.h as u32,
                    g.kernel as u32,
                    Some("audio_shortconv"),
                )?;
                self.cmd.barrier(self.dev);
            }
        }
        Ok(())
    }

    fn lfm(&mut self, g: &Geometry, b: &Work, layers: &[Layer]) -> Result<()> {
        for l in layers {
            self.rms(b.x, b.norm, l.norm, g.n, g.h, g.eps)?;
            match l.mixer {
                Mixer::Gqa { qkv, norms, output } => {
                    for (proj, dst) in qkv.into_iter().zip([b.q, b.k, b.v]) {
                        self.project(proj, b.norm, dst, g.n)?;
                    }
                    self.rms(b.q, b.q, norms[0], g.n * g.heads, g.d, g.eps)?;
                    self.rms(b.k, b.k, norms[1], g.n * g.kv_heads, g.d, g.eps)?;
                    self.attend(g, b, output)?;
                }
                Mixer::Conv {
                    input,
                    kernel,
                    output,
                } => {
                    self.project(input, b.norm, b.wide, g.n)?;
                    self.conv(g, b, kernel)?;
                    self.project(output, b.q, b.norm, g.n)?;
                }
            }
            self.residual(g, b)?;
            self.rms(b.x, b.norm, l.ffn_norm, g.n, g.h, g.eps)?;
            let [gate, down, up] = l.ffn;
            self.project(gate, b.norm, b.wide, g.n)?;
            self.project(up, b.norm, b.q, g.n)?;
            elementwise::silu_mul(
                self.dev,
                self.reg,
                &mut self.cmd,
                b.wide,
                b.q,
                b.wide,
                (g.n * g.ffn) as u32,
                Some("tower_swiglu"),
            )?;
            self.cmd.barrier(self.dev);
            self.project(down, b.wide, b.norm, g.n)?;
            self.residual(g, b)?;
        }
        Ok(())
    }

    fn vit(&mut self, g: &Geometry, b: &Work, blocks: &[VitBlock]) -> Result<()> {
        for l in blocks {
            self.norm(g, b, l.norm1, g.eps)?;
            self.project(l.qkv, b.norm, b.wide, g.n)?;
            self.elements(
                "vision_split",
                &[b.wide, b.q, b.k, b.v],
                &[(g.n * g.h) as u32, g.h as u32],
            )?;
            self.attend(g, b, l.output)?;
            self.residual(g, b)?;
            self.norm(g, b, l.norm2, g.eps)?;
            self.project(l.fc1, b.norm, b.wide, g.n)?;
            self.elements("tower_activation", &[b.wide], &[(g.n * g.ffn) as u32, 1])?;
            self.project(l.fc2, b.wide, b.norm, g.n)?;
            self.residual(g, b)?;
        }
        Ok(())
    }

    fn finish(&mut self, g: &Geometry, b: &Work, p: &Projector, eps: f32) -> Result<Vec<Vec<f32>>> {
        let rows = g.merged();
        self.norm(g, b, p.norm, eps)?;
        self.project(p.first, b.norm, b.wide, rows)?;
        self.elements(
            "tower_activation",
            &[b.wide],
            &[(rows * g.projector) as u32, 2],
        )?;
        let output = self.mapped(extent(rows, g.text)?)?;
        self.project(p.second, b.wide, self.buffers[output].as_slice(), rows)?;
        self.cmd.compute_to_host_barrier(self.dev);
        self.cmd.submit_and_wait(self.dev)?;
        let mut values = vec![vec![0f32; g.text]; rows];
        for (i, row) in values.iter_mut().enumerate() {
            self.buffers[output].read_host(i * g.text * 4, as_bytes_mut(row))?;
        }
        Ok(values)
    }
}

impl Geometry {
    fn merged(&self) -> usize {
        match self.seq {
            Sequence::Frame { merge, .. } => self.n / merge / merge,
            Sequence::Clip { .. } => self.n,
        }
    }
}

impl Vision {
    pub(super) fn encode(
        &self,
        model: &VulkanModel,
        pixels: &[f32],
        grids: &[[usize; 3]],
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        let merge = self.cfg.downsample_factor;
        let mut expected = 0usize;
        for &[t, h, w] in grids {
            if !h.is_multiple_of(merge) || !w.is_multiple_of(merge) {
                return Err(shape("incomplete spatial merge block"));
            }
            let frame = extent(h, w)?;
            let size = extent(extent(t, frame)?, self.cfg.patch_dim())?;
            expected = expected
                .checked_add(size)
                .ok_or_else(|| shape("pixel extent overflow"))?;
        }
        if expected != pixels.len() {
            return Err(shape("patch grids do not cover the pixel payload"));
        }
        let mut remaining = pixels;
        let mut result = Vec::with_capacity(grids.len());
        for &[t, h, w] in grids {
            let mut rows = Vec::new();
            for _ in 0..t {
                let (frame, rest) = remaining.split_at(h * w * self.cfg.patch_dim());
                rows.extend(self.frame(model, frame, h, w)?);
                remaining = rest;
            }
            result.push(rows);
        }
        Ok(result)
    }

    fn frame(
        &self,
        model: &VulkanModel,
        pixels: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let n = height * width;
        if n > 65535 {
            return Err(shape("vision frame exceeds Vulkan dispatch limits"));
        }
        let merge = c.downsample_factor;
        let grids = [[1, height, width]];
        let mut cos = vec![0.; extent(n, c.head_dim)?];
        let mut sin = vec![0.; cos.len()];
        VisionTower::build_axial_tables(
            &self.inv_freq,
            c.head_dim,
            merge,
            &mut cos,
            &mut sin,
            &grids,
        );
        let mut run = Run::new(model)?;
        let g = Geometry {
            n,
            h: c.hidden_size,
            heads: c.num_heads,
            kv_heads: c.num_kv_heads,
            d: c.head_dim,
            eps: c.norm_eps,
            kernel: c.conv_kernel_size,
            ffn: c.intermediate_size,
            projector: c.projector_hidden_size,
            text: c.text_hidden_size,
            seq: Sequence::Frame {
                cos: run.upload(as_bytes(&cos))?,
                sin: run.upload(as_bytes(&sin))?,
                height,
                width,
                merge,
            },
        };
        let b = run.work(&g)?;
        let input = run.upload(as_bytes(pixels))?;
        match &self.body {
            VisionBody::Lfm { norm, layers } => {
                run.cmd.begin(run.dev)?;
                run.project(self.patch, input, b.norm, n)?;
                run.rms(b.norm, b.x, *norm, n, g.h, g.eps)?;
                run.lfm(&g, &b, layers)?;
            }
            VisionBody::Qwen { positions, blocks } => {
                let (idx, weights) =
                    bilinear_pos_embed_taps(&grids, c.num_position_embeddings.isqrt(), merge, true)
                        .map_err(shape)?;
                let idx: Vec<_> = idx
                    .as_flattened()
                    .iter()
                    .map(|&i| u32::try_from(i).map_err(|_| shape("position index overflow")))
                    .collect::<Result<_>>()?;
                let indices = run.upload(as_bytes(&idx))?;
                let weights = run.upload(as_bytes(weights.as_flattened()))?;
                run.cmd.begin(run.dev)?;
                run.project(self.patch, input, b.x, n)?;
                run.elements(
                    "vision_position",
                    &[b.x, run.vector(*positions), indices, weights],
                    &[(n * g.h) as u32, g.h as u32],
                )?;
                run.vit(&g, &b, blocks)?;
            }
        }
        run.finish(&g, &b, &self.projector, c.projector_layer_norm_eps)
    }
}

impl Audio {
    pub(super) fn encode(&self, model: &VulkanModel, mel: &[Vec<f64>]) -> Result<Vec<Vec<f32>>> {
        let c = &self.cfg;
        let frames = mel.first().map_or(0, Vec::len);
        if frames == 0 || mel.len() != c.num_mel_bins || mel.iter().any(|r| r.len() != frames) {
            return Err(shape("empty or invalid log-mel matrix"));
        }
        let mut run = Run::new(model)?;
        let g = Geometry {
            n: c.num_encoder_tokens(frames),
            h: c.hidden_size,
            heads: c.num_heads,
            kv_heads: c.num_kv_heads,
            d: c.head_dim,
            eps: c.norm_eps,
            kernel: c.conv_kernel_size,
            ffn: c.ffn_dim,
            projector: c.text_hidden_size,
            text: c.text_hidden_size,
            seq: Sequence::Clip {
                freq: run.upload(as_bytes(&self.inv_freq))?,
                window: c.sliding_window,
            },
        };
        let b = run.work(&g)?;
        let channels = c.conv_channels;
        let mut height = mel.len();
        let mut width = frames;
        let data: Vec<_> = mel.iter().flatten().map(|&v| v as f32).collect();
        let input = run.upload(as_bytes(&data))?;
        let plane = run.buffer(extent(height.div_ceil(2), width.div_ceil(2))?, channels)?;
        let tmp = run.buffer(extent(height.div_ceil(4), width.div_ceil(4))?, channels)?;
        run.cmd.begin(run.dev)?;
        for (i, &(taps, bias)) in self.conv.iter().enumerate() {
            let pixels = height.div_ceil(2) * width.div_ceil(2);
            let count = (pixels * channels) as u32;
            let (src, dst) = if i == 0 { (input, plane) } else { (plane, tmp) };
            run.elements(
                "audio_stride",
                &[src, run.vector(taps), run.vector(bias), dst],
                &[
                    count,
                    height as u32,
                    width as u32,
                    channels as u32,
                    u32::from(i == 0),
                ],
            )?;
            height = height.div_ceil(2);
            width = width.div_ceil(2);
            if i > 0 {
                run.project(self.pointwise[i - 1], tmp, plane, pixels)?;
            }
            run.elements("tower_activation", &[plane], &[count, 0])?;
        }
        if width != g.n {
            return Err(shape("audio stride and encoder token count disagree"));
        }
        run.elements(
            "audio_flatten",
            &[plane, tmp],
            &[
                (height * width * channels) as u32,
                height as u32,
                width as u32,
                channels as u32,
            ],
        )?;
        run.project(self.lin_out, tmp, b.x, g.n)?;
        run.lfm(&g, &b, &self.layers)?;
        run.rms(b.x, b.x, self.norm, g.n, g.h, g.eps)?;
        run.finish(&g, &b, &self.projector, PROJECTOR_LAYER_NORM_EPS)
    }
}
