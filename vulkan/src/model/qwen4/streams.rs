use mantle_engine::runtime::{Instance, Residual, StreamMixer};

use super::engram::{Engram, EngramScratch};
use super::{
    BufferSlice, CommandRecorder, DeviceWeight, Loader, Plan, Result, Step, VulkanDevice, require,
};

#[cfg(test)]
mod tests;

impl Plan {
    pub(super) fn mixer(
        &mut self,
        m: &StreamMixer,
        count: usize,
        hidden: usize,
        inject: bool,
    ) -> Result<()> {
        let width = hidden.saturating_mul(count);
        let rank = m.down.rows();
        require(
            m.streams == count
                && m.norm.values.len() == width
                && m.inject.is_some() == inject
                && width.max(rank) <= 65535 * 128,
            "invalid stream mixer width, count or injection",
        )?;
        self.rank = self.rank.max(rank);
        self.weights += width * 4;
        self.matrix(&m.down, rank, width)?;
        self.matrix(&m.up, width, rank)?;
        if let Some(w) = &m.inject {
            self.matrix(w, count, width)?;
        }
        Ok(())
    }
}

struct Mixer {
    down: DeviceWeight,
    up: DeviceWeight,
    inject: Option<DeviceWeight>,
}

impl Mixer {
    fn load(loader: &mut Loader<'_>, m: &StreamMixer) -> Result<Self> {
        Ok(Self {
            down: loader.weight(&m.down)?,
            up: loader.weight(&m.up)?,
            inject: m.inject.as_ref().map(|w| loader.weight(w)).transpose()?,
        })
    }
}

struct LayerMixers {
    attn: Mixer,
    ffn: Mixer,
    engram: Option<Engram>,
}

pub(super) struct Buffers {
    pub count: u32,
    pub hidden: u32,
    pub state: BufferSlice,
    pub normed: BufferSlice,
    pub up: BufferSlice,
    low: BufferSlice,
    inject: BufferSlice,
}

impl Buffers {
    pub fn normalize(
        &self,
        step: &Step<'_>,
        cmd: &mut CommandRecorder,
        x: BufferSlice,
        w: BufferSlice,
        dst: BufferSlice,
    ) -> Result<()> {
        step.dispatch(
            cmd,
            "rmsnorm",
            &[x, w, dst],
            &[self.count, self.hidden, step.eps.to_bits(), 2],
            [self.count, 1, 1],
        )
    }

    fn mix(
        &self,
        step: &Step<'_>,
        cmd: &mut CommandRecorder,
        op: u32,
        len: u32,
        args: [BufferSlice; 3],
    ) -> Result<()> {
        step.dispatch(
            cmd,
            "stream_mix",
            &args,
            &[op, len, self.hidden, self.count],
            [len.div_ceil(128), 1, 1],
        )
    }

    fn read(
        &self,
        step: &Step<'_>,
        cmd: &mut CommandRecorder,
        mixer: &Mixer,
        norm: BufferSlice,
    ) -> Result<()> {
        self.normalize(step, cmd, self.state, norm, self.normed)?;
        step.project(cmd, &mixer.down, self.normed, self.low, "stream_down")?;
        self.mix(step, cmd, 1, mixer.down.meta.rows, [self.low; 3])?;
        step.project(cmd, &mixer.up, self.low, self.up, "stream_up")?;
        self.mix(
            step,
            cmd,
            2,
            self.hidden,
            [self.normed, self.up, step.scratch.norm_buf.as_slice()],
        )?;
        if let Some(w) = &mixer.inject {
            step.project(cmd, w, self.normed, self.inject, "stream_inject")?;
        }
        Ok(())
    }
}

pub(crate) struct Streams {
    layers: Vec<LayerMixers>,
    head: Mixer,
    buffers: Buffers,
    engram: Option<EngramScratch>,
}

impl Streams {
    pub(super) fn load(
        loader: &mut Loader<'_>,
        instance: &Instance,
        plan: &Plan,
        head: &StreamMixer,
    ) -> Result<Self> {
        let hidden = instance.config.embedding_length;
        let width = hidden * head.streams;
        let mut layers = Vec::with_capacity(instance.layers.len());
        for l in &instance.layers {
            let Residual::Streams { attn, ffn } = &l.residual else {
                unreachable!("validated stream residuals")
            };
            layers.push(LayerMixers {
                attn: Mixer::load(loader, attn)?,
                ffn: Mixer::load(loader, ffn)?,
                engram: l
                    .ngram_embed
                    .as_ref()
                    .map(|b| Engram::load(loader, b))
                    .transpose()?,
            });
        }
        Ok(Self {
            layers,
            head: Mixer::load(loader, head)?,
            buffers: Buffers {
                count: head.streams as u32,
                hidden: hidden as u32,
                state: loader.alloc(width)?,
                normed: loader.alloc(width)?,
                up: loader.alloc(width)?,
                low: loader.alloc(plan.rank)?,
                inject: loader.alloc(head.streams)?,
            },
            engram: (plan.embed > 0)
                .then(|| EngramScratch::new(loader, plan.embed, hidden, width))
                .transpose()?,
        })
    }

    pub fn begin(
        &mut self,
        step: &Step<'_>,
        cmd: &mut CommandRecorder,
        token: u32,
        pos: u32,
    ) -> Result<()> {
        for block in self.layers.iter_mut().filter_map(|l| l.engram.as_mut()) {
            block.stage(token, pos)?;
        }
        let b = &self.buffers;
        let x = step.scratch.hidden.as_slice();
        b.mix(step, cmd, 0, b.count * b.hidden, [x, x, b.state])
    }

    pub fn attention(
        &self,
        step: &Step<'_>,
        cmd: &mut CommandRecorder,
        layer: usize,
        norm: BufferSlice,
        pos: u32,
    ) -> Result<()> {
        let l = &self.layers[layer];
        if let Some(block) = &l.engram {
            block.add(
                step,
                cmd,
                &self.buffers,
                self.engram.as_ref().expect("allocated for n-grams"),
                pos,
            )?;
        }
        self.buffers.read(step, cmd, &l.attn, norm)
    }

    pub fn write_back(&self, step: &Step<'_>, cmd: &mut CommandRecorder) -> Result<()> {
        let b = &self.buffers;
        b.mix(
            step,
            cmd,
            3,
            b.count * b.hidden,
            [step.scratch.ffn_down.as_slice(), b.inject, b.state],
        )
    }

    pub fn ffn(
        &self,
        step: &Step<'_>,
        cmd: &mut CommandRecorder,
        layer: usize,
        norm: BufferSlice,
    ) -> Result<()> {
        self.write_back(step, cmd)?;
        self.buffers.read(step, cmd, &self.layers[layer].ffn, norm)
    }

    pub fn head(
        &self,
        step: &Step<'_>,
        cmd: &mut CommandRecorder,
        norm: BufferSlice,
    ) -> Result<()> {
        self.buffers.read(step, cmd, &self.head, norm)
    }

    pub(super) fn destroy(&mut self, dev: &VulkanDevice) {
        for block in self.layers.iter_mut().filter_map(|l| l.engram.as_mut()) {
            block.rows.destroy(dev);
        }
    }
}
