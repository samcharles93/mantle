//! CUDA graph capture and replay caches for decode steps, FFN blocks and layer segments.

use super::*;

pub(super) fn graphs_env_enabled(value: Option<&str>) -> bool {
    !matches!(
        value,
        Some(
            "0" | "f" | "F" | "false" | "False" | "FALSE" | "off" | "OFF" | "no" | "NO" | "n" | "N"
        )
    )
}

/// Counts of direct FFN launches, graph launches, and replay fallbacks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GraphStats {
    /// FFN sequences submitted directly to the stream.
    pub direct_launches: u64,
    /// FFN sequences submitted through a graph executable.
    pub graph_launches: u64,
    /// Why replay fell back to direct launches.
    pub fallback_reasons: Vec<String>,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) struct QuantGraphMatrix {
    pub(super) layout: ResidentLayout,
    pub(super) data: usize,
    pub(super) scales: usize,
    pub(super) sub_scales: usize,
    pub(super) rows: usize,
    pub(super) cols: usize,
}

impl QuantGraphMatrix {
    pub(super) fn new(weight: &Resident) -> Option<Self> {
        match weight.layout {
            ResidentLayout::CachedInt8 { .. }
            | ResidentLayout::RawQ4 { .. }
            | ResidentLayout::RawK4 { .. }
            | ResidentLayout::RawK6 { .. }
            | ResidentLayout::RawTable { .. }
            | ResidentLayout::RawAq4 { .. } => {}
            ResidentLayout::DenseBf16 | ResidentLayout::DenseF32 => return None,
        }
        let scales = weight.buffers.scales.as_deref()?;
        Some(Self {
            layout: weight.layout,
            data: weight.buffers.primary.address(),
            scales: scales.address(),
            sub_scales: weight
                .buffers
                .sub_scales
                .as_deref()
                .map_or(0, DeviceBuffer::address),
            rows: weight.rows,
            cols: weight.cols,
        })
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) struct FfnGraphKey {
    pub(super) up: QuantGraphMatrix,
    pub(super) gate: QuantGraphMatrix,
    pub(super) down: QuantGraphMatrix,
    pub(super) norm: usize,
    pub(super) x_quant: usize,
    pub(super) x_scale: usize,
    pub(super) act_quant: usize,
    pub(super) act_scale: usize,
    pub(super) ffn_up: usize,
    pub(super) ffn_gate: usize,
    pub(super) ffn_act: usize,
    pub(super) proj: usize,
    pub(super) width: usize,
    pub(super) hidden: usize,
    pub(super) mode: Int8Decode,
    pub(super) activation: FfnActivation,
    pub(super) round_bf16: bool,
    /// Width of an activation a fused norm already quantized.
    pub(super) ready: Option<usize>,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) struct RoutedFfnGraphKey {
    pub(super) layer_index: usize,
    pub(super) router: usize,
    pub(super) input: usize,
    pub(super) out: usize,
    pub(super) pre_quant_xq: usize,
    pub(super) pre_quant_xs: usize,
    pub(super) mode: Int8Decode,
    pub(super) batch_n: usize,
    pub(super) batch_table_bufs: usize,
    pub(super) batch_shared_bufs: usize,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) enum HeadOutput {
    FullLogits,
    Argmax,
    ScreenedTopK,
    None,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub(super) struct TokenGraphKey {
    pub(super) mode: Int8Decode,
    pub(super) include_embed: bool,
    pub(super) head_output: HeadOutput,
    pub(super) mtp_taps: bool,
    pub(super) chunk_counts: Vec<u8>,
    // Per-layer bucketed QSA selection capacity (`0` = dense or absent).
    // Distinguishes the dense/sparse branch and recaptures when the live
    // compressed block count crosses a power-of-two bucket.
    pub(super) qsa_cap_blocks: Vec<u32>,
}

#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub(super) struct SegmentGraphKey {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) pre_ffn_only: bool,
    pub(super) pending_wb_in: bool,
    pub(super) mode: Int8Decode,
    pub(super) chunk_counts: Vec<u8>,
    // Per-layer bucketed QSA selection capacity, as in TokenGraphKey.
    pub(super) qsa_cap_blocks: Vec<u32>,
}

pub(super) const TOKEN_GRAPH_CAP: usize = 8;
pub(super) const SEGMENT_GRAPH_CAP: usize = 128;
pub(super) const DELTANET_GRAPH_CAP: usize = 128;
pub(super) const GDP_GRAPH_CAP: usize = 128;

/// True when a layer's GPU pre-FFN half (norms, mixers, DeltaNet/Attention)
/// can be captured in a segment CUDA graph.
pub(super) fn layer_pre_ffn_graphable(
    layer: &DeviceLayer,
    kv: &[Option<DeviceKv>],
    pos: usize,
) -> bool {
    let uses_specache = layer.attention.as_ref().is_some_and(|attn| {
        kv.get(attn.kv_source)
            .and_then(Option::as_ref)
            .is_some_and(|cache| matches!(cache.storage, DeviceKvStorage::Specache(_)))
    });
    !uses_specache && !layer.round_bf16 && !attention_would_overflow_ring(layer, kv, pos)
}

/// True when the entire layer (pre-FFN and FFN) runs on GPU and can be
/// captured inside a multi-layer segment CUDA graph.
pub(super) fn layer_segment_graphable(
    layer: &DeviceLayer,
    kv: &[Option<DeviceKv>],
    pos: usize,
) -> bool {
    layer_pre_ffn_graphable(layer, kv, pos)
        && !matches!(
            layer.ffn,
            DeviceFfn::HostRouted(_) | DeviceFfn::HostDense(_)
        )
        && !matches!(
            &layer.ffn,
            DeviceFfn::DeviceRouted(routed)
                if matches!(routed.as_ref(), DeviceRoutedFfn::ResidentSeparate(_))
        )
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) struct DeltaNetGraphKey {
    pub(super) recurrent_state: usize,
    pub(super) conv_state: usize,
    pub(super) norm: usize,
    pub(super) proj: usize,
    pub(super) x_quant: usize,
    pub(super) x_scale: usize,
    pub(super) bf16_act: usize,
    pub(super) qkv: usize,
    pub(super) a: usize,
    pub(super) b: usize,
    pub(super) z: usize,
    pub(super) conv: usize,
    pub(super) out: usize,
    pub(super) v: usize,
    pub(super) mode: Int8Decode,
    pub(super) ready: Option<usize>,
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) struct GdpGraphKey {
    pub(super) layer_index: usize,
    pub(super) visit_slot: usize,
    pub(super) state: usize,
    pub(super) conv_state: usize,
    pub(super) y: usize,
    pub(super) y_ready: Option<usize>,
    pub(super) out: usize,
    pub(super) mode: Int8Decode,
}

/// Captured graphs keyed by `K`, evicting the oldest capture when full.
///
/// Dropping one entry rather than the whole map keeps the live keys cached:
/// segment keys change as attention chunk counts grow with the position, so
/// the oldest captures are the ones no longer replayed.
pub(super) struct BoundedGraphs<K, V = CudaGraphExec> {
    pub(super) execs: HashMap<K, V>,
    pub(super) order: VecDeque<K>,
    pub(super) cap: usize,
}

impl<K: Clone + Eq + std::hash::Hash, V> BoundedGraphs<K, V> {
    pub(super) fn new(cap: usize) -> Self {
        Self {
            execs: HashMap::new(),
            order: VecDeque::new(),
            cap,
        }
    }

    pub(super) fn get(&self, key: &K) -> Option<&V> {
        self.execs.get(key)
    }

    pub(super) fn insert(&mut self, key: K, exec: V) {
        if !self.execs.contains_key(&key) {
            while self.execs.len() >= self.cap {
                let Some(oldest) = self.order.pop_front() else {
                    break;
                };
                self.execs.remove(&oldest);
            }
            self.order.push_back(key.clone());
        }
        self.execs.insert(key, exec);
    }
}

pub(super) struct GraphCache {
    pub(super) enabled: bool,
    pub(super) execs: HashMap<FfnGraphKey, CudaGraphExec>,
    pub(super) routed_execs: HashMap<RoutedFfnGraphKey, CudaGraphExec>,
    pub(super) token_enabled: bool,
    pub(super) token_warmed: bool,
    pub(super) token_execs: Vec<(TokenGraphKey, CudaGraphExec)>,
    pub(super) segment_enabled: bool,
    pub(super) segment_warmed: HashSet<(usize, usize, bool, bool)>,
    pub(super) segment_execs: BoundedGraphs<SegmentGraphKey>,
    pub(super) deltanet_warmed: HashSet<usize>,
    pub(super) deltanet_execs: BoundedGraphs<DeltaNetGraphKey>,
    pub(super) gdp_warmed: HashSet<(usize, usize)>,
    pub(super) gdp_execs: BoundedGraphs<GdpGraphKey>,
    pub(super) stats: GraphStats,
}

impl GraphCache {
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            execs: HashMap::new(),
            routed_execs: HashMap::new(),
            token_enabled: enabled,
            token_warmed: false,
            token_execs: Vec::new(),
            segment_enabled: enabled,
            segment_warmed: HashSet::new(),
            segment_execs: BoundedGraphs::new(SEGMENT_GRAPH_CAP),
            deltanet_warmed: HashSet::new(),
            deltanet_execs: BoundedGraphs::new(DELTANET_GRAPH_CAP),
            gdp_warmed: HashSet::new(),
            gdp_execs: BoundedGraphs::new(GDP_GRAPH_CAP),
            stats: GraphStats::default(),
        }
    }

    /// Drops decode, segment and DeltaNet graphs after a sequence-state
    /// swap changes the KV and recurrent buffer addresses they captured. FFN
    /// graphs only reference weights and scratch, so they stay valid.
    pub(super) fn invalidate_state_graphs(&mut self) {
        self.token_warmed = false;
        self.token_execs.clear();
        self.segment_warmed.clear();
        self.segment_execs = BoundedGraphs::new(SEGMENT_GRAPH_CAP);
        self.deltanet_warmed.clear();
        self.deltanet_execs = BoundedGraphs::new(DELTANET_GRAPH_CAP);
        self.gdp_warmed.clear();
        self.gdp_execs = BoundedGraphs::new(GDP_GRAPH_CAP);
    }

    pub(super) fn run_delta_net<F>(
        &mut self,
        cuda: &Cuda,
        key: DeltaNetGraphKey,
        direct: F,
    ) -> Result<(), DeviceError>
    where
        F: FnMut(&Cuda) -> Result<(), DeviceError>,
    {
        let layer_id = key.recurrent_state;
        let warmed = self.deltanet_warmed.contains(&layer_id);
        Self::capture_or_launch_stateful(
            &mut self.enabled,
            warmed,
            || {
                self.deltanet_warmed.insert(layer_id);
            },
            key,
            &mut self.deltanet_execs,
            |execs, key| execs.get(key),
            |execs, key, exec| execs.insert(key, exec),
            &mut self.stats,
            cuda,
            "deltanet",
            direct,
        )
    }

    pub(super) fn run_gdp(
        &mut self,
        cuda: &Cuda,
        key: GdpGraphKey,
        body: impl FnOnce(&Cuda) -> Result<(), DeviceError>,
    ) -> Result<(), DeviceError> {
        let visit = (key.layer_index, key.visit_slot);
        let warmed = self.gdp_warmed.contains(&visit);
        let mut body = Some(body);
        Self::capture_or_launch_stateful(
            &mut self.enabled,
            warmed,
            || {
                self.gdp_warmed.insert(visit);
            },
            key,
            &mut self.gdp_execs,
            |execs, key| execs.get(key),
            |execs, key, exec| execs.insert(key, exec),
            &mut self.stats,
            cuda,
            "gdp",
            |cuda| (body.take().expect("gdp graph body runs once"))(cuda),
        )
    }

    pub(super) fn segment_enabled(&self) -> bool {
        self.segment_enabled
    }

    pub(super) fn run_token<F>(
        &mut self,
        cuda: &Cuda,
        key: TokenGraphKey,
        direct: F,
    ) -> Result<(), DeviceError>
    where
        F: FnMut(&Cuda) -> Result<(), DeviceError>,
    {
        let warmed = self.token_warmed;
        Self::capture_or_launch_stateful(
            &mut self.token_enabled,
            warmed,
            || self.token_warmed = true,
            key,
            &mut self.token_execs,
            |execs, key| execs.iter().find(|(k, _)| k == key).map(|(_, exec)| exec),
            |execs, key, exec| {
                if execs.len() >= TOKEN_GRAPH_CAP {
                    execs.remove(0);
                }
                execs.push((key, exec));
            },
            &mut self.stats,
            cuda,
            "token",
            direct,
        )
    }

    pub(super) fn run_segment<F>(
        &mut self,
        cuda: &Cuda,
        key: SegmentGraphKey,
        direct: F,
    ) -> Result<(), DeviceError>
    where
        F: FnMut(&Cuda) -> Result<(), DeviceError>,
    {
        let range = (key.start, key.end, key.pre_ffn_only, key.pending_wb_in);
        let warmed = self.segment_warmed.contains(&range);
        Self::capture_or_launch_stateful(
            &mut self.segment_enabled,
            warmed,
            || {
                self.segment_warmed.insert(range);
            },
            key,
            &mut self.segment_execs,
            |execs, key| execs.get(key),
            |execs, key, exec| execs.insert(key, exec),
            &mut self.stats,
            cuda,
            "segment",
            direct,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn capture_or_launch_stateful<K, E, F>(
        enabled: &mut bool,
        warmed: bool,
        mark_warmed: impl FnOnce(),
        key: K,
        execs: &mut E,
        find_cached: impl for<'a> FnOnce(&'a E, &K) -> Option<&'a CudaGraphExec>,
        insert_cached: impl FnOnce(&mut E, K, CudaGraphExec),
        stats: &mut GraphStats,
        cuda: &Cuda,
        label: &'static str,
        mut direct: F,
    ) -> Result<(), DeviceError>
    where
        F: FnMut(&Cuda) -> Result<(), DeviceError>,
    {
        let fallback = |enabled: &mut bool, stats: &mut GraphStats, reason: String| {
            eprintln!("CUDA {label} graph replay disabled, using direct launches: {reason}");
            stats.fallback_reasons.push(reason);
            *enabled = false;
        };

        if !*enabled {
            direct(cuda)?;
            stats.direct_launches += 1;
            return Ok(());
        }

        if !warmed {
            direct(cuda)?;
            mark_warmed();
            stats.direct_launches += 1;
            return Ok(());
        }

        if let Some(exec) = find_cached(execs, &key) {
            match exec.launch(cuda) {
                Ok(()) => {
                    stats.graph_launches += 1;
                    return Ok(());
                }
                Err(error) => {
                    fallback(
                        enabled,
                        stats,
                        format!("{label} graph launch failed: {error}"),
                    );
                    direct(cuda)?;
                    stats.direct_launches += 1;
                    return Ok(());
                }
            }
        }

        match capture_graph_no_warmup(cuda, &mut direct) {
            Ok(exec) => match exec.launch(cuda) {
                Ok(()) => {
                    insert_cached(execs, key, exec);
                    stats.graph_launches += 1;
                    Ok(())
                }
                Err(error) => {
                    drop(exec);
                    fallback(
                        enabled,
                        stats,
                        format!("{label} graph launch failed: {error}"),
                    );
                    direct(cuda)?;
                    stats.direct_launches += 1;
                    Ok(())
                }
            },
            Err(reason) => {
                fallback(
                    enabled,
                    stats,
                    format!("{label} graph capture failed: {reason}"),
                );
                direct(cuda)?;
                stats.direct_launches += 1;
                Ok(())
            }
        }
    }

    pub(super) fn run<F>(
        &mut self,
        cuda: &Cuda,
        key: FfnGraphKey,
        direct: F,
    ) -> Result<(), DeviceError>
    where
        F: FnMut(&Cuda) -> Result<(), DeviceError>,
    {
        Self::run_in(
            &mut self.enabled,
            &mut self.stats,
            &mut self.execs,
            cuda,
            key,
            direct,
        )
    }

    pub(super) fn run_routed<F>(
        &mut self,
        cuda: &Cuda,
        key: RoutedFfnGraphKey,
        direct: F,
    ) -> Result<(), DeviceError>
    where
        F: FnMut(&Cuda) -> Result<(), DeviceError>,
    {
        Self::run_in(
            &mut self.enabled,
            &mut self.stats,
            &mut self.routed_execs,
            cuda,
            key,
            direct,
        )
    }

    pub(super) fn run_in<K, F>(
        enabled: &mut bool,
        stats: &mut GraphStats,
        execs: &mut HashMap<K, CudaGraphExec>,
        cuda: &Cuda,
        key: K,
        mut direct: F,
    ) -> Result<(), DeviceError>
    where
        K: Eq + std::hash::Hash,
        F: FnMut(&Cuda) -> Result<(), DeviceError>,
    {
        let fallback = |enabled: &mut bool, stats: &mut GraphStats, reason: String| {
            eprintln!("CUDA FFN graph replay disabled, using direct launches: {reason}");
            stats.fallback_reasons.push(reason);
            *enabled = false;
        };

        if !*enabled {
            direct(cuda)?;
            stats.direct_launches += 1;
            return Ok(());
        }

        let launch_result = execs.get(&key).map(|exec| exec.launch(cuda));
        match launch_result {
            Some(Ok(())) => {
                stats.graph_launches += 1;
                return Ok(());
            }
            Some(Err(error)) => {
                fallback(enabled, stats, format!("FFN graph launch failed: {error}"));
                direct(cuda)?;
                stats.direct_launches += 1;
                return Ok(());
            }
            None => {}
        }

        // The first direct sequence warms up the kernels outside capture mode.
        stats.direct_launches += 1;
        match capture_graph(cuda, &mut direct) {
            Ok(exec) => match exec.launch(cuda) {
                Ok(()) => {
                    execs.insert(key, exec);
                    stats.graph_launches += 1;
                    Ok(())
                }
                Err(error) => {
                    drop(exec);
                    fallback(enabled, stats, format!("FFN graph launch failed: {error}"));
                    direct(cuda)?;
                    stats.direct_launches += 1;
                    Ok(())
                }
            },
            Err(reason) => {
                fallback(
                    enabled,
                    stats,
                    format!("FFN graph capture failed: {reason}"),
                );
                direct(cuda)?;
                stats.direct_launches += 1;
                Ok(())
            }
        }
    }
}

pub(super) fn ffn_graph_key(
    layer: &DeviceLayer,
    scratch: &Scratch,
    hidden: usize,
    mode: Int8Decode,
    ready: Option<usize>,
) -> Option<FfnGraphKey> {
    let ffn = layer.ffn.dense()?;
    Some(FfnGraphKey {
        up: QuantGraphMatrix::new(&ffn.up)?,
        gate: QuantGraphMatrix::new(&ffn.gate)?,
        down: QuantGraphMatrix::new(&ffn.down)?,
        norm: scratch.norm.address(),
        x_quant: scratch.x_quant.address(),
        x_scale: scratch.x_scale.address(),
        act_quant: scratch.act_quant.address(),
        act_scale: scratch.act_scale.address(),
        ffn_up: scratch.ffn_up.address(),
        ffn_gate: scratch.ffn_gate.address(),
        ffn_act: scratch.ffn_act.address(),
        proj: scratch.proj.address(),
        width: ffn.width,
        hidden,
        mode,
        activation: layer.ffn_activation,
        round_bf16: layer.round_bf16,
        ready,
    })
}
