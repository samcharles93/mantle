//! Replay needs the selected rows, their routing weights and the full-stream
//! expert importance. Hessians belong in the separate calibration file.
use std::borrow::Cow;
use std::path::Path;

use mcf::SafetensorsFile;
use serde::{Deserialize, Serialize};

use super::{
    BTreeMap, ContainerSet, ImportanceTensor, ProbeError, TensorInfo, column_mean_squares, taps,
};
use crate::importance::{read_f32, write_tensors_with};

const KEY: &str = "mantle.probe.v1";

#[derive(Serialize, Deserialize)]
struct Manifest {
    model: String,
    tokens: usize,
    rows: usize,
    // None means no sample, zero means off-route.
    calls: BTreeMap<String, Vec<Option<u64>>>,
}

pub(super) struct Input<'a> {
    pub values: Cow<'a, [f32]>,
    pub calls: u64,
}

#[derive(Default)]
pub(super) struct Samples<'a> {
    pub inputs: BTreeMap<String, Vec<Input<'a>>>,
    pub importance: BTreeMap<String, ImportanceTensor>,
}

pub(super) fn model_id(set: &ContainerSet, path: &Path) -> Result<String, mcf::McfError> {
    let digest = match mcf::read_integrity_metadata(set.primary())?.0 {
        Some(manifest) => manifest.root_digest,
        None => mcf::file_sha256(path)?.0,
    };
    let split = match set.manifest() {
        Some(manifest) => mcf::sha256_hex(&manifest.encode()?),
        None => String::new(),
    };
    Ok(format!("{}:{digest}:{split}", set.total_size()))
}

impl<'a> Samples<'a> {
    pub fn collect(captured: &'a taps::Captured, targets: &[(String, TensorInfo)]) -> Self {
        let mut samples = Self::default();
        for (name, info) in targets {
            let (inputs, importance) = match info.shape.as_slice() {
                [_, cols] => {
                    let Some(t) = captured.get(name) else {
                        continue;
                    };
                    if t.cols != *cols {
                        eprintln!(
                            "probe: skipping {name}: captured width {} doesn't match {cols}",
                            t.cols
                        );
                        continue;
                    }
                    let values = column_mean_squares(&t.values, t.rows, *cols);
                    // A silent input can't be scored and has no normalisable importance.
                    if values.iter().all(|v| *v == 0.0) {
                        eprintln!("probe: skipping {name}: all sampled inputs are zero");
                        continue;
                    }
                    (
                        vec![Input {
                            values: Cow::Borrowed(&t.values),
                            calls: u64::from(!t.off_route),
                        }],
                        ImportanceTensor::single(values),
                    )
                }
                &[experts, _, cols] => {
                    let Some(stack) = captured.stacked(name) else {
                        continue;
                    };
                    if stack.experts != experts || stack.cols != cols {
                        eprintln!("probe: skipping {name}: captured expert shape doesn't match");
                        continue;
                    }
                    let mut inputs = Vec::with_capacity(experts);
                    let mut values = Vec::new();
                    for i in 0..experts {
                        let routed = stack.routed_rows(i);
                        let (rows, calls) = if routed.is_empty() {
                            (stack.off_route_rows(i), 0)
                        } else {
                            (routed, stack.routed_calls(i))
                        };
                        inputs.push(Input {
                            values: Cow::Borrowed(rows),
                            calls,
                        });
                        let mut weights = stack.importance(i);
                        if weights.iter().all(|v| *v == 0.0) {
                            weights.fill(1.0);
                        }
                        values.extend(weights);
                    }
                    (
                        inputs,
                        ImportanceTensor {
                            slices: experts,
                            cols,
                            values,
                        },
                    )
                }
                _ => continue,
            };
            samples.inputs.insert(name.clone(), inputs);
            samples.importance.insert(name.clone(), importance);
        }
        samples
    }

    pub fn write(
        &self,
        path: &Path,
        model: String,
        tokens: usize,
        rows: usize,
    ) -> Result<(), ProbeError> {
        let mut manifest = Manifest {
            model,
            tokens,
            rows,
            calls: BTreeMap::new(),
        };
        let mut entries = Vec::new();
        for (name, inputs) in &self.inputs {
            let imp = &self.importance[name];
            entries.push((
                format!("importance:{name}"),
                imp.shape(),
                imp.values.as_slice(),
            ));
            let mut calls = Vec::new();
            for (i, input) in inputs.iter().enumerate() {
                let values = input.values.as_ref();
                calls.push((!values.is_empty()).then_some(input.calls));
                if !values.is_empty() {
                    entries.push((
                        format!("rows:{i}:{name}"),
                        vec![values.len() / imp.cols, imp.cols],
                        values,
                    ));
                }
            }
            manifest.calls.insert(name.clone(), calls);
        }
        let mut metadata = serde_json::Map::new();
        metadata.insert(
            KEY.into(),
            serde_json::Value::String(serde_json::to_string(&manifest)?),
        );
        write_tensors_with(
            path,
            entries
                .iter()
                .map(|(key, shape, data)| (key.as_str(), shape.clone(), *data)),
            metadata,
        )
    }

    pub fn read(
        path: &Path,
        model: String,
        targets: &[(String, TensorInfo)],
    ) -> Result<(Self, usize, usize), ProbeError> {
        let file = SafetensorsFile::open(path)?;
        let manifest: Manifest =
            serde_json::from_str(file.metadata.get(KEY).ok_or("probe: not a v1 capture")?)?;
        if manifest.model != model {
            return Err("probe: capture belongs to a different model".into());
        }
        if manifest.tokens == 0 || manifest.rows == 0 {
            return Err("probe: invalid capture counts".into());
        }
        let mut samples = Self::default();
        for (name, info) in targets {
            let Some(calls) = manifest.calls.get(name) else {
                continue;
            };
            let (slices, cols) = match *info.shape.as_slice() {
                [_, cols] => (1, cols),
                [experts, _, cols] => (experts, cols),
                _ => continue,
            };
            if calls.len() != slices || cols == 0 || slices == 0 {
                return Err(format!("probe: invalid capture dimensions for {name}").into());
            }
            let mut imp = ImportanceTensor {
                slices,
                cols,
                values: Vec::new(),
            };
            imp.values = tensor(&file, &format!("importance:{name}"), &imp.shape())?;
            if imp.values.iter().any(|v| *v < 0.0) {
                return Err(format!("probe: negative capture importance for {name}").into());
            }
            let mut inputs = Vec::new();
            for (i, calls) in calls.iter().enumerate() {
                let mut values = Vec::new();
                if calls.is_some() {
                    let key = format!("rows:{i}:{name}");
                    let n = file
                        .tensors
                        .get(&key)
                        .and_then(|t| t.shape.first())
                        .copied()
                        .unwrap_or(0);
                    let n = usize::try_from(n)?;
                    if n == 0 || (info.shape.len() == 2 && n > manifest.rows) {
                        return Err(format!("probe: invalid row count for {key}").into());
                    }
                    values = tensor(&file, &key, &[n, cols])?;
                } else if info.shape.len() == 2 {
                    return Err(format!("probe: missing rows for {name}").into());
                }
                inputs.push(Input {
                    values: Cow::Owned(values),
                    calls: calls.unwrap_or(0),
                });
            }
            samples.inputs.insert(name.clone(), inputs);
            samples.importance.insert(name.clone(), imp);
        }
        Ok((samples, manifest.tokens, manifest.rows))
    }
}

fn tensor(file: &SafetensorsFile, key: &str, shape: &[usize]) -> Result<Vec<f32>, ProbeError> {
    let info = file
        .tensors
        .get(key)
        .ok_or_else(|| format!("probe: missing capture tensor {key}"))?;
    let bytes = shape.iter().try_fold(4u64, |n, &d| n.checked_mul(d as u64));
    if info.dtype != "F32"
        || !info
            .shape
            .iter()
            .copied()
            .eq(shape.iter().map(|&d| d as i64))
        || bytes != Some(info.size())
    {
        return Err(format!("probe: invalid capture tensor {key}").into());
    }
    let values = read_f32(file, info)?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(format!("probe: non-finite capture tensor {key}").into());
    }
    Ok(values)
}
