//! Assemble the three independent depthwise filters in projection order.

use super::{ConvKernel, LoadError, ModelFile, invalid, require_name};
use mantle_model::Mistral5Names;
use mcf::DType;

pub(super) fn load_qkv_conv(
    model: &ModelFile,
    names: &Mistral5Names,
    layer: i64,
    rows: [usize; 3],
    cols: usize,
) -> Result<ConvKernel, LoadError> {
    let mut conv = ConvKernel {
        name: String::new(),
        dtype: DType::F32,
        rows: 0,
        cols,
        data: Vec::new(),
    };
    for (name_fn, rows) in [&names.gdp_q_conv, &names.gdp_k_conv, &names.gdp_v_conv]
        .into_iter()
        .zip(rows)
    {
        let name = require_name(name_fn, layer, "GDP depthwise filter")?;
        let entry = model
            .tensor(&name)
            .ok_or_else(|| LoadError::MissingTensor { name: name.clone() })?;
        if entry.shape != [rows, cols] {
            return Err(invalid(
                &name,
                &format!("GDP filter is {:?}, expected [{rows}, {cols}]", entry.shape),
            ));
        }
        if conv.rows != 0 {
            conv.name.push_str(", ");
        }
        conv.name.push_str(&name);
        conv.rows += rows;
        conv.data.extend(model.read_f32(&name)?);
    }
    Ok(conv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forward::latent_loop::{GdpDims, GdpScratch, gdp_step};
    use crate::loader::{LoadOptions, load_gdp_layer};
    use mantle_model::{detect_arch, load_hf_config_bytes};
    use mantle_testkit::max_abs_diff;
    use mcf::{SectionType, TensorIndexRecord, Writer};

    #[test]
    fn mistral5_gdp_matches_three_head_major_updates_per_token() {
        let mut cfg = load_hf_config_bytes(include_bytes!(
            "../../../testdata/mistral5/params-flash.json"
        ))
        .unwrap();
        cfg.hidden_size = 4;
        cfg.linear_num_key_heads = 2;
        cfg.linear_num_value_heads = 2;
        cfg.linear_key_head_dim = 2;
        cfg.linear_value_head_dim = 2;
        cfg.linear_conv_kernel_dim = 2;
        // Flash's -20 rarely clips on tiny inputs. Force the bound to matter.
        cfg.mistral5.as_mut().unwrap().linear_decay_lower_bound = Some(-0.25);
        let spec = detect_arch(&mut cfg).unwrap();
        let path = format!("mistral5-gdp-{}.mcf", std::process::id());
        let mut writer = Writer::new(std::fs::File::create_new(&path).unwrap()).unwrap();
        let mut data = writer.begin_section(SectionType::TENSOR_DATA, 1).unwrap();
        let mut records = Vec::new();
        for (seed, (leaf, rows, cols)) in [
            ("wq.weight", 4, 4),
            ("wk.weight", 12, 4),
            ("wv.weight", 12, 4),
            ("wo_gate.weight", 4, 4),
            ("w_beta.weight", 6, 4),
            ("w_decay.weight", 2, 4),
            ("wo.weight", 4, 4),
            ("q_conv1d.weight", 4, 2),
            ("k_conv1d.weight", 12, 2),
            ("v_conv1d.weight", 12, 2),
            ("decay.A_log", 1, 2),
            ("decay.dt_bias", 1, 2),
            ("o_norm.weight", 1, 4),
        ]
        .into_iter()
        .enumerate()
        {
            data.align(64).unwrap();
            records.push(TensorIndexRecord {
                name: format!("layers.0.attention.{leaf}"),
                dtype: DType::F32,
                shape: if rows == 1 {
                    vec![cols]
                } else {
                    vec![rows, cols]
                },
                shard_index: 0,
                data_off: data.current_abs_offset().unwrap(),
                data_size: rows * cols * 4,
            });
            for row in 0..rows {
                for col in 0..cols {
                    let code = (row * 5 + col * 7 + (seed as u64 + 1) * 3) % 17;
                    data.write_all(&((code as f32 - 8.0) / 8.0).to_le_bytes())
                        .unwrap();
                }
            }
        }
        data.end().unwrap();
        writer
            .write_section(
                SectionType::TENSOR_INDEX,
                mcf::TENSOR_INDEX_VERSION,
                &mcf::encode_tensor_index_section(&records).unwrap(),
            )
            .unwrap();
        writer.finalise().unwrap();
        drop(writer);

        let model = ModelFile::map(&path).unwrap();
        let mut gdp =
            load_gdp_layer(&model, &cfg, &spec, 0, 4, true, &LoadOptions::default()).unwrap();
        let run = |gdp: &crate::runtime::GdpLayer| {
            let mut scratch = GdpScratch::new(&GdpDims {
                conv_dim: gdp.conv_dim(),
                v_dim: gdp.v_dim(),
                v_heads: gdp.num_value_heads,
                b_dim: gdp.b_dim(),
            });
            let mut conv = gdp.conv_state.clone();
            let mut state = gdp.recurrent_state.clone();
            let mut outputs = Vec::new();
            for x in [
                [0.5, -0.25, 0.75, 1.0],
                [-0.5, 0.25, 1.0, -0.75],
                [0.25, 0.5, -0.75, 0.25],
            ] {
                let mut y = [0.0; 4];
                gdp_step(
                    gdp,
                    &x,
                    &mut y,
                    &mut conv,
                    &mut state,
                    cfg.rms_norm_eps as f32,
                    &mut scratch,
                    &mut [],
                    &mut [],
                )
                .unwrap();
                outputs.extend(y);
            }
            outputs.extend(state);
            assert!(outputs.iter().all(|v| v.is_finite()));
            // Independent float64 matrix recurrence: all three outputs followed
            // by the final two [key, value] state matrices, in head order.
            max_abs_diff(
                &outputs,
                &[
                    -0.4991243,
                    0.15352736,
                    0.32964042,
                    -0.137552,
                    -0.6210018,
                    -0.8798736,
                    0.4636913,
                    0.67227125,
                    0.59435,
                    -0.4231605,
                    0.053602256,
                    -1.2084984,
                    0.41720462,
                    0.32194576,
                    -0.09941636,
                    -0.05799561,
                    -0.20098004,
                    -0.12213614,
                    0.04823211,
                    0.028678715,
                ],
            )
        };
        let error = run(&gdp);
        gdp.head_major = false;
        let interleaved = run(&gdp);
        gdp.head_major = true;
        gdp.decay_lower_bound = None;
        let unclamped = run(&gdp);
        drop(gdp);
        drop(model);
        std::fs::remove_file(path).unwrap();
        eprintln!("GDP: max error {error:e}, step-major {interleaved:e}, no floor {unclamped:e}");
        assert!(error < 1e-5 && interleaved > 0.1 && unclamped > 0.01);
    }
}
