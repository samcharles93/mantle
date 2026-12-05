// Template: the tiny-oracle gate for a new architecture.
//
// Goes inside `engine/src/forward.rs`'s `#[cfg(test)] mod tests`, next to
// `moe_block_matches_the_tiny_oracle` and `lfm2_moe_matches_the_tiny_oracle`. It has
// to live in the crate: `load_moe_layer` is `pub(crate)` and the gate must exercise
// the production loader and the production token loop, not a copy.
//
// Fill the FILL(<arch>) blocks. Everything else is arch-agnostic, including the four
// comparison stages, which are ordered so each localises what the next cannot:
//
//   1. spec and config      the arch is dispatched and the aliases were read
//   2. presence             routed exactly above num_dense_layers, dense FFN below
//   3. the block alone      router, selection, per-expert weights, activation
//   4. the whole loop       every layer's residual at every position, final logits
//
// Reuse the helpers already in the module (`oracle_values`, `captured_selection`,
// `sorted_selection`, `run_moe_seq`) instead of re-writing them.
//
// Placeholders are marked `FILL(`, not the repo's placeholder marker, because
// `scripts/check_todos.py` rejects that marker in tracked source and everything under
// `.agents/` is tracked. `scripts/dupcheck.py` also scans every `.rs` in the tree, so this
// file stays a skeleton: if it trips the duplicate check, it has become a copy of a gate.

    fn <arch>_oracle_path(name: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../oracle/<arch>") // FILL(<arch>)
            .join(name)
    }

    /// Collects the residual stream after every decoder layer for one token.
    #[derive(Default)]
    struct ResidualSink {
        rows: Vec<Vec<f32>>,
    }

    impl TraceSink for ResidualSink {
        fn hidden_state(&mut self, layer: i32, values: &[f32]) {
            if layer >= 0 {
                self.rows.push(values.to_vec());
            }
        }
    }

    #[test]
    fn <arch>_matches_the_tiny_oracle() {
        let container = <arch>_oracle_path("tiny-model/tiny.mcf");
        assert!(container.exists(), "fixture missing: {}", container.display());
        let reference = <arch>_oracle_path("tiny.json");
        let raw = std::fs::read(&reference)
            .unwrap_or_else(|error| panic!("{}: {error}", reference.display()));
        let doc: serde_json::Value = serde_json::from_slice(&raw).expect("tiny.json");
        let cfg = &doc["config"];
        let hidden = cfg["hidden_size"].as_u64().expect("hidden") as usize;
        let experts = cfg["num_experts"].as_u64().expect("experts") as usize;
        let top_k = cfg["num_experts_per_tok"].as_u64().expect("top_k") as usize;
        let layers = cfg["num_hidden_layers"].as_u64().expect("layers") as usize;
        let dense_layers = cfg["num_dense_layers"].as_u64().expect("dense") as usize;
        let route_scale = cfg["routed_scaling_factor"].as_f64().expect("scale") as f32;
        let input_ids: Vec<i32> = doc["input_ids"][0]
            .as_array()
            .expect("input_ids")
            .iter()
            .map(|id| id.as_i64().expect("token") as i32)
            .collect();
        let seq = input_ids.len();
        // A tiny f32 fixture needs 1e-5; anything above that is the port, not the
        // tolerance.
        const TOL: f32 = 1e-5;

        // 1. Specification and config.
        let opened = crate::loader::open_container(&container).expect("open container");
        let spec = &opened.spec;
        let model = &opened.model;
        assert_eq!(spec.name, "<arch>"); // FILL(<arch>)
        assert_eq!(
            spec.moe_expert_layout,
            mantle_model::MoEExpertLayout::Separate // FILL(<arch>): or Interleaved
        );
        assert_eq!(opened.config.num_dense_layers as usize, dense_layers);
        assert_eq!(opened.config.num_experts_per_tok as usize, top_k);
        assert!(
            (opened.config.route_scale as f32 - route_scale).abs() < 1e-6,
            "the routed scale alias must reach route_scale, got {}",
            opened.config.route_scale
        );

        // 2. Presence, chosen by index and not by what the container happens to carry.
        let opts = crate::loader::LoadOptions::default();
        let instance = crate::loader::load_model(&container, 0, &opts).expect("load model");
        for (layer, loaded) in instance.layers.iter().enumerate().take(layers) {
            assert_eq!(
                loaded.moe.is_some(),
                layer >= dense_layers,
                "layer {layer}: routed block presence"
            );
            assert_eq!(
                loaded.ffn_up.is_some(),
                layer < dense_layers,
                "layer {layer}: dense FFN presence"
            );
        }

        // 3. The block on its own, fed the reference's normed block input.
        for (slot, layer) in (dense_layers..layers).enumerate() {
            let block = crate::loader::load_moe_layer(model, &opened.config, spec, layer, &opts)
                .expect("moe block");
            let normed = oracle_values(&doc["ffn"][layer]["input"]);
            let want_out = oracle_values(&doc["ffn"][layer]["output"]);
            let (out, logits, indices, weights) =
                run_moe_seq(&block, &normed, seq, experts, top_k, hidden);
            let block_diff = mantle_testkit::max_abs_diff_checked(&out, &want_out, "block output");
            let router = &doc["routers"][slot];
            let logits_diff = mantle_testkit::max_abs_diff_checked(
                &logits,
                &oracle_values(&router["logits"]),
                "router logits",
            );
            let mut weight_diff = 0.0f32;
            for (want, got) in captured_selection(router, seq, top_k)
                .iter()
                .zip(&sorted_selection(&indices, &weights, top_k))
            {
                let want_ids: Vec<u32> = want.iter().map(|pair| pair.0).collect();
                let got_ids: Vec<u32> = got.iter().map(|pair| pair.0).collect();
                assert_eq!(want_ids, got_ids, "layer {layer} selected experts");
                for ((_, want_weight), (_, got_weight)) in want.iter().zip(got) {
                    weight_diff = weight_diff.max((want_weight - got_weight).abs());
                }
            }
            println!(
                "<arch> layer {layer}: logits {logits_diff:.3e}, weights {weight_diff:.3e}, \
                 block {block_diff:.3e}"
            );
            assert!(logits_diff < TOL, "layer {layer} router logits {logits_diff:.3e}");
            assert!(weight_diff < TOL, "layer {layer} routing weights {weight_diff:.3e}");
            assert!(block_diff < TOL, "layer {layer} block output {block_diff:.3e}");

            // 3b. Discrimination: the fixture has to fail when a mechanism is removed.
            // Pick the mechanisms this architecture actually decides between; a
            // mechanism whose removal moves the block by less than TOL cannot be
            // gated here and needs a unit test in the crate that owns the formula.
            let mut dropped = block.clone();
            dropped.expert_bias.values = vec![0.0; experts];
            let (no_bias, ..) = run_moe_seq(&dropped, &normed, seq, experts, top_k, hidden);
            let bias_error =
                mantle_testkit::max_abs_diff_checked(&no_bias, &want_out, "no selection bias");
            println!("<arch> layer {layer}: bias removed moves the block by {bias_error:.3e}");
            assert!(
                TOL < bias_error,
                "layer {layer}: zeroing the bias moved the block by {bias_error:.3e}, so this \
                 fixture cannot gate the bias"
            );
        }

        // 4. The whole token loop: every layer's residual at every position.
        let mut model = Model::new(instance).expect("model");
        let mut worst = 0.0f32;
        let mut logits = Vec::new();
        for (position, &token) in input_ids.iter().enumerate() {
            let mut sink = ResidualSink::default();
            logits = model
                .forward_token_with_trace(token, &mut sink)
                .expect("forward token");
            assert_eq!(sink.rows.len(), layers, "position {position}: taps");
            for (layer, row) in sink.rows.iter().enumerate() {
                let want = oracle_values(&doc["layers"][layer]["output"][0][position]);
                let diff = mantle_testkit::max_abs_diff_checked(
                    row,
                    &want,
                    &format!("layer {layer} position {position}"),
                );
                worst = worst.max(diff);
                assert!(diff < TOL, "layer {layer} position {position}: residual {diff:.3e}");
            }
        }
        let logits_diff = mantle_testkit::max_abs_diff_checked(
            &logits,
            &oracle_values(&doc["logits"][0][seq - 1]),
            "logits",
        );
        println!("<arch> residual {worst:.3e}, final logits {logits_diff:.3e}");
        assert!(logits_diff < TOL, "final logits {logits_diff:.3e}");
    }
