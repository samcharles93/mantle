//! A probe capture covers every routed expert, including the ones the router
//! passes over, without changing the forward's output.
//!
//! One token through the tiny LFM2-MoE checkpoint routes `top_k` experts per
//! layer and passes the rest over, so both capture tiers are exercised on every
//! routed layer. The token goes through `Runner`, the path `mantle probe` uses.

use std::path::Path;

use mantle_engine::generate::Model;
use mantle_engine::loader::{LoadOptions, load_model};
use mantle_engine::runner::Runner;
use mantle_engine::runtime::MoEExperts;
use mantle_engine::taps;

const TOKEN: i32 = 5;

fn runner() -> Runner {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../oracle/lfm2_moe/tiny-model/tiny.mcf");
    let instance = load_model(path, 16, &LoadOptions::default()).expect("load");
    Runner::load(instance).expect("runner")
}

/// Per routed layer: `top_k` and each expert's `(up, gate, down)` names.
fn routed_layers(runner: &Runner) -> Vec<(usize, Vec<[String; 3]>)> {
    runner
        .instance()
        .layers
        .iter()
        .filter_map(|layer| {
            let block = layer.moe.as_ref()?;
            let MoEExperts::Separate(experts) = &block.experts else {
                panic!("the fixture stores one weight triple per expert");
            };
            let names = experts
                .iter()
                .map(|e| [e.up.name(), e.gate.name(), e.down.name()].map(str::to_string))
                .collect();
            Some((block.top_k, names))
        })
        .collect()
}

#[test]
fn every_expert_is_captured_and_the_logits_do_not_move() {
    let mut plain = runner();
    let want = plain.forward_token(TOKEN).expect("plain token");

    let mut probed = runner();
    let layers = routed_layers(&probed);
    assert!(!layers.is_empty(), "the fixture has routed layers");
    let names: Vec<String> = layers
        .iter()
        .flat_map(|(_, experts)| experts.iter().flatten().cloned())
        .collect();
    let session = taps::begin(&names, 4);
    let got = probed.forward_token(TOKEN).expect("probed token");
    let captured = session.finish();

    // The off-route experts run with their output discarded.
    assert_eq!(got, want, "a capture changed the logits");

    let mut first_inputs = Vec::new();
    for (top_k, experts) in &layers {
        let mut off_route = 0usize;
        let mut input: Option<&[f32]> = None;
        let mut down_rows: Vec<&[f32]> = Vec::new();
        for triple in experts {
            let tensors = triple.clone().map(|name| {
                captured
                    .get(&name)
                    .unwrap_or_else(|| panic!("{name} not captured"))
            });
            assert!(
                tensors.iter().all(|t| t.rows == 1),
                "{triple:?}: one token, one row"
            );
            let tier = tensors[0].off_route;
            assert!(
                tensors.iter().all(|t| t.off_route == tier),
                "{triple:?} split across tiers"
            );
            off_route += usize::from(tier);
            // Up and gate read the layer's input whether or not the router
            // picked the expert, so every expert's rows are that one input.
            for tensor in &tensors[..2] {
                match input {
                    None => input = Some(&tensor.values),
                    Some(seen) => assert_eq!(&tensor.values[..], seen, "{triple:?}"),
                }
            }
            down_rows.push(&tensors[2].values);
        }
        assert_eq!(
            off_route,
            experts.len() - top_k,
            "experts the router passed over"
        );
        // Down reads the expert's own activation, so no two experts agree.
        for (index, row) in down_rows.iter().enumerate() {
            assert!(
                down_rows[index + 1..].iter().all(|other| other != row),
                "two experts fed down the same activation"
            );
        }
        first_inputs.push(input.expect("an input row"));
    }
    // The shared input differs per layer, so the agreement above is not a
    // constant row.
    assert!(first_inputs.windows(2).all(|pair| pair[0] != pair[1]));
}
