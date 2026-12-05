//! Router selection benchmark: the shared top-k used by every routed block.
//!
//! ```sh
//! cargo bench --bench routing
//! ```

use std::hint::black_box;
use std::time::Instant;

use mantle_ops::routing::{RouterScore, select_routed_experts};

fn main() {
    let experts = 128usize;
    let top_k = 8usize;
    let logits: Vec<f32> = (0..experts)
        .map(|i| (i as f32 * 0.37).sin() * 3.0)
        .collect();
    let bias = vec![0.0f32; experts];
    let mut indices = vec![0usize; top_k];
    let mut weights = vec![0.0f32; top_k];
    let iters = 200_000usize;
    for score in [RouterScore::FastSigmoid, RouterScore::ExactSigmoid] {
        for _ in 0..1_000 {
            select_routed_experts(
                &logits,
                &bias,
                top_k,
                8.0,
                0.0,
                score,
                &mut indices,
                &mut weights,
            )
            .expect("router");
        }
        let mut best = u128::MAX;
        for _ in 0..5 {
            let start = Instant::now();
            for _ in 0..iters {
                select_routed_experts(
                    black_box(logits.as_slice()),
                    &bias,
                    top_k,
                    8.0,
                    0.0,
                    score,
                    black_box(&mut indices),
                    black_box(&mut weights),
                )
                .expect("router");
            }
            best = best.min(start.elapsed().as_nanos());
        }
        println!(
            "{score:?}: {:.1} ns/token ({experts} experts, top {top_k})",
            best as f64 / iters as f64
        );
    }
}
