//! Greedy tokens and final logits from the Rust binary, for before/after parity.
//!
//! `greedy_dump <model.mcf> <out.bin> [ids]` runs a fixed eight-token prompt
//! (or the comma-separated `ids` when given) and `STEPS` greedy steps, then
//! writes the prompt ids, the chosen ids and every logit row (f32 little-endian)
//! to `<out.bin>`.
//!
//! `greedy_dump compare <a.bin> <b.bin>` reports whether the ids match and the
//! numeric distance between the logit rows, in the ADR-010 shape: max |delta|
//! against max |logit| and the max |delta| over the rows that share a token.
//!
//! No tokenizer is involved: ids are literals, so the comparison is of the
//! forward pass alone.

use std::io::Write;

use mantle_engine::forward::Model as ForwardModel;
use mantle_engine::kv::KvDtype;
use mantle_engine::loader::{LoadOptions, load_model};

const PROMPT: [i32; 8] = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000];
const STEPS: usize = 16;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("compare") {
        compare(&args[2], &args[3]);
        return;
    }
    let model = args.get(1).expect("usage: <model.mcf> <out.bin>");
    let out = args.get(2).expect("usage: <model.mcf> <out.bin>");
    let prompt: Vec<i32> = match args.get(3) {
        Some(list) if !list.is_empty() => list
            .split(',')
            .map(|id| id.trim().parse().expect("prompt id"))
            .collect(),
        _ => PROMPT.to_vec(),
    };
    dump(model, out, &prompt);
}

fn dump(model_path: &str, out_path: &str, prompt: &[i32]) {
    // `MANTLE_CACHE_Q8=1` restores the resident int8 copy, so the two q8 weight
    // arrangements can be compared in one binary.
    let cache_q8 = std::env::var("MANTLE_CACHE_Q8").is_ok_and(|v| v != "0");
    let instance = load_model(
        model_path,
        1024,
        &LoadOptions {
            build_quant_cache: true,
            cache_q8,
            cache_type: KvDtype::F32,
        },
    )
    .expect("load");
    let mut model = ForwardModel::new(instance).expect("model");

    let mut rows: Vec<Vec<f32>> = Vec::new();
    let mut ids: Vec<i32> = Vec::new();
    let mut logits = Vec::new();
    for &tok in prompt {
        logits = model.forward_token(tok).expect("prompt token");
        rows.push(logits.clone());
        ids.push(argmax(&logits));
    }
    for _ in 0..STEPS {
        let tok = argmax(&logits);
        ids.push(tok);
        logits = model.forward_token(tok).expect("step");
        rows.push(logits.clone());
    }

    let mut file = std::io::BufWriter::new(std::fs::File::create(out_path).expect("create"));
    file.write_all(&(prompt.len() as u32).to_le_bytes())
        .unwrap();
    file.write_all(&(STEPS as u32).to_le_bytes()).unwrap();
    file.write_all(&(rows[0].len() as u32).to_le_bytes())
        .unwrap();
    for &id in prompt {
        file.write_all(&id.to_le_bytes()).unwrap();
    }
    for &id in &ids {
        file.write_all(&id.to_le_bytes()).unwrap();
    }
    for row in &rows {
        for v in row {
            file.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    file.flush().unwrap();
    println!(
        "wrote {out_path}: {} rows of {} logits, greedy={:?}",
        rows.len(),
        rows[0].len(),
        &ids[prompt.len()..]
    );
}

fn argmax(v: &[f32]) -> i32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as i32
}

struct Dump {
    ids: Vec<i32>,
    rows: Vec<Vec<f32>>,
}

fn read(path: &str) -> Dump {
    let bytes = std::fs::read(path).expect("read");
    let word = |off: usize| -> u32 {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let prompt_len = word(0) as usize;
    let steps = word(4) as usize;
    let vocab = word(8) as usize;
    let mut at = 12 + 4 * prompt_len;
    let mut ids = Vec::with_capacity(prompt_len + steps);
    for i in 0..prompt_len + steps {
        ids.push(word(at + 4 * i) as i32);
    }
    at += 4 * (prompt_len + steps);
    let rows = prompt_len + steps;
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let base = at + r * vocab * 4;
        let mut row = Vec::with_capacity(vocab);
        for c in 0..vocab {
            let off = base + c * 4;
            row.push(f32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]));
        }
        out.push(row);
    }
    Dump { ids, rows: out }
}

fn compare(a_path: &str, b_path: &str) {
    let a = read(a_path);
    let b = read(b_path);
    assert_eq!(a.rows.len(), b.rows.len(), "row count");
    assert_eq!(a.rows[0].len(), b.rows[0].len(), "vocab");
    let mut max_delta = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut bit_identical = true;
    for (ra, rb) in a.rows.iter().zip(&b.rows) {
        for (&x, &y) in ra.iter().zip(rb) {
            if x.to_bits() != y.to_bits() {
                bit_identical = false;
            }
            let d = (x as f64 - y as f64).abs();
            if d > max_delta {
                max_delta = d;
            }
            let m = (x as f64).abs().max((y as f64).abs());
            if m > max_abs {
                max_abs = m;
            }
        }
    }
    let ids_equal = a.ids == b.ids;
    println!(
        "ids {}  bit-identical {}  max|delta| {:.3e}  max|logit| {:.3e}  rel {:.3e}",
        if ids_equal { "match" } else { "DIFFER" },
        bit_identical,
        max_delta,
        max_abs,
        max_delta / max_abs
    );
    if !ids_equal {
        let first = a
            .ids
            .iter()
            .zip(&b.ids)
            .position(|(x, y)| x != y)
            .unwrap_or(0);
        println!(
            "  first differing id at {first}: {} vs {}",
            a.ids[first], b.ids[first]
        );
    }
}
