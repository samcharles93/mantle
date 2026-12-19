//! Byte-parity tests against the golden container fixture.

use std::collections::BTreeMap;
use std::io::Cursor;

use mcf::{
    Arch, DType, ExtrasValue, File, ModelInfo, QuantDomain, QuantRecord, RopeType, SectionType,
    TensorIndex, TensorIndexRecord, WriteTarget, Writer, bf16_from_f32,
    decode_audio_tokenizer_section, encode_audio_tokenizer_section, encode_gq_payload,
    encode_gq_tensor, encode_k_tensor, encode_model_info, encode_q_tensor,
    encode_quant_info_section, encode_tensor_index_section, encode_uq_payload, encode_uq_tensor,
    gq_dtype, gq_payload_layout_for, uq_payload_layout_for,
};
use serde::Deserialize;

const GOLDEN_MCF: &[u8] = include_bytes!("../fixtures/golden.mcf");
const GOLDEN_JSON: &str = include_str!("../fixtures/golden.json");

#[derive(Deserialize)]
struct Manifest {
    file: String,
    magic_hex: String,
    major: u16,
    minor: u16,
    header_size: u32,
    section_count: u32,
    section_dir_offset: u64,
    file_size: u64,
    flags: u64,
    sections: Vec<SectionJson>,
    tensors: Vec<TensorJson>,
    quant_records: Vec<QuantJson>,
    hf_config: String,
    audio_tokenizer: AudioJson,
    model_info_hex: String,
}

#[derive(Deserialize)]
struct SectionJson {
    #[serde(rename = "type")]
    ty: u32,
    name: String,
    version: u32,
    offset: u64,
    size: u64,
}

#[derive(Deserialize)]
struct TensorJson {
    name: String,
    dtype: u16,
    dtype_hex: String,
    shape: Vec<u64>,
    data_off: u64,
    data_size: u64,
    payload_hex: String,
    quant: Option<QuantJson>,
}

#[derive(Deserialize, Clone)]
struct QuantJson {
    tensor_index: u32,
    method: u8,
    domain: u8,
    block_size: u16,
    super_size: u16,
    min_clip: f32,
    max_clip: f32,
}

#[derive(Deserialize)]
struct AudioJson {
    config: String,
    safetensors_hex: String,
}

fn manifest() -> Manifest {
    serde_json::from_str(GOLDEN_JSON).expect("golden.json parses")
}

fn load() -> (File, Manifest) {
    let man = manifest();
    let file = File::from_bytes(GOLDEN_MCF.to_vec()).expect("golden.mcf parses");
    (file, man)
}

fn hex_to_bytes(text: &str) -> Vec<u8> {
    assert!(text.len().is_multiple_of(2), "hex string has odd length");
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for index in 0..bytes.len() / 2 {
        let digits = std::str::from_utf8(&bytes[index * 2..index * 2 + 2]).expect("hex is ASCII");
        out.push(u8::from_str_radix(digits, 16).expect("valid hex digits"));
    }
    out
}

fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

fn section_bytes(file: &File, ty: SectionType) -> Vec<u8> {
    let section = file.section(ty).expect("section present");
    file.read_section(section).expect("section readable")
}

#[test]
fn golden_header_and_directory() {
    let (file, man) = load();
    assert_eq!(man.file, "golden.mcf");
    assert_eq!(to_hex(&file.header().magic), man.magic_hex);
    assert_eq!(file.header().major, man.major);
    assert_eq!(file.header().minor, man.minor);
    assert_eq!(file.header().header_size, man.header_size);
    assert_eq!(file.header().section_count, man.section_count);
    assert_eq!(file.header().section_dir_offset, man.section_dir_offset);
    assert_eq!(file.header().file_size, man.file_size);
    assert_eq!(file.header().flags, man.flags);
    assert_eq!(file.len(), man.file_size);
    assert_ne!(man.flags & mcf::FLAG_TENSOR_DATA_ALIGNED64, 0);

    assert_eq!(file.sections().len(), man.sections.len());
    for (section, expected) in file.sections().iter().zip(&man.sections) {
        assert_eq!(section.ty.0, expected.ty);
        assert_eq!(section.version, expected.version);
        assert_eq!(section.offset, expected.offset);
        assert_eq!(section.size, expected.size);
        assert_eq!(section.offset % 8, 0, "section start alignment");
        match section.ty.known_name() {
            Some(name) => assert_eq!(name, expected.name),
            None => assert_eq!(format!("0x{:04X}", expected.ty), expected.name),
        }
    }
    assert!(file.section(SectionType::HF_CONFIG_JSON).is_some());
    assert_eq!(
        section_bytes(&file, SectionType::HF_CONFIG_JSON),
        man.hf_config.as_bytes()
    );
    let unknown = file
        .section(SectionType(0x0200))
        .expect("unknown section kept");
    assert_eq!(
        file.read_section(unknown).expect("readable"),
        b"future-section"
    );
}

#[test]
fn golden_tensor_index_and_payloads() {
    let (file, man) = load();
    let index_bytes = section_bytes(&file, SectionType::TENSOR_INDEX);
    let index = TensorIndex::parse(&index_bytes).expect("index parses");
    assert!(index.is_sorted_by_name());
    assert_eq!(
        index.flags() & mcf::TENSOR_INDEX_FLAG_NAMES_UTF8,
        mcf::TENSOR_INDEX_FLAG_NAMES_UTF8
    );
    assert_eq!(index.count(), man.tensors.len());

    for (i, expected) in man.tensors.iter().enumerate() {
        let entry = index.entry(i).expect("entry readable");
        assert_eq!(entry.dtype, DType(expected.dtype));
        assert_eq!(entry.data_off, expected.data_off);
        assert_eq!(entry.data_size, expected.data_size);
        assert_eq!(index.name(i).expect("name"), expected.name);
        assert_eq!(index.shape(i).expect("shape"), expected.shape);
        assert_eq!(index.find(&expected.name), Some(i));
        assert_eq!(expected.dtype_hex, format!("0x{:04X}", expected.dtype));

        if let Some(quant) = &expected.quant {
            assert_eq!(quant.tensor_index as usize, i);
            assert_eq!(quant.method, entry.dtype.0 as u8);
        }

        let payload = index.tensor_data(&file, i).expect("payload readable");
        assert_eq!(to_hex(payload), expected.payload_hex);
        assert_eq!(
            index.read_tensor_data(&file, i).expect("payload copied"),
            payload
        );
        // Every tensor payload lies inside the TensorData section.
        let data_section = file
            .section(SectionType::TENSOR_DATA)
            .expect("tensor data section");
        assert!(entry.data_off >= data_section.offset);
        assert!(entry.data_off + entry.data_size <= data_section.offset + data_section.size);
    }

    // Re-encoding the same records reproduces the fixture bytes identically.
    let records: Vec<TensorIndexRecord> = man
        .tensors
        .iter()
        .map(|tensor| TensorIndexRecord {
            name: tensor.name.clone(),
            dtype: DType(tensor.dtype),
            shape: tensor.shape.clone(),
            shard_index: 0,
            data_off: tensor.data_off,
            data_size: tensor.data_size,
        })
        .collect();
    let encoded = encode_tensor_index_section(&records).expect("index encodes");
    assert_eq!(encoded, index_bytes);
}

#[test]
fn golden_quant_info() {
    let (file, man) = load();
    let quant_bytes = section_bytes(&file, SectionType::QUANT_INFO);
    let info = mcf::QuantInfo::parse(&quant_bytes).expect("quantinfo parses");
    assert_eq!(info.count(), man.quant_records.len());

    for (i, expected) in man.quant_records.iter().enumerate() {
        let record = info.record(i).expect("record readable");
        assert_eq!(record.tensor_index, expected.tensor_index);
        assert_eq!(record.method, expected.method);
        assert_eq!(record.domain, expected.domain);
        assert_eq!(record.block_size, expected.block_size);
        assert_eq!(record.super_size, expected.super_size);
        assert_eq!(record.min_clip, expected.min_clip);
        assert_eq!(record.max_clip, expected.max_clip);
        assert_eq!(
            QuantDomain::from_u8(record.domain),
            Some(QuantDomain::Weights)
        );
    }
    assert_eq!(
        info.records().count(),
        man.quant_records.len(),
        "record iterator"
    );

    let records: Vec<QuantRecord> = man
        .quant_records
        .iter()
        .map(|record| QuantRecord {
            tensor_index: record.tensor_index,
            method: record.method,
            domain: record.domain,
            block_size: record.block_size,
            super_size: record.super_size,
            min_clip: record.min_clip,
            max_clip: record.max_clip,
        })
        .collect();
    let encoded = encode_quant_info_section(&records).expect("quantinfo encodes");
    assert_eq!(encoded, quant_bytes);
}

#[test]
fn golden_audio_tokenizer() {
    let (file, man) = load();
    let payload = file
        .audio_tokenizer_payload()
        .expect("audio payload decodes")
        .expect("audio payload present");
    assert_eq!(
        payload.config_json.as_slice(),
        man.audio_tokenizer.config.as_bytes()
    );
    assert_eq!(
        payload.safetensors,
        hex_to_bytes(&man.audio_tokenizer.safetensors_hex)
    );

    let raw = section_bytes(&file, SectionType::AUDIO_TOKENIZER);
    let decoded = decode_audio_tokenizer_section(&raw).expect("borrowed decode");
    assert_eq!(decoded.config_json, payload.config_json.as_slice());
    assert_eq!(decoded.safetensors, payload.safetensors.as_slice());

    let encoded = encode_audio_tokenizer_section(&payload.config_json, &payload.safetensors);
    assert_eq!(encoded, raw);
}

#[test]
fn golden_model_info_encoder_matches_fixture() {
    let (file, man) = load();
    let mut extras = BTreeMap::new();
    extras.insert("alpha".to_string(), ExtrasValue::U32(7));
    extras.insert("beta".to_string(), ExtrasValue::F32(0.5));
    extras.insert("blob".to_string(), ExtrasValue::Bytes(vec![1, 2, 3]));
    extras.insert("gamma".to_string(), ExtrasValue::Str("hello".to_string()));
    extras.insert("skip".to_string(), ExtrasValue::Nil);
    let info = ModelInfo {
        arch: Arch::GRANITE,
        model_name: "mcf-golden".to_string(),
        base_model: "synthetic".to_string(),
        vocab_size: 64,
        hidden_size: 32,
        layer_count: 1,
        head_count: 4,
        head_count_kv: 2,
        context_length: 128,
        train_context: 96,
        rope_type: RopeType::STANDARD,
        rope_freq_base: 10_000.0,
        rope_scale: 1.0,
        extras,
    };
    let encoded = encode_model_info(&info).expect("modelinfo encodes");
    assert_eq!(to_hex(&encoded), man.model_info_hex);
    assert_eq!(
        encoded,
        section_bytes(&file, SectionType::MODEL_INFO),
        "modelinfo section bytes"
    );
}

/// Deterministic weight matrix used by the golden fixture.
fn det_weights(rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            let mut value = (((row * 37 + col * 11) % 41) as i32 - 20) as f32 / 10.0;
            if (row + col) % 29 == 0 {
                value *= 6.0;
            }
            out[row * cols + col] = value;
        }
    }
    out
}

#[test]
fn golden_payload_encoders_match_fixture() {
    let man = manifest();
    for tensor in &man.tensors {
        let rows = tensor.shape[0] as usize;
        let cols = tensor.shape[1] as usize;
        let src = det_weights(rows, cols);
        let generated = match tensor.name.as_str() {
            "a_f32.weight" => src.iter().flat_map(|value| value.to_le_bytes()).collect(),
            "b_gq4.weight" => {
                let dtype = gq_dtype(4, 32).expect("dtype");
                let layout = gq_payload_layout_for(&tensor.shape, dtype).expect("layout");
                let scales: Vec<u16> = (0..layout.scale_bytes / 2)
                    .map(|i| bf16_from_f32(0.01 + 0.001 * i as f32))
                    .collect();
                let codes: Vec<i8> = (0..rows * cols)
                    .map(|i| ((i % 16) as i32 - 8) as i8)
                    .collect();
                encode_gq_payload(&tensor.shape, dtype, &scales, &codes).expect("gq payload")
            }
            "c_k4.weight" => encode_k_tensor(&src, rows, cols, 4).expect("k4"),
            "d_q4.weight" => encode_q_tensor(&src, rows, cols, 4).expect("q4"),
            "e_uq4.weight" => {
                let dtype = DType::UQ4;
                let layout = uq_payload_layout_for(&tensor.shape, dtype).expect("layout");
                let levels = layout.codebook_elems as usize;
                let codebooks: Vec<f32> = (0..layout.super_count as usize * levels)
                    .map(|i| (i % levels) as f32 * 0.125 - 1.0)
                    .collect();
                let scales: Vec<f32> = (0..layout.total_blocks as usize)
                    .map(|i| 0.01 * (i + 1) as f32)
                    .collect();
                let indices: Vec<u8> = (0..rows * cols).map(|i| (i % levels) as u8).collect();
                encode_uq_payload(&tensor.shape, dtype, &codebooks, &scales, &indices)
                    .expect("uq payload")
            }
            "f_gqt.weight" => {
                let (dtype, payload) =
                    encode_gq_tensor(&src, rows, cols, 4, 64).expect("gq tensor");
                assert_eq!(dtype.0, tensor.dtype);
                payload
            }
            "g_uqt.weight" => {
                let (dtype, payload) =
                    encode_uq_tensor(&src, rows, cols, 4, None).expect("uq tensor");
                assert_eq!(dtype.0, tensor.dtype);
                payload
            }
            "h_q8.weight" => encode_q_tensor(&src, rows, cols, 8).expect("q8"),
            "i_k3.weight" => encode_k_tensor(&src, rows, cols, 3).expect("k3"),
            other => panic!("unexpected tensor {other}"),
        };
        assert_eq!(
            to_hex(&generated),
            tensor.payload_hex,
            "encoder mismatch for {}",
            tensor.name
        );
    }
}

#[test]
fn golden_writer_reproduces_container() {
    let (file, man) = load();

    let mut order: Vec<_> = file.sections().to_vec();
    order.sort_by_key(|section| section.offset);

    let mut writer = Writer::new(Cursor::new(Vec::new())).expect("writer");
    writer.add_flags(man.flags).expect("flags");
    for section in &order {
        let bytes = file.read_section(section).expect("section readable");
        writer
            .write_section(section.ty, section.version, &bytes)
            .expect("write section");
    }
    writer.finalise().expect("finalise");
    let written = writer.into_inner().into_inner();
    assert_eq!(
        written, GOLDEN_MCF,
        "writer output differs from Go container"
    );

    // The written container parses to the same header and directory.
    let reparsed = File::from_bytes(written).expect("reparsed");
    assert_eq!(reparsed.header(), file.header());
    assert_eq!(reparsed.sections(), file.sections());
}

#[test]
fn writer_section_streaming_matches_buffered_write() {
    // A streamed section must produce exactly the same bytes as WriteSection.
    let mut buffered = Writer::new(Cursor::new(Vec::new())).expect("writer");
    buffered
        .write_section(SectionType::HF_CONFIG_JSON, 1, b"{\"a\":1}")
        .expect("write");
    buffered.finalise().expect("finalise");
    let buffered = buffered.into_inner().into_inner();

    let mut streamed = Writer::new(Cursor::new(Vec::new())).expect("writer");
    {
        let mut section = streamed
            .begin_section(SectionType::HF_CONFIG_JSON, 1)
            .expect("begin");
        section.write_all(b"{\"a\":1}").expect("write");
        assert_eq!(section.bytes_written().expect("bytes"), 7);
        section.end().expect("end");
    }
    streamed.finalise().expect("finalise");
    let streamed = streamed.into_inner().into_inner();
    assert_eq!(buffered, streamed);
}

#[test]
fn write_target_is_usable_for_cursor() {
    let mut cursor = Cursor::new(vec![9u8; 32]);
    cursor.truncate_to(4).expect("truncate");
    assert_eq!(cursor.get_ref().len(), 4);
}
