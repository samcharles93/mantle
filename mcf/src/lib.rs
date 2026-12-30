//! Model Container Format (MCF) reader and writer.
//!
//! MCF is a single-file, random-access container for model data. All
//! multi-byte fields are little-endian, section references are absolute file
//! offsets, sections start on 8-byte boundaries, and quantized payload
//! sub-regions are 64-byte aligned.
//!
//! Parsing is bounds-checked and overflow-safe, unknown sections are
//! tolerated, and no parsing path panics on malformed input.
//!
//! ## Design notes
//!
//! - [`File::open`] is file-backed and reads sections on demand instead of
//!   memory-mapping the whole container. [`File::from_bytes`] keeps the
//!   container resident and can return borrowed section slices. Because a
//!   file-backed section is not resident, [`File::audio_tokenizer_payload`]
//!   returns an owned payload.
//! - [`TensorIndex::name`] returns `Result<&str>` because Rust strings must be
//!   valid UTF-8. Raw bytes are available through [`TensorIndex::name_bytes`].
//! - Arithmetic on table offsets, name ranges, and payload geometry is checked
//!   against overflow.
//! - `QuantInfo` records are decoded explicitly from bytes.
//! - The q*/k*/gq*/uq* encoders split independent rows into contiguous chunks
//!   across rayon's global pool. Rows write disjoint regions, so the payload is
//!   byte-identical at any worker count.
//! - [`gq_name`] returns `Option`, and [`ModelInfo`] extras use the typed
//!   [`ExtrasValue`] enum; callers range-check values before converting to
//!   `U32`/`F32`.
//! - [`File::section_data`] returns `Result` on an out-of-range section.

// Hot paths reinterpret raw payload bytes in place, so a big-endian target is
// rejected at compile time instead of falling back at every call site.
const _: () = assert!(
    cfg!(target_endian = "little"),
    "Mantle requires a little-endian target"
);

mod aq;
mod audio_tokenizer;
mod aux_data;
mod compressed_tensors;
mod dtype;
mod error;
mod experts;
mod fp;
mod fp8;
mod gptq;
mod gq;
mod header;
mod integrity;
mod le;
mod modelinfo;
mod native_experts;
mod nq;
mod parallel;
mod quant_encode;
mod quant_payload;
mod quantinfo;
mod reader;
mod safetensors;
mod section;
mod sign;
mod split;
mod tc;
mod tensor_index;
mod tq;
mod uq;
mod validate;
mod writer;

pub use aq::{
    AQ4_BLOCK_BYTES, AQ4_BLOCK_SIZE, AQ4_MIN_GROUP, AQ4_OFFSET_GROUP, AQPayloadLayout, AqForm,
    aq_dtype, aq_group, aq_name, aq_params, aq_payload_layout_for, decode_aq_row, decode_aq4_block,
    encode_aq_tensor, is_aq_dtype, pack_aq_codes, pack_aq_packed,
};
pub use audio_tokenizer::{
    AUDIO_TOKENIZER_HEADER_SIZE, AUDIO_TOKENIZER_MAGIC, AUDIO_TOKENIZER_VERSION,
    AudioTokenizerPayload, DecodedAudioTokenizer, decode_audio_tokenizer_section,
    encode_audio_tokenizer_section,
};
pub use aux_data::{
    AUX_DATA_HEADER_SIZE, AUX_DATA_VERSION, AUX_ENTRY_HEADER_SIZE, AuxData, AuxEntry,
    AuxEntryRecord, AuxKind, CALIBRATION_ENTRY_NAME, MAX_AUX_ENTRIES, MAX_AUX_NAME_LEN,
    encode_aux_data,
};
pub use compressed_tensors::{
    CT_GIDX_SUFFIX, CT_PACKED_SUFFIX, CT_SCALE_SUFFIX, CT_SHAPE_SUFFIX, CT_ZERO_SUFFIX,
    CompressedTensorsScheme, CompressedTensorsTensor, compressed_tensors_module,
    parse_compressed_tensors_scheme, transcode_compressed_tensors,
};
pub use dtype::DType;
pub use error::{McfError, Result};
pub use experts::{
    ExpertFormat, ExpertTensor, dequantize_experts_to_bf16, dequantize_experts_to_f32,
};
pub use fp::{bf16_from_f32, bf16_to_f32, float32_to_fp16, fp16_to_f32};
pub use fp8::{
    E2M1_VALUES, MXFP4_BLOCK_SIZE, MXFP8_BLOCK_SIZE, NVFP4_BLOCK_SIZE, dequantize_mxfp4_2d_to_bf16,
    dequantize_mxfp8_2d_to_bf16, dequantize_nvfp4_2d_to_bf16, e4m3_to_f32, e8m0_to_f32,
};
pub use gptq::{DEFAULT_DAMP, HessianFactor, SECOND_MOMENT_BATCH, SecondMoment};
pub use gq::{
    GQPayloadLayout, decode_gq_row, encode_gq_payload, encode_gq_tensor, gq_dtype, gq_name,
    gq_params, gq_payload_layout_for, is_gq_dtype,
};
pub use header::{
    CURRENT_MAJOR, CURRENT_MINOR, FLAG_TENSOR_DATA_ALIGNED64, HEADER_SIZE, Header, MAGIC,
};
pub use integrity::{
    ChunkedDigest, INTEGRITY_ENTRY_NAME, INTEGRITY_MANIFEST_VERSION, IntegrityManifest,
    IntegrityStatus, PROVENANCE_ENTRY_NAME, Provenance, SIGNATURE_ENTRY_NAME, SectionDigest,
    TENSOR_CHUNK_SIZE, VerifyMode, VerifyReport, build_integrity_from_file,
    build_integrity_from_slice, encode_integrity_aux_section, extract_chat_template_sha256,
    extract_preserved_aux_entries, file_sha256, read_aux_entry_bytes, read_integrity_metadata,
    sha256_hex, verify_container, verify_container_set,
};
pub use modelinfo::{
    Arch, DRAFTER_ARCH_EXTRA, DrafterArch, ExtrasValue, KV_FLOAT32, KV_STRING, KV_UINT32,
    MODEL_INFO_VERSION_V1, MODEL_ROLE_EXTRA, ModelInfo, ModelRole, RopeType, decode_model_info,
    encode_model_info,
};
pub use native_experts::{
    MXFP4, MXFP8, NVFP4, NativeExpertLayout,
    decode_expert_slice_to_f32 as decode_native_expert_slice_to_f32,
    decode_to_bf16 as decode_native_experts_to_bf16, decode_to_f32 as decode_native_experts_to_f32,
    encode as encode_native_experts, layout_for as native_experts_layout,
    layout_for_shape as native_experts_layout_for_shape,
};
pub use nq::{
    NQ4_LEVELS, decode_nq_block, decode_nq_row, encode_nq_tensor, encode_nq_tensor_calibrated,
    encode_nq_tensor_stacked, encode_nq_tensor_stacked_from_slices, encode_nq_tensor_weighted,
    is_nq_dtype, nq_dtype, nq_group, nq_name, nq_payload_layout_for,
};
pub use quant_encode::{
    encode_k_tensor, encode_q_tensor, k_dtype_for_bits, pack_q8_packed, q_dtype_for_bits,
    quant_code_range,
};
pub use quant_payload::{
    QUANT_BLOCK_SIZE, QUANT_SUPER_BLOCKS, QUANT_SUPER_SIZE, SliceCalibration, align64,
    is_stacked_quant_dtype, quant_payload_size,
};
pub use quantinfo::{
    QUANT_INFO_HEADER_SIZE, QUANT_INFO_VERSION, QUANT_RECORD_SIZE, QuantDomain, QuantInfo,
    QuantRecord, encode_quant_info_section, validate_quant_record,
};
pub use reader::{File, MAX_SECTION_COUNT, SECTION_ALIGN, section_size_limit};
pub use safetensors::{
    CONSOLIDATED_SAFETENSORS_INDEX_FILE, SAFETENSORS_INDEX_FILE, SafetensorsFile, SafetensorsModel,
    SafetensorsTensorInfo, SafetensorsTensorRef,
};
pub use section::{SECTION_SIZE, Section, SectionType};
pub use sign::{
    KeyFile, SIGNATURE_BUNDLE_VERSION, SignatureBundle, SignatureSubject, parse_public_key,
    parse_secret_key, read_embedded_signature, sign_container_file, sign_subject,
    verify_signature_bundle,
};
pub use split::{
    ContainerSet, MAX_SHARD_NAME_LEN, MAX_SPLIT_SHARDS, SPLIT_MANIFEST_FLAG_PRIMARY,
    SPLIT_MANIFEST_HEADER_SIZE, SPLIT_MANIFEST_VERSION, SPLIT_MIN_MINOR, SplitManifest,
    SplitShardEntry, compute_split_set_id, encode_split_manifest, parse_split_shard_name,
    read_split_manifest, split_shard_filename, split_shard_stem,
};
pub use tc::{
    TC_BLOCK_SIZE, TC_LUT_I8, TC_LUT_SIZE, TC_RHT_SIGNS, TCPayloadLayout, apply_rht64_signs,
    decode_tc_block_codes, decode_tc_row, encode_tc_tensor, encode_tc_tensor_calibrated,
    encode_tc_tensor_stacked, encode_tc_tensor_stacked_from_slices, encode_tc_tensor_weighted,
    fwht64_in_place, is_tc_dtype, rht64_forward_in_place, rht64_forward_slice_in_place,
    rht64_inverse_in_place, tc_block_bytes, tc_dtype, tc_name, tc_params, tc_payload_layout_for,
    transform_hessian_fwht64, transform_hessian_fwht64_in_place,
};
pub use tensor_index::{
    MAX_TENSOR_RANK, TENSOR_INDEX_ENTRY_SIZE, TENSOR_INDEX_FLAG_NAMES_UTF8,
    TENSOR_INDEX_FLAG_SHARDED, TENSOR_INDEX_FLAG_SORTED_BY_NAME, TENSOR_INDEX_HEADER_SIZE,
    TENSOR_INDEX_VERSION, TensorIndex, TensorIndexEntry, TensorIndexHeader, TensorIndexRecord,
    encode_tensor_index_section,
};
pub use tq::{
    TQ_SUPER_BYTES, TQ_SUPER_SIZE, TQPayloadLayout, decode_tq_row, decode_tq_row_codes,
    decode_tq_super, encode_tq_tensor, encode_tq_tensor_calibrated, encode_tq_tensor_stacked,
    encode_tq_tensor_stacked_from_slices, encode_tq_tensor_weighted, is_tq_dtype, tq_dtype,
    tq_group, tq_name, tq_payload_layout_for,
};
pub use uq::{
    UQPayloadLayout, decode_uq_row, encode_uq_payload, encode_uq_tensor, is_uq_dtype, uq_bits,
    uq_dtype_for_bits, uq_payload_layout_for,
};
pub use validate::{
    expected_tensor_size, validate_quant_index, validate_split_tensor_store, validate_tensor_range,
    validate_tensor_store,
};
pub use writer::{SectionWriter, WriteTarget, Writer};
