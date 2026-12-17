//! Reader validation, malformed inputs, alignment and writer round trips.

use std::io::Cursor;
use std::sync::atomic::{AtomicUsize, Ordering};

use mcf::{File, HEADER_SIZE, McfError, SECTION_SIZE, Section, SectionType, Writer};

fn minimal_container() -> Vec<u8> {
    let mut out = vec![0u8; 72];
    out[0..4].copy_from_slice(b"MCF\0");
    out[4..6].copy_from_slice(&1u16.to_le_bytes());
    out[6..8].copy_from_slice(&2u16.to_le_bytes());
    out[8..12].copy_from_slice(&40u32.to_le_bytes());
    out[12..16].copy_from_slice(&1u32.to_le_bytes());
    out[16..24].copy_from_slice(&48u64.to_le_bytes());
    out[24..32].copy_from_slice(&72u64.to_le_bytes());
    out[32..40].copy_from_slice(&0u64.to_le_bytes());
    out[40..44].copy_from_slice(b"abcd");
    out[48..52].copy_from_slice(&0x0100u32.to_le_bytes());
    out[52..56].copy_from_slice(&1u32.to_le_bytes());
    out[56..64].copy_from_slice(&40u64.to_le_bytes());
    out[64..72].copy_from_slice(&4u64.to_le_bytes());
    out
}

fn put_u16(data: &mut [u8], off: usize, value: u16) {
    data[off..off + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(data: &mut [u8], off: usize, value: u32) {
    data[off..off + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(data: &mut [u8], off: usize, value: u64) {
    data[off..off + 8].copy_from_slice(&value.to_le_bytes());
}

fn assert_corrupt(data: Vec<u8>) {
    match File::from_bytes(data) {
        Err(McfError::Corrupt(_)) => {}
        Err(other) => panic!("expected corrupt error, got {other:?}"),
        Ok(_) => panic!("expected corrupt error, parsed successfully"),
    }
}

#[test]
fn minimal_container_parses() {
    let file = File::from_bytes(minimal_container()).expect("parses");
    assert_eq!(file.header().header_size, HEADER_SIZE as u32);
    assert_eq!(file.sections().len(), 1);
    let section = file.section(SectionType::HF_CONFIG_JSON).expect("section");
    assert_eq!(file.section_data(section).expect("data"), b"abcd");
    assert_eq!(file.read_section(section).expect("copy"), b"abcd");
    assert_eq!(file.read_range(40, 4).expect("range"), b"abcd");
    assert!(file.audio_tokenizer_payload().expect("audio").is_none());
}

#[test]
fn short_files_are_rejected() {
    for len in 0..HEADER_SIZE {
        assert!(File::from_bytes(vec![0u8; len]).is_err());
    }
}

#[test]
fn header_validation() {
    let mut bad_magic = minimal_container();
    bad_magic[0] = b'X';
    assert!(matches!(
        File::from_bytes(bad_magic),
        Err(McfError::InvalidMagic)
    ));

    let mut major = minimal_container();
    put_u16(&mut major, 4, 2);
    assert!(matches!(
        File::from_bytes(major),
        Err(McfError::UnsupportedMajor(2))
    ));

    // The whole fixed header is validated before checking major, so a bad
    // header_size is reported as InvalidMagic rather than UnsupportedMajor.
    let mut zero_header_size = minimal_container();
    put_u32(&mut zero_header_size, 8, 0);
    assert!(matches!(
        File::from_bytes(zero_header_size),
        Err(McfError::InvalidMagic)
    ));

    let mut no_sections = minimal_container();
    put_u32(&mut no_sections, 12, 0);
    assert!(matches!(
        File::from_bytes(no_sections),
        Err(McfError::InvalidMagic)
    ));

    let mut future_minor = minimal_container();
    put_u16(&mut future_minor, 6, mcf::CURRENT_MINOR + 1);
    assert!(matches!(
        File::from_bytes(future_minor),
        Err(McfError::UnsupportedMinor(v)) if v == u32::from(mcf::CURRENT_MINOR + 1)
    ));

    let mut supported_minor = minimal_container();
    put_u16(&mut supported_minor, 6, mcf::CURRENT_MINOR);
    assert!(File::from_bytes(supported_minor).is_ok());

    let mut wrong_size = minimal_container();
    put_u64(&mut wrong_size, 24, 71);
    assert_corrupt(wrong_size);

    let mut huge_header = minimal_container();
    put_u32(&mut huge_header, 8, 1000);
    assert_corrupt(huge_header);
}

#[test]
fn directory_validation() {
    let mut before_header = minimal_container();
    put_u64(&mut before_header, 16, 32);
    assert_corrupt(before_header);

    let mut past_end = minimal_container();
    put_u64(&mut past_end, 16, 64);
    assert_corrupt(past_end);

    let mut overflow = minimal_container();
    put_u64(&mut overflow, 16, u64::MAX - 4);
    assert_corrupt(overflow);

    let mut too_many = minimal_container();
    put_u32(&mut too_many, 12, 2);
    assert_corrupt(too_many);

    let mut count_overflow = minimal_container();
    put_u32(&mut count_overflow, 12, u32::MAX);
    assert_corrupt(count_overflow);
}

#[test]
fn section_validation() {
    let mut size_out_of_range = minimal_container();
    put_u64(&mut size_out_of_range, 64, 1000);
    assert_corrupt(size_out_of_range);

    let mut end_overflow = minimal_container();
    put_u64(&mut end_overflow, 56, u64::MAX);
    put_u64(&mut end_overflow, 64, 2);
    assert_corrupt(end_overflow);

    let mut overlaps_header = minimal_container();
    put_u64(&mut overlaps_header, 56, 8);
    assert_corrupt(overlaps_header);

    let mut overlaps_directory = minimal_container();
    put_u64(&mut overlaps_directory, 56, 48);
    assert_corrupt(overlaps_directory);

    let mut unaligned = minimal_container();
    put_u64(&mut unaligned, 56, 44);
    assert_corrupt(unaligned);
}

#[test]
fn unknown_sections_are_tolerated() {
    let mut data = minimal_container();
    put_u32(&mut data, 48, 0x9999);
    let file = File::from_bytes(data).expect("unknown section tolerated");
    let section = file.section(SectionType(0x9999)).expect("preserved");
    assert_eq!(file.read_section(section).expect("readable"), b"abcd");
    assert_eq!(section.ty.known_name(), None);
    assert_eq!(section.ty.to_string(), "0x9999");
}

#[test]
fn overlapping_sections_are_rejected() {
    let mut data = vec![0u8; 96];
    data[0..4].copy_from_slice(b"MCF\0");
    put_u16(&mut data, 4, 1);
    put_u16(&mut data, 6, 2);
    put_u32(&mut data, 8, 40);
    put_u32(&mut data, 12, 2);
    put_u64(&mut data, 16, 48);
    put_u64(&mut data, 24, 96);
    for (index, kind) in [0x0100u32, 0x0101u32].iter().enumerate() {
        let base = 48 + index * SECTION_SIZE;
        put_u32(&mut data, base, *kind);
        put_u32(&mut data, base + 4, 1);
        put_u64(&mut data, base + 8, 40);
        put_u64(&mut data, base + 16, 4);
    }
    assert_corrupt(data);
}

#[test]
fn zero_length_sections_are_accepted() {
    let mut writer = Writer::new(Cursor::new(Vec::new())).expect("writer");
    writer
        .write_section(SectionType::VOCAB_JSON, 1, &[])
        .expect("write empty");
    writer.finalise().expect("finalise");
    let file = File::from_bytes(writer.into_inner().into_inner()).expect("parses");
    let section = file.section(SectionType::VOCAB_JSON).expect("section");
    assert_eq!(section.size, 0);
    assert_eq!(file.read_section(section).expect("readable"), b"");
}

#[test]
fn writer_aligns_sections_to_eight_bytes() {
    let mut writer = Writer::new(Cursor::new(Vec::new())).expect("writer");
    writer
        .write_section(SectionType::VOCAB_JSON, 1, b"x")
        .expect("first");
    writer
        .write_section(SectionType::MERGES_TXT, 1, b"abc")
        .expect("second");
    writer.finalise().expect("finalise");
    let bytes = writer.into_inner().into_inner();
    let file = File::from_bytes(bytes).expect("parses");
    let first = file.section(SectionType::VOCAB_JSON).expect("first");
    let second = file.section(SectionType::MERGES_TXT).expect("second");
    assert_eq!(first.offset, 40);
    assert_eq!(second.offset, 48);
    assert_eq!(second.offset % 8, 0);
}

#[test]
fn writer_rejects_duplicate_sections() {
    let mut writer = Writer::new(Cursor::new(Vec::new())).expect("writer");
    writer
        .write_section(SectionType::VOCAB_JSON, 1, b"a")
        .expect("first");
    assert!(
        writer
            .write_section(SectionType::VOCAB_JSON, 1, b"b")
            .is_err()
    );
    writer.finalise().expect("finalise");
}

#[test]
fn unfinished_section_blocks_finalise() {
    let mut writer = Writer::new(Cursor::new(Vec::new())).expect("writer");
    {
        let mut section = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("begin");
        section.write_all(b"m").expect("write");
        // Dropped without end, leaving the writer in an unfinished state.
    }
    assert!(writer.finalise().is_err());
    assert!(
        writer
            .write_section(SectionType::MODEL_INFO, 1, b"x")
            .is_err()
    );
}

#[test]
fn writer_sorts_directory_by_type() {
    let mut writer = Writer::new(Cursor::new(Vec::new())).expect("writer");
    writer
        .write_section(SectionType::TENSOR_DATA, 1, b"data")
        .expect("data");
    writer
        .write_section(SectionType::MODEL_INFO, 1, b"info")
        .expect("info");
    writer.finalise().expect("finalise");
    let file = File::from_bytes(writer.into_inner().into_inner()).expect("parses");
    let types: Vec<u32> = file.sections().iter().map(|s| s.ty.0).collect();
    assert_eq!(types, vec![1, 4]);
}

#[test]
fn file_backed_reader_matches_memory_reader() {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "mcf-reader-test-{}-{}.mcf",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));

    let mut writer = Writer::new(std::fs::File::create(&path).expect("create")).expect("writer");
    writer
        .write_section(SectionType::HF_CONFIG_JSON, 1, b"{\"model_type\":\"x\"}")
        .expect("write");
    writer.finalise().expect("finalise");

    let memory = File::from_bytes(std::fs::read(&path).expect("read")).expect("memory parse");
    let file = File::open(&path).expect("file parse");
    assert_eq!(file.header(), memory.header());
    assert_eq!(file.sections(), memory.sections());
    assert_eq!(file.len(), memory.len());
    assert!(file.data().is_none());
    let section = file.section(SectionType::HF_CONFIG_JSON).expect("section");
    assert!(file.section_data(section).is_err());
    assert_eq!(
        file.read_section(section).expect("read"),
        b"{\"model_type\":\"x\"}"
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn unaligned_section_dir_offset_is_rejected_for_bytes_and_file() {
    // 72-byte container: header 0..40, section payload 40..44, and a 24-byte
    // directory placed at offset 44..68 (in-bounds and non-overlapping, but not
    // 8-byte aligned).
    let mut unaligned = vec![0u8; 72];
    unaligned[0..4].copy_from_slice(b"MCF\0");
    put_u16(&mut unaligned, 4, 1);
    put_u16(&mut unaligned, 6, 2);
    put_u32(&mut unaligned, 8, 40);
    put_u32(&mut unaligned, 12, 1);
    put_u64(&mut unaligned, 16, 44);
    put_u64(&mut unaligned, 24, 72);
    put_u64(&mut unaligned, 32, 0);
    unaligned[40..44].copy_from_slice(b"abcd");
    put_u32(&mut unaligned, 44, SectionType::HF_CONFIG_JSON.0);
    put_u32(&mut unaligned, 48, 1);
    put_u64(&mut unaligned, 52, 40);
    put_u64(&mut unaligned, 60, 4);

    let err = File::from_bytes(unaligned.clone())
        .err()
        .expect("unaligned directory rejected by from_bytes");
    assert!(
        matches!(err, McfError::Corrupt(msg) if msg.contains("aligned")),
        "{err}"
    );

    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "mcf-unaligned-dir-{}-{}.mcf",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, &unaligned).expect("write unaligned");
    let std_file = std::fs::File::open(&path).expect("open");
    let err = File::from_std_file(std_file)
        .err()
        .expect("unaligned directory rejected by from_std_file");
    assert!(
        matches!(err, McfError::Corrupt(msg) if msg.contains("aligned")),
        "{err}"
    );
    let err = File::map(&path)
        .err()
        .expect("unaligned directory rejected by map");
    assert!(
        matches!(err, McfError::Corrupt(msg) if msg.contains("aligned")),
        "{err}"
    );

    // Discrimination: the same layout with the directory aligned at offset 48
    // opens cleanly through both paths.
    std::fs::write(&path, minimal_container()).expect("write aligned");
    let std_file = std::fs::File::open(&path).expect("open aligned");
    assert!(File::from_std_file(std_file).is_ok());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn section_data_checks_bounds() {
    let file = File::from_bytes(minimal_container()).expect("parses");
    let bogus = Section {
        ty: SectionType::VOCAB_JSON,
        version: 1,
        offset: u64::MAX - 1,
        size: 10,
    };
    assert!(file.section_data(&bogus).is_err());
    assert!(file.read_section(&bogus).is_err());
    let huge = Section {
        ty: SectionType::VOCAB_JSON,
        version: 1,
        offset: 40,
        size: u64::MAX / 2,
    };
    assert!(matches!(
        file.read_section(&huge),
        Err(McfError::Corrupt(_))
    ));
    assert!(file.read_range(u64::MAX, 1).is_err());
    assert!(file.read_range(70, 10).is_err());
}

#[test]
fn streamed_section_padding_is_counted_in_size() {
    let mut writer = Writer::new(Cursor::new(Vec::new())).expect("writer");
    {
        let mut section = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("begin");
        section.write_all(b"a").expect("write");
        section.align(64).expect("align");
        assert_eq!(section.bytes_written().expect("bytes"), 24);
        section.end().expect("end");
    }
    writer.finalise().expect("finalise");
    let file = File::from_bytes(writer.into_inner().into_inner()).expect("parses");
    let section = file.section(SectionType::TENSOR_DATA).expect("section");
    assert_eq!(section.size, 24);
}

#[test]
fn section_writer_truncate_rolls_back() {
    let mut writer = Writer::new(Cursor::new(Vec::new())).expect("writer");
    {
        let mut section = writer
            .begin_section(SectionType::TENSOR_DATA, 1)
            .expect("begin");
        let start = section.current_abs_offset().expect("offset");
        section.write_all(b"garbage").expect("write");
        section.truncate_abs(start).expect("truncate");
        section.write_all(b"ok").expect("write");
        section.end().expect("end");
    }
    writer.finalise().expect("finalise");
    let file = File::from_bytes(writer.into_inner().into_inner()).expect("parses");
    let section = file.section(SectionType::TENSOR_DATA).expect("section");
    assert_eq!(file.read_section(section).expect("read"), b"ok");
}
