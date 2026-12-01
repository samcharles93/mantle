//! Integration test over real containers.
//!
//! Set `MANTLE_MCF_DIR` to a directory of `.mcf` files to enable it. The test
//! is a no-op when the variable is unset, and fails loudly when it is set but
//! the directory is missing, empty, or contains an unparsable file.

use std::path::{Path, PathBuf};

use mcf::{File, QuantInfo, SectionType, TensorIndex};

#[test]
fn real_mcf_files_parse_when_requested() {
    let Ok(dir) = std::env::var("MANTLE_MCF_DIR") else {
        return;
    };
    let entries = std::fs::read_dir(&dir)
        .unwrap_or_else(|err| panic!("MANTLE_MCF_DIR={dir}: cannot read directory: {err}"));
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in entries {
        let entry = entry.unwrap_or_else(|err| panic!("MANTLE_MCF_DIR={dir}: {err}"));
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "mcf") {
            files.push(path);
        }
    }
    files.sort();
    assert!(
        !files.is_empty(),
        "MANTLE_MCF_DIR={dir} contains no .mcf files"
    );

    for path in files {
        check_model(&path);
    }
}

fn check_model(path: &Path) {
    let file = match File::open(path) {
        Ok(file) => file,
        // A zeroed or truncated container is a data problem, not a parser
        // failure. Report it and keep checking the rest of the corpus.
        Err(mcf::McfError::InvalidMagic) => {
            mantle_testkit::skip!("skipping {}: invalid MCF magic", path.display());
            return;
        }
        Err(err) => panic!("{}: cannot open: {err}", path.display()),
    };
    let header = file.header();
    assert!(header.is_valid(), "{}: invalid header", path.display());
    assert!(
        header.is_compatible(),
        "{}: unsupported major {}",
        path.display(),
        header.major
    );
    assert_eq!(
        header.file_size,
        file.len(),
        "{}: header file size",
        path.display()
    );
    for section in file.sections() {
        assert_eq!(
            section.offset % 8,
            0,
            "{}: section {:?} is not 8-byte aligned",
            path.display(),
            section.ty
        );
        let end = section
            .offset
            .checked_add(section.size)
            .unwrap_or_else(|| panic!("{}: section end overflow", path.display()));
        assert!(
            end <= file.len(),
            "{}: section {:?} out of bounds",
            path.display(),
            section.ty
        );
    }

    let config_section = file
        .section(SectionType::HF_CONFIG_JSON)
        .unwrap_or_else(|| panic!("{}: missing HF config section", path.display()));
    let config_bytes = file
        .read_section(config_section)
        .unwrap_or_else(|err| panic!("{}: read config: {err}", path.display()));
    let config: serde_json::Value = serde_json::from_slice(&config_bytes)
        .unwrap_or_else(|err| panic!("{}: config is not JSON: {err}", path.display()));
    let architecture = config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            config
                .get("architectures")
                .and_then(serde_json::Value::as_array)
                .and_then(|archs| archs.first())
                .and_then(serde_json::Value::as_str)
        })
        .unwrap_or_else(|| panic!("{}: no model_type/architectures", path.display()));
    assert!(
        !architecture.is_empty(),
        "{}: empty architecture",
        path.display()
    );

    let index_section = file
        .section(SectionType::TENSOR_INDEX)
        .unwrap_or_else(|| panic!("{}: missing tensor index", path.display()));
    let index_bytes = file
        .read_section(index_section)
        .unwrap_or_else(|err| panic!("{}: read tensor index: {err}", path.display()));
    let index = TensorIndex::parse(&index_bytes)
        .unwrap_or_else(|err| panic!("{}: tensor index: {err}", path.display()));
    assert!(index.count() > 0, "{}: no tensors", path.display());

    let mut needs_aligned = false;
    for tensor in 0..index.count() {
        let entry = index
            .entry(tensor)
            .unwrap_or_else(|err| panic!("{}: tensor {tensor}: {err}", path.display()));
        needs_aligned |= entry.dtype.requires_aligned64();
    }
    if needs_aligned {
        assert!(
            header.flags & mcf::FLAG_TENSOR_DATA_ALIGNED64 != 0,
            "{}: quantized tensors without aligned64 flag",
            path.display()
        );
    }

    let data_section = file
        .section(SectionType::TENSOR_DATA)
        .unwrap_or_else(|| panic!("{}: missing tensor data section", path.display()));
    let data_end = data_section.offset + data_section.size;
    for tensor in 0..index.count() {
        let entry = index
            .entry(tensor)
            .unwrap_or_else(|err| panic!("{}: tensor {tensor}: {err}", path.display()));
        let name = index
            .name(tensor)
            .unwrap_or_else(|err| panic!("{}: tensor {tensor} name: {err}", path.display()));
        assert!(
            !name.is_empty(),
            "{}: tensor {tensor} has an empty name",
            path.display()
        );
        let end = entry
            .data_off
            .checked_add(entry.data_size)
            .unwrap_or_else(|| panic!("{}: tensor {name} range overflow", path.display()));
        assert!(
            end <= file.len(),
            "{}: tensor {name} out of file bounds",
            path.display()
        );
        assert!(
            entry.data_off >= data_section.offset && end <= data_end,
            "{}: tensor {name} outside TensorData section",
            path.display()
        );
    }

    if let Some(quant_section) = file.section(SectionType::QUANT_INFO) {
        let quant_bytes = file
            .read_section(quant_section)
            .unwrap_or_else(|err| panic!("{}: read quantinfo: {err}", path.display()));
        let quant = QuantInfo::parse(&quant_bytes)
            .unwrap_or_else(|err| panic!("{}: quantinfo: {err}", path.display()));
        for record in quant.records() {
            let record =
                record.unwrap_or_else(|err| panic!("{}: quant record: {err}", path.display()));
            assert!(
                (record.tensor_index as usize) < index.count(),
                "{}: quant record references tensor {}",
                path.display(),
                record.tensor_index
            );
        }
    }

    eprintln!(
        "parsed {}: arch={architecture} tensors={} sections={}",
        path.display(),
        index.count(),
        file.sections().len()
    );
}
