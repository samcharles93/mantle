//! MCF container reader.
//!
//! The reader validates the fixed header and section directory eagerly, and
//! reads section payloads on demand. Opening a file does **not** load tensor
//! data into memory, so multi-gigabyte containers can be inspected cheaply.
//! `File::from_bytes` keeps the whole container in memory and can hand out
//! borrowed section slices; `File::map` and `File::map_file` borrow directly
//! from a read-only memory map; `File::open` is file-backed and copies each
//! requested section.

use std::collections::HashSet;
use std::fs::File as StdFile;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use crate::audio_tokenizer::{
    AUDIO_TOKENIZER_VERSION, AudioTokenizerPayload, decode_audio_tokenizer_section,
};
use crate::error::{McfError, Result};
use crate::header::{HEADER_SIZE, Header};
use crate::section::{SECTION_SIZE, Section, SectionType};

/// Section starts must be aligned to this many bytes.
pub const SECTION_ALIGN: u64 = 8;

/// Maximum number of section directory entries accepted by the reader.
pub const MAX_SECTION_COUNT: u32 = 4_096;

/// Default maximum payload bytes when reading metadata sections into memory.
pub fn section_size_limit(ty: SectionType) -> Option<u64> {
    match ty {
        SectionType::HF_CONFIG_JSON
        | SectionType::HF_GENERATION_CONFIG_JSON
        | SectionType::PROCESSOR_CONFIG_JSON
        | SectionType::MODEL_INFO
        | SectionType::SPLIT_MANIFEST => Some(16 << 20),
        SectionType::TOKENIZER_CONFIG_JSON => Some(8 << 20),
        SectionType::TOKENIZER_JSON
        | SectionType::VOCAB_JSON
        | SectionType::MERGES_TXT
        | SectionType::TIKTOKEN_MODEL
        | SectionType::TEKKEN_JSON => Some(128 << 20),
        SectionType::QUANT_INFO | SectionType::AUX_DATA => Some(64 << 20),
        SectionType::TENSOR_INDEX => Some(256 << 20),
        SectionType::AUDIO_TOKENIZER => Some(2 << 30),
        _ => None,
    }
}

enum Backing {
    Memory(Vec<u8>),
    Mmap(Arc<Mmap>),
    Handle(StdFile),
}

/// A validated MCF container.
pub struct File {
    backing: Backing,
    len: u64,
    header: Header,
    sections: Vec<Section>,
}

impl File {
    /// Opens and validates an MCF file without mapping or loading its payloads.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = StdFile::open(path).map_err(|err| {
            McfError::Io(std::io::Error::new(
                err.kind(),
                format!("{}: {err}", path.display()),
            ))
        })?;
        Self::from_std_file(file)
    }

    /// Validates an already-opened file handle without memory-mapping it.
    pub fn from_std_file(file: StdFile) -> Result<Self> {
        let len = file.metadata()?.len();
        if len < HEADER_SIZE as u64 {
            return Err(McfError::Corrupt("file shorter than fixed header"));
        }

        let mut header_bytes = [0u8; HEADER_SIZE];
        read_exact_at_file(&file, 0, &mut header_bytes)?;
        let header = Header::decode(&header_bytes)
            .ok_or(McfError::Corrupt("file shorter than fixed header"))?;
        header.validate(len)?;

        let (dir_start, dir_end) = directory_range(&header, len)?;
        let dir_size = dir_end - dir_start;
        let dir_len = usize::try_from(dir_size)
            .map_err(|_| McfError::Corrupt("section directory too large for this platform"))?;
        let mut dir = vec![0u8; dir_len];
        read_exact_at_file(&file, dir_start, &mut dir)?;
        let sections = decode_directory(&dir, header.section_count)?;
        validate_sections(&sections, &header, len, dir_start, dir_end)?;

        Ok(Self {
            backing: Backing::Handle(file),
            len,
            header,
            sections,
        })
    }

    /// Validates an in-memory container. Section payloads remain borrowed from
    /// `data`, which this type owns.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self> {
        let (len, header, sections) = parse(&data)?;
        Ok(Self {
            backing: Backing::Memory(data),
            len,
            header,
            sections,
        })
    }

    /// Opens a container through a read-only memory map.
    ///
    /// Section and tensor payloads are then borrowed directly from the mapping,
    /// so multi-gigabyte weights can be read without copying. The mapping is
    /// treated as immutable: modifying the container while it is mapped is
    /// undefined behaviour.
    pub fn map(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = StdFile::open(path).map_err(|err| {
            McfError::Io(std::io::Error::new(
                err.kind(),
                format!("{}: {err}", path.display()),
            ))
        })?;
        Self::map_file(&file).map_err(|err| match err {
            McfError::Io(io_err) => McfError::Io(std::io::Error::new(
                io_err.kind(),
                format!("{}: mmap: {io_err}", path.display()),
            )),
            other => other,
        })
    }

    /// Maps an already-opened read-only file handle. Opening once and passing
    /// the descriptor prevents TOCTOU path swaps between validation and load.
    pub fn map_file(file: &StdFile) -> Result<Self> {
        let len = file.metadata()?.len();
        if len < HEADER_SIZE as u64 {
            return Err(McfError::Corrupt("file shorter than fixed header"));
        }
        // SAFETY: the file is opened read-only, the mapping is never written
        // through, and callers are told not to mutate the container.
        let mmap = Arc::new(unsafe { Mmap::map(file) }?);
        let (len, header, sections) = parse(&mmap)?;
        Ok(Self {
            backing: Backing::Mmap(mmap),
            len,
            header,
            sections,
        })
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Section directory in file order (the writer stores it sorted by type).
    pub fn sections(&self) -> &[Section] {
        &self.sections
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the first section with the given type.
    pub fn section(&self, ty: SectionType) -> Option<&Section> {
        self.sections.iter().find(|section| section.ty == ty)
    }

    /// Borrowed container bytes, available for `from_bytes`, `map`, and
    /// `map_file` containers (`None` for file-backed containers opened with
    /// `open` or `from_std_file`).
    pub fn data(&self) -> Option<&[u8]> {
        match &self.backing {
            Backing::Memory(data) => Some(data),
            Backing::Mmap(map) => Some(&map[..]),
            Backing::Handle(_) => None,
        }
    }

    /// The shared read-only mapping, when this container was opened with
    /// [`File::map`] or [`File::map_file`]. Cloning the `Arc` keeps the mapping
    /// alive independently of the `File`, which is what lets weight views
    /// outlive the reader.
    pub fn mapped(&self) -> Option<Arc<Mmap>> {
        match &self.backing {
            Backing::Mmap(map) => Some(Arc::clone(map)),
            _ => None,
        }
    }

    /// Borrowed section payload. Returns an error for file-backed containers,
    /// because the bytes are not resident; use [`File::read_section`] instead.
    pub fn section_data(&self, section: &Section) -> Result<&[u8]> {
        match &self.backing {
            Backing::Memory(data) => {
                let (start, end) = self.section_range(section)?;
                data.get(start..end)
                    .ok_or(McfError::Corrupt("section out of bounds"))
            }
            Backing::Mmap(map) => {
                let (start, end) = self.section_range(section)?;
                map.get(start..end)
                    .ok_or(McfError::Corrupt("section out of bounds"))
            }
            Backing::Handle(_) => Err(McfError::Corrupt(
                "section data is not resident for file-backed containers",
            )),
        }
    }

    /// Borrowed section payload, rejecting payloads larger than `max_bytes`.
    pub fn section_data_bounded(&self, section: &Section, max_bytes: u64) -> Result<&[u8]> {
        if section.size > max_bytes {
            return Err(McfError::Corrupt("section exceeds maximum allowed size"));
        }
        self.section_data(section)
    }

    /// Reads a section payload, copying it out of the container.
    pub fn read_section(&self, section: &Section) -> Result<Vec<u8>> {
        self.check_section_bounds(section)?;
        let size = usize::try_from(section.size)
            .map_err(|_| McfError::Corrupt("section too large for this platform"))?;
        let mut out = vec![0u8; size];
        match &self.backing {
            Backing::Memory(data) => {
                let (start, end) = self.section_range(section)?;
                let bytes = data
                    .get(start..end)
                    .ok_or(McfError::Corrupt("section out of bounds"))?;
                out.copy_from_slice(bytes);
                Ok(out)
            }
            Backing::Mmap(map) => {
                let (start, end) = self.section_range(section)?;
                let bytes = map
                    .get(start..end)
                    .ok_or(McfError::Corrupt("section out of bounds"))?;
                out.copy_from_slice(bytes);
                Ok(out)
            }
            Backing::Handle(file) => {
                read_exact_at_file(file, section.offset, &mut out)?;
                Ok(out)
            }
        }
    }

    /// Reads a section payload after enforcing `section.size <= max_bytes`.
    pub fn read_section_bounded(&self, section: &Section, max_bytes: u64) -> Result<Vec<u8>> {
        if section.size > max_bytes {
            return Err(McfError::Corrupt("section exceeds maximum allowed size"));
        }
        self.read_section(section)
    }

    /// Reads a known metadata section using [`section_size_limit`] as its cap.
    /// Returns `Ok(None)` when the section is absent.
    pub fn read_metadata_section(&self, ty: SectionType) -> Result<Option<Vec<u8>>> {
        let Some(section) = self.section(ty) else {
            return Ok(None);
        };
        match section_size_limit(ty) {
            Some(limit) => self.read_section_bounded(section, limit).map(Some),
            None => self.read_section(section).map(Some),
        }
    }

    /// Reads an arbitrary absolute byte range after bounds checking it.
    pub fn read_range(&self, offset: u64, size: u64) -> Result<Vec<u8>> {
        let end = offset
            .checked_add(size)
            .ok_or(McfError::Corrupt("range offset overflow"))?;
        if end > self.len {
            return Err(McfError::Corrupt("range out of bounds"));
        }
        let size = usize::try_from(size)
            .map_err(|_| McfError::Corrupt("range too large for this platform"))?;
        let mut out = vec![0u8; size];
        self.read_range_into(offset, &mut out)?;
        Ok(out)
    }

    /// Reads `buf.len()` bytes at absolute file offset `offset` into `buf`.
    pub fn read_range_into(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or(McfError::Corrupt("range offset overflow"))?;
        if end > self.len {
            return Err(McfError::Corrupt("range out of bounds"));
        }
        match &self.backing {
            Backing::Memory(data) => {
                let start = usize::try_from(offset)
                    .map_err(|_| McfError::Corrupt("range out of bounds"))?;
                let end = start
                    .checked_add(buf.len())
                    .ok_or(McfError::Corrupt("range out of bounds"))?;
                let bytes = data
                    .get(start..end)
                    .ok_or(McfError::Corrupt("range out of bounds"))?;
                buf.copy_from_slice(bytes);
                Ok(())
            }
            Backing::Mmap(map) => {
                let start = usize::try_from(offset)
                    .map_err(|_| McfError::Corrupt("range out of bounds"))?;
                let end = start
                    .checked_add(buf.len())
                    .ok_or(McfError::Corrupt("range out of bounds"))?;
                let bytes = map
                    .get(start..end)
                    .ok_or(McfError::Corrupt("range out of bounds"))?;
                buf.copy_from_slice(bytes);
                Ok(())
            }
            Backing::Handle(file) => read_exact_at_file(file, offset, buf),
        }
    }

    /// Decodes the optional audio tokenizer section (0x0107).
    ///
    /// Returns `None` when the section is absent. A present but malformed
    /// payload is an error. The returned payload is owned because file-backed
    /// sections are read on demand.
    pub fn audio_tokenizer_payload(&self) -> Result<Option<AudioTokenizerPayload>> {
        let Some(data) = self.read_metadata_section(SectionType::AUDIO_TOKENIZER)? else {
            return Ok(None);
        };
        let decoded = decode_audio_tokenizer_section(&data)?;
        // The spec requires the directory version to equal the payload version;
        // a disagreement means one of them was rewritten.
        let directory_version = self
            .section(SectionType::AUDIO_TOKENIZER)
            .map(|section| section.version);
        if directory_version != Some(AUDIO_TOKENIZER_VERSION) {
            return Err(McfError::AudioTokenizer(format!(
                "audio_tokenizer: directory version {directory_version:?} does not match payload version {AUDIO_TOKENIZER_VERSION}"
            )));
        }
        Ok(Some(decoded.to_owned_payload()))
    }

    fn check_section_bounds(&self, section: &Section) -> Result<u64> {
        let end = section
            .offset
            .checked_add(section.size)
            .ok_or(McfError::Corrupt("section offset overflow"))?;
        if end > self.len {
            return Err(McfError::Corrupt("section out of bounds"));
        }
        Ok(end)
    }

    fn section_range(&self, section: &Section) -> Result<(usize, usize)> {
        let end = self.check_section_bounds(section)?;
        let start = usize::try_from(section.offset)
            .map_err(|_| McfError::Corrupt("section out of bounds"))?;
        let end = usize::try_from(end).map_err(|_| McfError::Corrupt("section out of bounds"))?;
        Ok((start, end))
    }
}

#[cfg(unix)]
pub(crate) fn read_exact_at_file(file: &StdFile, offset: u64, buf: &mut [u8]) -> Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)?;
    Ok(())
}

#[cfg(windows)]
pub(crate) fn read_exact_at_file(
    file: &StdFile,
    mut offset: u64,
    mut buf: &mut [u8],
) -> Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(McfError::Io(std::io::ErrorKind::UnexpectedEof.into()));
        }
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

/// Validates a container's header and section directory from borrowed bytes.
fn parse(data: &[u8]) -> Result<(u64, Header, Vec<Section>)> {
    let len = data.len() as u64;
    if data.len() < HEADER_SIZE {
        return Err(McfError::Corrupt("file shorter than fixed header"));
    }
    let header_bytes = data
        .get(0..HEADER_SIZE)
        .ok_or(McfError::Corrupt("file shorter than fixed header"))?;
    let header =
        Header::decode(header_bytes).ok_or(McfError::Corrupt("file shorter than fixed header"))?;
    header.validate(len)?;

    let (dir_start, dir_end) = directory_range(&header, len)?;
    let start = usize::try_from(dir_start)
        .map_err(|_| McfError::Corrupt("section directory out of range"))?;
    let end = usize::try_from(dir_end)
        .map_err(|_| McfError::Corrupt("section directory out of range"))?;
    let dir = data
        .get(start..end)
        .ok_or(McfError::Corrupt("section directory out of bounds"))?;
    let sections = decode_directory(dir, header.section_count)?;
    validate_sections(&sections, &header, len, dir_start, dir_end)?;
    Ok((len, header, sections))
}

fn directory_range(header: &Header, file_len: u64) -> Result<(u64, u64)> {
    if header.section_count > MAX_SECTION_COUNT {
        return Err(McfError::Corrupt("section count exceeds maximum"));
    }
    let dir_size = u64::from(header.section_count)
        .checked_mul(SECTION_SIZE as u64)
        .ok_or(McfError::Corrupt("section directory size overflow"))?;
    let dir_start = header.section_dir_offset;
    if dir_start < u64::from(header.header_size) {
        return Err(McfError::Corrupt("section directory overlaps header"));
    }
    let dir_end = dir_start
        .checked_add(dir_size)
        .ok_or(McfError::Corrupt("section directory offset overflow"))?;
    if dir_end > file_len {
        return Err(McfError::Corrupt("section directory out of bounds"));
    }
    if !dir_start.is_multiple_of(SECTION_ALIGN) {
        return Err(McfError::Corrupt(
            "section directory offset is not 8-byte aligned",
        ));
    }
    Ok((dir_start, dir_end))
}

fn decode_directory(dir: &[u8], section_count: u32) -> Result<Vec<Section>> {
    let count = usize::try_from(section_count)
        .map_err(|_| McfError::Corrupt("too many sections for this platform"))?;
    let mut sections = Vec::with_capacity(count);
    for index in 0..count {
        sections.push(Section::decode_at(dir, index)?);
    }
    Ok(sections)
}

fn validate_sections(
    sections: &[Section],
    header: &Header,
    file_len: u64,
    dir_start: u64,
    dir_end: u64,
) -> Result<()> {
    let mut seen_types = HashSet::with_capacity(sections.len());
    let mut spans: Vec<(u64, u64)> = Vec::with_capacity(sections.len());
    for section in sections {
        if !seen_types.insert(section.ty) {
            return Err(McfError::Corrupt("duplicate section type"));
        }
        if section.size > file_len {
            return Err(McfError::Corrupt("section size out of range"));
        }
        let end = section
            .offset
            .checked_add(section.size)
            .ok_or(McfError::Corrupt("section offset overflow"))?;
        if end > file_len {
            return Err(McfError::Corrupt("section out of bounds"));
        }
        if section.offset < u64::from(header.header_size) {
            return Err(McfError::Corrupt("section overlaps header"));
        }
        if ranges_overlap(section.offset, end, dir_start, dir_end) {
            return Err(McfError::Corrupt("section overlaps section directory"));
        }
        if section.offset % SECTION_ALIGN != 0 {
            return Err(McfError::Corrupt("section offset is not 8-byte aligned"));
        }
        if section.size > 0 {
            spans.push((section.offset, end));
        }
    }
    spans.sort_unstable();
    for pair in spans.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(McfError::Corrupt("sections overlap"));
        }
    }
    Ok(())
}

fn ranges_overlap(a0: u64, a1: u64, b0: u64, b1: u64) -> bool {
    a0 < b1 && b0 < a1
}
