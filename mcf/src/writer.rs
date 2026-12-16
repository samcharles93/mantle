//! Streaming MCF writer.
//!
//! The writer reserves the fixed header up front, writes sections at 8-byte
//! aligned offsets, then writes the section directory and patches the header
//! during [`Writer::finalise`]. Section types may be written in any order and
//! are sorted by type in the directory.

use std::collections::HashSet;
use std::io::{self, Cursor, Read, Seek, SeekFrom, Write};

use crate::error::{McfError, Result};
use crate::header::{CURRENT_MAJOR, CURRENT_MINOR, HEADER_SIZE, Header, MAGIC};
use crate::reader::SECTION_ALIGN;
use crate::section::{Section, SectionType};

const PAD_CHUNK: usize = 4096;

/// Target of a [`Writer`]: a writable, seekable destination that can be
/// truncated to a length.
pub trait WriteTarget: Write + Seek {
    fn truncate_to(&mut self, len: u64) -> io::Result<()>;
    /// Flush to stable storage where the target supports it.
    fn sync_all(&mut self) -> io::Result<()> {
        self.flush()
    }
}

impl WriteTarget for std::fs::File {
    fn truncate_to(&mut self, len: u64) -> io::Result<()> {
        self.set_len(len)
    }

    fn sync_all(&mut self) -> io::Result<()> {
        std::fs::File::sync_all(self)
    }
}

impl WriteTarget for Cursor<Vec<u8>> {
    fn truncate_to(&mut self, len: u64) -> io::Result<()> {
        let len = usize::try_from(len).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "truncate length too large")
        })?;
        let position = self.position();
        self.get_mut().truncate(len);
        if position > len as u64 {
            self.set_position(len as u64);
        }
        Ok(())
    }
}

/// Streaming MCF writer.
pub struct Writer<W: WriteTarget> {
    target: W,
    sections: Vec<Section>,
    seen: HashSet<SectionType>,
    open: bool,
    closed: bool,
    flags: u64,
    /// Header minor version; raised only for features the file actually uses.
    minor: u16,
}

impl<W: WriteTarget> Writer<W> {
    /// Truncates the target, reserves the fixed header and aligns the first
    /// section start.
    pub fn new(mut target: W) -> Result<Self> {
        target.truncate_to(0)?;
        target.seek(SeekFrom::Start(0))?;
        let mut writer = Self {
            target,
            sections: Vec::new(),
            seen: HashSet::new(),
            open: false,
            closed: false,
            flags: 0,
            minor: CURRENT_MINOR,
        };
        writer.write_zeros(HEADER_SIZE as u64)?;
        writer.align_to(SECTION_ALIGN)?;
        Ok(writer)
    }

    /// Writes a complete section payload and records it in the directory.
    pub fn write_section(&mut self, ty: SectionType, version: u32, data: &[u8]) -> Result<()> {
        self.check_writable(ty)?;
        self.align_to(SECTION_ALIGN)?;
        let offset = self.target.stream_position()?;
        self.target.write_all(data)?;
        self.record(ty, version, offset, data.len() as u64);
        Ok(())
    }

    /// Copies a section payload from a reader without buffering it all.
    pub fn write_section_from_reader<R: Read>(
        &mut self,
        ty: SectionType,
        version: u32,
        reader: &mut R,
    ) -> Result<u64> {
        self.check_writable(ty)?;
        self.align_to(SECTION_ALIGN)?;
        let offset = self.target.stream_position()?;
        let written = io::copy(reader, &mut self.target)?;
        self.record(ty, version, offset, written);
        Ok(written)
    }

    /// Raises the header minor version, never lowering it. Callers set this
    /// only when the file uses a feature introduced in that version, so files
    /// that do not stay byte-identical to older writers.
    pub fn require_minor(&mut self, minor: u16) -> Result<()> {
        if self.closed {
            return Err(McfError::InvalidInput("mcf: writer already finalised"));
        }
        self.minor = self.minor.max(minor);
        Ok(())
    }

    /// ORs flags into the file header.
    pub fn add_flags(&mut self, flags: u64) -> Result<()> {
        if self.closed {
            return Err(McfError::InvalidInput("mcf: writer already finalised"));
        }
        self.flags |= flags;
        Ok(())
    }

    /// Begins streaming one section. The returned writer must be ended before
    /// any other section can be written.
    pub fn begin_section(&mut self, ty: SectionType, version: u32) -> Result<SectionWriter<'_, W>> {
        self.check_writable(ty)?;
        self.align_to(SECTION_ALIGN)?;
        let start = self.target.stream_position()?;
        self.open = true;
        self.seen.insert(ty);
        Ok(SectionWriter {
            writer: self,
            ty,
            version,
            start,
            ended: false,
        })
    }

    /// Writes the directory, truncates to the final size and patches the
    /// header. The writer must not be used afterwards.
    pub fn finalise(&mut self) -> Result<()> {
        if self.closed {
            return Err(McfError::InvalidInput("mcf: writer already finalised"));
        }
        if self.open {
            return Err(McfError::InvalidInput("mcf: section write in progress"));
        }
        if self.sections.is_empty() {
            return Err(McfError::InvalidInput(
                "mcf: cannot finalise with no sections",
            ));
        }
        self.closed = true;

        self.sections.sort_by_key(|section| section.ty.0);
        self.align_to(SECTION_ALIGN)?;
        let section_dir_offset = self.target.stream_position()?;

        for section in &self.sections {
            self.target.write_all(&section.encode())?;
        }

        let file_size = self.target.stream_position()?;
        self.target.truncate_to(file_size)?;

        let section_count = u32::try_from(self.sections.len())
            .map_err(|_| McfError::InvalidInput("mcf: too many sections"))?;
        let header = Header {
            magic: MAGIC,
            major: CURRENT_MAJOR,
            minor: self.minor,
            header_size: HEADER_SIZE as u32,
            section_count,
            section_dir_offset,
            file_size,
            flags: self.flags,
        };

        self.target.seek(SeekFrom::Start(0))?;
        self.target.write_all(&header.encode())?;
        self.target.sync_all()?;
        Ok(())
    }

    /// Sections recorded so far (in write order).
    pub fn sections(&self) -> &[Section] {
        &self.sections
    }

    /// Header flags accumulated so far.
    pub fn flags(&self) -> u64 {
        self.flags
    }

    /// Header minor version that [`Self::finalise`] will write.
    pub fn minor(&self) -> u16 {
        self.minor
    }

    /// Unwraps the target. Only meaningful for in-memory targets.
    pub fn into_inner(self) -> W {
        self.target
    }

    fn check_writable(&self, ty: SectionType) -> Result<()> {
        if self.closed {
            return Err(McfError::InvalidInput("mcf: writer already finalised"));
        }
        if self.open {
            return Err(McfError::InvalidInput("mcf: section write in progress"));
        }
        if self.seen.contains(&ty) {
            return Err(McfError::InvalidInput("mcf: duplicate section type"));
        }
        Ok(())
    }

    fn record(&mut self, ty: SectionType, version: u32, offset: u64, size: u64) {
        self.sections.push(Section {
            ty,
            version,
            offset,
            size,
        });
        self.seen.insert(ty);
    }

    fn align_to(&mut self, alignment: u64) -> Result<()> {
        if alignment <= 1 {
            return Ok(());
        }
        let position = self.target.stream_position()?;
        let remainder = position % alignment;
        if remainder == 0 {
            return Ok(());
        }
        self.write_zeros(alignment - remainder)
    }

    fn write_zeros(&mut self, mut count: u64) -> Result<()> {
        let zeros = [0u8; PAD_CHUNK];
        while count > 0 {
            let chunk = count.min(PAD_CHUNK as u64) as usize;
            self.target.write_all(&zeros[..chunk])?;
            count -= chunk as u64;
        }
        Ok(())
    }
}

/// A section being streamed directly to the target.
pub struct SectionWriter<'a, W: WriteTarget> {
    writer: &'a mut Writer<W>,
    ty: SectionType,
    version: u32,
    start: u64,
    ended: bool,
}

impl<W: WriteTarget> SectionWriter<'_, W> {
    /// Current absolute file offset.
    pub fn current_abs_offset(&mut self) -> Result<u64> {
        self.check_active()?;
        Ok(self.writer.target.stream_position()?)
    }

    /// Bytes written in this section so far, including alignment padding.
    pub fn bytes_written(&mut self) -> Result<u64> {
        self.check_active()?;
        let position = self.writer.target.stream_position()?;
        if position < self.start {
            return Err(McfError::InvalidInput("mcf: invalid file position"));
        }
        Ok(position - self.start)
    }

    /// Truncates back to an absolute offset and seeks there. Intended for
    /// pack-time rollback (for example deduplication).
    pub fn truncate_abs(&mut self, absolute: u64) -> Result<()> {
        self.check_active()?;
        if absolute < self.start {
            return Err(McfError::InvalidInput("mcf: truncate before section start"));
        }
        let position = self.writer.target.stream_position()?;
        if absolute > position {
            return Err(McfError::InvalidInput(
                "mcf: truncate past current position",
            ));
        }
        self.writer.target.truncate_to(absolute)?;
        self.writer.target.seek(SeekFrom::Start(absolute))?;
        Ok(())
    }

    /// Writes zero padding until the target position is aligned to `n`.
    pub fn align(&mut self, alignment: u64) -> Result<()> {
        self.check_active()?;
        self.writer.align_to(alignment)
    }

    /// Streams bytes into the section.
    pub fn write_all(&mut self, data: &[u8]) -> Result<()> {
        self.check_active()?;
        self.writer.target.write_all(data)?;
        Ok(())
    }

    /// Finalises the section and records it in the directory.
    pub fn end(mut self) -> Result<()> {
        self.check_active()?;
        let position = self.writer.target.stream_position()?;
        if position < self.start {
            return Err(McfError::InvalidInput("mcf: invalid file position"));
        }
        let section = Section {
            ty: self.ty,
            version: self.version,
            offset: self.start,
            size: position - self.start,
        };
        self.writer.sections.push(section);
        self.writer.open = false;
        self.ended = true;
        Ok(())
    }

    fn check_active(&self) -> Result<()> {
        if self.ended {
            return Err(McfError::InvalidInput("mcf: section writer ended"));
        }
        if !self.writer.open {
            return Err(McfError::InvalidInput("mcf: section writer not active"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finalise_rejects_zero_section_container() {
        let mut writer = Writer::new(Cursor::new(Vec::new())).expect("writer");
        let err = writer.finalise().expect_err("0-section finalise must fail");
        assert!(err.to_string().contains("no sections"), "{err}");

        // Writer remains usable after the rejected finalise call.
        writer
            .write_section(SectionType::HF_CONFIG_JSON, 1, b"{}")
            .expect("write section");
        writer.finalise().expect("finalise with one section");
        let parsed = crate::File::from_bytes(writer.into_inner().into_inner()).expect("valid mcf");
        assert_eq!(parsed.sections().len(), 1);
    }
}
