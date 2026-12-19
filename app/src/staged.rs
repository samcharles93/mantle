//! Output files written under a temporary name beside the destination and
//! renamed into place only once complete.
//!
//! A failed or interrupted `pack` or `quantize` would otherwise leave a
//! truncated container under the real name, and writing over the input
//! would truncate the file still being read.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// The temporary half of an output file. Dropping it without
/// [`Self::commit`] removes the temporary file.
pub(crate) struct StagedOutput {
    temp: PathBuf,
    dest: PathBuf,
    committed: bool,
}

impl StagedOutput {
    /// Creates `.<name>.partial-<pid>` in the destination's directory, so the
    /// final rename stays on one filesystem.
    pub(crate) fn create(dest: &Path) -> io::Result<(Self, fs::File)> {
        let name = dest.file_name().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("output path {} has no filename", dest.display()),
            )
        })?;
        let temp = dest.with_file_name(format!(
            ".{}.partial-{}",
            name.to_string_lossy(),
            std::process::id()
        ));
        let file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&temp)?;
        Ok((
            Self {
                temp,
                dest: dest.to_path_buf(),
                committed: false,
            },
            file,
        ))
    }

    /// The temporary file, for re-reading what has been written so far.
    pub(crate) fn path(&self) -> &Path {
        &self.temp
    }

    /// Moves the finished file to the destination, replacing any file there.
    pub(crate) fn commit(self) -> io::Result<()> {
        let dest = self.dest.clone();
        self.commit_to(&dest)
    }

    /// Moves the finished file to `dest`, replacing any file there.
    pub(crate) fn commit_to(mut self, dest: &Path) -> io::Result<()> {
        if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::rename(&self.temp, dest)?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for StagedOutput {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.temp);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("mantle-staged-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    fn entries(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(dir)
            .expect("read_dir")
            .map(|entry| {
                entry
                    .expect("entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        names.sort();
        names
    }

    #[test]
    fn commit_replaces_the_destination_and_drop_leaves_it_alone() {
        let dir = scratch("commit");
        let dest = dir.join("model.mcf");
        fs::write(&dest, b"old").expect("seed");

        let (staged, mut file) = StagedOutput::create(&dest).expect("create");
        file.write_all(b"new").expect("write");
        assert_eq!(
            fs::read(&dest).expect("read"),
            b"old",
            "visible before commit"
        );
        drop(file);
        staged.commit().expect("commit");
        assert_eq!(fs::read(&dest).expect("read"), b"new");
        assert_eq!(entries(&dir), ["model.mcf"]);

        let (staged, mut file) = StagedOutput::create(&dest).expect("create");
        file.write_all(b"half").expect("write");
        drop(staged);
        assert_eq!(
            fs::read(&dest).expect("read"),
            b"new",
            "failed run kept out"
        );
        assert_eq!(entries(&dir), ["model.mcf"], "temporary file removed");
        fs::remove_dir_all(&dir).ok();
    }
}
