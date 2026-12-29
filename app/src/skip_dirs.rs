//! Directory names skipped when walking a workspace tree.

/// VCS metadata, build output, dependency caches, and virtualenv directories
/// skipped by default in `find`, the fallback `grep` walker, and the
/// prompt-lookup workspace index.
pub const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    "vendor",
    "out",
    "__pycache__",
];

/// True when `name` is one of [`SKIP_DIRS`].
pub fn is_skipped_dir(name: &str) -> bool {
    SKIP_DIRS.contains(&name)
}
