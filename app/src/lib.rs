//! Library half of the `mantle` binary: the parts tested from outside it.

pub mod skip_dirs;
pub mod stops;
pub mod template;
pub mod tools;

/// Build version stamped by `app/build.rs` (for example `v1232` or `dev`).
pub const VERSION: &str = env!("MANTLE_BUILD_VERSION");

/// Short git commit stamped by `app/build.rs`, when available.
pub const COMMIT: Option<&str> = match option_env!("MANTLE_BUILD_COMMIT") {
    Some(s) if !s.is_empty() => Some(s),
    _ => None,
};

/// Rust target triple stamped by `app/build.rs` (for example `x86_64-unknown-linux-gnu`).
pub const TARGET: &str = env!("MANTLE_BUILD_TARGET");

/// Release build variant (`cuda`, `vulkan` or `cpu`).
pub const VARIANT: &str = if cfg!(feature = "cuda") {
    "cuda"
} else if cfg!(feature = "vulkan") {
    "vulkan"
} else {
    "cpu"
};

pub fn home_dir() -> Option<std::path::PathBuf> {
    home_from(std::env::var_os)
}

fn home_from(
    get: impl Fn(&'static str) -> Option<std::ffi::OsString>,
) -> Option<std::path::PathBuf> {
    let vars: &[_] = if cfg!(windows) {
        &["HOME", "USERPROFILE"]
    } else {
        &["HOME"]
    };
    vars.iter()
        .find_map(|name| get(name).filter(|value| !value.is_empty()))
        .map(std::path::PathBuf::from)
}

#[test]
fn home_precedes_the_windows_profile_even_when_both_are_set() {
    use std::path::PathBuf;
    assert_eq!(
        home_from(|name| Some(name.into())),
        Some(PathBuf::from("HOME"))
    );
    let fallback = home_from(|name| Some(if name == "HOME" { "" } else { name }.into()));
    assert_eq!(
        fallback,
        cfg!(windows).then(|| PathBuf::from("USERPROFILE"))
    );
    assert_eq!(home_from(|_| None), None);
}

#[test]
fn build_version_is_vn_or_dev() {
    assert_ne!(VERSION, "0.0.0");
    if VERSION == "dev" {
        return;
    }
    let rest = VERSION
        .strip_prefix('v')
        .unwrap_or_else(|| panic!("expected vN or dev, got {VERSION:?}"));
    let (digits, suffix) = match rest.split_once('-') {
        Some((digits, suffix)) => (digits, Some(suffix)),
        None => (rest, None),
    };
    assert!(
        !digits.is_empty()
            && !digits.starts_with('0')
            && digits.bytes().all(|b| b.is_ascii_digit()),
        "invalid vN version digits in {VERSION:?}"
    );
    if let Some(suffix) = suffix {
        assert!(
            !suffix.is_empty()
                && suffix
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-'),
            "invalid vN prerelease suffix in {VERSION:?}"
        );
    }
}
