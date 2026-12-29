//! Library half of the `mantle` binary: the parts tested from outside it.

pub mod skip_dirs;
pub mod stops;
pub mod template;
pub mod tools;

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
