#[cfg(any(unix, test))]
mod raw;

#[cfg_attr(not(unix), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlashCompletion {
    pub cmd: &'static str,
    pub arg: Option<&'static str>,
    pub desc: &'static str,
    pub auto_submit: bool,
}

#[cfg(unix)]
pub(crate) use raw::PromptEditor;

#[cfg(not(unix))]
pub(crate) use fallback::PromptEditor;

#[cfg(not(unix))]
mod fallback {
    use std::path::PathBuf;

    use super::SlashCompletion;
    use crate::chat::Input;

    pub(crate) struct PromptEditor {
        editor: rustyline::DefaultEditor,
        history_path: Option<PathBuf>,
    }

    impl PromptEditor {
        #[allow(dead_code)]
        pub(crate) fn new(history_path: Option<PathBuf>) -> Result<Self, String> {
            Self::with_completions(history_path, &[])
        }

        pub(crate) fn with_completions(
            history_path: Option<PathBuf>,
            _completions: &'static [SlashCompletion],
        ) -> Result<Self, String> {
            let mut editor = rustyline::DefaultEditor::new().map_err(|err| err.to_string())?;
            if let Some(path) = &history_path {
                let _ = editor.load_history(path);
            }
            Ok(Self {
                editor,
                history_path,
            })
        }

        pub(crate) fn read(&mut self, prompt: &str, initial: &str) -> Input {
            use rustyline::error::ReadlineError;
            match self.editor.readline_with_initial(prompt, (initial, "")) {
                Ok(line) => Input::Line(line),
                Err(ReadlineError::Interrupted) => Input::Interrupted { had_text: false },
                Err(_) => Input::End,
            }
        }

        pub(crate) fn remember(&mut self, line: &str) {
            let _ = self.editor.add_history_entry(line);
            if let Some(path) = &self.history_path {
                if let Some(dir) = path.parent() {
                    let _ = std::fs::create_dir_all(dir);
                }
                let _ = self.editor.save_history(path);
            }
        }
    }
}
