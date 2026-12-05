//! Conversations, saved conversations and side-by-side runs.
//!
//! A conversation re-renders every message through the chat template each
//! turn; the session underneath reuses the KV cache for the part that did not
//! change. Each conversation saves itself after every reply in the
//! `--messages-json` format, so `--continue` and `--messages-json` can pick it
//! up again.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use mantle_app::template::{Message, Value, load_messages_json};
use mantle_engine::multimodal::MediaInput;

use crate::style::{self, Output, Stats};
use crate::turn::{self, Loaded, Outcome};
use crate::{
    RunArgs, add_system, assistant_message, config, paths, render_conversation, stats_form,
    user_message,
};

/// Set by Ctrl-C while a reply is streaming.
static CANCEL: AtomicBool = AtomicBool::new(false);
/// True while a reply is streaming; Ctrl-C at any other time exits.
static STREAMING: AtomicBool = AtomicBool::new(false);

/// Runs `f` with a flag that Ctrl-C sets, so a reply stops where it is
/// instead of killing the process. Outside `f`, Ctrl-C exits as usual.
pub fn interruptible<T>(f: impl FnOnce(&AtomicBool) -> T) -> T {
    static HANDLER: OnceLock<()> = OnceLock::new();
    HANDLER.get_or_init(|| {
        let installed = ctrlc::set_handler(|| {
            if STREAMING.load(Ordering::SeqCst) {
                CANCEL.store(true, Ordering::SeqCst);
            } else {
                std::process::exit(130);
            }
        });
        if let Err(err) = installed {
            style::warning(&format!("Ctrl-C cannot stop a reply: {err}"));
        }
    });
    CANCEL.store(false, Ordering::SeqCst);
    STREAMING.store(true, Ordering::SeqCst);
    let result = f(&CANCEL);
    STREAMING.store(false, Ordering::SeqCst);
    result
}

/// `$XDG_STATE_HOME/mantle`, else `~/.local/state/mantle`.
fn state_dir() -> Option<PathBuf> {
    let xdg = std::env::var("XDG_STATE_HOME")
        .ok()
        .filter(|dir| Path::new(dir).is_absolute());
    let base = match xdg {
        Some(dir) => PathBuf::from(dir),
        None => PathBuf::from(std::env::var("HOME").ok()?).join(".local/state"),
    };
    Some(base.join("mantle"))
}

/// Where conversations are saved.
pub fn chats_dir() -> Option<PathBuf> {
    state_dir().map(|dir| dir.join("chats"))
}

fn unix_seconds() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default()
}

/// A new conversation file for `name`: `<name>-<unix seconds>.json`.
fn new_chat_path(name: &str) -> Option<PathBuf> {
    chats_dir().map(|dir| dir.join(format!("{name}-{}.json", unix_seconds())))
}

/// The most recent saved conversation for `name` in `dir`.
fn latest_in(dir: &Path, name: &str) -> Option<PathBuf> {
    let prefix = format!("{name}-");
    let mut best: Option<(u64, PathBuf)> = None;
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let file = entry.file_name().to_string_lossy().into_owned();
        let stamp = file
            .strip_prefix(&prefix)
            .and_then(|rest| rest.strip_suffix(".json"))
            .and_then(|digits| digits.parse::<u64>().ok());
        if let Some(stamp) = stamp
            && best.as_ref().is_none_or(|(seen, _)| stamp >= *seen)
        {
            best = Some((stamp, entry.path()));
        }
    }
    best.map(|(_, path)| path)
}

/// A saved conversation: its file and its messages.
pub type Saved = (PathBuf, Vec<Message>);

/// The most recent saved conversation with this model, for `--continue`.
pub fn latest(model: &Path) -> Result<Option<Saved>, Box<dyn std::error::Error>> {
    let name = crate::catalog::model_name(model);
    let Some(path) = chats_dir().and_then(|dir| latest_in(&dir, &name)) else {
        return Err(paths::Usage(format!("no saved conversation with {name} to continue")).into());
    };
    let messages = load_messages_json(&path)?;
    Ok(Some((path, messages)))
}

/// The text of a message, from a string or the text blocks of a block list.
fn message_text(message: &Message) -> String {
    match &message.content {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .filter_map(|block| block.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Writes the conversation in the `--messages-json` format. Media blocks keep
/// only their text, since the files they came from are not recorded.
pub fn save(path: &Path, model: &str, messages: &[Message]) -> Result<(), String> {
    let messages: Vec<serde_json::Value> = messages
        .iter()
        .map(|m| serde_json::json!({ "role": m.role, "content": message_text(m) }))
        .collect();
    let body = serde_json::json!({ "model": model, "messages": messages });
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|err| format!("{}: {err}", dir.display()))?;
    }
    let text = serde_json::to_string_pretty(&body).map_err(|err| err.to_string())?;
    std::fs::write(path, text + "\n").map_err(|err| format!("{}: {err}", path.display()))
}

/// What a line typed in a conversation asks for.
#[derive(Debug, PartialEq, Eq)]
enum Command<'a> {
    Help,
    Bye,
    Clear,
    Retry,
    System(Option<&'a str>),
    Save(Option<&'a str>),
    Model(Option<&'a str>),
    Unknown(&'a str),
}

/// Reads a `/command`; anything else is a message.
fn parse_command(line: &str) -> Option<Command<'_>> {
    let rest = line.trim().strip_prefix('/')?;
    let (word, arg) = match rest.split_once(char::is_whitespace) {
        Some((word, arg)) => (word, Some(arg.trim()).filter(|arg| !arg.is_empty())),
        None => (rest, None),
    };
    Some(match word {
        "?" | "help" => Command::Help,
        "bye" | "exit" | "quit" => Command::Bye,
        "clear" => Command::Clear,
        "retry" => Command::Retry,
        "system" => Command::System(arg),
        "save" => Command::Save(arg),
        "model" => Command::Model(arg),
        other => Command::Unknown(other),
    })
}

const HELP: &str = "\
/model [name]   switch model, keeping the conversation
/retry          answer the last message again
/system [text]  set the system message, or clear it
/clear          start a new conversation
/save [file]    save the conversation to a file
/bye            leave (Ctrl-D also works)
Ctrl-C stops a reply. End a line with \\ to continue it on the next.";

/// One line of input.
pub enum Input {
    Line(String),
    /// Ctrl-C at the prompt: drop the line.
    Interrupted,
    /// Ctrl-D: leave.
    End,
}

/// Where the lines of a conversation come from.
pub trait Lines {
    fn read(&mut self, prompt: &str) -> Input;
    fn remember(&mut self, _line: &str) {}
}

/// Line editing and history through rustyline.
struct Editor {
    editor: rustyline::DefaultEditor,
    history: Option<PathBuf>,
}

impl Editor {
    fn new() -> Result<Self, String> {
        let mut editor = rustyline::DefaultEditor::new().map_err(|err| err.to_string())?;
        let history = state_dir().map(|dir| dir.join("history"));
        if let Some(path) = &history {
            let _ = editor.load_history(path);
        }
        Ok(Self { editor, history })
    }
}

impl Lines for Editor {
    fn read(&mut self, prompt: &str) -> Input {
        use rustyline::error::ReadlineError;
        match self.editor.readline(prompt) {
            Ok(line) => Input::Line(line),
            Err(ReadlineError::Interrupted) => Input::Interrupted,
            Err(_) => Input::End,
        }
    }

    fn remember(&mut self, line: &str) {
        let _ = self.editor.add_history_entry(line);
        if let Some(path) = &self.history {
            if let Some(dir) = path.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let _ = self.editor.save_history(path);
        }
    }
}

/// Reads one message, joining lines that end in `\`.
fn read_message(lines: &mut dyn Lines) -> Input {
    let mut message = String::new();
    let mut prompt = ">>> ";
    loop {
        match lines.read(prompt) {
            Input::Line(line) => match line.strip_suffix('\\') {
                Some(head) => {
                    message.push_str(head);
                    message.push('\n');
                    prompt = "... ";
                }
                None => {
                    message.push_str(&line);
                    return Input::Line(message);
                }
            },
            other => return other,
        }
    }
}

/// Loads a model and says what is happening, since a large one takes a while.
fn load_announced(
    path: &Path,
    cli: &RunArgs,
    cfg: &config::Config,
    seed: i64,
) -> Result<Loaded, Box<dyn std::error::Error>> {
    style::notice(&format!("loading {}…", crate::catalog::model_name(path)));
    turn::load(path, cli, cfg, seed)
}

/// The one-line banner: model, backend, context, and how to get help.
fn banner(loaded: &Loaded) -> String {
    format!(
        "{} · {} · ctx {} · /? for commands",
        loaded.name,
        loaded.backend,
        loaded.turns.context_limit()
    )
}

/// Answers the last message and prints the stats line.
fn reply(
    loaded: &mut Loaded,
    messages: &[Message],
    media: &MediaInput,
    cli: &RunArgs,
    seed: i64,
) -> Result<Outcome, Box<dyn std::error::Error>> {
    let rendered = render_conversation(loaded, messages, cli)?;
    let mut output = Output::detect()
        .with_framing(rendered.display.framing.clone())
        .with_stats(stats_form(cli, Stats::Line));
    let outcome = interruptible(|cancel| {
        turn::stream_turn(loaded, &rendered, media, cli, &mut output, cancel)
    })?;
    println!();
    output.summary(&outcome.summary, &loaded.name, seed);
    Ok(outcome)
}

/// A conversation with `model` until `/bye` or Ctrl-D.
pub fn run(
    model: &Path,
    cli: &RunArgs,
    cfg: &config::Config,
    seed: i64,
    start: (Option<PathBuf>, Vec<Message>),
    media: MediaInput,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut lines = Editor::new()?;
    converse(&mut lines, model, cli, cfg, seed, start, media)
}

/// The conversation loop, reading from any [`Lines`].
pub fn converse(
    lines: &mut dyn Lines,
    model: &Path,
    cli: &RunArgs,
    cfg: &config::Config,
    seed: i64,
    start: (Option<PathBuf>, Vec<Message>),
    mut media: MediaInput,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut loaded = Some(load_announced(model, cli, cfg, seed)?);
    let (mut file, mut messages) = start;
    add_system(&mut messages, cli.system.as_deref());
    let current = |loaded: &Option<Loaded>| -> String {
        loaded.as_ref().map(|l| l.name.clone()).unwrap_or_default()
    };
    if file.is_none() {
        file = new_chat_path(&current(&loaded));
    }
    style::notice(&banner(loaded.as_ref().expect("loaded")));
    let turns = messages.iter().filter(|m| m.role == "user").count();
    if turns > 0 {
        style::notice(&format!("continuing a conversation of {turns} messages"));
    }
    let mut first_media = !media.is_empty();
    loop {
        let line = match read_message(lines) {
            Input::Line(line) => line,
            Input::Interrupted => continue,
            Input::End => break,
        };
        if line.trim().is_empty() {
            continue;
        }
        lines.remember(&line);
        let mut retry = false;
        if let Some(command) = parse_command(&line) {
            match command {
                Command::Help => style::notice(HELP),
                Command::Bye => break,
                Command::Clear => {
                    messages.retain(|m| m.role.eq_ignore_ascii_case("system"));
                    media = MediaInput::default();
                    first_media = false;
                    file = new_chat_path(&current(&loaded));
                    if let Some(loaded) = loaded.as_mut() {
                        loaded.turns.reset();
                    }
                    style::notice("new conversation");
                }
                Command::System(text) => {
                    messages.retain(|m| !m.role.eq_ignore_ascii_case("system"));
                    add_system(&mut messages, text);
                    style::notice(match text {
                        Some(_) => "system message set",
                        None => "system message cleared",
                    });
                }
                Command::Save(target) => {
                    let path = target.map(PathBuf::from).or_else(|| file.clone());
                    match path {
                        Some(path) => match save(&path, &current(&loaded), &messages) {
                            Ok(()) => style::notice(&format!("saved to {}", path.display())),
                            Err(err) => style::warning(&err),
                        },
                        None => style::warning("no state directory; name a file: /save <file>"),
                    }
                }
                Command::Model(name) => {
                    let dir = paths::models_dir(cli.models_path.as_deref(), &cfg.models_dir);
                    let lookup = paths::Lookup {
                        name,
                        dir,
                        default_model: cfg.default_model.as_deref(),
                        allow_all: false,
                        context: crate::fit::picker_context(cli.max_context),
                    };
                    let chosen = paths::resolve_models(&lookup, Some(&mut paths::Terminal));
                    match chosen {
                        Ok(paths) => {
                            // Free the old weights first: two large models may
                            // not fit at once.
                            let previous = loaded.take().map(|l| l.path);
                            match load_announced(&paths[0], cli, cfg, seed) {
                                Ok(next) => {
                                    style::notice(&banner(&next));
                                    loaded = Some(next);
                                }
                                Err(err) => {
                                    style::warning(&format!("could not load it: {err}"));
                                    if let Some(previous) = previous {
                                        loaded = Some(load_announced(&previous, cli, cfg, seed)?);
                                    }
                                }
                            }
                        }
                        Err(err) => style::warning(&err.to_string()),
                    }
                }
                Command::Retry => match messages.last() {
                    Some(last) if last.role == "assistant" => {
                        messages.pop();
                        retry = true;
                    }
                    Some(last) if last.role == "user" => retry = true,
                    _ => style::warning("nothing to answer again"),
                },
                Command::Unknown(word) => {
                    style::warning(&format!("no command /{word}; /? lists them"))
                }
            }
            if !retry {
                continue;
            }
        }
        if !retry {
            let attach = if first_media {
                &media
            } else {
                &MediaInput::default()
            };
            messages.push(user_message(&line, attach));
            first_media = false;
        }
        let Some(active) = loaded.as_mut() else {
            style::warning("no model loaded; /model to pick one");
            continue;
        };
        match reply(active, &messages, &media, cli, seed) {
            Ok(outcome) => {
                messages.push(assistant_message(&outcome.answer));
                if let Some(path) = &file
                    && let Err(err) = save(path, &active.name, &messages)
                {
                    style::warning(&format!("could not save the conversation: {err}"));
                }
            }
            Err(err) => {
                // The KV cache may hold part of a turn that did not finish.
                active.turns.reset();
                if !retry {
                    messages.pop();
                }
                let text = err.to_string();
                let hint = match text.starts_with("context full") {
                    true => "; /clear to start over, or raise -c",
                    false => "",
                };
                style::warning(&format!("{text}{hint}"));
            }
        }
    }
    Ok(())
}

/// One prompt to each model in turn, same seed, then a table to compare them.
pub fn side_by_side(
    models: &[PathBuf],
    cli: &RunArgs,
    cfg: &config::Config,
    seed: i64,
    prompt: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut messages = Vec::new();
    add_system(&mut messages, cli.system.as_deref());
    messages.push(user_message(prompt, &MediaInput::default()));
    let mut rows = Vec::new();
    for model in models {
        let name = crate::catalog::model_name(model);
        println!("=== {name} ===");
        let size = std::fs::metadata(model).map(|m| m.len()).unwrap_or(0);
        let loaded = turn::load(model, cli, cfg, seed);
        let mut loaded = match loaded {
            Ok(loaded) => loaded,
            Err(err) => {
                style::warning(&format!("{name}: {err}"));
                rows.push(vec![name, crate::human::bytes(size), "failed".into()]);
                continue;
            }
        };
        let rendered = render_conversation(&loaded, &messages, cli)?;
        let mut output = Output::detect()
            .with_framing(rendered.display.framing.clone())
            .with_stats(stats_form(cli, Stats::Off));
        let media = MediaInput::default();
        let outcome = interruptible(|cancel| {
            turn::stream_turn(&mut loaded, &rendered, &media, cli, &mut output, cancel)
        });
        println!("\n");
        match outcome {
            Ok(outcome) => {
                output.summary(&outcome.summary, &loaded.name, seed);
                let s = &outcome.summary;
                rows.push(vec![
                    name,
                    crate::human::bytes(size),
                    crate::human::rate(s.gen_tps),
                    crate::human::rate(s.prompt_tps),
                    crate::human::count(s.gen_tokens),
                    crate::human::count(s.thought_tokens),
                    crate::human::duration(s.total_secs),
                    s.stop.to_string(),
                ]);
            }
            Err(err) => {
                style::warning(&format!("{name}: {err}"));
                rows.push(vec![name, crate::human::bytes(size), "failed".into()]);
            }
        }
    }
    if cli.stats != "json" && !cli.quiet {
        let mut table = paths::Table::new(&[
            "MODEL", "SIZE", "GENERATE", "PREFILL", "TOKENS", "THOUGHT", "TIME", "STOP",
        ]);
        for row in rows {
            table.add_row(row);
        }
        eprint!("{}", table.render());
        style::notice(&format!("seed {seed}; repeat with --seed {seed}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_are_read_with_their_argument() {
        assert_eq!(parse_command("/?"), Some(Command::Help));
        assert_eq!(parse_command(" /bye "), Some(Command::Bye));
        assert_eq!(parse_command("/exit"), Some(Command::Bye));
        assert_eq!(
            parse_command("/system be brief"),
            Some(Command::System(Some("be brief")))
        );
        assert_eq!(parse_command("/system   "), Some(Command::System(None)));
        assert_eq!(
            parse_command("/model granite"),
            Some(Command::Model(Some("granite")))
        );
        assert_eq!(parse_command("/save"), Some(Command::Save(None)));
        assert_eq!(parse_command("/frob"), Some(Command::Unknown("frob")));
        assert_eq!(
            parse_command("hello /bye"),
            None,
            "a message, not a command"
        );
    }

    struct Script(Vec<&'static str>);

    impl Lines for Script {
        fn read(&mut self, _prompt: &str) -> Input {
            match self.0.is_empty() {
                true => Input::End,
                false => Input::Line(self.0.remove(0).to_string()),
            }
        }
    }

    #[test]
    fn a_trailing_backslash_continues_the_message() {
        let mut script = Script(vec!["first\\", "second", "third"]);
        let Input::Line(message) = read_message(&mut script) else {
            panic!("expected a message");
        };
        assert_eq!(message, "first\nsecond");
    }

    #[test]
    fn the_latest_conversation_is_the_newest_for_that_exact_model() {
        let dir = std::env::temp_dir().join(format!("mantle-chats-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        for file in [
            "m-100.json",
            "m-300.json",
            "m.k4-900.json",
            "m-x-999.json",
            "m-200.json",
        ] {
            std::fs::write(dir.join(file), "[]").expect("write");
        }
        assert_eq!(latest_in(&dir, "m"), Some(dir.join("m-300.json")));
        assert_eq!(latest_in(&dir, "m.k4"), Some(dir.join("m.k4-900.json")));
        assert_eq!(latest_in(&dir, "other"), None);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_saved_conversation_loads_back_as_messages() {
        let dir = std::env::temp_dir().join(format!("mantle-save-{}", std::process::id()));
        let path = dir.join("c.json");
        let messages = vec![
            user_message("hi", &MediaInput::default()),
            assistant_message("hello"),
            user_message(
                "what is this",
                &MediaInput {
                    images: vec![vec![1]],
                    ..MediaInput::default()
                },
            ),
        ];
        save(&path, "m", &messages).expect("save");
        let loaded = load_messages_json(&path).expect("load");
        let pairs: Vec<(String, String)> = loaded
            .iter()
            .map(|m| (m.role.clone(), message_text(m)))
            .collect();
        assert_eq!(
            pairs,
            [
                ("user".to_string(), "hi".to_string()),
                ("assistant".to_string(), "hello".to_string()),
                ("user".to_string(), "what is this".to_string()),
            ]
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A scripted conversation: two messages, a retry and an unknown command,
    /// saved after each reply in the `--messages-json` format.
    #[test]
    fn a_scripted_conversation_saves_each_exchange() {
        let Some(model) = crate::turn::tests::small_model() else {
            return;
        };
        let cli = crate::turn::tests::run_args(&[
            "--backend",
            "cpu",
            "-c",
            "512",
            "-n",
            "6",
            "--seed",
            "2",
            "-q",
            "--system",
            "Be brief.",
        ]);
        let file =
            std::env::temp_dir().join(format!("mantle-converse-{}.json", std::process::id()));
        let mut script = Script(vec![
            "Hi there.",
            "/frob",
            "Tell me a fact.",
            "/retry",
            "/bye",
            "never read",
        ]);
        converse(
            &mut script,
            &model,
            &cli,
            &config::Config::default(),
            2,
            (Some(file.clone()), Vec::new()),
            MediaInput::default(),
        )
        .expect("converse");
        assert_eq!(script.0, ["never read"], "/bye stops reading");
        let saved = load_messages_json(&file).expect("saved conversation");
        let roles: Vec<&str> = saved.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "user", "assistant"]);
        assert_eq!(message_text(&saved[0]), "Be brief.");
        assert_eq!(message_text(&saved[3]), "Tell me a fact.");
        std::fs::remove_file(&file).ok();
    }
}
