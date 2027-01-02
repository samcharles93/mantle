//! Conversations, saved conversations and side-by-side runs.
//!
//! A conversation re-renders every message through the chat template each
//! turn; the session underneath reuses the KV cache for the part that did not
//! change. Each conversation saves itself after every reply in the
//! `--messages-json` format, so `--continue` and `--messages-json` can pick it
//! up again.

use std::fmt;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use mantle_app::template::{Message, ToolCall, Value, load_messages_json};
use mantle_app::tools::ToolSet;
use mantle_engine::multimodal::MediaInput;
use serde::ser::{Serialize, SerializeMap, Serializer};

use crate::agent::{self, AgentConfig};
use crate::keys;
use crate::staged::StagedOutput;
use crate::style::{self, Output, Stats};
use crate::turn::{self, Loaded};
use crate::{RunArgs, add_system, config, paths, render_conversation, stats_form, user_message};

/// Set by Ctrl-C or Esc while a reply is streaming.
static CANCEL: AtomicBool = AtomicBool::new(false);
/// True while a reply is streaming; Ctrl-C at any other time exits.
static STREAMING: AtomicBool = AtomicBool::new(false);

/// Restores [`STREAMING`] to `false` when the guarded turn exits or panics.
struct StreamingGuard;

impl Drop for StreamingGuard {
    fn drop(&mut self) {
        STREAMING.store(false, Ordering::SeqCst);
    }
}

/// Runs `f` with a flag that Ctrl-C or Esc sets, so a turn (including tool
/// confirmation and execution) stops where it is instead of killing the
/// process. Outside `f`, Ctrl-C exits as usual.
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
    let _guard = StreamingGuard;
    let _keys = keys::watch(&CANCEL);
    f(&CANCEL)
}

/// `$XDG_STATE_HOME/mantle`, else `~/.local/state/mantle`.
fn state_dir() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute())
        .or_else(|| paths::home_dir().map(|home| home.join(".local").join("state")))?;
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

struct TextBlocks<'a>(&'a [Value]);

impl fmt::Display for TextBlocks<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut separator = "";
        for text in self
            .0
            .iter()
            .filter_map(|block| block.get("text")?.as_str())
        {
            f.write_str(separator)?;
            f.write_str(text)?;
            separator = "\n";
        }
        Ok(())
    }
}

impl Serialize for TextBlocks<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

struct SavedCalls<'a>(&'a [ToolCall]);

impl Serialize for SavedCalls<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(serde::Serialize)]
        struct Function<'a> {
            arguments: &'a Value,
            name: &'a str,
        }
        #[derive(serde::Serialize)]
        struct Call<'a> {
            function: Function<'a>,
            id: &'a str,
            r#type: &'a str,
        }
        let empty = Value::Object(Default::default());
        serializer.collect_seq(self.0.iter().map(|call| Call {
            function: Function {
                arguments: call.function.arguments.as_ref().unwrap_or(&empty),
                name: &call.function.name,
            },
            id: &call.id,
            r#type: if call.call_type.is_empty() {
                "function"
            } else {
                &call.call_type
            },
        }))
    }
}

struct SavedMessage<'a>(&'a Message);

impl Serialize for SavedMessage<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let m = self.0;
        let mut obj = serializer.serialize_map(None)?;
        match &m.content {
            None if m.tool_calls.is_empty() => obj.serialize_entry("content", "")?,
            Some(Value::Array(blocks)) => obj.serialize_entry("content", &TextBlocks(blocks))?,
            other => obj.serialize_entry("content", other)?,
        }
        if !m.name.is_empty() {
            obj.serialize_entry("name", &m.name)?;
        }
        if let Some(reasoning) = &m.reasoning_content
            && !reasoning.is_empty()
        {
            obj.serialize_entry("reasoning_content", reasoning)?;
        }
        obj.serialize_entry("role", &m.role)?;
        if !m.tool_call_id.is_empty() {
            obj.serialize_entry("tool_call_id", &m.tool_call_id)?;
        }
        if !m.tool_calls.is_empty() {
            obj.serialize_entry("tool_calls", &SavedCalls(&m.tool_calls))?;
        }
        obj.end()
    }
}

struct SavedMessages<'a>(&'a [Message]);

impl Serialize for SavedMessages<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.0.iter().map(SavedMessage))
    }
}

/// Writes the conversation in the `--messages-json` format. Media blocks keep
/// only their text, since the files they came from are not recorded; tool calls
/// and tool results round-trip intact.
pub fn save(path: &Path, model: &str, messages: &[Message]) -> Result<(), String> {
    #[derive(serde::Serialize)]
    struct Conversation<'a> {
        messages: SavedMessages<'a>,
        model: &'a str,
    }
    let body = Conversation {
        messages: SavedMessages(messages),
        model,
    };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|err| format!("{}: {err}", dir.display()))?;
    }
    let error = |err: std::io::Error| format!("{}: {err}", path.display());
    let (staged, file) = StagedOutput::create(path).map_err(error)?;
    let mut writer = BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, &body)
        .map_err(|err| format!("{}: {err}", path.display()))?;
    writer.write_all(b"\n").map_err(error)?;
    writer.flush().map_err(error)?;
    drop(writer);
    staged.commit().map_err(error)
}

/// What a line typed in a conversation asks for.
#[derive(Debug, PartialEq, Eq)]
enum Command<'a> {
    Help,
    Exit,
    Clear,
    Retry,
    System(Option<&'a str>),
    Tools(Option<&'a str>),
    Save(Option<&'a str>),
    Model(Option<&'a str>),
    Draft(Option<&'a str>),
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
        "exit" | "quit" => Command::Exit,
        "clear" => Command::Clear,
        "retry" => Command::Retry,
        "system" => Command::System(arg),
        "tools" => Command::Tools(arg),
        "save" => Command::Save(arg),
        "model" => Command::Model(arg),
        "draft" => Command::Draft(arg),
        other => Command::Unknown(other),
    })
}

const HELP_COL_WIDTH: usize = 20;

const HELP_COMMANDS: &[(&str, Option<&str>, &str)] = &[
    ("/model", Some("name"), "load a different model"),
    (
        "/draft",
        Some("name"),
        "attach or clear a speculative drafter (`off` to disable)",
    ),
    ("/retry", None, "retry the last agent response"),
    ("/system", Some("text"), "set the system message"),
    (
        "/tools",
        Some("list"),
        "built-in tools (`on`, `off`, or `read, grep, find, ls`)",
    ),
    ("/clear", None, "start a new conversation"),
    ("/save", Some("file"), "save the conversation to a file"),
];

const HELP_KEYS: &[(&str, &str)] = &[
    #[cfg(any(unix, windows))]
    ("Esc or Ctrl-C", "stop the response"),
    #[cfg(not(any(unix, windows)))]
    ("Ctrl-C", "stop the response"),
    ("Enter", "send a message"),
    #[cfg(unix)]
    ("Shift-Enter", "multi-line messages"),
    ("Ctrl-D / Ctrl-C x2", "exit"),
];

fn render_help(colour: bool) -> String {
    let mut lines = Vec::with_capacity(HELP_COMMANDS.len() + HELP_KEYS.len() + 1);
    for &(cmd, param, desc) in HELP_COMMANDS {
        let plain_len = cmd.len() + param.map_or(0, |p| p.len() + 3);
        let pad = HELP_COL_WIDTH.saturating_sub(plain_len);
        let left = match (colour, param) {
            (true, Some(p)) => format!("\x1b[1;33m{cmd}\x1b[0m \x1b[33m[{p}]\x1b[0m"),
            (true, None) => format!("\x1b[1;33m{cmd}\x1b[0m"),
            (false, Some(p)) => format!("{cmd} [{p}]"),
            (false, None) => cmd.to_string(),
        };
        lines.push(format!("{left}{:pad$}{desc}", ""));
    }
    lines.push(String::new());
    for &(key, desc) in HELP_KEYS {
        let pad = HELP_COL_WIDTH.saturating_sub(key.len());
        lines.push(format!("{key}{:pad$}{desc}", ""));
    }
    lines.join("\n")
}

/// One line of input.
#[derive(Debug, PartialEq, Eq)]
pub enum Input {
    Line(String),
    /// Ctrl-C at the prompt: `had_text` is true when non-empty input was cleared.
    Interrupted {
        had_text: bool,
    },
    /// Ctrl-D: leave.
    End,
}

/// Where the lines of a conversation come from.
pub trait Lines {
    /// Reads a line, starting from `initial` as if it had been typed.
    fn read(&mut self, prompt: &str, initial: &str) -> Input;
    fn remember(&mut self, _line: &str) {}
}

const SLASH_COMPLETIONS: &[crate::prompt::SlashCompletion] = &[
    crate::prompt::SlashCompletion {
        cmd: "/model",
        arg: Some("name"),
        desc: "load a different model",
        auto_submit: true,
    },
    crate::prompt::SlashCompletion {
        cmd: "/draft",
        arg: Some("name"),
        desc: "attach or clear a speculative drafter (`off` to disable)",
        auto_submit: true,
    },
    crate::prompt::SlashCompletion {
        cmd: "/retry",
        arg: None,
        desc: "retry the last agent response",
        auto_submit: true,
    },
    crate::prompt::SlashCompletion {
        cmd: "/system",
        arg: Some("text"),
        desc: "set the system message",
        auto_submit: false,
    },
    crate::prompt::SlashCompletion {
        cmd: "/tools",
        arg: Some("list"),
        desc: "built-in tools (`on`, `off`, or `read, grep, find, ls`)",
        auto_submit: false,
    },
    crate::prompt::SlashCompletion {
        cmd: "/clear",
        arg: None,
        desc: "start a new conversation",
        auto_submit: true,
    },
    crate::prompt::SlashCompletion {
        cmd: "/save",
        arg: Some("file"),
        desc: "save the conversation to a file",
        auto_submit: false,
    },
    crate::prompt::SlashCompletion {
        cmd: "/help",
        arg: None,
        desc: "show commands and keybindings",
        auto_submit: true,
    },
    crate::prompt::SlashCompletion {
        cmd: "/exit",
        arg: None,
        desc: "leave the conversation",
        auto_submit: true,
    },
];

/// Line editing and history.
struct Editor(crate::prompt::PromptEditor);

impl Editor {
    fn new() -> Result<Self, String> {
        let history = state_dir().map(|dir| dir.join("history"));
        Ok(Self(crate::prompt::PromptEditor::with_completions(
            history,
            SLASH_COMPLETIONS,
        )?))
    }
}

impl Lines for Editor {
    fn read(&mut self, prompt: &str, initial: &str) -> Input {
        self.0.read(prompt, initial)
    }

    fn remember(&mut self, line: &str) {
        self.0.remember(line);
    }
}

/// Reads one message, joining lines that end in `\`. The first line starts
/// from `initial`.
fn read_message(lines: &mut dyn Lines, initial: &str) -> Input {
    let mut message = String::new();
    let mut prompt = "> ";
    let mut initial = initial;
    loop {
        match lines.read(prompt, std::mem::take(&mut initial)) {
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
            Input::Interrupted { had_text } => {
                return Input::Interrupted {
                    had_text: had_text || !message.is_empty(),
                };
            }
            Input::End => return Input::End,
        }
    }
}

/// Loads a model behind a live spinner so slow loads give immediate feedback.
fn load_announced(
    path: &Path,
    cli: &RunArgs,
    cfg: &config::Config,
    seed: i64,
) -> Result<(Loaded, std::time::Duration), Box<dyn std::error::Error>> {
    let spinner = style::Spinner::start(format!("loading {}", crate::catalog::model_name(path)));
    let loaded = turn::load(path, cli, cfg, seed)?;
    let elapsed = spinner.finish();
    Ok((loaded, elapsed))
}

fn active_tool_summary(agent: &AgentConfig) -> Option<String> {
    if !agent.enabled() {
        return None;
    }
    let mut tool_summary = agent.tools.summary();
    if let Some(mcp) = &agent.mcp {
        let mcp_summary = mcp.summary();
        if !mcp_summary.is_empty() {
            if !tool_summary.is_empty() {
                tool_summary.push_str(", ");
            }
            tool_summary.push_str(&mcp_summary);
        }
    }
    Some(tool_summary)
}

fn active_drafter_label(loaded: &Loaded) -> Option<String> {
    let path = loaded.draft_model.as_deref()?;
    let name = crate::catalog::model_name(path);
    Some(crate::text::sanitize_terminal(&name, false).into_owned())
}

/// The one-line plain banner: model, backend, context, optional residency/drafter/SpeCache/tools, and help hint.
fn banner(loaded: &Loaded, agent: &AgentConfig) -> String {
    let residency = loaded
        .residency
        .as_deref()
        .map_or_else(String::new, |r| format!(" · {r}"));
    let drafter =
        active_drafter_label(loaded).map_or_else(String::new, |d| format!(" · draft {d}"));
    let specache = loaded
        .specache
        .map_or_else(String::new, |sc| format!(" · {}", sc.banner_label()));
    match active_tool_summary(agent) {
        Some(tool_summary) => format!(
            "{} · {} · ctx {}{residency}{drafter}{specache} · tools: {} · /help for commands",
            loaded.name,
            loaded.backend,
            loaded.turns.context_limit(),
            tool_summary
        ),
        None => format!(
            "{} · {} · ctx {}{residency}{drafter}{specache} · /help for commands",
            loaded.name,
            loaded.backend,
            loaded.turns.context_limit()
        ),
    }
}

fn render_banner(
    loaded: &Loaded,
    agent: &AgentConfig,
    load_elapsed: Option<std::time::Duration>,
    colour: bool,
) -> String {
    if !colour {
        return banner(loaded, agent);
    }
    let name = crate::text::sanitize_terminal(&loaded.name, false);
    let backend_pill = match loaded.backend {
        "cuda" => "\x1b[32mcuda\x1b[0m".to_string(),
        "vulkan" => "\x1b[35mvulkan\x1b[0m".to_string(),
        "cpu" => "\x1b[33mcpu\x1b[0m".to_string(),
        other => format!("\x1b[36m{other}\x1b[0m"),
    };
    let elapsed = load_elapsed
        .filter(|d| *d >= std::time::Duration::from_millis(100))
        .map(|d| format!(" · loaded in {}", crate::human::duration(d.as_secs_f64())))
        .unwrap_or_default();
    let line1 = format!(
        "\x1b[2m╭─ \x1b[0m\x1b[1m{name}\x1b[0m  {backend_pill}  \x1b[2mctx {}{elapsed}\x1b[0m",
        loaded.turns.context_limit()
    );
    let residency_line = loaded.residency.as_deref().map(|r| {
        let clean = crate::text::sanitize_terminal(r, false);
        format!("\x1b[2m│  {clean}\x1b[0m")
    });
    let mut extras = Vec::new();
    if let Some(d) = active_drafter_label(loaded) {
        extras.push(format!("\x1b[33mdraft {d}\x1b[0m"));
    }
    if let Some(sc) = loaded.specache {
        extras.push(format!("\x1b[36m{}\x1b[0m", sc.banner_label()));
    }
    if let Some(tools) = active_tool_summary(agent) {
        extras.push(format!("\x1b[2mtools:\x1b[0m {tools}"));
    }
    extras.push("\x1b[2m/model switch · /draft drafter · /help commands\x1b[0m".to_string());
    let line2 = format!("\x1b[2m╰─ \x1b[0m{}", extras.join("\x1b[2m · \x1b[0m"));
    match residency_line {
        Some(mid) => format!("{line1}\n{mid}\n{line2}"),
        None => format!("{line1}\n{line2}"),
    }
}

/// A conversation with `model` until `/exit`, Ctrl-D or Ctrl-C twice.
#[allow(dead_code)]
pub fn run(
    model: &Path,
    cli: &RunArgs,
    cfg: &config::Config,
    seed: i64,
    start: (Option<PathBuf>, Vec<Message>),
    media: MediaInput,
    agent: AgentConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let empty_flags = std::collections::BTreeSet::new();
    run_with_profile_context(
        model,
        cli,
        cli,
        &empty_flags,
        cfg,
        None,
        seed,
        start,
        media,
        agent,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_with_profile_context(
    model: &Path,
    cli: &RunArgs,
    base_cli: &RunArgs,
    set_flags: &std::collections::BTreeSet<&'static str>,
    cfg: &config::Config,
    config_dir: Option<&Path>,
    seed: i64,
    start: (Option<PathBuf>, Vec<Message>),
    media: MediaInput,
    agent: AgentConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut lines = Editor::new()?;
    let (loaded, elapsed) = load_announced(model, cli, cfg, seed)?;
    converse_loaded_timed(
        &mut lines,
        loaded,
        Some(elapsed),
        cli,
        base_cli,
        set_flags,
        cfg,
        config_dir,
        seed,
        start,
        media,
        agent,
    )
}

/// Returns the length to truncate `messages` to so the last `user` message
/// becomes the tail, or `None` if there is no `user` message behind trailing
/// `assistant`/`tool` messages.
fn retry_target_len(messages: &[Message]) -> Option<usize> {
    let mut len = messages.len();
    while len > 0
        && (messages[len - 1].role.eq_ignore_ascii_case("assistant")
            || messages[len - 1].role.eq_ignore_ascii_case("tool"))
    {
        len -= 1;
    }
    (len > 0 && messages[len - 1].role.eq_ignore_ascii_case("user")).then_some(len)
}

/// Applies `/tools <spec>` against the active CLI flags and agent config.
/// Returns `Ok(enabled)` on success, or an explanatory warning message.
fn apply_tools_command(raw: &str, cli: &RunArgs, agent: &mut AgentConfig) -> Result<bool, String> {
    let next = ToolSet::parse_list(raw)?;
    if !next.is_empty() && cli.no_template {
        return Err("cannot enable tools when --no-template is set".to_string());
    }
    if !next.is_empty() && cli.tools_json.is_some() {
        return Err("cannot enable built-in tools when --tools-json is set".to_string());
    }
    if !next.is_empty() && agent.workdir == Path::new(".") {
        agent.workdir = std::env::current_dir()
            .map_err(|err| format!("could not resolve working directory: {err}"))?;
    }
    agent.tools = next;
    Ok(agent.enabled())
}

/// A second Ctrl-C at an empty prompt within this long leaves.
const QUIT_WINDOW: std::time::Duration = std::time::Duration::from_secs(5);

/// What the prompt's first line shows from the last reply.
struct LastReply {
    prompt_tps: f64,
    gen_tps: f64,
    context: usize,
    context_limit: usize,
    stop: &'static str,
    spec_rounds: usize,
    spec_drafted: usize,
    spec_accepted: usize,
}

impl From<&style::RunSummary> for LastReply {
    fn from(summary: &style::RunSummary) -> Self {
        Self {
            prompt_tps: summary.prompt_tps,
            gen_tps: summary.gen_tps,
            context: summary.context,
            context_limit: summary.context_limit,
            stop: summary.stop,
            spec_rounds: summary.spec_rounds,
            spec_drafted: summary.spec_drafted,
            spec_accepted: summary.spec_accepted,
        }
    }
}

/// Visible cell count of a statusline fragment after stripping ANSI CSI SGR
/// sequences (`\x1b[...m`).
fn visible_cells(text: &str) -> usize {
    let mut cells = 0usize;
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' && chars.peek() == Some(&'[') {
            let _ = chars.next();
            for seq in chars.by_ref() {
                if ('@'..='~').contains(&seq) {
                    break;
                }
            }
        } else {
            cells += 1;
        }
    }
    cells
}

/// The prompt's first line: the time, then the last reply's prompt and
/// generation speeds and how full the context is, speculative decoding stats
/// when active, and why it stopped when the model did not end it.
#[cfg(test)]
fn prompt_header(clock: &str, last: Option<&LastReply>) -> String {
    prompt_header_for_width(clock, last, None)
}

fn prompt_header_for_width(clock: &str, last: Option<&LastReply>, cols: Option<usize>) -> String {
    let Some(last) = last else {
        return format!("[{clock}]");
    };
    let context = match last.context_limit {
        0 => last.context.to_string(),
        limit => format!("{}/{limit}", last.context),
    };
    let mut left = format!(
        "[{clock}] Prompt: {} | Gen: {}",
        crate::human::rate(last.prompt_tps),
        crate::human::rate(last.gen_tps),
    );
    let mut tail = String::new();
    if last.spec_rounds > 0 {
        let mean = (last.spec_rounds + last.spec_accepted) as f64 / last.spec_rounds as f64;
        let rate = if last.spec_drafted > 0 {
            100.0 * last.spec_accepted as f64 / last.spec_drafted as f64
        } else {
            0.0
        };
        tail.push_str(&format!(" | Spec: {mean:.2} tok/step ({rate:.1}%)"));
    }
    if last.stop != "eos" {
        tail.push_str(&format!(" | Stopped: {}", last.stop));
    }
    let right = format!("Ctx: {context}");
    if let Some(cols) = cols {
        let left_full = format!("{left}{tail}");
        let target = cols.saturating_sub(1);
        let l_cells = visible_cells(&left_full);
        let r_cells = visible_cells(&right);
        if target >= l_cells + 2 + r_cells {
            return format!(
                "{left_full}{}{right}",
                " ".repeat(target - l_cells - r_cells)
            );
        }
    }
    left.push_str(&format!(" | {right}{tail}"));
    left
}

#[cfg(test)]
fn render_prompt_header(clock: &str, last: Option<&LastReply>, colour: bool) -> String {
    render_prompt_header_for_width(clock, last, colour, None)
}

fn render_prompt_header_for_width(
    clock: &str,
    last: Option<&LastReply>,
    colour: bool,
    cols: Option<usize>,
) -> String {
    if !colour {
        return prompt_header_for_width(clock, last, cols);
    }
    let Some(last) = last else {
        return format!("\x1b[2m[{clock}]\x1b[0m");
    };
    let mut left = format!(
        "\x1b[2m[{clock}]\x1b[0m  prefill \x1b[1m{}\x1b[0m \x1b[2m·\x1b[0m gen \x1b[1m{}\x1b[0m",
        crate::human::rate(last.prompt_tps),
        crate::human::rate(last.gen_tps),
    );
    let right = if last.context_limit > 0 {
        let (bar, pct) = style::context_bar(last.context, last.context_limit, 10);
        let bar_colour = if pct > 90 {
            "\x1b[31m"
        } else if pct >= 70 {
            "\x1b[33m"
        } else {
            "\x1b[32m"
        };
        format!(
            "ctx {}/{} {bar_colour}[{bar} {pct}%]\x1b[0m",
            last.context, last.context_limit
        )
    } else {
        format!("ctx {}", last.context)
    };
    let mut tail = String::new();
    if last.spec_rounds > 0 {
        let mean = (last.spec_rounds + last.spec_accepted) as f64 / last.spec_rounds as f64;
        let rate = if last.spec_drafted > 0 {
            100.0 * last.spec_accepted as f64 / last.spec_drafted as f64
        } else {
            0.0
        };
        tail.push_str(&format!(
            " \x1b[2m·\x1b[0m \x1b[36mspec {mean:.2} tok/step ({rate:.1}%)\x1b[0m"
        ));
    }
    if last.stop != "eos" {
        tail.push_str(&format!(
            " \x1b[2m·\x1b[0m \x1b[33mstopped: {}\x1b[0m",
            last.stop
        ));
    }
    if let Some(cols) = cols {
        let left_full = format!("{left}{tail}");
        let target = cols.saturating_sub(1);
        let l_cells = visible_cells(&left_full);
        let r_cells = visible_cells(&right);
        if target >= l_cells + 2 + r_cells {
            return format!(
                "{left_full}{}{right}",
                " ".repeat(target - l_cells - r_cells)
            );
        }
    }
    left.push_str(&format!(" \x1b[2m·\x1b[0m {right}{tail}"));
    left
}

/// The local time as `HH:MM:SS`.
#[cfg(unix)]
fn local_clock() -> String {
    // SAFETY: time with a null argument only returns the time; localtime_r
    // fills `tm` on success, checked before it is read.
    unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut tm = std::mem::MaybeUninit::<libc::tm>::zeroed();
        if libc::localtime_r(&now, tm.as_mut_ptr()).is_null() {
            return utc_clock();
        }
        let tm = tm.assume_init();
        format!("{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec)
    }
}

/// UTC where the local zone cannot be read.
#[cfg(not(unix))]
fn local_clock() -> String {
    utc_clock()
}

fn utc_clock() -> String {
    let day = unix_seconds() % 86_400;
    format!("{:02}:{:02}:{:02}", day / 3600, day / 60 % 60, day % 60)
}

/// The conversation loop, reading from any [`Lines`].
#[allow(clippy::too_many_arguments, dead_code)]
pub fn converse(
    lines: &mut dyn Lines,
    model: &Path,
    cli: &RunArgs,
    cfg: &config::Config,
    seed: i64,
    start: (Option<PathBuf>, Vec<Message>),
    media: MediaInput,
    agent: AgentConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let empty_flags = std::collections::BTreeSet::new();
    let (loaded, elapsed) = load_announced(model, cli, cfg, seed)?;
    converse_loaded_timed(
        lines,
        loaded,
        Some(elapsed),
        cli,
        cli,
        &empty_flags,
        cfg,
        None,
        seed,
        start,
        media,
        agent,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn converse_loaded(
    lines: &mut dyn Lines,
    loaded: Loaded,
    cli: &RunArgs,
    cfg: &config::Config,
    seed: i64,
    start: (Option<PathBuf>, Vec<Message>),
    media: MediaInput,
    agent: AgentConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let empty_flags = std::collections::BTreeSet::new();
    converse_loaded_timed(
        lines,
        loaded,
        None,
        cli,
        cli,
        &empty_flags,
        cfg,
        None,
        seed,
        start,
        media,
        agent,
    )
}

#[allow(clippy::too_many_arguments)]
fn converse_loaded_timed(
    lines: &mut dyn Lines,
    loaded: Loaded,
    load_elapsed: Option<std::time::Duration>,
    initial_cli: &RunArgs,
    base_cli: &RunArgs,
    set_flags: &std::collections::BTreeSet<&'static str>,
    initial_cfg: &config::Config,
    config_dir: Option<&Path>,
    seed: i64,
    start: (Option<PathBuf>, Vec<Message>),
    mut media: MediaInput,
    mut agent: AgentConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut active_cli = initial_cli.clone();
    let mut active_cfg = config::Config {
        min_p: initial_cfg.min_p,
        models_dir: initial_cfg.models_dir.clone(),
        backend: initial_cfg.backend.clone(),
        remote: initial_cfg.remote.clone(),
        default_model: initial_cfg.default_model.clone(),
        temperature: initial_cfg.temperature,
        top_k: initial_cfg.top_k,
        top_p: initial_cfg.top_p,
        repeat_penalty: initial_cfg.repeat_penalty,
        max_context: initial_cfg.max_context,
        steps: initial_cfg.steps,
        seed: initial_cfg.seed,
        auto_update: initial_cfg.auto_update,
        min_release_age: initial_cfg.min_release_age.clone(),
        models: initial_cfg.models.clone(),
    };
    let mut loaded = Some(loaded);
    let (mut file, mut messages) = start;
    add_system(&mut messages, active_cli.system.as_deref());
    let current = |loaded: &Option<Loaded>| -> String {
        loaded.as_ref().map(|l| l.name.clone()).unwrap_or_default()
    };
    if file.is_none() {
        file = new_chat_path(&current(&loaded));
    }
    let active_loaded = loaded.as_ref().expect("loaded");
    style::styled_notice(
        &render_banner(active_loaded, &agent, load_elapsed, true),
        &render_banner(active_loaded, &agent, load_elapsed, false),
    );
    let turns = messages
        .iter()
        .filter(|m| m.role.eq_ignore_ascii_case("user"))
        .count();
    if turns > 0 {
        style::notice(&format!("continuing a conversation of {turns} messages"));
    }
    let mut first_media = !media.is_empty();
    keys::enable_bar();
    let mut draft = String::new();
    let mut last: Option<LastReply> = None;
    let mut interrupted: Option<std::time::Instant> = None;
    let mut show_header = true;
    let mut show_rule = true;
    loop {
        if CANCEL.swap(false, Ordering::SeqCst) {
            // A stopped reply sends nothing on its own: what was queued comes
            // back at the prompt to send, change or drop.
            let typed = keys::take();
            let parts: Vec<String> = [std::mem::take(&mut draft)]
                .into_iter()
                .chain(typed.queued)
                .chain([typed.draft])
                .collect();
            draft = parts
                .iter()
                .map(|part| part.trim())
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
        }
        if show_header {
            let clock = local_clock();
            let cols = keys::prompt_cols();
            style::styled_notice(
                &render_prompt_header_for_width(&clock, last.as_ref(), true, cols),
                &render_prompt_header_for_width(&clock, last.as_ref(), false, cols),
            );
            show_header = false;
        }
        let line = match keys::pop_queued() {
            Some(line) => {
                println!("> {line}");
                line
            }
            None => {
                let typed_draft = keys::take_draft();
                let initial = if draft.is_empty() {
                    typed_draft
                } else if typed_draft.is_empty() {
                    std::mem::take(&mut draft)
                } else {
                    format!("{} {}", std::mem::take(&mut draft), typed_draft)
                };
                if show_rule {
                    keys::print_prompt_rule();
                    show_rule = false;
                }
                match read_message(lines, &initial) {
                    Input::Line(line) => line,
                    Input::Interrupted { had_text } => {
                        if had_text {
                            interrupted = None;
                            continue;
                        }
                        if interrupted.is_some_and(|at| at.elapsed() < QUIT_WINDOW) {
                            break;
                        }
                        interrupted = Some(std::time::Instant::now());
                        style::notice("press Ctrl-C again to exit");
                        continue;
                    }
                    Input::End => break,
                }
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        interrupted = None;
        lines.remember(&line);
        let mut retry = None;
        if let Some(command) = parse_command(&line) {
            match command {
                Command::Help => style::styled_notice(&render_help(true), &render_help(false)),
                Command::Exit => break,
                Command::Clear => {
                    messages.retain(|m| m.role.eq_ignore_ascii_case("system"));
                    media = MediaInput::default();
                    first_media = false;
                    file = new_chat_path(&current(&loaded));
                    if let Some(loaded) = loaded.as_mut() {
                        loaded.turns.reset();
                        if active_cli.profile {
                            loaded.reset_profile();
                        }
                    }
                    style::notice("new conversation");
                    last = None;
                    show_header = true;
                }
                Command::System(text) => {
                    let prev_system_count = messages
                        .iter()
                        .filter(|m| m.role.eq_ignore_ascii_case("system"))
                        .count();
                    let unchanged = match text {
                        None => prev_system_count == 0,
                        Some(next) => {
                            prev_system_count == 1
                                && messages.first().is_some_and(|m| {
                                    m.role.eq_ignore_ascii_case("system") && m.text() == Some(next)
                                })
                        }
                    };
                    messages.retain(|m| !m.role.eq_ignore_ascii_case("system"));
                    add_system(&mut messages, text);
                    if !unchanged && let Some(loaded) = loaded.as_mut() {
                        loaded.turns.reset();
                    }
                    style::notice(match text {
                        Some(_) => "system message set",
                        None => "system message cleared",
                    });
                }
                Command::Tools(spec) => match spec {
                    None => {
                        if agent.enabled() {
                            style::notice(&format!(
                                "tools enabled: {} (workdir {})",
                                agent.tools.summary(),
                                agent.workdir.display()
                            ));
                        } else {
                            style::notice("tools off; `/tools on` enables read, grep, find, ls");
                        }
                    }
                    Some(raw) => match apply_tools_command(raw, &active_cli, &mut agent) {
                        Ok(enabled) => {
                            if let Some(loaded) = loaded.as_mut() {
                                loaded.turns.reset();
                            }
                            if enabled {
                                style::notice(&format!("tools enabled: {}", agent.tools.summary()));
                            } else {
                                style::notice("tools disabled");
                            }
                        }
                        Err(err) => style::warning(&err),
                    },
                },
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
                    let dir = paths::models_dir(
                        active_cli.models_path.as_deref(),
                        &active_cfg.models_dir,
                    );
                    let lookup = paths::Lookup {
                        name,
                        dir,
                        default_model: active_cfg.default_model.as_deref(),
                        allow_all: false,
                        context: crate::fit::picker_context(active_cli.max_context),
                        exclude_drafters: true,
                        allow_drafter: true,
                        initial_drafter: None,
                    };
                    let chosen =
                        paths::resolve_models_with_drafter(&lookup, Some(&mut paths::Terminal));
                    match chosen {
                        Ok(picked) => {
                            let next_path = &picked.paths[0];
                            match crate::configure_single_run_target(
                                next_path,
                                None,
                                picked.drafter,
                                base_cli,
                                set_flags,
                                initial_cfg,
                                config_dir,
                            ) {
                                Ok((next_cli, next_cfg)) => {
                                    // Free the old weights first: two large models may
                                    // not fit at once.
                                    let previous = loaded.take().map(|l| {
                                        (
                                            l.path,
                                            active_cli.clone(),
                                            active_cfg_snapshot(&active_cfg),
                                        )
                                    });
                                    match load_announced(next_path, &next_cli, &next_cfg, seed) {
                                        Ok((next, elapsed)) => {
                                            active_cli = next_cli;
                                            active_cfg = next_cfg;
                                            style::styled_notice(
                                                &render_banner(&next, &agent, Some(elapsed), true),
                                                &render_banner(&next, &agent, Some(elapsed), false),
                                            );
                                            loaded = Some(next);
                                            last = None;
                                            show_header = true;
                                        }
                                        Err(err) => {
                                            style::warning(&format!("could not load it: {err}"));
                                            if let Some((prev_path, prev_cli, prev_cfg)) = previous
                                            {
                                                let (prev_loaded, _) = load_announced(
                                                    &prev_path, &prev_cli, &prev_cfg, seed,
                                                )?;
                                                active_cli = prev_cli;
                                                active_cfg = prev_cfg;
                                                loaded = Some(prev_loaded);
                                            }
                                        }
                                    }
                                }
                                Err(err) => style::warning(&err.to_string()),
                            }
                        }
                        Err(err) => {
                            let msg = err.to_string();
                            if msg == "no model chosen" {
                                style::notice("kept current model");
                            } else {
                                style::warning(&msg);
                            }
                        }
                    }
                }
                Command::Draft(name) => {
                    let Some(current_path) = loaded.as_ref().map(|l| l.path.clone()) else {
                        style::warning("no model loaded; /model to pick one");
                        show_rule = true;
                        continue;
                    };
                    let dir = paths::models_dir(
                        active_cli.models_path.as_deref(),
                        &active_cfg.models_dir,
                    );
                    let target_family = crate::catalog::describe(&current_path).family;
                    let resolved = paths::resolve_drafter(
                        name,
                        dir.as_deref(),
                        active_cli.draft_model.as_deref(),
                        Some(&target_family),
                    );
                    match resolved {
                        Ok(next_drafter) => {
                            if next_drafter == active_cli.draft_model {
                                if next_drafter.is_none() {
                                    style::notice("no speculative drafter active");
                                } else {
                                    style::notice("drafter already active");
                                }
                            } else {
                                let prev_cli = active_cli.clone();
                                crate::apply_drafter_choice(&mut active_cli, Some(next_drafter));
                                let _ = loaded.take();
                                match load_announced(&current_path, &active_cli, &active_cfg, seed)
                                {
                                    Ok((next, elapsed)) => {
                                        style::styled_notice(
                                            &render_banner(&next, &agent, Some(elapsed), true),
                                            &render_banner(&next, &agent, Some(elapsed), false),
                                        );
                                        loaded = Some(next);
                                        last = None;
                                        show_header = true;
                                    }
                                    Err(err) => {
                                        style::warning(&format!("could not load drafter: {err}"));
                                        active_cli = prev_cli;
                                        let (prev_loaded, _) = load_announced(
                                            &current_path,
                                            &active_cli,
                                            &active_cfg,
                                            seed,
                                        )?;
                                        loaded = Some(prev_loaded);
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            let msg = err.to_string();
                            if msg == "no drafter chosen" {
                                style::notice("kept current drafter");
                            } else {
                                style::warning(&msg);
                            }
                        }
                    }
                }
                Command::Retry => {
                    retry = retry_target_len(&messages);
                    if retry.is_none() {
                        style::warning("nothing to answer again");
                    }
                }
                Command::Unknown(word) => {
                    style::warning(&format!("no command /{word}; /help lists them"))
                }
            }
            if retry.is_none() {
                show_rule = true;
                continue;
            }
        }
        let Some(active) = loaded.as_mut() else {
            style::warning("no model loaded; /model to pick one");
            show_rule = true;
            continue;
        };
        // Turns append only. A retry also displaces the previous answer and
        // its tool rounds, but never needs a copy of the unchanged prefix.
        let checkpoint = retry.unwrap_or(messages.len());
        let displaced = if retry.is_some() {
            messages.split_off(checkpoint)
        } else {
            let attach = if first_media {
                &media
            } else {
                &MediaInput::default()
            };
            messages.push(user_message(&line, attach));
            Vec::new()
        };
        match agent::run_turn(
            active,
            &mut messages,
            &media,
            &active_cli,
            seed,
            &agent,
            // The prompt's first line shows the speeds and context instead.
            stats_form(&active_cli, Stats::Off),
        ) {
            Ok(outcome) => {
                last = Some(LastReply::from(&outcome.summary));
                show_header = true;
                show_rule = true;
                if outcome.summary.stop != turn::Stop::Cancelled.label()
                    && messages
                        .last()
                        .is_some_and(|m| m.role.eq_ignore_ascii_case("assistant"))
                {
                    if active_cli.profile {
                        crate::print_profile(active.profile.as_deref(), outcome.summary.gen_tokens);
                        active.reset_profile();
                    }
                    if retry.is_none() {
                        first_media = false;
                    }
                    if let Some(path) = &file
                        && let Err(err) = save(path, &active.name, &messages)
                    {
                        style::warning(&format!("could not save the conversation: {err}"));
                    }
                    continue;
                }
            }
            Err(err) => {
                show_rule = true;
                let text = err.to_string();
                let hint = match text.starts_with("context full") {
                    true => "; /clear to start over, or raise -c",
                    false => "",
                };
                style::warning(&format!("{text}{hint}"));
            }
        }
        // A failed, cancelled or unanswered turn must not break alternation.
        active.turns.reset();
        if active_cli.profile {
            active.reset_profile();
        }
        messages.truncate(checkpoint);
        messages.extend(displaced);
    }
    #[cfg(not(test))]
    if let Some(active) = loaded.take() {
        active.leak_for_process_exit();
    }
    Ok(())
}

fn active_cfg_snapshot(cfg: &config::Config) -> config::Config {
    config::Config {
        min_p: cfg.min_p,
        models_dir: cfg.models_dir.clone(),
        backend: cfg.backend.clone(),
        remote: cfg.remote.clone(),
        default_model: cfg.default_model.clone(),
        temperature: cfg.temperature,
        top_k: cfg.top_k,
        top_p: cfg.top_p,
        repeat_penalty: cfg.repeat_penalty,
        max_context: cfg.max_context,
        steps: cfg.steps,
        seed: cfg.seed,
        auto_update: cfg.auto_update,
        min_release_age: cfg.min_release_age.clone(),
        models: cfg.models.clone(),
    }
}

/// One prompt to each model in turn, same seed, then a table to compare them.
#[cfg(test)]
pub fn side_by_side(
    models: &[PathBuf],
    cli: &RunArgs,
    cfg: &config::Config,
    seed: i64,
    prompt: &str,
    media: &MediaInput,
) -> Result<(), Box<dyn std::error::Error>> {
    let targets: Vec<(PathBuf, RunArgs, config::Config)> = models
        .iter()
        .map(|model| {
            (
                model.clone(),
                cli.clone(),
                config::Config {
                    min_p: cfg.min_p,
                    models_dir: cfg.models_dir.clone(),
                    backend: cfg.backend.clone(),
                    ..config::Config::default()
                },
            )
        })
        .collect();
    side_by_side_with(&targets, cli, seed, prompt, media)
}

/// One prompt to each per-model configured target in turn, same seed, then a table.
pub fn side_by_side_with(
    targets: &[(PathBuf, RunArgs, config::Config)],
    base_cli: &RunArgs,
    seed: i64,
    prompt: &str,
    media: &MediaInput,
) -> Result<(), Box<dyn std::error::Error>> {
    if base_cli.continue_chat {
        return Err(paths::Usage("--continue takes one model at a time".into()).into());
    }
    let messages = crate::prompt_messages(base_cli, prompt, media, None)?;
    let mut table = (base_cli.stats != "json" && !base_cli.quiet).then(|| {
        paths::Table::new(&[
            "MODEL", "SIZE", "GENERATE", "PREFILL", "TOKENS", "THOUGHT", "TIME", "STOP",
        ])
    });
    for (model, cli, cfg) in targets {
        let name = crate::catalog::model_name(model);
        println!("=== {name} ===");
        let size = || crate::human::bytes(std::fs::metadata(model).map(|m| m.len()).unwrap_or(0));
        let loaded = turn::load(model, cli, cfg, seed);
        let mut loaded = match loaded {
            Ok(loaded) => loaded,
            Err(err) => {
                style::warning(&format!("{name}: {err}"));
                if let Some(table) = &mut table {
                    table.add_row(vec![name, size(), "failed".into()]);
                }
                continue;
            }
        };
        let rendered = render_conversation(&loaded, &messages, cli)?;
        let mut output = Output::detect()
            .with_framing(&rendered.display.framing)
            .with_stats(stats_form(cli, Stats::Off));
        let outcome = interruptible(|cancel| {
            turn::stream_turn(
                &mut loaded,
                &rendered,
                media,
                cli,
                cli.steps,
                &mut output,
                cancel,
            )
        });
        println!("\n");
        match outcome {
            Ok(outcome) => {
                output.summary(&outcome.summary, &loaded.name, seed);
                let Some(table) = &mut table else { continue };
                let s = &outcome.summary;
                table.add_row(vec![
                    name,
                    size(),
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
                if let Some(table) = &mut table {
                    table.add_row(vec![name, size(), "failed".into()]);
                }
            }
        }
    }
    if let Some(table) = table {
        eprint!("{}", table.render());
        style::notice(&format!("seed {seed}; repeat with --seed {seed}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn help_renders_plain_and_styled_with_aligned_columns() {
        let plain = render_help(false);
        assert!(!plain.contains('\x1b'));
        let commands = "\
/model [name]       load a different model
/draft [name]       attach or clear a speculative drafter (`off` to disable)
/retry              retry the last agent response
/system [text]      set the system message
/tools [list]       built-in tools (`on`, `off`, or `read, grep, find, ls`)
/clear              start a new conversation
/save [file]        save the conversation to a file";
        let stop = if cfg!(any(unix, windows)) {
            "Esc or Ctrl-C       stop the response"
        } else {
            "Ctrl-C              stop the response"
        };
        let multiline = if cfg!(unix) {
            "Shift-Enter         multi-line messages\n"
        } else {
            ""
        };
        assert_eq!(
            plain,
            format!(
                "{commands}\n\n{stop}\nEnter               send a message\n{multiline}Ctrl-D / Ctrl-C x2  exit"
            )
        );

        let styled = render_help(true);
        let styled_lines: Vec<&str> = styled.lines().collect();
        assert_eq!(
            styled_lines[0],
            "\x1b[1;33m/model\x1b[0m \x1b[33m[name]\x1b[0m       load a different model"
        );
        assert_eq!(
            styled_lines[1],
            "\x1b[1;33m/draft\x1b[0m \x1b[33m[name]\x1b[0m       attach or clear a speculative drafter (`off` to disable)"
        );
        assert_eq!(
            styled_lines[2],
            "\x1b[1;33m/retry\x1b[0m              retry the last agent response"
        );
    }

    #[test]
    fn commands_are_read_with_their_argument() {
        assert_eq!(parse_command("/?"), Some(Command::Help));
        assert_eq!(parse_command("/help"), Some(Command::Help));
        assert_eq!(parse_command(" /exit "), Some(Command::Exit));
        assert_eq!(parse_command("/quit"), Some(Command::Exit));
        assert_eq!(parse_command("/bye"), Some(Command::Unknown("bye")));
        assert_eq!(
            parse_command("/system be brief"),
            Some(Command::System(Some("be brief")))
        );
        assert_eq!(parse_command("/system   "), Some(Command::System(None)));
        assert_eq!(
            parse_command("/model granite"),
            Some(Command::Model(Some("granite")))
        );
        assert_eq!(parse_command("/draft"), Some(Command::Draft(None)));
        assert_eq!(
            parse_command("/draft off"),
            Some(Command::Draft(Some("off")))
        );
        assert_eq!(
            parse_command("/draft DFlash2"),
            Some(Command::Draft(Some("DFlash2")))
        );
        assert_eq!(parse_command("/save"), Some(Command::Save(None)));
        assert_eq!(
            parse_command("/tools read,grep"),
            Some(Command::Tools(Some("read,grep")))
        );
        assert_eq!(parse_command("/tools"), Some(Command::Tools(None)));
        assert_eq!(parse_command("/frob"), Some(Command::Unknown("frob")));
        assert_eq!(
            parse_command("hello /exit"),
            None,
            "a message, not a command"
        );
    }

    #[test]
    fn the_prompt_header_shows_the_last_reply() {
        assert_eq!(prompt_header("22:41:18", None), "[22:41:18]");
        let mut last = LastReply {
            prompt_tps: 1069.66,
            gen_tps: 35.6,
            context: 13537,
            context_limit: 18432,
            stop: "eos",
            spec_rounds: 0,
            spec_drafted: 0,
            spec_accepted: 0,
        };
        assert_eq!(
            prompt_header("22:41:18", Some(&last)),
            "[22:41:18] Prompt: 1070 tok/s | Gen: 35.6 tok/s | Ctx: 13537/18432"
        );
        last.spec_rounds = 10;
        last.spec_drafted = 70;
        last.spec_accepted = 24;
        assert_eq!(
            prompt_header("22:41:18", Some(&last)),
            "[22:41:18] Prompt: 1070 tok/s | Gen: 35.6 tok/s | Ctx: 13537/18432 | Spec: 3.40 tok/step (34.3%)"
        );
        last.stop = "context";
        last.context = 18432;
        assert_eq!(
            prompt_header("22:41:18", Some(&last)),
            "[22:41:18] Prompt: 1070 tok/s | Gen: 35.6 tok/s | Ctx: 18432/18432 | Spec: 3.40 tok/step (34.3%) | Stopped: context"
        );
    }

    #[test]
    fn queued_commands_drain_before_delivering_unsubmitted_draft() {
        use crate::agent::tests::{ScriptedStep, mock_loaded_steps};

        let _keys_lock = lock_chat_keys();
        struct CaptureInitial {
            initials: Vec<String>,
        }
        impl Lines for CaptureInitial {
            fn read(&mut self, _prompt: &str, initial: &str) -> Input {
                self.initials.push(initial.to_string());
                Input::End
            }
        }

        let _ = keys::take();
        CANCEL.store(false, Ordering::SeqCst);
        keys::seed_for_test(
            vec!["/tools code".to_string(), "/tools coding".to_string()],
            "testing...",
        );
        let (loaded, _) = mock_loaded_steps(vec![ScriptedStep::ok("unused")]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let mut capture = CaptureInitial {
            initials: Vec::new(),
        };
        converse_loaded(
            &mut capture,
            loaded,
            &cli,
            &config::Config::default(),
            1,
            (None, Vec::new()),
            MediaInput::default(),
            AgentConfig {
                tools: ToolSet::none(),
                workdir: std::env::temp_dir(),
                max_turns: 4,
                confirm: false,
                mcp: None,
            },
        )
        .expect("converse");
        assert_eq!(
            capture.initials,
            vec!["testing...".to_string()],
            "unsubmitted draft must arrive at the prompt after queued slash commands drain"
        );
        assert_eq!(keys::take(), keys::Typed::default());
    }

    #[test]
    fn cancelled_turn_merges_queued_and_draft_into_prompt() {
        use crate::agent::tests::{ScriptedStep, mock_loaded_steps};

        let _keys_lock = lock_chat_keys();
        struct CaptureInitial {
            initials: Vec<String>,
        }
        impl Lines for CaptureInitial {
            fn read(&mut self, _prompt: &str, initial: &str) -> Input {
                self.initials.push(initial.to_string());
                Input::End
            }
        }

        let _ = keys::take();
        CANCEL.store(true, Ordering::SeqCst);
        keys::seed_for_test(vec!["queued follow-up".to_string()], "partial draft");
        let (loaded, _) = mock_loaded_steps(vec![ScriptedStep::ok("unused")]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let mut capture = CaptureInitial {
            initials: Vec::new(),
        };
        converse_loaded(
            &mut capture,
            loaded,
            &cli,
            &config::Config::default(),
            1,
            (None, Vec::new()),
            MediaInput::default(),
            AgentConfig {
                tools: ToolSet::none(),
                workdir: std::env::temp_dir(),
                max_turns: 4,
                confirm: false,
                mcp: None,
            },
        )
        .expect("converse");
        assert_eq!(
            capture.initials,
            vec!["queued follow-up partial draft".to_string()]
        );
        assert_eq!(keys::take(), keys::Typed::default());
    }

    fn lock_chat_keys() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn slash_completions_all_parse_as_known_commands() {
        for item in SLASH_COMPLETIONS {
            let parsed = parse_command(item.cmd);
            assert!(
                !matches!(parsed, None | Some(Command::Unknown(_))),
                "unrecognised slash completion: {}",
                item.cmd
            );
        }
    }

    #[test]
    fn styled_banner_and_prompt_header_format_context_thresholds() {
        let (mut loaded, _) = crate::agent::tests::mock_loaded_steps(vec![]);
        let agent = AgentConfig {
            tools: ToolSet::none(),
            workdir: std::env::temp_dir(),
            max_turns: 4,
            confirm: false,
            mcp: None,
        };
        let plain = render_banner(
            &loaded,
            &agent,
            Some(std::time::Duration::from_secs(2)),
            false,
        );
        assert_eq!(plain, banner(&loaded, &agent));
        let styled = render_banner(
            &loaded,
            &agent,
            Some(std::time::Duration::from_secs(2)),
            true,
        );
        assert!(styled.contains("╭─"), "{styled}");
        assert!(styled.contains("╰─"), "{styled}");
        assert!(styled.contains("loaded in 2s"), "{styled}");

        loaded.residency =
            Some("moe 1 gpu / 23 cpu (12.28GiB pinned) · vram 2.98GiB · 278.3MiB free".into());
        loaded.draft_model = Some(PathBuf::from("/models/Inkling-2-Mini-DFlash2.nq4-32.mcf"));
        let plain_res = render_banner(&loaded, &agent, None, false);
        assert!(plain_res.contains("moe 1 gpu / 23 cpu"), "{plain_res}");
        assert!(
            plain_res.contains("draft Inkling-2-Mini-DFlash2.nq4-32"),
            "{plain_res}"
        );
        let styled_res = render_banner(&loaded, &agent, None, true);
        assert!(styled_res.contains("│  moe 1 gpu / 23 cpu"), "{styled_res}");
        assert!(
            styled_res.contains("\x1b[33mdraft Inkling-2-Mini-DFlash2.nq4-32\x1b[0m"),
            "{styled_res}"
        );

        let mut last = LastReply {
            prompt_tps: 100.0,
            gen_tps: 20.0,
            context: 500,
            context_limit: 1000,
            stop: "eos",
            spec_rounds: 0,
            spec_drafted: 0,
            spec_accepted: 0,
        };
        let ok = render_prompt_header("10:00:00", Some(&last), true);
        assert!(ok.contains("\x1b[32m[█████░░░░░ 50%]"), "{ok}");

        // Wide terminals right-align the context bar flush with keys::rule_line(cols, ...).
        for cols in [80usize, 120, 191] {
            let wide_styled =
                render_prompt_header_for_width("01:22:17", Some(&last), true, Some(cols));
            let wide_plain =
                render_prompt_header_for_width("01:22:17", Some(&last), false, Some(cols));
            let rule_width = visible_cells(&keys::rule_line(cols, 0, true));
            assert_eq!(
                visible_cells(&wide_styled),
                rule_width,
                "cols={cols}: {wide_styled}"
            );
            assert_eq!(
                visible_cells(&wide_plain),
                rule_width,
                "cols={cols}: {wide_plain}"
            );
            assert!(wide_plain.ends_with("Ctx: 500/1000"), "{wide_plain}");
        }
        // Narrow terminals fall back cleanly without wrapping past single-separator join.
        let narrow = render_prompt_header_for_width("01:22:17", Some(&last), false, Some(50));
        assert!(narrow.contains(" | Ctx: 500/1000"), "{narrow}");

        last.context = 800;
        let warn = render_prompt_header("10:00:00", Some(&last), true);
        assert!(warn.contains("\x1b[33m[████████░░ 80%]"), "{warn}");

        last.context = 950;
        let high = render_prompt_header("10:00:00", Some(&last), true);
        assert!(high.contains("\x1b[31m[██████████ 95%]"), "{high}");
    }

    #[test]
    fn the_clock_is_hours_minutes_seconds() {
        let clock = local_clock();
        let parts: Vec<u32> = clock
            .split(':')
            .map(|p| p.parse().expect("digits"))
            .collect();
        assert_eq!(clock.len(), 8, "{clock}");
        assert!(
            parts.len() == 3 && parts[0] < 24 && parts[1] < 60 && parts[2] < 61,
            "{clock}"
        );
    }

    struct Script(Vec<&'static str>);

    impl Lines for Script {
        fn read(&mut self, _prompt: &str, _initial: &str) -> Input {
            match self.0.is_empty() {
                true => Input::End,
                false => Input::Line(self.0.remove(0).to_string()),
            }
        }
    }

    #[test]
    fn ctrl_c_clears_draft_first_and_exits_on_two_empty_presses() {
        use std::collections::VecDeque;

        use crate::agent::tests::{ScriptedStep, mock_loaded_steps};

        let _keys_lock = lock_chat_keys();
        let _ = keys::take();
        CANCEL.store(false, Ordering::SeqCst);

        struct Inputs(VecDeque<Input>);
        impl Lines for Inputs {
            fn read(&mut self, _prompt: &str, _initial: &str) -> Input {
                self.0.pop_front().unwrap_or(Input::End)
            }
        }

        let (loaded, _) = mock_loaded_steps(vec![ScriptedStep::ok("unused")]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let mut inputs = Inputs(VecDeque::from([
            Input::Interrupted { had_text: true },
            Input::Interrupted { had_text: false },
            Input::Interrupted { had_text: false },
            Input::Line("should not be reached".to_string()),
        ]));
        converse_loaded(
            &mut inputs,
            loaded,
            &cli,
            &config::Config::default(),
            1,
            (None, Vec::new()),
            MediaInput::default(),
            AgentConfig {
                tools: ToolSet::none(),
                workdir: std::env::temp_dir(),
                max_turns: 4,
                confirm: false,
                mcp: None,
            },
        )
        .expect("converse");
        assert_eq!(
            inputs.0.len(),
            1,
            "second empty Ctrl-C within QUIT_WINDOW exits before reading the trailing line"
        );
    }

    #[test]
    fn a_trailing_backslash_continues_the_message() {
        let mut script = Script(vec!["first\\", "second", "third"]);
        let Input::Line(message) = read_message(&mut script, "") else {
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
    fn comparison_rejects_continuing_distinct_conversations() {
        let cli = crate::turn::tests::run_args(&["--continue"]);
        let err = side_by_side(
            &[PathBuf::from("one.mcf"), PathBuf::from("two.mcf")],
            &cli,
            &config::Config::default(),
            1,
            "new prompt",
            &MediaInput::default(),
        )
        .expect_err("cannot share a continuation across models");
        assert!(err.to_string().contains("--continue"), "{err}");
    }

    #[test]
    fn saved_messages_flatten_text_and_keep_tool_defaults() {
        let messages = [
            Message {
                role: "user".into(),
                content: Some(Value::from(serde_json::json!([
                    {"text": "one \"quoted\""},
                    {"type": "image"},
                    {"text": "two\nlines"}
                ]))),
                ..Default::default()
            },
            Message {
                role: "assistant".into(),
                tool_calls: vec![ToolCall::default()],
                ..Default::default()
            },
        ];
        let saved = serde_json::to_string(&SavedMessages(&messages)).unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&saved).unwrap(),
            serde_json::json!([
                {"role": "user", "content": "one \"quoted\"\ntwo\nlines"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "", "type": "function", "function": {"name": "", "arguments": {}}}
                ]}
            ])
        );
    }

    #[test]
    fn a_saved_conversation_loads_back_as_messages() {
        let dir = std::env::temp_dir().join(format!("mantle-save-{}", std::process::id()));
        let path = dir.join("c.json");
        let messages = vec![
            user_message("hi", &MediaInput::default()),
            crate::assistant_message("hello"),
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
            .map(|m| (m.role.clone(), m.text().unwrap().to_owned()))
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

    #[test]
    fn saved_conversation_preserves_tool_calls_and_responses() {
        use std::collections::BTreeMap;

        use mantle_app::template::{ToolCall, ToolCallFunction};

        let dir = std::env::temp_dir().join(format!("mantle-save-tools-{}", std::process::id()));
        let path = dir.join("tools.json");
        let messages = vec![
            user_message("Read Cargo.toml", &MediaInput::default()),
            Message {
                role: "assistant".to_string(),
                content: None,
                tool_calls: vec![ToolCall {
                    id: "call_1".to_string(),
                    call_type: "function".to_string(),
                    function: ToolCallFunction {
                        name: "read".to_string(),
                        arguments: Some(Value::Object(BTreeMap::from([(
                            "path".to_string(),
                            Value::String("Cargo.toml".to_string()),
                        )]))),
                    },
                }],
                ..Default::default()
            },
            Message {
                role: "tool".to_string(),
                name: "read".to_string(),
                tool_call_id: "call_1".to_string(),
                content: Some(Value::String("[workspace]".to_string())),
                ..Default::default()
            },
            crate::assistant_message("Done."),
        ];
        save(&path, "m", &messages).expect("save");
        let loaded = load_messages_json(&path).expect("load");
        assert_eq!(loaded.len(), 4);
        assert_eq!(loaded[1].tool_calls.len(), 1);
        assert_eq!(loaded[1].tool_calls[0].id, "call_1");
        assert_eq!(loaded[1].tool_calls[0].function.name, "read");
        assert_eq!(
            loaded[1].tool_calls[0]
                .function
                .arguments
                .as_ref()
                .and_then(|v| v.get("path"))
                .and_then(Value::as_str),
            Some("Cargo.toml")
        );
        assert_eq!(loaded[2].name, "read");
        assert_eq!(loaded[2].tool_call_id, "call_1");
        assert_eq!(loaded[2].text(), Some("[workspace]"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn save_preserves_structured_content_and_reasoning_content() {
        use std::collections::BTreeMap;

        let dir = std::env::temp_dir().join(format!("mantle-save-struct-{}", std::process::id()));
        let path = dir.join("structured.json");
        let obj = Value::Object(BTreeMap::from([("count".to_string(), Value::Number(42.0))]));
        let messages = vec![
            Message {
                role: "tool".to_string(),
                name: "stats".to_string(),
                tool_call_id: "call_1".to_string(),
                content: Some(obj.clone()),
                ..Default::default()
            },
            Message {
                role: "tool".to_string(),
                name: "flag".to_string(),
                tool_call_id: "call_2".to_string(),
                content: Some(Value::Bool(true)),
                ..Default::default()
            },
            Message {
                role: "tool".to_string(),
                name: "num".to_string(),
                tool_call_id: "call_3".to_string(),
                content: Some(Value::Number(7.0)),
                ..Default::default()
            },
            Message {
                role: "assistant".to_string(),
                content: Some(Value::String("final answer".to_string())),
                reasoning_content: Some("thought through it".to_string()),
                ..Default::default()
            },
        ];
        save(&path, "m", &messages).expect("save");
        let loaded = load_messages_json(&path).expect("load");
        assert_eq!(loaded.len(), 4);
        assert_eq!(loaded[0].content, Some(obj));
        assert_eq!(loaded[1].content, Some(Value::Bool(true)));
        assert_eq!(loaded[2].content, Some(Value::Number(7.0)));
        assert_eq!(loaded[3].text(), Some("final answer"));
        assert_eq!(
            loaded[3].reasoning_content.as_deref(),
            Some("thought through it")
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn retry_target_requires_prior_user_and_skips_tool_rounds() {
        let orphan = vec![
            Message {
                role: "system".to_string(),
                content: Some(Value::String("sys".to_string())),
                ..Default::default()
            },
            crate::assistant_message("orphan"),
        ];
        assert_eq!(retry_target_len(&orphan), None);

        let with_tools = vec![
            Message {
                role: "System".to_string(),
                content: Some(Value::String("sys".to_string())),
                ..Default::default()
            },
            user_message("check file", &MediaInput::default()),
            crate::assistant_message("calling tool"),
            Message {
                role: "Tool".to_string(),
                content: Some(Value::String("ok".to_string())),
                ..Default::default()
            },
            crate::assistant_message("done"),
        ];
        assert_eq!(retry_target_len(&with_tools), Some(2));
    }

    #[test]
    fn retry_without_user_or_on_error_preserves_existing_messages() {
        use crate::agent::tests::{ScriptedStep, mock_loaded_steps};

        let _keys_lock = lock_chat_keys();
        let _ = keys::take();
        CANCEL.store(false, Ordering::SeqCst);

        let dir = std::env::temp_dir().join(format!("mantle-retry-err-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let save_path = dir.join("chat.json");

        // 1. `/retry` on `[system, assistant]` must not delete the assistant message.
        let (loaded, _) = mock_loaded_steps(vec![]);
        let cli = crate::turn::tests::run_args(&["-q"]);
        let start_msgs = vec![
            Message {
                role: "system".to_string(),
                content: Some(Value::String("sys".to_string())),
                ..Default::default()
            },
            crate::assistant_message("keep me"),
        ];
        let mut script = Script(vec!["/retry", "/save", "/exit"]);
        converse_loaded(
            &mut script,
            loaded,
            &cli,
            &config::Config::default(),
            1,
            (Some(save_path.clone()), start_msgs),
            MediaInput::default(),
            AgentConfig {
                tools: ToolSet::none(),
                workdir: dir.clone(),
                max_turns: 4,
                confirm: false,
                mcp: None,
            },
        )
        .expect("converse");
        let saved = load_messages_json(&save_path).expect("saved");
        assert_eq!(saved.len(), 2);
        assert_eq!(saved[1].text(), Some("keep me"));

        // 2. Failed `/retry` must restore the prior valid reply.
        let (loaded, _) = mock_loaded_steps(vec![
            ScriptedStep::ok("valid reply"),
            ScriptedStep::err("context full: limit reached"),
            ScriptedStep {
                cancelled: true,
                ..ScriptedStep::ok("partial retry")
            },
        ]);
        let mut script = Script(vec!["hello", "/retry", "/retry", "/save", "/exit"]);
        converse_loaded(
            &mut script,
            loaded,
            &cli,
            &config::Config::default(),
            1,
            (Some(save_path.clone()), Vec::new()),
            MediaInput::default(),
            AgentConfig {
                tools: ToolSet::none(),
                workdir: dir.clone(),
                max_turns: 4,
                confirm: false,
                mcp: None,
            },
        )
        .expect("converse");
        let saved = load_messages_json(&save_path).expect("saved");
        let roles: Vec<&str> = saved.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["user", "assistant"]);
        assert_eq!(saved[1].text(), Some("valid reply"));

        // 3. Turn 1 error with media must restore `first_media` for the next attempt.
        let (loaded, log) = mock_loaded_steps(vec![
            ScriptedStep::err("temporary failure"),
            ScriptedStep::ok("saw image"),
        ]);
        let media = MediaInput {
            images: vec![vec![9, 8, 7]],
            ..MediaInput::default()
        };
        let mut script = Script(vec!["first try", "second try", "/exit"]);
        converse_loaded(
            &mut script,
            loaded,
            &cli,
            &config::Config::default(),
            1,
            (Some(save_path.clone()), Vec::new()),
            media,
            AgentConfig {
                tools: ToolSet::none(),
                workdir: dir.clone(),
                max_turns: 4,
                confirm: false,
                mcp: None,
            },
        )
        .expect("converse");
        let prompts = &log.lock().expect("lock").prompts;
        assert_eq!(prompts.len(), 2);
        assert!(
            prompts[1].contains("<|image_pad|>"),
            "second attempt must still carry first_media: {}",
            prompts[1]
        );
        let saved = load_messages_json(&save_path).expect("saved");
        assert_eq!(saved.len(), 2);
        assert_eq!(saved[0].text(), Some("second try"));
        assert_eq!(saved[1].text(), Some("saw image"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tools_command_rejects_conflicting_flags_and_resolves_dot_workdir() {
        let mut agent = AgentConfig {
            tools: ToolSet::none(),
            workdir: PathBuf::from("."),
            max_turns: 4,
            confirm: false,
            mcp: None,
        };
        let no_tpl = crate::turn::tests::run_args(&["--no-template"]);
        let err = apply_tools_command("on", &no_tpl, &mut agent).unwrap_err();
        assert!(err.contains("--no-template"), "{err}");
        assert!(!agent.enabled());

        let tools_json = crate::turn::tests::run_args(&["--tools-json", "tools.json"]);
        let err = apply_tools_command("read", &tools_json, &mut agent).unwrap_err();
        assert!(err.contains("--tools-json"), "{err}");
        assert!(!agent.enabled());

        // Turning tools off is still allowed even when --no-template is set.
        assert_eq!(apply_tools_command("off", &no_tpl, &mut agent), Ok(false));

        let plain = crate::turn::tests::run_args(&[]);
        assert_eq!(apply_tools_command("read", &plain, &mut agent), Ok(true));
        assert!(agent.workdir.is_absolute(), "resolved '.' workdir");
    }

    #[test]
    fn empty_cancelled_round_rolls_back_user_turn_for_mistral3_alternation() {
        use crate::agent::tests::{ScriptedStep, mock_loaded_steps};

        let _keys_lock = lock_chat_keys();
        let _ = keys::take();
        CANCEL.store(false, Ordering::SeqCst);

        let dir =
            std::env::temp_dir().join(format!("mantle-cancel-mistral3-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let save_path = dir.join("mistral.json");

        let (mut loaded, _) = mock_loaded_steps(vec![
            ScriptedStep {
                reply: Ok(String::new()),
                tokens_generated: 0,
                cancelled: true,
                capped: false,
            },
            ScriptedStep::ok("second reply"),
            ScriptedStep {
                reply: Ok(String::new()),
                tokens_generated: 0,
                cancelled: true,
                capped: false,
            },
            ScriptedStep::ok("third reply"),
        ]);
        loaded.arch = "mistral3".to_string();

        let cli = crate::turn::tests::run_args(&["-q"]);
        let mut script = Script(vec![
            "cancelled first prompt",
            "second prompt",
            "/retry",
            "third prompt",
            "/exit",
        ]);
        converse_loaded(
            &mut script,
            loaded,
            &cli,
            &config::Config::default(),
            1,
            (Some(save_path.clone()), Vec::new()),
            MediaInput::default(),
            AgentConfig {
                tools: ToolSet::read_only(),
                workdir: dir.clone(),
                max_turns: 4,
                confirm: false,
                mcp: None,
            },
        )
        .expect("converse");

        let saved = load_messages_json(&save_path).expect("saved");
        let pairs: Vec<(&str, Option<&str>)> =
            saved.iter().map(|m| (m.role.as_str(), m.text())).collect();
        assert_eq!(
            pairs,
            [
                ("user", Some("second prompt")),
                ("assistant", Some("second reply")),
                ("user", Some("third prompt")),
                ("assistant", Some("third reply")),
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A scripted conversation: two messages, a retry and an unknown command,
    /// saved after each reply in the `--messages-json` format.
    #[cfg(feature = "full-parity")]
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
            "/exit",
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
            AgentConfig {
                tools: ToolSet::none(),
                workdir: std::env::temp_dir(),
                max_turns: 4,
                confirm: false,
                mcp: None,
            },
        )
        .expect("converse");
        assert_eq!(script.0, ["never read"], "/exit stops reading");
        let saved = load_messages_json(&file).expect("saved conversation");
        let roles: Vec<&str> = saved.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "user", "assistant"]);
        assert_eq!(saved[0].text(), Some("Be brief."));
        assert_eq!(saved[3].text(), Some("Tell me a fact."));
        std::fs::remove_file(&file).ok();
    }
}
