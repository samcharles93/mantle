//! Inline Ratatui model picker with fuzzy search and family/variant drill-down.

use std::collections::BTreeSet;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};

use crossterm::event::{
    self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyEvent, KeyEventKind,
    KeyModifiers,
};
use crossterm::{execute, terminal};
use ratatui::backend::{Backend, ClearType, CrosstermBackend};
use ratatui::layout::{Constraint, Direction, Layout, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, List, ListItem, ListState, Paragraph, Scrollbar, ScrollbarOrientation,
    ScrollbarState,
};
use ratatui::{Frame, Terminal, TerminalOptions, Viewport};

use crate::catalog::{self, ModelInfo};

/// Minimum terminal dimensions required to render the inline picker cleanly.
const MIN_PICKER_COLS: u16 = 32;
const MIN_PICKER_ROWS: u16 = 8;

/// Optional speculative drafter change returned by the interactive picker:
/// - `None`: keep whatever drafter was already configured.
/// - `Some(None)`: explicitly detach any drafter (`"none"`).
/// - `Some(Some(path))`: attach `path` as the speculative drafter.
pub type DrafterChoice = Option<Option<PathBuf>>;

/// Input parameters for an interactive model selection prompt.
pub struct PickRequest<'a> {
    pub title: &'a str,
    pub base_dir: Option<&'a Path>,
    pub models: &'a [ModelInfo],
    pub drafters: &'a [ModelInfo],
    pub default_model: Option<&'a str>,
    pub allow_all: bool,
    pub context: usize,
    pub available_memory: Option<u64>,
    pub hide_drafters: bool,
    pub start_in_variants: bool,
    pub allow_drafter: bool,
    pub initial_drafter: Option<&'a Path>,
    pub drafter_only: bool,
}

/// Outcome of running the interactive model picker.
#[derive(Debug, PartialEq, Eq)]
pub enum PickOutcome {
    One {
        path: PathBuf,
        drafter: DrafterChoice,
    },
    All {
        paths: Vec<PathBuf>,
        drafter: DrafterChoice,
    },
    NoDrafter,
    Cancelled,
    Fallback,
}

/// Fuzzy match score and matched character indices inside the primary label.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FuzzyMatch {
    pub score: i64,
    pub name_hits: Vec<usize>,
}

/// Matches a whitespace-separated query against `primary` and `extra_fields`.
/// Every token must match at least one field; hits inside `primary` are
/// returned in sorted char-index order for highlighting.
pub(crate) fn fuzzy_match(query: &str, primary: &str, extra_fields: &[&str]) -> Option<FuzzyMatch> {
    let tokens: Vec<&str> = query.split_whitespace().collect();
    if tokens.is_empty() {
        return Some(FuzzyMatch {
            score: 0,
            name_hits: Vec::new(),
        });
    }
    let mut total_score = 0i64;
    let mut hits = BTreeSet::new();
    for token in tokens {
        let primary_match = score_token(token, primary);
        let extra_best = extra_fields
            .iter()
            .filter_map(|field| score_token(token, field).map(|(score, _)| score))
            .max();
        match (primary_match, extra_best) {
            (Some((p_score, p_hits)), Some(e_score)) => {
                total_score += (p_score + 200).max(e_score);
                hits.extend(p_hits);
            }
            (Some((p_score, p_hits)), None) => {
                total_score += p_score + 200;
                hits.extend(p_hits);
            }
            (None, Some(e_score)) => {
                total_score += e_score;
            }
            (None, None) => return None,
        }
    }
    Some(FuzzyMatch {
        score: total_score,
        name_hits: hits.into_iter().collect(),
    })
}

/// Matches a model against a filter query across its name, family, quantisation,
/// architecture, capabilities, and relative container path.
pub(crate) fn model_matches_query(
    model: &ModelInfo,
    base_dir: Option<&Path>,
    query: &str,
) -> Option<FuzzyMatch> {
    model_matches_query_with_name(model, &model.name, base_dir, query)
}

fn model_matches_query_with_name(
    model: &ModelInfo,
    display_name: &str,
    base_dir: Option<&Path>,
    query: &str,
) -> Option<FuzzyMatch> {
    let rel = catalog::relative_display(&model.path, base_dir);
    let thinks = if model.thinks { "thinks" } else { "" };
    let vision = if model.vision { "vision" } else { "" };
    let audio = if model.audio { "audio" } else { "" };
    let drafter = if model.is_drafter { "drafter" } else { "" };
    fuzzy_match(
        query,
        display_name,
        &[
            &model.name,
            &model.family,
            &model.quant,
            &model.arch,
            thinks,
            vision,
            audio,
            drafter,
            &rel,
        ],
    )
}

/// True when `display_name` already ends with `.{quant}` (case-insensitively),
/// so printing `quant` again in the metadata column would duplicate it.
fn quant_is_redundant(display_name: &str, quant: &str) -> bool {
    if quant.is_empty() {
        return true;
    }
    let Some(prefix_len) = display_name.len().checked_sub(quant.len() + 1) else {
        return false;
    };
    display_name.is_char_boundary(prefix_len)
        && display_name.as_bytes()[prefix_len] == b'.'
        && display_name[prefix_len + 1..].eq_ignore_ascii_case(quant)
}

fn lower_chars(text: &str) -> Vec<char> {
    text.chars()
        .map(|c| c.to_lowercase().next().unwrap_or(c))
        .collect()
}

fn is_word_boundary(raw: &[char], idx: usize) -> bool {
    if idx == 0 {
        return true;
    }
    let prev = raw[idx - 1];
    let cur = raw[idx];
    matches!(prev, '-' | '_' | '.' | '/' | ':' | ' ') || (prev.is_lowercase() && cur.is_uppercase())
}

fn score_token(token: &str, target: &str) -> Option<(i64, Vec<usize>)> {
    let q = lower_chars(token);
    if q.is_empty() {
        return Some((0, Vec::new()));
    }
    let raw: Vec<char> = target.chars().collect();
    if raw.len() < q.len() {
        return None;
    }
    let t = lower_chars(target);

    if t == q {
        let len_bonus = i64::try_from(q.len()).unwrap_or(0) * 10;
        return Some((10_000 + len_bonus, (0..raw.len()).collect()));
    }
    if t.starts_with(&q) {
        let len_bonus = i64::try_from(q.len()).unwrap_or(0) * 10;
        return Some((5_000 + len_bonus, (0..q.len()).collect()));
    }
    if let Some(best_sub) = best_contiguous_match(&q, &t, &raw) {
        return Some(best_sub);
    }
    best_subsequence_match(&q, &t, &raw)
}

fn best_contiguous_match(q: &[char], t: &[char], raw: &[char]) -> Option<(i64, Vec<usize>)> {
    let mut best: Option<(i64, usize)> = None;
    for start in 0..=t.len().saturating_sub(q.len()) {
        if &t[start..start + q.len()] != q {
            continue;
        }
        let mut score = 2_000 + i64::try_from(q.len()).unwrap_or(0) * 20;
        if is_word_boundary(raw, start) {
            score += 400;
        }
        score -= i64::try_from(start).unwrap_or(0);
        if best.is_none_or(|(b_score, _)| score > b_score) {
            best = Some((score, start));
        }
    }
    best.map(|(score, start)| (score, (start..start + q.len()).collect()))
}

fn best_subsequence_match(q: &[char], t: &[char], raw: &[char]) -> Option<(i64, Vec<usize>)> {
    let mut best: Option<(i64, Vec<usize>)> = None;
    for start in 0..t.len() {
        if t[start] != q[0] {
            continue;
        }
        let mut hits = Vec::with_capacity(q.len());
        hits.push(start);
        let mut pos = start + 1;
        for &qc in &q[1..] {
            let Some(rel) = t[pos..].iter().position(|&tc| tc == qc) else {
                hits.clear();
                break;
            };
            let idx = pos + rel;
            hits.push(idx);
            pos = idx + 1;
        }
        if hits.len() != q.len() {
            continue;
        }
        let mut score = 400i64;
        for (k, &idx) in hits.iter().enumerate() {
            if idx == 0 {
                score += 40;
            } else if is_word_boundary(raw, idx) {
                score += 35;
            }
            if k > 0 {
                let gap = idx - hits[k - 1] - 1;
                if gap == 0 {
                    score += 40;
                } else {
                    score -= i64::try_from(gap).unwrap_or(0) * 5;
                }
            }
        }
        score -= i64::try_from(start).unwrap_or(0);
        if best.as_ref().is_none_or(|(b_score, _)| score > *b_score) {
            best = Some((score, hits));
        }
    }
    best
}

#[derive(Clone, Debug)]
struct Theme {
    accent: Style,
    selected: Style,
    match_hl: Style,
    muted: Style,
    border: Style,
    quant: Style,
    fit_ok: Style,
    fit_bad: Style,
    badge_thinks: Style,
    badge_vision: Style,
    badge_audio: Style,
    badge_drafter: Style,
    default_star: Style,
}

impl Theme {
    fn new(colour: bool) -> Self {
        if !colour {
            return Self {
                accent: Style::default().add_modifier(Modifier::BOLD),
                selected: Style::default().add_modifier(Modifier::BOLD),
                match_hl: Style::default().add_modifier(Modifier::UNDERLINED),
                muted: Style::default(),
                border: Style::default(),
                quant: Style::default(),
                fit_ok: Style::default(),
                fit_bad: Style::default(),
                badge_thinks: Style::default(),
                badge_vision: Style::default(),
                badge_audio: Style::default(),
                badge_drafter: Style::default(),
                default_star: Style::default().add_modifier(Modifier::BOLD),
            };
        }
        Self {
            accent: Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
            selected: Style::default().add_modifier(Modifier::BOLD),
            match_hl: Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD | Modifier::UNDERLINED),
            muted: Style::default().add_modifier(Modifier::DIM),
            border: Style::default().add_modifier(Modifier::DIM),
            quant: Style::default().fg(Color::Cyan),
            fit_ok: Style::default().fg(Color::Green),
            fit_bad: Style::default().fg(Color::Red),
            badge_thinks: Style::default().fg(Color::Magenta),
            badge_vision: Style::default().fg(Color::Blue),
            badge_audio: Style::default().fg(Color::Cyan),
            badge_drafter: Style::default().fg(Color::Yellow),
            default_star: Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        }
    }
}

fn strip_drafter_tag(family: &str) -> &str {
    let lower = family.to_ascii_lowercase();
    for marker in [
        "-dflash", "-dspine", "-dspark", "_dflash", "_dspine", "_dspark",
    ] {
        if let Some(pos) = lower.find(marker)
            && pos > 0
            && family.is_char_boundary(pos)
        {
            return &family[..pos];
        }
    }
    family
}

/// Scores how closely a drafter's family matches a highlighted target family:
/// `2` when the drafter base matches the target family directly, `1` when one
/// contains the other (for example `Swift-Qwen4-35B-A3B` and
/// `Qwen4-35B-A3B-DSpine2-b8`), and `0` otherwise.
fn drafter_affinity(drafter: &ModelInfo, target_family: Option<&str>) -> u8 {
    let Some(target) = target_family.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0;
    };
    let base = strip_drafter_tag(&drafter.family);
    if base.is_empty() {
        return 0;
    }
    let t_low = target.to_ascii_lowercase();
    let b_low = base.to_ascii_lowercase();
    if t_low == b_low || t_low.starts_with(&format!("{b_low}-")) {
        2
    } else if t_low.contains(&b_low) || b_low.contains(&t_low) {
        1
    } else {
        0
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SavedView {
    mode: Mode,
    query: String,
    cursor: usize,
    selected_key: Option<String>,
    offset: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Mode {
    Families,
    Variants {
        family: String,
        from_families: bool,
        saved_family_key: Option<String>,
        saved_family_offset: usize,
    },
    Drafters {
        target_family: Option<String>,
        saved: Option<Box<SavedView>>,
    },
}

#[derive(Clone, Debug)]
enum VisibleItem {
    Family {
        family: String,
        variants: Vec<ModelInfo>,
        has_default: bool,
    },
    Variant {
        info: ModelInfo,
        is_default: bool,
        hits: Vec<usize>,
    },
    AllVariants {
        paths: Vec<PathBuf>,
    },
    NoDrafter {
        is_active: bool,
    },
    Drafter {
        info: ModelInfo,
        is_active: bool,
        affinity: u8,
        hits: Vec<usize>,
    },
}

impl VisibleItem {
    fn stable_key(&self) -> String {
        match self {
            Self::Family { family, .. } => format!("f:{family}"),
            Self::Variant { info, .. } => format!("v:{}", info.path.display()),
            Self::AllVariants { .. } => "all".to_string(),
            Self::NoDrafter { .. } => "d:none".to_string(),
            Self::Drafter { info, .. } => format!("d:{}", info.path.display()),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Action {
    Continue,
    Done(PickOutcome),
}

struct PickerState {
    title: String,
    base_dir: Option<PathBuf>,
    all_models: Vec<ModelInfo>,
    drafter_pool: Vec<ModelInfo>,
    display_names: std::collections::HashMap<PathBuf, String>,
    default_model: Option<String>,
    allow_all: bool,
    allow_drafter: bool,
    drafter_only: bool,
    initial_drafter: Option<PathBuf>,
    drafter_choice: DrafterChoice,
    context: usize,
    available_memory: Option<u64>,
    has_drafters: bool,
    has_non_drafters: bool,
    show_drafters: bool,
    mode: Mode,
    query: String,
    cursor: usize,
    items: Vec<VisibleItem>,
    list_state: ListState,
}

impl PickerState {
    fn new(req: &PickRequest<'_>) -> Self {
        let mut drafter_pool: Vec<ModelInfo> = Vec::new();
        for info in req.models.iter().chain(req.drafters.iter()) {
            if info.is_drafter && !drafter_pool.iter().any(|d| d.path == info.path) {
                drafter_pool.push(info.clone());
            }
        }
        let has_drafters = req.models.iter().any(|m| m.is_drafter);
        let has_non_drafters = req.models.iter().any(|m| !m.is_drafter);
        // Show drafters automatically if nothing else exists in the set.
        let show_drafters = (!req.hide_drafters || !has_non_drafters) && !req.allow_drafter;
        let mode = if req.drafter_only {
            Mode::Drafters {
                target_family: (!req.title.is_empty()).then(|| req.title.to_string()),
                saved: None,
            }
        } else if req.start_in_variants {
            Mode::Variants {
                family: req.title.to_string(),
                from_families: false,
                saved_family_key: None,
                saved_family_offset: 0,
            }
        } else {
            Mode::Families
        };
        let mut combined_for_names: Vec<ModelInfo> = req.models.to_vec();
        for d in &drafter_pool {
            if !combined_for_names.iter().any(|m| m.path == d.path) {
                combined_for_names.push(d.clone());
            }
        }
        let display_names: std::collections::HashMap<PathBuf, String> = combined_for_names
            .iter()
            .zip(catalog::display_variant_names(&combined_for_names))
            .map(|(m, label)| (m.path.clone(), label))
            .collect();
        let mut state = Self {
            title: crate::text::sanitize_terminal(req.title, false).into_owned(),
            base_dir: req.base_dir.map(Path::to_path_buf),
            all_models: req.models.to_vec(),
            drafter_pool,
            display_names,
            default_model: req.default_model.map(str::to_string),
            allow_all: req.allow_all,
            allow_drafter: req.allow_drafter,
            drafter_only: req.drafter_only,
            initial_drafter: req.initial_drafter.map(Path::to_path_buf),
            drafter_choice: None,
            context: req.context,
            available_memory: req.available_memory,
            has_drafters,
            has_non_drafters,
            show_drafters,
            mode,
            query: String::new(),
            cursor: 0,
            items: Vec::new(),
            list_state: ListState::default(),
        };
        state.rebuild_items(None);
        if req.drafter_only {
            state.select_initial_drafter();
        } else {
            state.select_default();
        }
        state
    }

    fn display_name<'a>(&'a self, info: &'a ModelInfo) -> &'a str {
        self.display_names
            .get(&info.path)
            .map(String::as_str)
            .unwrap_or(&info.name)
    }

    fn effective_drafter(&self) -> Option<&Path> {
        match &self.drafter_choice {
            Some(Some(path)) => Some(path.as_path()),
            Some(None) => None,
            None => self.initial_drafter.as_deref(),
        }
    }

    fn effective_drafter_label(&self) -> Option<String> {
        let path = self.effective_drafter()?;
        let label = self
            .display_names
            .get(path)
            .cloned()
            .or_else(|| {
                self.drafter_pool
                    .iter()
                    .find(|d| d.path == path)
                    .map(|d| d.name.clone())
            })
            .unwrap_or_else(|| catalog::model_name(path));
        Some(crate::text::sanitize_terminal(&label, false).into_owned())
    }

    fn can_attach_drafter(&self) -> bool {
        self.allow_drafter && !self.drafter_only && !self.drafter_pool.is_empty()
    }

    fn highlighted_target_family(&self) -> Option<String> {
        if let Some(idx) = self.list_state.selected()
            && let Some(item) = self.items.get(idx)
        {
            match item {
                VisibleItem::Family { family, .. } => return Some(family.clone()),
                VisibleItem::Variant { info, .. } => return Some(info.family.clone()),
                _ => {}
            }
        }
        match &self.mode {
            Mode::Variants { family, .. } => Some(family.clone()),
            _ => None,
        }
    }

    fn scoped_family(&self) -> Option<&str> {
        match &self.mode {
            Mode::Variants {
                family,
                from_families: true,
                ..
            } if self.query.trim().is_empty() => Some(family.as_str()),
            _ => None,
        }
    }

    fn can_toggle_drafters(&self) -> bool {
        if self.allow_drafter || self.drafter_only || matches!(self.mode, Mode::Drafters { .. }) {
            return false;
        }
        if let Some(family) = self.scoped_family() {
            let has_d = self
                .all_models
                .iter()
                .any(|m| m.is_drafter && m.family == family);
            let has_n = self
                .all_models
                .iter()
                .any(|m| !m.is_drafter && m.family == family);
            return has_d && has_n;
        }
        self.has_drafters && self.has_non_drafters
    }

    fn hidden_drafter_count(&self) -> usize {
        if self.show_drafters || self.allow_drafter || self.drafter_only {
            return 0;
        }
        if let Some(family) = self.scoped_family() {
            return self
                .all_models
                .iter()
                .filter(|m| m.is_drafter && m.family == family)
                .count();
        }
        self.all_models.iter().filter(|m| m.is_drafter).count()
    }

    fn visible_models(&self) -> Vec<ModelInfo> {
        self.all_models
            .iter()
            .filter(|m| self.show_drafters || !m.is_drafter)
            .cloned()
            .collect()
    }

    fn is_default(&self, name: &str) -> bool {
        self.default_model
            .as_deref()
            .is_some_and(|d| d.eq_ignore_ascii_case(name))
    }

    fn selected_key(&self) -> Option<String> {
        self.list_state
            .selected()
            .and_then(|idx| self.items.get(idx))
            .map(VisibleItem::stable_key)
    }

    fn rebuild_items(&mut self, prefer_key: Option<String>) {
        let keep_key = prefer_key.or_else(|| self.selected_key());
        let visible = self.visible_models();
        let query = self.query.trim();
        let mut next = Vec::new();

        match &self.mode {
            Mode::Families if query.is_empty() => {
                for group in catalog::families(visible) {
                    let family = group[0].family.clone();
                    let has_default = group.iter().any(|m| self.is_default(&m.name));
                    next.push(VisibleItem::Family {
                        family,
                        variants: group,
                        has_default,
                    });
                }
            }
            Mode::Families => {
                let mut matched: Vec<(i64, bool, ModelInfo, Vec<usize>)> = visible
                    .into_iter()
                    .filter_map(|info| {
                        let label = self.display_name(&info);
                        let m = model_matches_query_with_name(
                            &info,
                            label,
                            self.base_dir.as_deref(),
                            query,
                        )?;
                        let is_def = self.is_default(&info.name);
                        Some((m.score, is_def, info, m.name_hits))
                    })
                    .collect();
                matched.sort_by(|a, b| {
                    b.0.cmp(&a.0)
                        .then_with(|| b.1.cmp(&a.1))
                        .then_with(|| {
                            self.display_name(&a.2)
                                .to_lowercase()
                                .cmp(&self.display_name(&b.2).to_lowercase())
                        })
                        .then_with(|| a.2.path.cmp(&b.2.path))
                });
                for (_, is_default, info, hits) in matched {
                    next.push(VisibleItem::Variant {
                        info,
                        is_default,
                        hits,
                    });
                }
            }
            Mode::Variants {
                family,
                from_families,
                ..
            } => {
                let mut scoped: Vec<ModelInfo> = if *from_families {
                    visible
                        .into_iter()
                        .filter(|m| m.family == *family)
                        .collect()
                } else {
                    visible
                };
                scoped.sort_by(|a, b| {
                    self.display_name(a)
                        .to_lowercase()
                        .cmp(&self.display_name(b).to_lowercase())
                        .then_with(|| a.path.cmp(&b.path))
                });
                if query.is_empty() {
                    if self.allow_all && scoped.len() > 1 {
                        next.push(VisibleItem::AllVariants {
                            paths: scoped.iter().map(|m| m.path.clone()).collect(),
                        });
                    }
                    for info in scoped {
                        let is_default = self.is_default(&info.name);
                        next.push(VisibleItem::Variant {
                            info,
                            is_default,
                            hits: Vec::new(),
                        });
                    }
                } else {
                    let mut matched: Vec<(i64, bool, ModelInfo, Vec<usize>)> = scoped
                        .into_iter()
                        .filter_map(|info| {
                            let label = self.display_name(&info);
                            let m = model_matches_query_with_name(
                                &info,
                                label,
                                self.base_dir.as_deref(),
                                query,
                            )?;
                            let is_def = self.is_default(&info.name);
                            Some((m.score, is_def, info, m.name_hits))
                        })
                        .collect();
                    matched.sort_by(|a, b| {
                        b.0.cmp(&a.0)
                            .then_with(|| b.1.cmp(&a.1))
                            .then_with(|| {
                                self.display_name(&a.2)
                                    .to_lowercase()
                                    .cmp(&self.display_name(&b.2).to_lowercase())
                            })
                            .then_with(|| a.2.path.cmp(&b.2.path))
                    });
                    for (_, is_default, info, hits) in matched {
                        next.push(VisibleItem::Variant {
                            info,
                            is_default,
                            hits,
                        });
                    }
                }
            }
            Mode::Drafters { target_family, .. } => {
                let active_path = self.effective_drafter().map(Path::to_path_buf);
                let none_active = active_path.is_none();
                if query.is_empty() {
                    next.push(VisibleItem::NoDrafter {
                        is_active: none_active,
                    });
                    let mut drafters: Vec<(u8, ModelInfo)> = self
                        .drafter_pool
                        .iter()
                        .map(|info| {
                            (
                                drafter_affinity(info, target_family.as_deref()),
                                info.clone(),
                            )
                        })
                        .collect();
                    drafters.sort_by(|a, b| {
                        b.0.cmp(&a.0)
                            .then_with(|| {
                                self.display_name(&a.1)
                                    .to_lowercase()
                                    .cmp(&self.display_name(&b.1).to_lowercase())
                            })
                            .then_with(|| a.1.path.cmp(&b.1.path))
                    });
                    for (affinity, info) in drafters {
                        let is_active = active_path.as_deref() == Some(info.path.as_path());
                        next.push(VisibleItem::Drafter {
                            info,
                            is_active,
                            affinity,
                            hits: Vec::new(),
                        });
                    }
                } else {
                    if fuzzy_match(query, "none", &["off", "disable", "clear", "no drafter"])
                        .is_some()
                    {
                        next.push(VisibleItem::NoDrafter {
                            is_active: none_active,
                        });
                    }
                    let mut matched: Vec<(i64, u8, ModelInfo, Vec<usize>)> = self
                        .drafter_pool
                        .iter()
                        .filter_map(|info| {
                            let label = self.display_name(info);
                            let m = model_matches_query_with_name(
                                info,
                                label,
                                self.base_dir.as_deref(),
                                query,
                            )?;
                            let affinity = drafter_affinity(info, target_family.as_deref());
                            Some((m.score, affinity, info.clone(), m.name_hits))
                        })
                        .collect();
                    matched.sort_by(|a, b| {
                        b.0.cmp(&a.0)
                            .then_with(|| b.1.cmp(&a.1))
                            .then_with(|| {
                                self.display_name(&a.2)
                                    .to_lowercase()
                                    .cmp(&self.display_name(&b.2).to_lowercase())
                            })
                            .then_with(|| a.2.path.cmp(&b.2.path))
                    });
                    for (_, affinity, info, hits) in matched {
                        let is_active = active_path.as_deref() == Some(info.path.as_path());
                        next.push(VisibleItem::Drafter {
                            info,
                            is_active,
                            affinity,
                            hits,
                        });
                    }
                }
            }
        }

        self.items = next;
        if self.items.is_empty() {
            self.list_state.select(None);
            *self.list_state.offset_mut() = 0;
        } else {
            let restored = keep_key
                .as_deref()
                .and_then(|key| self.items.iter().position(|item| item.stable_key() == key));
            let clamped = restored.unwrap_or_else(|| {
                self.list_state
                    .selected()
                    .unwrap_or(0)
                    .min(self.items.len() - 1)
            });
            self.list_state.select(Some(clamped));
        }
    }

    fn select_default(&mut self) {
        if self.items.is_empty() {
            self.list_state.select(None);
            return;
        }
        let default_pos = self.items.iter().position(|item| match item {
            VisibleItem::Family { has_default, .. } => *has_default,
            VisibleItem::Variant { is_default, .. } => *is_default,
            VisibleItem::AllVariants { .. }
            | VisibleItem::NoDrafter { .. }
            | VisibleItem::Drafter { .. } => false,
        });
        let initial = default_pos.unwrap_or_else(|| {
            if matches!(self.items.first(), Some(VisibleItem::AllVariants { .. }))
                && self.items.len() > 1
            {
                1
            } else {
                0
            }
        });
        self.list_state.select(Some(initial));
    }

    fn select_initial_drafter(&mut self) {
        if self.items.is_empty() {
            self.list_state.select(None);
            return;
        }
        let active_drafter = self.items.iter().position(|item| {
            matches!(
                item,
                VisibleItem::Drafter {
                    is_active: true,
                    ..
                }
            )
        });
        let preferred = active_drafter
            .or_else(|| {
                self.items.iter().position(
                    |item| matches!(item, VisibleItem::Drafter { affinity, .. } if *affinity > 0),
                )
            })
            .or_else(|| {
                self.items
                    .iter()
                    .position(|item| matches!(item, VisibleItem::Drafter { .. }))
            })
            .unwrap_or(0);
        self.list_state.select(Some(preferred));
    }

    fn open_drafter_picker(&mut self) {
        if !self.can_attach_drafter() || matches!(self.mode, Mode::Drafters { .. }) {
            return;
        }
        let target_family = self.highlighted_target_family();
        let saved = SavedView {
            mode: self.mode.clone(),
            query: std::mem::take(&mut self.query),
            cursor: self.cursor,
            selected_key: self.selected_key(),
            offset: self.list_state.offset(),
        };
        self.cursor = 0;
        self.mode = Mode::Drafters {
            target_family,
            saved: Some(Box::new(saved)),
        };
        self.rebuild_items(None);
        self.select_initial_drafter();
    }

    fn pop_from_drafters(&mut self) -> bool {
        let Mode::Drafters {
            saved: Some(saved), ..
        } = &self.mode
        else {
            return false;
        };
        let saved = (**saved).clone();
        self.mode = saved.mode;
        self.query = saved.query;
        self.cursor = saved.cursor;
        self.rebuild_items(saved.selected_key);
        *self.list_state.offset_mut() = saved.offset;
        true
    }

    fn move_selection(&mut self, delta: isize) {
        if self.items.is_empty() {
            self.list_state.select(None);
            return;
        }
        let cur = self.list_state.selected().unwrap_or(0) as isize;
        let max = (self.items.len() - 1) as isize;
        let next = (cur + delta).clamp(0, max) as usize;
        self.list_state.select(Some(next));
    }

    fn drill_into_family(&mut self, family: String) {
        let saved_key = self.selected_key();
        let saved_offset = self.list_state.offset();
        self.mode = Mode::Variants {
            family,
            from_families: true,
            saved_family_key: saved_key,
            saved_family_offset: saved_offset,
        };
        self.query.clear();
        self.cursor = 0;
        self.rebuild_items(None);
        self.select_default();
    }

    fn pop_to_families(&mut self) -> bool {
        let Mode::Variants {
            from_families: true,
            saved_family_key,
            saved_family_offset,
            ..
        } = &self.mode
        else {
            return false;
        };
        let key = saved_family_key.clone();
        let offset = *saved_family_offset;
        self.mode = Mode::Families;
        self.query.clear();
        self.cursor = 0;
        self.rebuild_items(key);
        *self.list_state.offset_mut() = offset;
        true
    }

    fn clear_query(&mut self) {
        self.query.clear();
        self.cursor = 0;
        self.rebuild_items(None);
        if matches!(self.mode, Mode::Drafters { .. }) {
            self.select_initial_drafter();
        } else {
            self.select_default();
        }
    }

    fn insert_char(&mut self, ch: char) {
        let byte_idx = char_to_byte(&self.query, self.cursor);
        self.query.insert(byte_idx, ch);
        self.cursor += 1;
        self.rebuild_items(None);
    }

    fn insert_paste(&mut self, text: &str) {
        let clean: String = text
            .chars()
            .filter(|c| !matches!(c, '\r' | '\n') && !c.is_control())
            .collect();
        if clean.is_empty() {
            return;
        }
        let byte_idx = char_to_byte(&self.query, self.cursor);
        self.query.insert_str(byte_idx, &clean);
        self.cursor += clean.chars().count();
        self.rebuild_items(None);
    }

    fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let start = char_to_byte(&self.query, self.cursor - 1);
        let end = char_to_byte(&self.query, self.cursor);
        self.query.drain(start..end);
        self.cursor -= 1;
        self.rebuild_items(None);
    }

    fn delete_at_cursor(&mut self) {
        let len = self.query.chars().count();
        if self.cursor >= len {
            return;
        }
        let start = char_to_byte(&self.query, self.cursor);
        let end = char_to_byte(&self.query, self.cursor + 1);
        self.query.drain(start..end);
        self.rebuild_items(None);
    }

    fn kill_word_back(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let chars: Vec<char> = self.query.chars().collect();
        let mut pos = self.cursor;
        while pos > 0 && chars[pos - 1].is_whitespace() {
            pos -= 1;
        }
        while pos > 0 && !chars[pos - 1].is_whitespace() {
            pos -= 1;
        }
        let start = char_to_byte(&self.query, pos);
        let end = char_to_byte(&self.query, self.cursor);
        self.query.drain(start..end);
        self.cursor = pos;
        self.rebuild_items(None);
    }

    fn activate_selected(&mut self) -> Action {
        let Some(idx) = self.list_state.selected() else {
            return Action::Continue;
        };
        let Some(item) = self.items.get(idx).cloned() else {
            return Action::Continue;
        };
        match item {
            VisibleItem::Family {
                family, variants, ..
            } => {
                if variants.len() == 1 {
                    Action::Done(PickOutcome::One {
                        path: variants[0].path.clone(),
                        drafter: self.drafter_choice.clone(),
                    })
                } else {
                    self.drill_into_family(family);
                    Action::Continue
                }
            }
            VisibleItem::Variant { info, .. } => Action::Done(PickOutcome::One {
                path: info.path,
                drafter: self.drafter_choice.clone(),
            }),
            VisibleItem::AllVariants { paths } => Action::Done(PickOutcome::All {
                paths,
                drafter: self.drafter_choice.clone(),
            }),
            VisibleItem::NoDrafter { .. } => {
                if self.drafter_only {
                    Action::Done(PickOutcome::NoDrafter)
                } else {
                    self.drafter_choice = Some(None);
                    self.pop_from_drafters();
                    Action::Continue
                }
            }
            VisibleItem::Drafter { info, .. } => {
                if self.drafter_only {
                    Action::Done(PickOutcome::One {
                        path: info.path,
                        drafter: None,
                    })
                } else {
                    self.drafter_choice = Some(Some(info.path));
                    self.pop_from_drafters();
                    Action::Continue
                }
            }
        }
    }

    fn all_current_variants(&self) -> Option<Vec<PathBuf>> {
        if !self.allow_all || !matches!(self.mode, Mode::Variants { .. }) {
            return None;
        }
        let paths: Vec<PathBuf> = self
            .items
            .iter()
            .filter_map(|item| match item {
                VisibleItem::Variant { info, .. } => Some(info.path.clone()),
                _ => None,
            })
            .collect();
        (!paths.is_empty()).then_some(paths)
    }

    fn handle_event(&mut self, event: &Event, page_size: usize) -> Action {
        match event {
            Event::Paste(text) => {
                self.insert_paste(text);
                Action::Continue
            }
            Event::Resize(_, _) => Action::Continue,
            Event::Key(key) => self.handle_key(*key, page_size),
            _ => Action::Continue,
        }
    }

    fn handle_key(&mut self, key: KeyEvent, page_size: usize) -> Action {
        if key.kind == KeyEventKind::Release {
            return Action::Continue;
        }
        let is_press = key.kind == KeyEventKind::Press;
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let step = page_size.max(1) as isize;

        match key.code {
            KeyCode::Char('c') if ctrl => return Action::Done(PickOutcome::Cancelled),
            KeyCode::Char('d') if ctrl => {
                if self.query.is_empty() {
                    return Action::Done(PickOutcome::Cancelled);
                }
                self.delete_at_cursor();
                return Action::Continue;
            }
            KeyCode::Char('u') if ctrl => {
                self.clear_query();
                return Action::Continue;
            }
            KeyCode::Char('w') if ctrl => {
                self.kill_word_back();
                return Action::Continue;
            }
            KeyCode::Char('p' | 'k') if ctrl => {
                self.move_selection(-1);
                return Action::Continue;
            }
            KeyCode::Char('n' | 'j') if ctrl => {
                self.move_selection(1);
                return Action::Continue;
            }
            KeyCode::Char('a') if ctrl => {
                if is_press && let Some(paths) = self.all_current_variants() {
                    return Action::Done(PickOutcome::All {
                        paths,
                        drafter: self.drafter_choice.clone(),
                    });
                }
                self.cursor = 0;
                return Action::Continue;
            }
            KeyCode::Char('e') if ctrl => {
                self.cursor = self.query.chars().count();
                return Action::Continue;
            }
            KeyCode::Char('o') if ctrl => {
                if is_press {
                    if matches!(self.mode, Mode::Drafters { saved: Some(_), .. }) {
                        self.pop_from_drafters();
                    } else if self.can_attach_drafter() {
                        self.open_drafter_picker();
                    } else if self.can_toggle_drafters() {
                        self.show_drafters = !self.show_drafters;
                        self.rebuild_items(None);
                    }
                }
                return Action::Continue;
            }
            KeyCode::Up => self.move_selection(-1),
            KeyCode::Down => self.move_selection(1),
            KeyCode::PageUp => self.move_selection(-step),
            KeyCode::PageDown => self.move_selection(step),
            KeyCode::Home => self.move_selection(-(self.items.len() as isize)),
            KeyCode::End => self.move_selection(self.items.len() as isize),
            KeyCode::Right => {
                if is_press
                    && matches!(self.mode, Mode::Families)
                    && self.query.trim().is_empty()
                    && let Some(idx) = self.list_state.selected()
                    && let Some(VisibleItem::Family {
                        family, variants, ..
                    }) = self.items.get(idx).cloned()
                    && variants.len() > 1
                {
                    self.drill_into_family(family);
                    return Action::Continue;
                }
                let len = self.query.chars().count();
                if self.cursor < len {
                    self.cursor += 1;
                }
            }
            KeyCode::Left => {
                if is_press && self.query.is_empty() {
                    if self.pop_from_drafters() {
                        return Action::Continue;
                    }
                    if matches!(
                        self.mode,
                        Mode::Variants {
                            from_families: true,
                            ..
                        }
                    ) {
                        self.pop_to_families();
                        return Action::Continue;
                    }
                }
                if self.cursor > 0 {
                    self.cursor -= 1;
                }
            }
            KeyCode::Enter if is_press => return self.activate_selected(),
            KeyCode::Esc if is_press => {
                if !self.query.is_empty() {
                    self.clear_query();
                } else if !self.pop_from_drafters() && !self.pop_to_families() {
                    return Action::Done(PickOutcome::Cancelled);
                }
            }
            KeyCode::Backspace => {
                if !self.query.is_empty() {
                    self.backspace();
                } else if is_press && !self.pop_from_drafters() {
                    self.pop_to_families();
                }
            }
            KeyCode::Delete => self.delete_at_cursor(),
            KeyCode::Char(ch) if !ctrl && !alt && !ch.is_control() => {
                self.insert_char(ch);
            }
            _ => {}
        }
        Action::Continue
    }

    fn header_title(&self) -> String {
        match &self.mode {
            Mode::Families => format!(" mantle · {} ", self.title),
            Mode::Variants { family, .. } => {
                let clean = crate::text::sanitize_terminal(family, false);
                format!(" mantle · {clean} ")
            }
            Mode::Drafters { target_family, .. } => match target_family.as_deref() {
                Some(family) if !family.is_empty() => {
                    let clean = crate::text::sanitize_terminal(family, false);
                    if self.drafter_only {
                        format!(" mantle · drafter · {clean} ")
                    } else {
                        format!(" mantle · attach drafter · {clean} ")
                    }
                }
                _ => " mantle · attach drafter ".to_string(),
            },
        }
    }

    fn header_badge(&self) -> String {
        let draft_note = if matches!(self.mode, Mode::Drafters { .. }) {
            String::new()
        } else {
            self.effective_drafter_label()
                .map_or_else(String::new, |name| format!(" · draft: {name}"))
        };
        let hidden = self.hidden_drafter_count();
        let hidden_note = match hidden {
            0 => String::new(),
            1 => " · 1 drafter hidden".to_string(),
            n => format!(" · {n} drafters hidden"),
        };
        let query = self.query.trim();
        if !query.is_empty() {
            let total = match &self.mode {
                Mode::Drafters { .. } => self.drafter_pool.len(),
                _ => self.visible_models().len(),
            };
            format!(
                " {}/{total} matches{hidden_note}{draft_note} ",
                self.items.len()
            )
        } else {
            match &self.mode {
                Mode::Families => {
                    let count = self.visible_models().len();
                    format!(" {count} models{hidden_note}{draft_note} ")
                }
                Mode::Variants { .. } => {
                    let count = self
                        .items
                        .iter()
                        .filter(|i| matches!(i, VisibleItem::Variant { .. }))
                        .count();
                    format!(" {count} variants{hidden_note}{draft_note} ")
                }
                Mode::Drafters { .. } => {
                    let count = self.drafter_pool.len();
                    match count {
                        1 => " 1 drafter ".to_string(),
                        n => format!(" {n} drafters "),
                    }
                }
            }
        }
    }

    fn footer_hints(&self, width: u16) -> String {
        let in_drafter_subview = matches!(self.mode, Mode::Drafters { saved: Some(_), .. });
        let in_drill = in_drafter_subview
            || matches!(
                self.mode,
                Mode::Variants {
                    from_families: true,
                    ..
                }
            );
        if width < 74 {
            let back = if !self.query.is_empty() {
                "Esc clear"
            } else if in_drill {
                "← back"
            } else {
                "Esc"
            };
            if self.can_attach_drafter() && !in_drafter_subview && width >= 54 {
                return format!(" ↑↓ · Enter · Ctrl-O draft · {back} ");
            }
            return format!(" ↑↓ · Enter · {back} ");
        }
        let mut parts = vec!["↑↓ move"];
        match &self.mode {
            Mode::Families if self.query.trim().is_empty() => parts.push("→/Enter select"),
            Mode::Drafters { .. } => parts.push("Enter attach"),
            _ => parts.push("Enter select"),
        }
        if in_drill && self.query.is_empty() {
            parts.push("←/Esc back");
        } else if !self.query.is_empty() {
            parts.push("Esc clear");
        } else {
            parts.push("type to filter");
        }
        if self.allow_all && matches!(self.mode, Mode::Variants { .. }) {
            parts.push("Ctrl-A all");
        }
        if !in_drafter_subview {
            if self.can_attach_drafter() {
                if self.effective_drafter().is_some() {
                    parts.push("Ctrl-O change drafter");
                } else {
                    parts.push("Ctrl-O attach drafter");
                }
            } else if self.can_toggle_drafters() {
                parts.push("Ctrl-O drafters");
            }
        }
        if self.query.is_empty() && !in_drill {
            parts.push("Esc cancel");
        }
        format!(" {} ", parts.join(" · "))
    }

    fn render(&mut self, frame: &mut Frame, theme: &Theme) {
        let area = frame.area();
        if area.width < 16 || area.height < 5 {
            let msg = Paragraph::new("Resize terminal or press Esc").style(theme.muted);
            frame.render_widget(msg, area);
            return;
        }

        let top_title = truncate_chars(
            &self.header_title(),
            usize::from(area.width.saturating_sub(4)),
        );
        let badge = self.header_badge();
        let bottom_hints = truncate_chars(
            &self.footer_hints(area.width),
            usize::from(area.width.saturating_sub(4)),
        );

        let mut block = Block::bordered()
            .border_type(BorderType::Rounded)
            .border_style(theme.border)
            .title_top(Line::from(Span::styled(top_title, theme.accent)));
        if usize::from(area.width) > badge.chars().count() + 18 {
            block = block.title_top(Line::from(Span::styled(badge, theme.muted)).right_aligned());
        }
        block = block.title_bottom(Line::from(Span::styled(bottom_hints, theme.muted)));

        let inner = block.inner(area);
        frame.render_widget(block, area);
        if inner.width == 0 || inner.height < 3 {
            return;
        }

        let detail_rows = match inner.height {
            0..=5 => 0,
            6 => 1,
            _ => 2,
        };
        let mut constraints = vec![
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(1),
        ];
        if detail_rows > 0 {
            constraints.push(Constraint::Length(1));
            constraints.push(Constraint::Length(detail_rows));
        }
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints(constraints)
            .split(inner);

        self.render_search_bar(frame, chunks[0], theme);
        self.render_separator(frame, chunks[1], theme);
        self.render_list(frame, chunks[2], theme);
        if detail_rows > 0 {
            self.render_separator(frame, chunks[3], theme);
            self.render_details(frame, chunks[4], theme);
        }
    }

    fn render_search_bar(&self, frame: &mut Frame, area: Rect, theme: &Theme) {
        let prefix = " ❯ ";
        let prefix_chars = prefix.chars().count();
        let max_q = usize::from(area.width).saturating_sub(prefix_chars + 1);
        let q_chars: Vec<char> = self.query.chars().collect();
        let scroll = self.cursor.saturating_sub(max_q);
        let shown: String = q_chars.iter().skip(scroll).take(max_q).collect();

        let line = if self.query.is_empty() {
            let hint = truncate_chars("filter by name, quant, arch, vision, audio…", max_q.max(1));
            Line::from(vec![
                Span::styled(prefix, theme.accent),
                Span::styled(hint, theme.muted),
            ])
        } else {
            Line::from(vec![Span::styled(prefix, theme.accent), Span::raw(shown)])
        };
        frame.render_widget(Paragraph::new(line), area);

        let cursor_col = prefix_chars + self.cursor.saturating_sub(scroll);
        let x = area.x
            + u16::try_from(cursor_col)
                .unwrap_or(0)
                .min(area.width.saturating_sub(1));
        frame.set_cursor_position(Position::new(x, area.y));
    }

    fn render_separator(&self, frame: &mut Frame, area: Rect, theme: &Theme) {
        let rule = "─".repeat(usize::from(area.width));
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(rule, theme.border))),
            area,
        );
    }

    fn render_list(&mut self, frame: &mut Frame, area: Rect, theme: &Theme) {
        if self.items.is_empty() {
            let query = crate::text::sanitize_terminal(self.query.trim(), false);
            let noun = if matches!(self.mode, Mode::Drafters { .. }) {
                "drafters"
            } else {
                "models"
            };
            let mut spans = vec![Span::styled(
                format!("  No {noun} match \"{query}\""),
                theme.muted,
            )];
            if !matches!(self.mode, Mode::Drafters { .. })
                && !self.show_drafters
                && self
                    .drafter_pool
                    .iter()
                    .any(|m| model_matches_query(m, self.base_dir.as_deref(), &query).is_some())
            {
                let hint = if self.can_attach_drafter() {
                    " · press Ctrl-O to attach a drafter"
                } else {
                    " · press Ctrl-O to include hidden drafters"
                };
                spans.push(Span::styled(hint, theme.badge_drafter));
            }
            frame.render_widget(Paragraph::new(Line::from(spans)), area);
            return;
        }

        let needs_scroll = self.items.len() > usize::from(area.height);
        let row_width = usize::from(area.width).saturating_sub(if needs_scroll { 2 } else { 0 });
        let selected = self.list_state.selected();

        // Precompute aligned column widths over visible rows so names, counts,
        // quants, and sizes line up cleanly across the viewport.
        let mut max_name = 12usize;
        let mut max_quant = 0usize;
        for item in &self.items {
            match item {
                VisibleItem::Family {
                    family, variants, ..
                } => {
                    max_name = max_name.max(family.chars().count());
                    if variants.len() == 1 {
                        max_quant = max_quant.max(variants[0].quant.chars().count());
                    }
                }
                VisibleItem::Variant { info, .. } | VisibleItem::Drafter { info, .. } => {
                    let label = self.display_name(info);
                    max_name = max_name.max(label.chars().count());
                    if !quant_is_redundant(label, &info.quant) {
                        max_quant = max_quant.max(info.quant.chars().count());
                    }
                }
                VisibleItem::AllVariants { .. } | VisibleItem::NoDrafter { .. } => {}
            }
        }
        let name_cap = row_width.saturating_sub(24).max(12);
        let name_col = max_name.min(name_cap);
        let quant_col = max_quant.min(20);

        let list_items: Vec<ListItem> = self
            .items
            .iter()
            .enumerate()
            .map(|(idx, item)| {
                let is_sel = selected == Some(idx);
                ListItem::new(self.format_row(item, is_sel, row_width, name_col, quant_col, theme))
            })
            .collect();

        let list = List::new(list_items);
        frame.render_stateful_widget(list, area, &mut self.list_state);

        if needs_scroll {
            let mut sb_state =
                ScrollbarState::new(self.items.len()).position(selected.unwrap_or(0));
            let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
                .begin_symbol(None)
                .end_symbol(None)
                .track_symbol(Some("│"))
                .thumb_symbol("┃")
                .style(theme.border)
                .thumb_style(theme.accent);
            frame.render_stateful_widget(scrollbar, area, &mut sb_state);
        }
    }

    fn format_row(
        &self,
        item: &VisibleItem,
        is_sel: bool,
        row_width: usize,
        name_col: usize,
        quant_col: usize,
        theme: &Theme,
    ) -> Line<'static> {
        let pointer = if is_sel {
            Span::styled("▸ ", theme.accent)
        } else {
            Span::raw("  ")
        };
        let mut spans = vec![pointer];
        let mut used = 2usize;

        match item {
            VisibleItem::AllVariants { paths } => {
                let label = format!("all {} variants (one after another)", paths.len());
                spans.push(Span::styled(
                    truncate_chars(&label, row_width.saturating_sub(used)),
                    if is_sel { theme.accent } else { theme.selected },
                ));
                return Line::from(spans);
            }
            VisibleItem::NoDrafter { is_active } => {
                if *is_active {
                    spans.push(Span::styled("✓ ", theme.fit_ok));
                } else {
                    spans.push(Span::raw("  "));
                }
                used += 2;
                let label = "none (no speculative drafter)";
                spans.push(Span::styled(
                    truncate_chars(label, row_width.saturating_sub(used)),
                    if is_sel { theme.selected } else { theme.muted },
                ));
                return Line::from(spans);
            }
            VisibleItem::Family {
                family,
                variants,
                has_default,
            } => {
                if *has_default {
                    spans.push(Span::styled("★ ", theme.default_star));
                } else {
                    spans.push(Span::raw("  "));
                }
                used += 2;

                let clean_family = crate::text::sanitize_terminal(family, false);
                let shown_name = truncate_chars(&clean_family, name_col);
                let pad_name = name_col.saturating_sub(shown_name.chars().count());
                spans.push(Span::styled(
                    shown_name,
                    if is_sel {
                        theme.selected
                    } else {
                        Style::default()
                    },
                ));
                if pad_name > 0 {
                    spans.push(Span::raw(" ".repeat(pad_name)));
                }
                used += name_col;

                if variants.len() == 1 {
                    let v = &variants[0];
                    self.push_single_meta(
                        &mut spans, &mut used, v, row_width, quant_col, false, theme,
                    );
                } else {
                    let count_str = format!("  {:>2} variants ▸", variants.len());
                    if used + count_str.chars().count() <= row_width {
                        used += count_str.chars().count();
                        spans.push(Span::styled(count_str, theme.muted));
                    }
                    let smallest = variants.iter().map(|v| v.size).min().unwrap_or(0);
                    let largest = variants.iter().map(|v| v.size).max().unwrap_or(0);
                    let range = if smallest == largest {
                        crate::human::bytes(smallest)
                    } else {
                        format!(
                            "{}–{}",
                            crate::human::bytes(smallest),
                            crate::human::bytes(largest)
                        )
                    };
                    let size_col = format!("  {range:>17}");
                    if used + size_col.chars().count() <= row_width {
                        used += size_col.chars().count();
                        spans.push(Span::raw(size_col));
                    }
                    // Show whether at least one variant fits in host memory.
                    if let Some(best) = variants
                        .iter()
                        .min_by_key(|v| v.memory_needed(self.context))
                    {
                        self.push_fit_badge(&mut spans, &mut used, best, row_width, theme, true);
                    }
                    self.push_cap_badges(&mut spans, &mut used, &variants[0], row_width, theme);
                }
            }
            VisibleItem::Variant {
                info,
                is_default,
                hits,
            } => {
                if *is_default {
                    spans.push(Span::styled("★ ", theme.default_star));
                } else {
                    spans.push(Span::raw("  "));
                }
                used += 2;
                self.push_variant_columns(
                    &mut spans, &mut used, info, hits, is_sel, row_width, name_col, quant_col,
                    theme,
                );
            }
            VisibleItem::Drafter {
                info,
                is_active,
                affinity,
                hits,
            } => {
                if *is_active {
                    spans.push(Span::styled("✓ ", theme.fit_ok));
                } else {
                    spans.push(Span::raw("  "));
                }
                used += 2;
                self.push_variant_columns(
                    &mut spans, &mut used, info, hits, is_sel, row_width, name_col, quant_col,
                    theme,
                );
                if *affinity > 0 && row_width >= 72 {
                    let tag = " · matches target";
                    if used + tag.chars().count() <= row_width {
                        spans.push(Span::styled(tag, theme.fit_ok));
                    }
                }
            }
        }
        Line::from(spans)
    }

    #[allow(clippy::too_many_arguments)]
    fn push_variant_columns(
        &self,
        spans: &mut Vec<Span<'static>>,
        used: &mut usize,
        info: &ModelInfo,
        hits: &[usize],
        is_sel: bool,
        row_width: usize,
        name_col: usize,
        quant_col: usize,
        theme: &Theme,
    ) {
        let raw_name = self.display_name(info);
        let clean_name = crate::text::sanitize_terminal(raw_name, false);
        let hide_quant = quant_is_redundant(raw_name, &info.quant);
        let name_len = clean_name.chars().count();
        let base_style = if is_sel {
            theme.selected
        } else {
            Style::default()
        };
        if name_len <= name_col {
            push_highlighted_name(spans, &clean_name, hits, base_style, theme.match_hl);
            let pad = name_col - name_len;
            if pad > 0 {
                spans.push(Span::raw(" ".repeat(pad)));
            }
            *used += name_col;
        } else {
            let truncated = truncate_chars(&clean_name, name_col);
            let filtered_hits: Vec<usize> = hits
                .iter()
                .copied()
                .filter(|&i| i < name_col.saturating_sub(1))
                .collect();
            push_highlighted_name(
                spans,
                &truncated,
                &filtered_hits,
                base_style,
                theme.match_hl,
            );
            *used += truncated.chars().count();
        }

        self.push_single_meta(spans, used, info, row_width, quant_col, hide_quant, theme);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_single_meta(
        &self,
        spans: &mut Vec<Span<'static>>,
        used: &mut usize,
        info: &ModelInfo,
        row_width: usize,
        quant_col: usize,
        hide_quant: bool,
        theme: &Theme,
    ) {
        let size_str = format!("  {:>8}", crate::human::bytes(info.size));
        if *used + size_str.chars().count() <= row_width {
            *used += size_str.chars().count();
            spans.push(Span::raw(size_str));
        }
        if row_width >= 48 && quant_col > 0 {
            let q_width = 2 + quant_col;
            if *used + q_width <= row_width {
                *used += q_width;
                if hide_quant {
                    spans.push(Span::raw(" ".repeat(q_width)));
                } else {
                    let clean_q = crate::text::sanitize_terminal(&info.quant, false);
                    let q_shown = truncate_chars(&clean_q, quant_col);
                    let q_pad = quant_col.saturating_sub(q_shown.chars().count());
                    spans.push(Span::raw("  "));
                    spans.push(Span::styled(q_shown, theme.quant));
                    if q_pad > 0 {
                        spans.push(Span::raw(" ".repeat(q_pad)));
                    }
                }
            }
        }
        self.push_fit_badge(spans, used, info, row_width, theme, false);
        self.push_cap_badges(spans, used, info, row_width, theme);
    }

    fn push_fit_badge(
        &self,
        spans: &mut Vec<Span<'static>>,
        used: &mut usize,
        info: &ModelInfo,
        row_width: usize,
        theme: &Theme,
        compact: bool,
    ) {
        let Some(avail) = self.available_memory else {
            return;
        };
        let needed = info.memory_needed(self.context);
        let fits = needed <= avail;
        let (label, style) = if fits {
            (
                if compact { "  ✓" } else { "  ✓ fits" }.to_string(),
                theme.fit_ok,
            )
        } else if compact {
            ("  ✗".to_string(), theme.fit_bad)
        } else {
            (
                format!("  ✗ needs {}", crate::human::bytes(needed)),
                theme.fit_bad,
            )
        };
        if *used + label.chars().count() <= row_width {
            *used += label.chars().count();
            spans.push(Span::styled(label, style));
        }
    }

    fn push_cap_badges(
        &self,
        spans: &mut Vec<Span<'static>>,
        used: &mut usize,
        info: &ModelInfo,
        row_width: usize,
        theme: &Theme,
    ) {
        if row_width < 66 {
            return;
        }
        let mut caps: Vec<(&str, Style)> = Vec::new();
        if info.is_drafter {
            caps.push(("drafter", theme.badge_drafter));
        }
        if info.thinks {
            caps.push(("thinks", theme.badge_thinks));
        }
        if info.vision {
            caps.push(("vision", theme.badge_vision));
        }
        if info.audio {
            caps.push(("audio", theme.badge_audio));
        }
        for (idx, (tag, style)) in caps.into_iter().enumerate() {
            let sep = if idx == 0 { "  " } else { " · " };
            let need = sep.chars().count() + tag.chars().count();
            if *used + need > row_width {
                break;
            }
            *used += need;
            spans.push(Span::styled(sep, theme.muted));
            spans.push(Span::styled(tag.to_string(), style));
        }
    }

    fn render_details(&self, frame: &mut Frame, area: Rect, theme: &Theme) {
        let Some(idx) = self.list_state.selected() else {
            return;
        };
        let Some(item) = self.items.get(idx) else {
            return;
        };
        let width = usize::from(area.width);
        let (line1, line2) = match item {
            VisibleItem::AllVariants { paths } => (
                Line::from(Span::styled(
                    format!(
                        " runs all {} variants sequentially with the same prompt",
                        paths.len()
                    ),
                    theme.muted,
                )),
                Line::from(Span::raw("")),
            ),
            VisibleItem::NoDrafter { is_active } => {
                let status = if *is_active {
                    " speculative drafter disabled"
                } else {
                    " press Enter to detach the active speculative drafter"
                };
                (
                    Line::from(Span::styled(truncate_chars(status, width), theme.muted)),
                    Line::from(Span::raw("")),
                )
            }
            VisibleItem::Family { variants, .. } => {
                let head = &variants[0];
                let mut quants: Vec<String> = variants
                    .iter()
                    .map(|v| crate::text::sanitize_terminal(&v.quant, false).into_owned())
                    .collect();
                quants.dedup();
                let mut parts = Vec::new();
                if !head.arch.is_empty() {
                    parts.push(format!("arch: {}", head.arch));
                }
                if head.max_context > 0 {
                    parts.push(format!(
                        "ctx: {}",
                        crate::human::count(head.max_context as usize)
                    ));
                }
                parts.push(format!("quants: {}", quants.join(", ")));
                let l1 = Line::from(Span::styled(
                    truncate_chars(&format!(" {}", parts.join(" · ")), width),
                    theme.muted,
                ));
                let rel = catalog::relative_display(&head.path, self.base_dir.as_deref());
                let path_note = if variants.len() > 1 {
                    format!(
                        " {} (+{} more) · Enter to browse variants",
                        rel,
                        variants.len() - 1
                    )
                } else {
                    format!(" path: {rel}")
                };
                let l2 = Line::from(Span::styled(truncate_chars(&path_note, width), theme.muted));
                (l1, l2)
            }
            VisibleItem::Variant { info, .. } | VisibleItem::Drafter { info, .. } => {
                let mut parts = Vec::new();
                if !info.arch.is_empty() {
                    parts.push(format!("arch: {}", info.arch));
                }
                if info.max_context > 0 {
                    parts.push(format!(
                        "ctx: {}",
                        crate::human::count(info.max_context as usize)
                    ));
                }
                parts.push(format!(
                    "quant: {}",
                    crate::text::sanitize_terminal(&info.quant, false)
                ));
                if let Some(avail) = self.available_memory {
                    let needed = info.memory_needed(self.context);
                    parts.push(format!(
                        "mem: {} / {} free",
                        crate::human::bytes(needed),
                        crate::human::bytes(avail)
                    ));
                }
                let l1 = Line::from(Span::styled(
                    truncate_chars(&format!(" {}", parts.join(" · ")), width),
                    theme.muted,
                ));
                let rel = catalog::relative_display(&info.path, self.base_dir.as_deref());
                let l2 = Line::from(Span::styled(
                    truncate_chars(&format!(" path: {rel}"), width),
                    theme.muted,
                ));
                (l1, l2)
            }
        };

        let mut lines = vec![line1];
        if area.height >= 2 {
            lines.push(line2);
        }
        frame.render_widget(Paragraph::new(lines), area);
    }
}

fn char_to_byte(text: &str, char_idx: usize) -> usize {
    text.char_indices()
        .nth(char_idx)
        .map_or(text.len(), |(idx, _)| idx)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = text.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

fn push_highlighted_name(
    spans: &mut Vec<Span<'static>>,
    text: &str,
    hits: &[usize],
    base: Style,
    highlight: Style,
) {
    if hits.is_empty() {
        spans.push(Span::styled(text.to_string(), base));
        return;
    }
    let hit_set: BTreeSet<usize> = hits.iter().copied().collect();
    let mut run = String::new();
    let mut run_hit = false;
    for (idx, ch) in text.chars().enumerate() {
        let is_hit = hit_set.contains(&idx);
        if !run.is_empty() && is_hit != run_hit {
            let style = if run_hit { highlight } else { base };
            spans.push(Span::styled(std::mem::take(&mut run), style));
        }
        run_hit = is_hit;
        run.push(ch);
    }
    if !run.is_empty() {
        let style = if run_hit { highlight } else { base };
        spans.push(Span::styled(run, style));
    }
}

struct PickerGuard {
    raw_mode: bool,
    bracketed_paste: bool,
    terminal: Option<Terminal<CrosstermBackend<std::io::Stderr>>>,
}

impl PickerGuard {
    fn enter(height: u16) -> Option<Self> {
        let _ = std::io::stderr().flush();
        if terminal::enable_raw_mode().is_err() {
            return None;
        }
        let mut guard = Self {
            raw_mode: true,
            bracketed_paste: false,
            terminal: None,
        };
        if execute!(std::io::stderr(), EnableBracketedPaste).is_ok() {
            guard.bracketed_paste = true;
        }
        let backend = CrosstermBackend::new(std::io::stderr());
        let options = TerminalOptions {
            viewport: Viewport::Inline(height),
        };
        let term = Terminal::with_options(backend, options).ok()?;
        guard.terminal = Some(term);
        Some(guard)
    }
}

impl Drop for PickerGuard {
    fn drop(&mut self) {
        if let Some(mut term) = self.terminal.take() {
            let top = term.get_frame().area().as_position();
            let _ = term.backend_mut().set_cursor_position(top);
            let _ = term.backend_mut().clear_region(ClearType::AfterCursor);
            let _ = term.show_cursor();
            let _ = Backend::flush(term.backend_mut());
        }
        if self.bracketed_paste {
            let _ = execute!(std::io::stderr(), DisableBracketedPaste);
        }
        if self.raw_mode {
            let _ = terminal::disable_raw_mode();
        }
    }
}

/// Runs the interactive inline model picker on `stderr`, returning
/// [`PickOutcome::Fallback`] if the terminal environment cannot host it.
pub fn run_picker(req: &PickRequest<'_>) -> PickOutcome {
    if req.models.is_empty() {
        return PickOutcome::Fallback;
    }
    if !(std::io::stdin().is_terminal()
        && std::io::stderr().is_terminal()
        && std::io::stdout().is_terminal())
        || crate::style::is_dumb_term()
    {
        return PickOutcome::Fallback;
    }
    let Ok((cols, rows)) = terminal::size() else {
        return PickOutcome::Fallback;
    };
    if cols < MIN_PICKER_COLS || rows < MIN_PICKER_ROWS {
        return PickOutcome::Fallback;
    }

    let mut state = PickerState::new(req);
    let list_rows = state.items.len().clamp(4, 14);
    let height = (list_rows + 7).min(usize::from(rows).saturating_sub(1)) as u16;
    let Some(mut guard) = PickerGuard::enter(height) else {
        return PickOutcome::Fallback;
    };
    let theme = Theme::new(crate::style::stderr_styled());

    let outcome = loop {
        let Some(term) = guard.terminal.as_mut() else {
            break PickOutcome::Fallback;
        };
        if term.draw(|frame| state.render(frame, &theme)).is_err() {
            break PickOutcome::Fallback;
        }
        let page_size = usize::from(term.get_frame().area().height).saturating_sub(7);
        let Ok(ev) = event::read() else {
            break PickOutcome::Cancelled;
        };
        if let Action::Done(outcome) = state.handle_event(&ev, page_size) {
            break outcome;
        }
    };

    drop(guard);

    if let PickOutcome::One {
        path: ref chosen,
        drafter: ref drafter_choice,
    } = outcome
        && let Some(info) = req
            .models
            .iter()
            .chain(req.drafters.iter())
            .find(|m| m.path == *chosen)
    {
        let raw_name = state.display_name(info);
        let name = crate::text::sanitize_terminal(raw_name, false);
        let size = crate::human::bytes(info.size);
        let quant = crate::text::sanitize_terminal(&info.quant, false);
        let quant_suffix = if quant_is_redundant(raw_name, &info.quant) {
            String::new()
        } else {
            format!(" · {quant}")
        };
        let effective_drafter = match drafter_choice {
            Some(Some(p)) => Some(p.as_path()),
            Some(None) => None,
            None => req.initial_drafter,
        };
        let effective_dname = effective_drafter
            .filter(|_| !req.drafter_only)
            .map(|p| crate::text::sanitize_terminal(&catalog::model_name(p), false).into_owned());
        let draft_note_plain = effective_dname
            .as_deref()
            .map_or_else(String::new, |dname| format!(" · draft {dname}"));
        let draft_note_styled = effective_dname
            .as_deref()
            .map_or_else(String::new, |dname| {
                format!("\x1b[0m \x1b[2m·\x1b[0m \x1b[33mdraft {dname}")
            });
        let styled = format!(
            "\x1b[36m▸\x1b[0m \x1b[1m{name}\x1b[0m \x1b[2m· {size}{quant_suffix}{draft_note_styled}\x1b[0m"
        );
        let plain = format!("▸ {name} · {size}{quant_suffix}{draft_note_plain}");
        crate::style::styled_notice(&styled, &plain);
    }

    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;

    fn model(name: &str, family: &str, quant: &str, size: u64, is_drafter: bool) -> ModelInfo {
        ModelInfo {
            path: PathBuf::from(format!("/models/{family}/{name}.mcf")),
            name: name.to_string(),
            family: family.to_string(),
            size,
            arch: "qwen3".to_string(),
            quant: quant.to_string(),
            thinks: family.contains("Qwen"),
            vision: family.contains("VL"),
            audio: family.contains("Omni"),
            is_drafter,
            max_context: 32_768,
            kv_bytes_per_token: 4096,
        }
    }

    fn key(code: KeyCode) -> Event {
        Event::Key(KeyEvent::new(code, KeyModifiers::NONE))
    }

    fn ctrl(ch: char) -> Event {
        Event::Key(KeyEvent::new(KeyCode::Char(ch), KeyModifiers::CONTROL))
    }

    fn sample_models() -> Vec<ModelInfo> {
        vec![
            model("Qwen3-0.6B.k4", "Qwen3-0.6B", "k4", 400 << 20, false),
            model("Qwen3-0.6B", "Qwen3-0.6B", "full", 1200 << 20, false),
            model(
                "LFM3-VL-2B.nq4-32",
                "LFM3-VL-2B",
                "nq4-32",
                1800 << 20,
                false,
            ),
            model("LFM3-Omni-2B", "LFM3-Omni-2B", "full", 4000 << 20, false),
            model("Qwen4-DFlash2", "Qwen4-DFlash2", "bf16", 200 << 20, true),
        ]
    }

    fn req<'a>(models: &'a [ModelInfo]) -> PickRequest<'a> {
        PickRequest {
            title: "/models",
            base_dir: Some(Path::new("/models")),
            models,
            drafters: &[],
            default_model: Some("Qwen3-0.6B.k4"),
            allow_all: false,
            context: 4096,
            available_memory: Some(8 << 30),
            hide_drafters: true,
            start_in_variants: false,
            allow_drafter: false,
            initial_drafter: None,
            drafter_only: false,
        }
    }

    #[test]
    fn fuzzy_matcher_supports_multitoken_and_rank_order() {
        let exact = fuzzy_match("qwen3", "Qwen3", &[]).expect("exact");
        let prefix = fuzzy_match("qwen", "Qwen3-0.6B", &[]).expect("prefix");
        let sub = fuzzy_match("0.6b", "Qwen3-0.6B", &[]).expect("substring");
        let seq = fuzzy_match("q3b", "Qwen3-0.6B", &[]).expect("subsequence");
        assert!(exact.score > prefix.score);
        assert!(prefix.score > sub.score);
        assert!(sub.score > seq.score);
        assert_eq!(prefix.name_hits, vec![0, 1, 2, 3]);

        // Multi-token across name + quant/capability extra fields.
        let multi = fuzzy_match(
            "lfm3 nq4 vision",
            "LFM3-VL-2B.nq4-32",
            &["LFM3-VL-2B", "nq4-32", "vision"],
        )
        .expect("multi-token");
        assert!(!multi.name_hits.is_empty());
        assert!(fuzzy_match("lfm3 audio", "LFM3-VL-2B.nq4-32", &["vision"]).is_none());
    }

    #[test]
    fn drafters_are_hidden_by_default_and_toggled_with_ctrl_o() {
        let models = sample_models();
        let mut state = PickerState::new(&req(&models));
        assert_eq!(state.hidden_drafter_count(), 1);
        assert!(
            !state.items.iter().any(
                |i| matches!(i, VisibleItem::Family { family, .. } if family == "Qwen4-DFlash2")
            )
        );

        assert_eq!(state.handle_event(&ctrl('o'), 10), Action::Continue);
        assert_eq!(state.hidden_drafter_count(), 0);
        assert!(
            state.items.iter().any(
                |i| matches!(i, VisibleItem::Family { family, .. } if family == "Qwen4-DFlash2")
            )
        );

        // When every model is a drafter, do not hide them into an empty picker.
        let drafters_only = vec![model("D1", "D1", "bf16", 100 << 20, true)];
        let d_state = PickerState::new(&req(&drafters_only));
        assert_eq!(d_state.items.len(), 1);
        assert!(!d_state.can_toggle_drafters());
    }

    #[test]
    fn family_drill_down_and_back_restore_selection_and_offset() {
        let models = sample_models();
        let mut state = PickerState::new(&req(&models));
        // Default model is Qwen3-0.6B.k4, so Qwen3-0.6B family starts selected.
        let initial_sel = state.list_state.selected().expect("selected");
        assert!(matches!(
            &state.items[initial_sel],
            VisibleItem::Family { family, .. } if family == "Qwen3-0.6B"
        ));

        // Drill into Qwen3-0.6B variants with Right.
        assert_eq!(
            state.handle_event(&key(KeyCode::Right), 10),
            Action::Continue
        );
        assert!(matches!(
            state.mode,
            Mode::Variants {
                from_families: true,
                ..
            }
        ));
        assert_eq!(state.items.len(), 2);
        // Default variant Qwen3-0.6B.k4 is preselected.
        let var_sel = state.list_state.selected().expect("variant selected");
        assert!(matches!(
            &state.items[var_sel],
            VisibleItem::Variant { info, is_default: true, .. } if info.name == "Qwen3-0.6B.k4"
        ));

        // Left returns to Families and restores selection.
        assert_eq!(
            state.handle_event(&key(KeyCode::Left), 10),
            Action::Continue
        );
        assert_eq!(state.mode, Mode::Families);
        assert_eq!(state.list_state.selected(), Some(initial_sel));
    }

    #[test]
    fn single_variant_family_selects_immediately_and_filter_matches_variants() {
        let models = sample_models();
        let mut state = PickerState::new(&req(&models));

        // Typing filters flat across all visible variants.
        for ch in "omni".chars() {
            state.handle_event(&key(KeyCode::Char(ch)), 10);
        }
        assert_eq!(state.items.len(), 1);
        assert_eq!(
            state.handle_event(&key(KeyCode::Enter), 10),
            Action::Done(PickOutcome::One {
                path: PathBuf::from("/models/LFM3-Omni-2B/LFM3-Omni-2B.mcf"),
                drafter: None,
            })
        );

        // Esc clears active filter first; second Esc cancels.
        let mut state2 = PickerState::new(&req(&models));
        state2.handle_event(&key(KeyCode::Char('x')), 10);
        assert_eq!(
            state2.handle_event(&key(KeyCode::Esc), 10),
            Action::Continue
        );
        assert!(state2.query.is_empty());
        assert_eq!(
            state2.handle_event(&key(KeyCode::Esc), 10),
            Action::Done(PickOutcome::Cancelled)
        );
    }

    #[test]
    fn key_release_ignored_and_paste_strips_newlines() {
        let models = sample_models();
        let mut state = PickerState::new(&req(&models));
        let release_enter = Event::Key(KeyEvent {
            code: KeyCode::Enter,
            modifiers: KeyModifiers::NONE,
            kind: KeyEventKind::Release,
            state: crossterm::event::KeyEventState::NONE,
        });
        assert_eq!(state.handle_event(&release_enter, 10), Action::Continue);
        assert_eq!(
            state.handle_event(&Event::Paste("nq4\r\n".into()), 10),
            Action::Continue
        );
        assert_eq!(state.query, "nq4");
    }

    #[test]
    fn allow_all_works_from_row_and_ctrl_a() {
        let models = vec![
            model("Qwen3-0.6B", "Qwen3-0.6B", "full", 1200 << 20, false),
            model("Qwen3-0.6B.k4", "Qwen3-0.6B", "k4", 400 << 20, false),
        ];
        let mut request = req(&models);
        request.allow_all = true;
        request.start_in_variants = true;
        let mut state = PickerState::new(&request);
        assert!(matches!(state.items[0], VisibleItem::AllVariants { .. }));
        // Selecting row 0 picks All.
        state.handle_event(&key(KeyCode::Home), 10);
        assert!(matches!(
            state.handle_event(&key(KeyCode::Enter), 10),
            Action::Done(PickOutcome::All { paths, drafter: None }) if paths.len() == 2
        ));
        // Ctrl-A also picks All from any row.
        assert!(matches!(
            state.handle_event(&ctrl('a'), 10),
            Action::Done(PickOutcome::All { paths, drafter: None }) if paths.len() == 2
        ));
    }

    #[test]
    fn test_backend_renders_cleanly_across_sizes_and_monochrome() {
        let models = sample_models();
        for (w, h, colour) in [
            (120, 20, true),
            (80, 16, true),
            (48, 12, true),
            (32, 8, false),
            (10, 4, true),
        ] {
            let mut state = PickerState::new(&req(&models));
            let theme = Theme::new(colour);
            let backend = TestBackend::new(w, h);
            let mut terminal = Terminal::new(backend).expect("test terminal");
            terminal
                .draw(|frame| state.render(frame, &theme))
                .expect("draw");
            let buf = terminal.backend().buffer();
            let text: String = (0..h)
                .map(|y| (0..w).map(|x| buf[(x, y)].symbol()).collect::<String>())
                .collect::<Vec<_>>()
                .join("\n");
            if w >= 16 && h >= 5 {
                assert!(text.contains("mantle"), "missing title at {w}x{h}:\n{text}");
                assert!(
                    text.contains("Qwen3-0.6B"),
                    "missing item at {w}x{h}:\n{text}"
                );
            } else {
                assert!(text.contains("Resize"), "missing tiny guard at {w}x{h}");
            }
        }
    }

    #[test]
    fn duplicate_variant_names_disambiguate_and_scope_drafter_badge() {
        let mut v1 = model(
            "Inkling-2-Mini.q8+nq4-32",
            "Inkling-2-Mini",
            "q8+nq4-32",
            15 << 30,
            false,
        );
        v1.path = PathBuf::from("/models/Inkling-2-Mini/Inkling-2-Mini.nq4-32-q8-gptq.mcf");
        let mut v2 = model(
            "Inkling-2-Mini.q8+nq4-32",
            "Inkling-2-Mini",
            "q8+nq4-32",
            16 << 30,
            false,
        );
        v2.path = PathBuf::from("/models/Inkling-2-Mini/Inkling-2-Mini.nvfp4-nq4-q8.mcf");
        let mut v3 = model(
            "Inkling-2-Mini.q8+tq-64+nq4-32",
            "Inkling-2-Mini",
            "q8+tq-64+nq4-32",
            13 << 30,
            false,
        );
        v3.path = PathBuf::from("/models/Inkling-2-Mini/Inkling-2-Mini.nvfp4-tq64-q8.mcf");
        let drafter = model(
            "Inkling-2-Mini-DFlash2.nq4-32",
            "Inkling-2-Mini-DFlash2",
            "nq4-32",
            266 << 20,
            true,
        );
        let models = vec![v1, v2, v3, drafter];

        let mut state = PickerState::new(&req(&models));
        assert_eq!(state.hidden_drafter_count(), 1);
        assert!(state.can_toggle_drafters());

        // Drill into Inkling-2-Mini: unrelated drafters should not show in header/footer.
        assert_eq!(
            state.handle_event(&key(KeyCode::Right), 10),
            Action::Continue
        );
        assert_eq!(state.hidden_drafter_count(), 0);
        assert!(!state.can_toggle_drafters());
        assert_eq!(state.header_badge(), " 3 variants ");

        let theme = Theme::new(false);
        let backend = TestBackend::new(100, 12);
        let mut terminal = Terminal::new(backend).expect("test terminal");
        terminal
            .draw(|frame| state.render(frame, &theme))
            .expect("draw");
        let buf = terminal.backend().buffer();
        let text: String = (0..12)
            .map(|y| (0..100).map(|x| buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            text.contains("Inkling-2-Mini.nq4-32-q8-gptq"),
            "missing gptq stem:\n{text}"
        );
        assert!(
            text.contains("Inkling-2-Mini.nvfp4-nq4-q8"),
            "missing nvfp4 stem:\n{text}"
        );
        assert!(
            text.contains("q8+tq-64+nq4-32"),
            "quant should not truncate:\n{text}"
        );
        assert!(
            !text.contains("drafters hidden"),
            "unrelated drafters leaked into family header:\n{text}"
        );
    }

    #[test]
    fn ctrl_o_attaches_and_clears_drafter_from_families_and_variants() {
        let target_i = model(
            "Inkling-2-Mini.nq4-32",
            "Inkling-2-Mini",
            "nq4-32",
            15 << 30,
            false,
        );
        let target_q1 = model(
            "Qwen4-35B-A3B.nq4-32",
            "Qwen4-35B-A3B",
            "nq4-32",
            31 << 30,
            false,
        );
        let target_q2 = model(
            "Qwen4-35B-A3B.tc2-64",
            "Qwen4-35B-A3B",
            "tc2-64",
            17 << 30,
            false,
        );
        let draft_q = model(
            "Qwen4-35B-A3B-DSpine2-b8.nq4-32",
            "Qwen4-35B-A3B-DSpine2-b8",
            "nq4-32",
            300 << 20,
            true,
        );
        let draft_i = model(
            "Inkling-2-Mini-DFlash2.nq4-32",
            "Inkling-2-Mini-DFlash2",
            "nq4-32",
            265 << 20,
            true,
        );
        let models = vec![
            target_i.clone(),
            target_q1.clone(),
            target_q2,
            draft_q.clone(),
            draft_i.clone(),
        ];

        let mut request = req(&models);
        request.allow_drafter = true;
        request.default_model = Some("Inkling-2-Mini.nq4-32");
        let mut state = PickerState::new(&request);
        assert!(state.can_attach_drafter());
        assert!(state.footer_hints(100).contains("Ctrl-O attach drafter"));

        // Pressing Ctrl-O on Inkling-2-Mini opens Mode::Drafters with the
        // matching Inkling drafter sorted first and pre-selected.
        assert_eq!(state.handle_event(&ctrl('o'), 10), Action::Continue);
        assert!(matches!(state.mode, Mode::Drafters { .. }));
        let sel = state.list_state.selected().expect("drafter selected");
        assert!(matches!(
            &state.items[sel],
            VisibleItem::Drafter { info, affinity: 2, .. } if info.path == draft_i.path
        ));

        // Pressing Enter attaches draft_i and returns to Mode::Families.
        assert_eq!(
            state.handle_event(&key(KeyCode::Enter), 10),
            Action::Continue
        );
        assert_eq!(state.mode, Mode::Families);
        assert_eq!(state.effective_drafter(), Some(draft_i.path.as_path()));
        assert!(
            state
                .header_badge()
                .contains("draft: Inkling-2-Mini-DFlash2.nq4-32")
        );
        assert!(state.footer_hints(100).contains("Ctrl-O change drafter"));

        // Move down to Qwen4-35B-A3B, drill into variants, and press Ctrl-O inside Variants.
        state.handle_event(&key(KeyCode::Down), 10);
        state.handle_event(&key(KeyCode::Right), 10);
        assert!(matches!(state.mode, Mode::Variants { .. }));
        assert!(state.footer_hints(100).contains("Ctrl-O change drafter"));
        assert_eq!(state.handle_event(&ctrl('o'), 10), Action::Continue);
        assert!(matches!(state.mode, Mode::Drafters { .. }));

        // Esc cancels out of Mode::Drafters without losing the attached drafter.
        assert_eq!(state.handle_event(&key(KeyCode::Esc), 10), Action::Continue);
        assert!(matches!(state.mode, Mode::Variants { .. }));
        assert_eq!(state.effective_drafter(), Some(draft_i.path.as_path()));

        // Open Ctrl-O again, select row 1 (Qwen4 DSpine2 sorted first for Qwen4!), and attach it.
        state.handle_event(&ctrl('o'), 10);
        state.handle_event(&key(KeyCode::Home), 10);
        state.handle_event(&key(KeyCode::Down), 10);
        state.handle_event(&key(KeyCode::Enter), 10);
        assert_eq!(state.effective_drafter(), Some(draft_q.path.as_path()));

        // Pressing Enter on Qwen4 variant returns both target path and attached drafter.
        assert_eq!(
            state.handle_event(&key(KeyCode::Enter), 10),
            Action::Done(PickOutcome::One {
                path: target_q1.path,
                drafter: Some(Some(draft_q.path)),
            })
        );
    }

    #[test]
    fn drafter_only_mode_supports_attaching_and_detaching() {
        let draft_i = model(
            "Inkling-2-Mini-DFlash2.nq4-32",
            "Inkling-2-Mini-DFlash2",
            "nq4-32",
            265 << 20,
            true,
        );
        let models = vec![draft_i.clone()];
        let mut request = req(&models);
        request.title = "Inkling-2-Mini";
        request.drafter_only = true;
        request.initial_drafter = Some(draft_i.path.as_path());

        let mut state = PickerState::new(&request);
        assert!(matches!(state.mode, Mode::Drafters { saved: None, .. }));
        // Active drafter is pre-selected.
        assert_eq!(state.list_state.selected(), Some(1));

        // Selecting row 0 ("none") detaches in drafter_only mode.
        state.handle_event(&key(KeyCode::Home), 10);
        assert_eq!(
            state.handle_event(&key(KeyCode::Enter), 10),
            Action::Done(PickOutcome::NoDrafter)
        );
    }
}
