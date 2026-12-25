//! Form for `ask`: one page per question, then a review page.

use dl_core::ask::{Answer, Kind, Question, Reply};
use crate::app::{ACCENT, DIM, ERR, OK, WARN};
use crate::editor::Editor;
use crate::wrap::wrap;
use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Clear, Paragraph};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Row {
    Opt(usize),
    Other,
    Field,
    Note,
    Skip,
}

#[derive(Debug, Clone, Default)]
pub struct Page {
    pub cursor: usize,
    /// Single/confirm: the chosen option; multi: toggles.
    pub picked: Vec<bool>,
    pub other_on: bool,
    pub other: Editor,
    pub field: Editor,
    pub note: Editor,
    pub skipped: bool,
    pub answered: bool,
    pub error: String,
}

pub struct Form {
    pub agent: String,
    pub questions: Vec<Question>,
    pub pages: Vec<Page>,
    /// `questions.len()` is the review page.
    pub page: usize,
    /// Body width of the last draw: wrapped text fields move by visual row at this width.
    width: std::cell::Cell<usize>,
}

pub enum Outcome {
    Submit(Vec<Answer>),
}

impl Form {
    pub fn new(agent: String, questions: Vec<Question>) -> Self {
        let pages = questions
            .iter()
            .map(|q| {
                let picked = q.options.iter().map(|_| false).collect();
                // Start on the recommended option.
                let cursor = q.options.iter().position(|o| q.is_recommended(&o.label)).unwrap_or(0);
                let mut field = Editor::new();
                field.set_text(&q.default);
                Page { picked, cursor, field, other: Editor::new(), note: Editor::new(), ..Default::default() }
            })
            .collect();
        Self { agent, questions, pages, page: 0, width: std::cell::Cell::new(60) }
    }

    /// Rows of a question page, in display order.
    pub fn rows(q: &Question) -> Vec<Row> {
        let mut r: Vec<Row> = match q.kind {
            Kind::Single | Kind::Multi => (0..q.options.len()).map(Row::Opt).chain([Row::Other]).collect(),
            Kind::Confirm => (0..q.options.len()).map(Row::Opt).collect(),
            Kind::Text | Kind::Number => vec![Row::Field],
        };
        r.extend([Row::Note, Row::Skip]);
        r
    }

    pub fn on_review(&self) -> bool {
        self.page >= self.questions.len()
    }

    pub fn all_answered(&self) -> bool {
        self.pages.iter().all(|p| p.answered)
    }

    fn advance(&mut self) {
        let n = self.questions.len();
        self.page = (1..=n).map(|d| (self.page + d) % (n + 1)).find(|&i| i == n || !self.pages[i].answered).unwrap_or(n);
    }

    pub fn answer(&self, i: usize) -> Answer {
        let (q, p) = (&self.questions[i], &self.pages[i]);
        let labels = || q.options.iter().zip(&p.picked).filter(|(_, on)| **on).map(|(o, _)| o.label.clone()).collect::<Vec<_>>();
        let value = if p.skipped {
            Reply::Skipped
        } else {
            match q.kind {
                Kind::Single | Kind::Confirm if p.other_on => Reply::Other(p.other.text().trim().to_string()),
                Kind::Single | Kind::Confirm => Reply::Chosen(labels()),
                Kind::Multi => {
                    let mut c = labels();
                    match (p.other_on && !p.other.text().trim().is_empty(), c.is_empty()) {
                        (true, true) => Reply::Other(p.other.text().trim().to_string()),
                        (true, false) => {
                            c.push(format!("Other: {}", p.other.text().trim()));
                            Reply::Chosen(c)
                        }
                        _ => Reply::Chosen(c),
                    }
                }
                Kind::Text => Reply::Text(p.field.text().trim().to_string()),
                Kind::Number => Reply::Number(p.field.text().trim().parse().unwrap_or(0.0)),
            }
        };
        Answer { value, note: p.note.text().trim().to_string() }
    }

    /// Check and accept the current page; `Err` explains why not.
    fn accept(&mut self) -> Result<(), String> {
        let i = self.page;
        let q = &self.questions[i];
        let p = &mut self.pages[i];
        match q.kind {
            Kind::Single | Kind::Confirm if !p.other_on && !p.picked.iter().any(|x| *x) => return Err("choose an option".into()),
            Kind::Single if p.other_on && p.other.text().trim().is_empty() => return Err("type your answer next to Other".into()),
            Kind::Multi if !p.picked.iter().any(|x| *x) && !(p.other_on && !p.other.text().trim().is_empty()) => {
                return Err("select at least one (Space), or Skip".into());
            }
            Kind::Text if p.field.text().trim().is_empty() => return Err("type an answer, or Skip".into()),
            Kind::Number => {
                let v: f64 = p.field.text().trim().parse().map_err(|_| "type a number".to_string())?;
                if q.min.is_some_and(|lo| v < lo) || q.max.is_some_and(|hi| v > hi) {
                    return Err(format!("between {} and {}", q.min.map(|x| x.to_string()).unwrap_or("-∞".into()), q.max.map(|x| x.to_string()).unwrap_or("∞".into())));
                }
            }
            _ => {}
        }
        p.skipped = false;
        p.answered = true;
        p.error.clear();
        self.advance();
        Ok(())
    }

    pub fn on_key(&mut self, k: KeyEvent) -> Option<Outcome> {
        let n = self.questions.len();
        match k.code {
            KeyCode::Tab | KeyCode::Right if !self.typing() || k.code == KeyCode::Tab => {
                self.page = (self.page + 1) % (n + 1);
                return None;
            }
            KeyCode::BackTab | KeyCode::Left if !self.typing() || k.code == KeyCode::BackTab => {
                self.page = (self.page + n) % (n + 1);
                return None;
            }
            _ => {}
        }
        if self.on_review() {
            if k.code == KeyCode::Enter {
                if self.all_answered() {
                    return Some(Outcome::Submit((0..n).map(|i| self.answer(i)).collect()));
                }
                self.page = self.pages.iter().position(|p| !p.answered).unwrap_or(0);
            }
            return None;
        }
        let i = self.page;
        let q = self.questions[i].clone();
        let rows = Self::rows(&q);
        let p = &mut self.pages[i];
        p.cursor = p.cursor.min(rows.len() - 1);
        let row = rows[p.cursor];
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let alt = k.modifiers.contains(KeyModifiers::ALT);
        let box_w = text_width(self.width.get(), &prefix(&q, p, row, true));
        if let Some(e) = Self::text_of(p, row) {
            let done = match k.code {
                KeyCode::Up => e.visual_move(box_w, -1),
                KeyCode::Down => e.visual_move(box_w, 1),
                KeyCode::Left if ctrl || alt => (e.word_left(), true).1,
                KeyCode::Right if ctrl || alt => (e.word_right(), true).1,
                KeyCode::Left => (e.left(), true).1,
                KeyCode::Right => (e.right(), true).1,
                KeyCode::Home => (e.home(), true).1,
                KeyCode::End => (e.end(), true).1,
                KeyCode::Char('a') if ctrl => (e.home(), true).1,
                KeyCode::Char('e') if ctrl => (e.end(), true).1,
                KeyCode::Char('u') if ctrl => (e.kill_to_start(), true).1,
                KeyCode::Char('w') if ctrl => (e.delete_word_back(), true).1,
                KeyCode::Backspace if ctrl || alt => (e.delete_word_back(), true).1,
                KeyCode::Backspace => (e.backspace(), true).1,
                // qterminal's default keytab sends ^H (0x08) for Backspace, not DEL.
                KeyCode::Char('h') if ctrl => (e.backspace(), true).1,
                KeyCode::Delete if ctrl || alt => (e.delete_word_forward(), true).1,
                KeyCode::Delete => (e.delete(), true).1,
                _ => false,
            };
            if done {
                return None;
            }
        }
        match k.code {
            KeyCode::Up => p.cursor = p.cursor.saturating_sub(1),
            KeyCode::Down => p.cursor = (p.cursor + 1).min(rows.len() - 1),
            KeyCode::Char(' ') if matches!(row, Row::Opt(_)) => {
                let Row::Opt(o) = row else { unreachable!() };
                if q.kind == Kind::Multi {
                    p.picked[o] = !p.picked[o];
                } else {
                    p.picked.iter_mut().enumerate().for_each(|(j, x)| *x = j == o);
                    p.other_on = false;
                }
            }
            KeyCode::Char(' ') if row == Row::Other && q.kind == Kind::Multi && p.other.is_empty() => p.other_on = !p.other_on,
            KeyCode::Char(c) if !ctrl && matches!(row, Row::Opt(_)) && c.is_ascii_digit() => {
                let o = c.to_digit(10).unwrap() as usize;
                if (1..=q.options.len()).contains(&o) {
                    p.cursor = o - 1;
                    if q.kind == Kind::Multi {
                        p.picked[o - 1] = !p.picked[o - 1];
                    } else {
                        p.picked.iter_mut().enumerate().for_each(|(j, x)| *x = j == o - 1);
                        p.other_on = false;
                        if let Err(e) = self.accept() {
                            self.pages[i].error = e;
                        }
                    }
                }
            }
            KeyCode::Enter => {
                match row {
                    Row::Opt(o) if q.kind != Kind::Multi => {
                        p.picked.iter_mut().enumerate().for_each(|(j, x)| *x = j == o);
                        p.other_on = false;
                    }
                    Row::Opt(o) if !p.picked.iter().any(|x| *x) && !p.other_on => p.picked[o] = true,
                    Row::Other if q.kind != Kind::Multi => {
                        p.other_on = true;
                        p.picked.iter_mut().for_each(|x| *x = false);
                    }
                    Row::Skip => {
                        p.skipped = true;
                        p.answered = true;
                        p.error.clear();
                        self.advance();
                        return None;
                    }
                    _ => {}
                }
                if let Err(e) = self.accept() {
                    self.pages[i].error = e;
                }
            }
            KeyCode::Char(c) if !ctrl => {
                if row == Row::Other {
                    p.other_on = true;
                    if q.kind != Kind::Multi {
                        p.picked.iter_mut().for_each(|x| *x = false);
                    }
                }
                if let Some(t) = Self::text_of(p, row) {
                    t.insert_char(c);
                }
            }
            _ => {}
        }
        None
    }

    /// Pasted text goes in at the cursor of the current text field (line breaks become spaces).
    /// False: the cursor is not in one.
    pub fn paste(&mut self, s: &str) -> bool {
        if !self.typing() {
            return false;
        }
        for c in s.trim_end_matches(['\r', '\n']).replace("\r\n", " ").replace(['\r', '\n', '\t'], " ").chars() {
            self.on_key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE));
        }
        true
    }

    fn text_of(p: &mut Page, row: Row) -> Option<&mut Editor> {
        match row {
            Row::Other => Some(&mut p.other),
            Row::Field => Some(&mut p.field),
            Row::Note => Some(&mut p.note),
            _ => None,
        }
    }

    /// The cursor is in a text field (arrows edit nothing, but Left/Right stay with the form).
    fn typing(&self) -> bool {
        if self.on_review() {
            return false;
        }
        let q = &self.questions[self.page];
        let rows = Self::rows(q);
        matches!(rows.get(self.pages[self.page].cursor), Some(Row::Other | Row::Field | Row::Note))
    }
}

/// Most lines of a text field shown at once.
const BOX_LINES: usize = 3;

/// What precedes a text field on its first line (its width is the field's indent).
fn prefix(q: &Question, p: &Page, row: Row, cur: bool) -> String {
    let pointer = if cur { "› " } else { "  " };
    match row {
        Row::Other => {
            let mark = match (q.kind, p.other_on) {
                (Kind::Multi, true) => "[x]",
                (Kind::Multi, false) => "[ ]",
                (_, true) => "(•)",
                _ => "( )",
            };
            format!("{pointer}{mark} Other: ")
        }
        Row::Note => format!("{pointer}✎ note: "),
        _ => format!("{pointer}▸ "),
    }
}

/// Columns for a field's text: the body width less the indent and one column for the scroll mark.
fn text_width(w: usize, prefix: &str) -> usize {
    w.max(20).saturating_sub(prefix.width() + 1).max(4)
}

/// A wrapped, editable text field of `min` to `BOX_LINES` lines, with a block cursor when `cur`.
/// Longer text scrolls to keep the cursor in view (↑ ↓ in the last column mark hidden lines);
/// without the cursor it shows its start.
fn text_box(prefix: &str, e: &Editor, cur: bool, hint: &str, min: usize, w: usize, st: Style) -> Vec<Line<'static>> {
    let indent = prefix.width();
    let tw = text_width(w, prefix);
    let (lines, (crow, ccol)) = e.layout(tw);
    let start = if cur { crow.saturating_sub(BOX_LINES - 1).min(lines.len().saturating_sub(BOX_LINES)) } else { 0 };
    let shown = lines.len().clamp(min, BOX_LINES);
    let bg = st.bg(Color::Rgb(40, 44, 52));
    (0..shown)
        .map(|i| {
            let r = start + i;
            let mut spans = vec![Span::styled(if i == 0 { prefix.to_string() } else { " ".repeat(indent) }, st)];
            let text = lines.get(r).cloned().unwrap_or_default();
            if e.is_empty() && !cur && i == 0 {
                spans.push(Span::styled(format!("{hint:<tw$}"), bg.fg(DIM)));
            } else if cur && r == crow {
                // Split at the cursor's display column.
                let (mut before, mut wsum) = (String::new(), 0);
                let mut rest = text.chars().peekable();
                while let Some(&c) = rest.peek() {
                    if wsum >= ccol {
                        break;
                    }
                    wsum += c.width().unwrap_or(0);
                    before.push(c);
                    rest.next();
                }
                let at = rest.next().map(String::from).unwrap_or_else(|| " ".into());
                let after: String = rest.collect();
                let used = before.width() + at.width() + after.width();
                spans.push(Span::styled(before, bg));
                spans.push(Span::styled(at, bg.add_modifier(Modifier::REVERSED)));
                spans.push(Span::styled(format!("{after}{}", " ".repeat(tw.saturating_sub(used))), bg));
            } else {
                spans.push(Span::styled(format!("{text}{}", " ".repeat(tw.saturating_sub(text.width()))), bg));
            }
            let mark = if i == 0 && start > 0 { "↑" } else if i + 1 == shown && start + shown < lines.len() { "↓" } else { " " };
            spans.push(Span::styled(mark.to_string(), Style::default().fg(DIM)));
            Line::from(spans)
        })
        .collect()
}

impl Form {
    /// Lines of the panel body for a width (also gives its height).
    pub fn lines(&self, w: usize, more: usize) -> Vec<Line<'static>> {
        let w = w.max(20);
        self.width.set(w);
        let n = self.questions.len();
        let mut chips: Vec<Span> = vec![];
        for (i, q) in self.questions.iter().enumerate() {
            let p = &self.pages[i];
            let mark = if p.skipped { "⤼" } else if p.answered { "✓" } else { " " };
            let label = if q.header.is_empty() { q.id.clone() } else { q.header.clone() };
            let st = if i == self.page { Style::default().fg(Color::Black).bg(ACCENT) } else if p.answered { Style::default().fg(OK) } else { Style::default().fg(DIM) };
            chips.push(Span::styled(format!(" {mark} {label} "), st));
            chips.push(Span::raw(" "));
        }
        let st = if self.on_review() { Style::default().fg(Color::Black).bg(ACCENT) } else { Style::default().fg(DIM) };
        chips.push(Span::styled(" Review ", st));
        if more > 0 {
            chips.push(Span::styled(format!("  +{more} more form{}", if more == 1 { "" } else { "s" }), Style::default().fg(DIM)));
        }
        let mut out = vec![Line::from(chips)];
        if self.on_review() {
            for i in 0..n {
                let a = dl_core::ask::format(&self.questions[i..=i], &[self.answer(i)]);
                let body = a.lines().nth(1).unwrap_or("").trim_start_matches("- ").to_string();
                let text = if self.pages[i].answered { body } else { format!("{}: (not answered)", self.questions[i].id) };
                let color = if self.pages[i].answered { Color::Reset } else { ERR };
                out.extend(wrap(&text, w).into_iter().map(|l| Line::styled(l, Style::default().fg(color))));
            }
            let help = if self.all_answered() { "Enter send answers · Tab/Shift+Tab change an answer" } else { "Enter go to the first unanswered question" };
            out.push(Line::styled(help, Style::default().fg(DIM)));
            return out;
        }
        let q = &self.questions[self.page];
        let p = &self.pages[self.page];
        out.extend(wrap(&q.question, w).into_iter().take(4).map(|l| Line::styled(l, Style::default().add_modifier(Modifier::BOLD))));
        let rows = Self::rows(q);
        for (ri, row) in rows.iter().enumerate() {
            let cur = ri == p.cursor;
            let pointer = if cur { "› " } else { "  " };
            let base = if cur { Style::default().add_modifier(Modifier::BOLD) } else { Style::default() };
            let line = match row {
                Row::Opt(o) => {
                    let opt = &q.options[*o];
                    let on = p.picked[*o];
                    let mark = match (q.kind, on) {
                        (Kind::Multi, true) => "[x]",
                        (Kind::Multi, false) => "[ ]",
                        (_, true) => "(•)",
                        _ => "( )",
                    };
                    let mut spans = vec![Span::styled(format!("{pointer}{mark} {}. {}", o + 1, opt.label), base)];
                    if q.is_recommended(&opt.label) {
                        spans.push(Span::styled("  ★ recommended", Style::default().fg(WARN)));
                    }
                    if !opt.description.is_empty() {
                        spans.push(Span::styled(format!("  — {}", opt.description), Style::default().fg(DIM)));
                    }
                    Line::from(spans)
                }
                Row::Other => {
                    out.extend(text_box(&prefix(q, p, *row, cur), &p.other, cur, "(type your own answer)", 2, w, base));
                    continue;
                }
                Row::Field if q.kind == Kind::Text => {
                    out.extend(text_box(&prefix(q, p, *row, cur), &p.field, cur, "", 2, w, base.fg(ACCENT)));
                    continue;
                }
                Row::Field => {
                    let (text, (_, col)) = p.field.layout(usize::MAX / 2);
                    let text = text.concat();
                    let caret = if cur { format!("{}▏{}", text.chars().take(col).collect::<String>(), text.chars().skip(col).collect::<String>()) } else { text };
                    let unit = if q.unit.is_empty() { String::new() } else { format!(" {}", q.unit) };
                    let range = match (q.min, q.max) {
                        (Some(a), Some(b)) => format!("  ({a}–{b})"),
                        (Some(a), None) => format!("  (≥ {a})"),
                        (None, Some(b)) => format!("  (≤ {b})"),
                        _ => String::new(),
                    };
                    Line::from(vec![
                        Span::styled(format!("{pointer}▸ {caret}{unit}"), base.fg(ACCENT)),
                        Span::styled(range, Style::default().fg(DIM)),
                    ])
                }
                Row::Note => {
                    out.extend(text_box(&prefix(q, p, *row, cur), &p.note, cur, "(optional)", 1, w, base.fg(DIM)));
                    continue;
                }
                Row::Skip => Line::styled(format!("{pointer}⤼ skip: the agent decides"), base.fg(DIM)),
            };
            out.push(line);
        }
        if !q.why.is_empty() {
            out.extend(wrap(&format!("★ {}", q.why), w).into_iter().take(2).map(|l| Line::styled(l, Style::default().fg(WARN))));
        }
        if !p.error.is_empty() {
            out.push(Line::styled(format!("✖ {}", p.error), Style::default().fg(ERR)));
        }
        let help = match q.kind {
            Kind::Multi => "↑↓ move · Space toggle · 1-9 toggle · Enter next · Tab/Shift+Tab pages",
            Kind::Text | Kind::Number => "type · ←→ Home End edit · ↑↓ move · Enter next · Tab/Shift+Tab pages",
            _ => "↑↓ move · Enter choose · 1-9 choose · Tab/Shift+Tab pages",
        };
        out.push(Line::styled(help, Style::default().fg(DIM)));
        out
    }

    pub fn draw(&self, f: &mut Frame, area: Rect, more: usize) {
        let n = self.questions.len();
        let title = format!(" ? {} asks {} question{} ", self.agent, n, if n == 1 { "" } else { "s" });
        let block = Block::default()
            .borders(Borders::ALL)
            .border_type(BorderType::Double)
            .border_style(Style::default().fg(WARN))
            .title(Line::styled(title, Style::default().fg(WARN).add_modifier(Modifier::BOLD)));
        let inner = block.inner(area);
        f.render_widget(Clear, area);
        f.render_widget(block, area);
        f.render_widget(Paragraph::new(self.lines(inner.width as usize, more)), inner);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::crossterm::event::KeyEventKind;

    fn key(c: KeyCode) -> KeyEvent {
        KeyEvent { code: c, modifiers: KeyModifiers::NONE, kind: KeyEventKind::Press, state: ratatui::crossterm::event::KeyEventState::NONE }
    }

    fn form() -> Form {
        let q = dl_core::ask::parse(
            r#"{"questions":[
            {"header":"Fixture","question":"Removable?","type":"single","options":["Removable","Permanent"],"recommended":"Permanent"},
            {"question":"Materials?","type":"multi","options":["PLA","PETG","ASA"]},
            {"question":"Clearance?","type":"number","unit":"mm","min":0,"max":1},
            {"question":"Go?","type":"confirm"}
        ]}"#,
        )
        .unwrap();
        Form::new("primary".into(), q)
    }

    fn typ(f: &mut Form, s: &str) {
        for c in s.chars() {
            f.on_key(key(KeyCode::Char(c)));
        }
    }

    #[test]
    fn answers_every_type_and_submits() {
        let mut f = form();
        assert_eq!(f.pages[0].cursor, 1, "starts on the recommendation");
        f.on_key(key(KeyCode::Enter)); // Permanent
        assert_eq!(f.page, 1);
        f.on_key(key(KeyCode::Char(' '))); // PLA
        f.on_key(key(KeyCode::Down));
        f.on_key(key(KeyCode::Down));
        f.on_key(key(KeyCode::Down)); // Other
        typ(&mut f, "nylon");
        f.on_key(key(KeyCode::Enter));
        assert_eq!(f.page, 2);
        typ(&mut f, "5");
        f.on_key(key(KeyCode::Enter));
        assert!(f.pages[2].error.contains("between"), "{}", f.pages[2].error);
        f.on_key(key(KeyCode::Backspace));
        typ(&mut f, "0.3");
        f.on_key(key(KeyCode::Down)); // note
        typ(&mut f, "tight printer");
        f.on_key(key(KeyCode::Enter));
        assert_eq!(f.page, 3);
        f.on_key(key(KeyCode::Down));
        f.on_key(key(KeyCode::Down));
        f.on_key(key(KeyCode::Down)); // Skip
        f.on_key(key(KeyCode::Enter));
        assert!(f.on_review());
        let Some(Outcome::Submit(a)) = f.on_key(key(KeyCode::Enter)) else { panic!("no submit") };
        let text = dl_core::ask::format(&f.questions, &a);
        assert!(text.contains("q1 Fixture: \"Permanent\" (your recommendation)"), "{text}");
        assert!(text.contains("q2: \"PLA\", \"Other: nylon\""), "{text}");
        assert!(text.contains("q3: 0.3 mm — note: \"tight printer\""), "{text}");
        assert!(text.contains("q4: skipped"), "{text}");
    }

    fn shown(f: &Form, w: usize) -> Vec<String> {
        f.lines(w, 0).iter().map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>().trim_end().to_string()).collect()
    }

    fn with(c: KeyCode, m: KeyModifiers) -> KeyEvent {
        KeyEvent { modifiers: m, ..key(c) }
    }

    #[test]
    fn long_text_wraps_and_scrolls_with_the_cursor() {
        let mut f = form();
        f.on_key(key(KeyCode::Down)); // Other
        let height = f.lines(40, 0).len();
        typ(&mut f, "one two three four five six seven");
        let l = shown(&f, 40);
        assert_eq!(l.len(), height, "two lines fit without growing: {l:?}");
        assert!(l.iter().any(|x| x.contains("Other: one two")), "{l:?}");
        typ(&mut f, &" and more words".repeat(8));
        typ(&mut f, " END");
        let l = shown(&f, 40);
        assert_eq!(l.len(), height + 1, "three lines at most: {l:?}");
        assert!(l.iter().any(|x| x.contains("EN")) && l.iter().any(|x| x.ends_with('↑')), "end in view, more above: {l:?}");
        assert!(!l.iter().any(|x| x.contains("one two")), "{l:?}");
        assert!(l.iter().filter(|x| !x.contains('·')).all(|x| x.width() <= 40), "{l:?}");
        // ↑ moves by visual row and scrolls back; on the first row it leaves the field.
        let tw = text_width(40, &prefix(&f.questions[0], &f.pages[0], Row::Other, true));
        while f.pages[0].other.layout(tw).1.0 > 0 {
            f.on_key(key(KeyCode::Up));
        }
        assert_eq!(f.pages[0].cursor, 2, "still on Other");
        let l = shown(&f, 40);
        assert!(l.iter().any(|x| x.contains("one two")) && l.iter().any(|x| x.ends_with('↓')), "start in view, more below: {l:?}");
        f.on_key(key(KeyCode::Up)); // first visual row: leaves the field
        assert_eq!(f.pages[0].cursor, 1);
        f.on_key(key(KeyCode::Down));
        f.on_key(key(KeyCode::Down)); // note
        assert!(shown(&f, 40).iter().any(|x| x.contains("Other: one two")), "unfocused: the start is shown");
    }

    #[test]
    fn edits_anywhere_in_the_text() {
        let mut f = form();
        f.on_key(key(KeyCode::Down)); // Other
        typ(&mut f, "blue green");
        f.on_key(key(KeyCode::Home));
        typ(&mut f, "dark ");
        f.on_key(with(KeyCode::Right, KeyModifiers::CONTROL)); // after "blue"
        f.on_key(key(KeyCode::Right));
        f.on_key(with(KeyCode::Delete, KeyModifiers::CONTROL)); // "green"
        typ(&mut f, "teal");
        assert_eq!(f.pages[0].other.text(), "dark blue teal");
        f.on_key(with(KeyCode::Left, KeyModifiers::CONTROL));
        f.on_key(with(KeyCode::Left, KeyModifiers::CONTROL)); // before "blue"
        f.on_key(key(KeyCode::Left)); // Left edits, never changes the page
        assert_eq!(f.page, 0);
        f.on_key(key(KeyCode::Delete));
        typ(&mut f, "-");
        assert_eq!(f.pages[0].other.text(), "dark-blue teal");
        f.on_key(key(KeyCode::End));
        f.on_key(with(KeyCode::Backspace, KeyModifiers::CONTROL));
        f.on_key(key(KeyCode::Backspace));
        assert_eq!(f.pages[0].other.text(), "dark-blue");
        f.on_key(with(KeyCode::Char('a'), KeyModifiers::CONTROL));
        assert!(f.paste("very\r\n"));
        f.on_key(with(KeyCode::Char('e'), KeyModifiers::CONTROL));
        f.on_key(key(KeyCode::Left));
        f.on_key(with(KeyCode::Char('u'), KeyModifiers::CONTROL));
        assert_eq!(f.pages[0].other.text(), "e");
        f.on_key(key(KeyCode::End));
        f.on_key(key(KeyCode::Tab)); // Tab still changes the page
        assert_eq!(f.page, 1);
    }

    #[test]
    fn paste_goes_to_the_text_field() {
        let mut f = form();
        assert!(!f.paste("x"), "on an option");
        f.on_key(key(KeyCode::Down));
        assert!(f.paste("two\r\nlines\n"));
        assert_eq!((f.pages[0].other.text().as_str(), f.pages[0].other_on), ("two lines", true));
    }

    #[test]
    fn review_sends_back_to_unanswered() {
        let mut f = form();
        f.on_key(key(KeyCode::Char('1'))); // Removable, advances
        f.page = 4;
        assert!(f.on_key(key(KeyCode::Enter)).is_none());
        assert_eq!(f.page, 1);
    }
}
