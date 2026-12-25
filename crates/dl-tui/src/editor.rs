//! Multi-line input editor with soft wrapping and history.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use unicode_width::UnicodeWidthChar;

#[derive(Debug, Clone, Default)]
pub struct Editor {
    lines: Vec<Vec<char>>,
    row: usize,
    col: usize,
    history: Vec<String>,
    hist_pos: Option<usize>,
    draft: Option<String>,
}

impl Editor {
    pub fn new() -> Self {
        Self { lines: vec![vec![]], ..Default::default() }
    }

    pub fn text(&self) -> String {
        self.lines.iter().map(|l| l.iter().collect::<String>()).collect::<Vec<_>>().join("\n")
    }

    pub fn is_empty(&self) -> bool {
        self.lines.len() == 1 && self.lines[0].is_empty()
    }

    pub fn set_text(&mut self, t: &str) {
        self.lines = t.split('\n').map(|l| l.chars().collect()).collect();
        if self.lines.is_empty() {
            self.lines.push(vec![]);
        }
        self.row = self.lines.len() - 1;
        self.col = self.lines[self.row].len();
    }

    pub fn clear(&mut self) {
        self.set_text("");
        self.hist_pos = None;
        self.draft = None;
    }

    /// Take the text for submission and record it in history.
    pub fn take(&mut self) -> String {
        let t = self.text();
        if !t.trim().is_empty() && self.history.last() != Some(&t) {
            self.history.push(t.clone());
        }
        self.clear();
        t
    }

    pub fn insert_char(&mut self, c: char) {
        if c == '\n' {
            return self.newline();
        }
        let c = if c == '\t' { ' ' } else { c };
        self.lines[self.row].insert(self.col, c);
        self.col += 1;
    }

    pub fn insert_str(&mut self, s: &str) {
        for c in s.replace("\r\n", "\n").replace('\r', "\n").chars() {
            self.insert_char(c);
        }
    }

    pub fn newline(&mut self) {
        let rest = self.lines[self.row].split_off(self.col);
        self.lines.insert(self.row + 1, rest);
        self.row += 1;
        self.col = 0;
    }

    pub fn backspace(&mut self) {
        if self.col > 0 {
            self.col -= 1;
            self.lines[self.row].remove(self.col);
        } else if self.row > 0 {
            let cur = self.lines.remove(self.row);
            self.row -= 1;
            self.col = self.lines[self.row].len();
            self.lines[self.row].extend(cur);
        }
    }

    pub fn delete(&mut self) {
        if self.col < self.lines[self.row].len() {
            self.lines[self.row].remove(self.col);
        } else if self.row + 1 < self.lines.len() {
            let next = self.lines.remove(self.row + 1);
            self.lines[self.row].extend(next);
        }
    }

    pub fn delete_word_back(&mut self) {
        while self.col > 0 && self.lines[self.row][self.col - 1] == ' ' {
            self.backspace();
        }
        while self.col > 0 && self.lines[self.row][self.col - 1] != ' ' {
            self.backspace();
        }
    }

    pub fn delete_word_forward(&mut self) {
        let l = &self.lines[self.row];
        if self.col == l.len() {
            return self.delete();
        }
        let mut end = self.col;
        while end < l.len() && l[end] == ' ' {
            end += 1;
        }
        while end < l.len() && l[end] != ' ' {
            end += 1;
        }
        self.lines[self.row].drain(self.col..end);
    }


    pub fn kill_to_start(&mut self) {
        self.lines[self.row].drain(..self.col);
        self.col = 0;
    }

    pub fn left(&mut self) {
        if self.col > 0 {
            self.col -= 1;
        } else if self.row > 0 {
            self.row -= 1;
            self.col = self.lines[self.row].len();
        }
    }
    pub fn right(&mut self) {
        if self.col < self.lines[self.row].len() {
            self.col += 1;
        } else if self.row + 1 < self.lines.len() {
            self.row += 1;
            self.col = 0;
        }
    }
    pub fn word_left(&mut self) {
        self.left();
        while self.col > 0 && self.lines[self.row][self.col - 1] != ' ' {
            self.col -= 1;
        }
    }
    pub fn word_right(&mut self) {
        self.right();
        let l = &self.lines[self.row];
        while self.col < l.len() && l[self.col] != ' ' {
            self.col += 1;
        }
    }
    pub fn home(&mut self) {
        self.col = 0;
    }
    pub fn end(&mut self) {
        self.col = self.lines[self.row].len();
    }
    pub fn char_before_cursor(&self) -> Option<char> {
        self.col.checked_sub(1).map(|c| self.lines[self.row][c])
    }
    pub fn on_first_row(&self) -> bool {
        self.row == 0
    }
    pub fn on_last_row(&self) -> bool {
        self.row + 1 == self.lines.len()
    }
    pub fn up(&mut self) {
        if self.row > 0 {
            self.row -= 1;
            self.col = self.col.min(self.lines[self.row].len());
        }
    }
    pub fn down(&mut self) {
        if self.row + 1 < self.lines.len() {
            self.row += 1;
            self.col = self.col.min(self.lines[self.row].len());
        }
    }

    pub fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let pos = match self.hist_pos {
            None => {
                self.draft = Some(self.text());
                self.history.len() - 1
            }
            Some(0) => 0,
            Some(p) => p - 1,
        };
        self.hist_pos = Some(pos);
        let t = self.history[pos].clone();
        self.set_text(&t);
    }

    pub fn history_next(&mut self) {
        let Some(p) = self.hist_pos else { return };
        if p + 1 < self.history.len() {
            self.hist_pos = Some(p + 1);
            let t = self.history[p + 1].clone();
            self.set_text(&t);
        } else {
            self.hist_pos = None;
            let d = self.draft.take().unwrap_or_default();
            self.set_text(&d);
        }
    }

    /// Editing keys shared by input fields: cursor movement, deletion, typing and (when
    /// `multiline`) newlines. Returns false for keys it does not handle (Enter, Tab, Esc, ...);
    /// Up/Down are handled only inside a multi-line text, not on its first/last row.
    pub fn edit_key(&mut self, k: KeyEvent, multiline: bool) -> bool {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let alt = k.modifiers.contains(KeyModifiers::ALT);
        let shift = k.modifiers.contains(KeyModifiers::SHIFT);
        match k.code {
            KeyCode::Enter if multiline && (shift || alt) => self.newline(),
            KeyCode::Enter if multiline && self.char_before_cursor() == Some('\\') => {
                self.backspace();
                self.newline();
            }
            KeyCode::Char('j') if ctrl && multiline => self.newline(),
            KeyCode::Char('u') if ctrl => self.kill_to_start(),
            KeyCode::Char('w') if ctrl => self.delete_word_back(),
            KeyCode::Char('a') if ctrl => self.home(),
            KeyCode::Char('e') if ctrl => self.end(),
            KeyCode::Backspace if ctrl || alt => self.delete_word_back(),
            KeyCode::Backspace => self.backspace(),
            // qterminal's default keytab sends ^H (0x08) for Backspace, not DEL.
            KeyCode::Char('h') if ctrl => self.backspace(),
            KeyCode::Delete => self.delete(),
            KeyCode::Left if ctrl || alt => self.word_left(),
            KeyCode::Right if ctrl || alt => self.word_right(),
            KeyCode::Left => self.left(),
            KeyCode::Right => self.right(),
            KeyCode::Home => self.home(),
            KeyCode::End => self.end(),
            KeyCode::Up if multiline && !self.on_first_row() => self.up(),
            KeyCode::Down if multiline && !self.on_last_row() => self.down(),
            KeyCode::Char(c) if !ctrl || (alt && !c.is_ascii_alphabetic()) => self.insert_char(c),
            _ => return false,
        }
        true
    }

    /// A one-line field `width` columns wide, scrolled so the cursor stays visible. Returns
    /// the visible text and the cursor's column in it.
    pub fn view_line(&self, width: usize) -> (String, usize) {
        let width = width.max(2);
        let line = &self.lines[self.row];
        let w = |cs: &[char]| cs.iter().map(|c| c.width().unwrap_or(0)).sum::<usize>();
        let mut start = 0;
        while start < self.col && w(&line[start..self.col]) >= width {
            start += 1;
        }
        let mut out = String::new();
        let mut used = 0;
        for c in &line[start..] {
            let cw = c.width().unwrap_or(0);
            if used + cw > width {
                break;
            }
            out.push(*c);
            used += cw;
        }
        (out, w(&line[start..self.col]))
    }

    /// Start columns (char indexes) of the current line's visual rows when wrapped to `width`, as
    /// in `layout`.
    fn row_starts(&self, width: usize) -> Vec<usize> {
        let width = width.max(2);
        let line = &self.lines[self.row];
        let (mut starts, mut w) = (vec![0], 0);
        for (c, ch) in line.iter().enumerate() {
            let cw = ch.width().unwrap_or(0);
            if w + cw > width {
                starts.push(c);
                w = 0;
            }
            w += cw;
        }
        if w >= width && self.col == line.len() {
            starts.push(line.len());
        }
        starts
    }

    /// Move one visual row up (-1) or down (1) within the wrapped current line, keeping the column.
    /// False at its first or last visual row.
    pub fn visual_move(&mut self, width: usize, dir: isize) -> bool {
        let starts = self.row_starts(width);
        let at = starts.iter().rposition(|&s| s <= self.col).unwrap_or(0);
        let Some(to) = at.checked_add_signed(dir).filter(|&t| t < starts.len()) else { return false };
        let line = &self.lines[self.row];
        let offset: usize = line[starts[at]..self.col].iter().map(|c| c.width().unwrap_or(0)).sum();
        let end = starts.get(to + 1).copied().unwrap_or(line.len());
        let (mut col, mut w) = (starts[to], 0);
        while col < end && w + line[col].width().unwrap_or(0) <= offset {
            w += line[col].width().unwrap_or(0);
            col += 1;
        }
        // The last column of a full row belongs to the next row.
        if col == end && to + 1 < starts.len() && col > starts[to] {
            col -= 1;
        }
        self.col = col;
        true
    }


    /// Soft-wrap to `width` columns. Returns visual lines and the cursor's (row, col).
    pub fn layout(&self, width: usize) -> (Vec<String>, (usize, usize)) {
        let width = width.max(2);
        let mut out = vec![];
        let mut cursor = (0, 0);
        for (r, line) in self.lines.iter().enumerate() {
            let mut cur = String::new();
            let mut w = 0;
            for (c, ch) in line.iter().enumerate() {
                let cw = ch.width().unwrap_or(0);
                if w + cw > width {
                    out.push(std::mem::take(&mut cur));
                    w = 0;
                }
                if r == self.row && c == self.col {
                    cursor = (out.len(), w);
                }
                cur.push(*ch);
                w += cw;
            }
            if r == self.row && self.col == line.len() {
                if w >= width {
                    out.push(std::mem::take(&mut cur));
                    w = 0;
                }
                cursor = (out.len(), w);
            }
            out.push(cur);
        }
        (out, cursor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_and_wrap() {
        let mut e = Editor::new();
        e.insert_str("hello\nworld");
        assert_eq!(e.text(), "hello\nworld");
        e.backspace();
        e.home();
        e.backspace(); // joins lines
        assert_eq!(e.text(), "helloworl");
        let (lines, cur) = e.layout(4);
        assert_eq!(lines, vec!["hell", "owor", "l"]);
        assert_eq!(cur, (1, 1));
    }

    #[test]
    fn edit_keys_and_one_line_view() {
        let key = |c| KeyEvent::new(c, KeyModifiers::NONE);
        let mut e = Editor::new();
        e.insert_str("abcdef");
        for _ in 0..3 {
            assert!(e.edit_key(key(KeyCode::Left), false));
        }
        assert!(e.edit_key(key(KeyCode::Char('X')), false));
        assert_eq!(e.text(), "abcXdef");
        assert!(!e.edit_key(key(KeyCode::Enter), false));
        assert!(e.edit_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT), true));
        assert_eq!(e.text(), "abcX\ndef");
        // Up leaves the field from the first row only.
        assert!(e.edit_key(key(KeyCode::Up), true));
        assert!(!e.edit_key(key(KeyCode::Up), true));
        let mut e = Editor::new();
        e.insert_str("0123456789");
        assert_eq!(e.view_line(4), ("789".to_string(), 3));
        e.home();
        assert_eq!(e.view_line(4), ("0123".to_string(), 0));
    }

    #[test]
    fn visual_rows_and_words() {
        let mut e = Editor::new();
        e.insert_str("abcd efgh ij");
        let (lines, cur) = e.layout(5);
        assert_eq!((lines.as_slice(), cur), (["abcd ", "efgh ", "ij"].map(String::from).as_slice(), (2, 2)));
        assert!(e.visual_move(5, -1));
        assert_eq!(e.layout(5).1, (1, 2));
        assert!(e.visual_move(5, -1) && !e.visual_move(5, -1));
        assert_eq!(e.layout(5).1, (0, 2));
        assert!(e.visual_move(5, 1) && e.visual_move(5, 1) && !e.visual_move(5, 1));
        e.home();
        e.delete_word_forward();
        assert_eq!(e.text(), " efgh ij");
        e.delete_word_forward();
        assert_eq!(e.text(), " ij");
    }


    #[test]
    fn history_roundtrip() {
        let mut e = Editor::new();
        e.insert_str("one");
        e.take();
        e.insert_str("two");
        e.take();
        e.insert_str("draft");
        e.history_prev();
        assert_eq!(e.text(), "two");
        e.history_prev();
        assert_eq!(e.text(), "one");
        e.history_next();
        e.history_next();
        assert_eq!(e.text(), "draft");
    }
}
