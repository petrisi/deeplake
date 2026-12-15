//! deeplake terminal UI.

mod app;
mod askform;
mod editor;
mod markdown;
mod paste;
pub mod picker;
pub mod shell;
mod wrap;

use crossterm::event::{
    DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture, EventStream,
    KeyboardEnhancementFlags, PopKeyboardEnhancementFlags, PushKeyboardEnhancementFlags,
};
use crossterm::execute;
use crossterm::terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode};
use futures::StreamExt;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use std::io::stdout;
use std::time::Duration;

struct TermGuard {
    kbd: bool,
}

impl TermGuard {
    fn enter() -> std::io::Result<Self> {
        enable_raw_mode()?;
        execute!(stdout(), EnterAlternateScreen, EnableMouseCapture, EnableBracketedPaste)?;
        let kbd = crossterm::terminal::supports_keyboard_enhancement().unwrap_or(false);
        if kbd {
            execute!(stdout(), PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES))?;
        }
        Ok(Self { kbd })
    }
}

fn restore(kbd: bool) {
    if kbd {
        let _ = execute!(stdout(), PopKeyboardEnhancementFlags);
    }
    let _ = execute!(stdout(), DisableBracketedPaste, DisableMouseCapture, LeaveAlternateScreen);
    let _ = disable_raw_mode();
}

impl Drop for TermGuard {
    fn drop(&mut self) {
        restore(self.kbd);
    }
}

/// Where sessions and the knowledge folder live, for `/sessions` and `/learnings`.
#[derive(Debug, Clone)]
pub struct MemPaths {
    pub sessions: std::path::PathBuf,
    pub knowledge: std::path::PathBuf,
    /// Commit and push knowledge changes (the `knowledge_sync` setting).
    pub sync: bool,
}

/// Project mode: run the shell over an engine until everything has stopped.
pub async fn run_projects(
    engine: dl_engine::EngineHandle,
    mut events: tokio::sync::mpsc::UnboundedReceiver<dl_engine::EngineEvent>,
    opts: shell::ShellOpts,
) -> anyhow::Result<()> {
    let guard = TermGuard::enter()?;
    let kbd = guard.kbd;
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        restore(kbd);
        prev(info);
    }));
    let mut terminal = Terminal::new(CrosstermBackend::new(stdout()))?;
    terminal.clear()?;
    let picker = if std::env::var("DEEPLAKE_GRAPHICS").is_ok_and(|v| v == "off" || v == "halfblocks") {
        ratatui_image::picker::Picker::halfblocks()
    } else {
        ratatui_image::picker::Picker::from_query_stdio().unwrap_or_else(|_| ratatui_image::picker::Picker::halfblocks())
    };
    let (ui_tx, mut ui_rx) = tokio::sync::mpsc::unbounded_channel();
    let resume = opts.resume.clone();
    let mut sh = shell::Shell::new(engine.clone(), opts, ui_tx.clone());
    sh.picker = Some(picker);
    // -c / -r: open that session straight away.
    if let Some((folder, log)) = resume {
        tokio::spawn(async move {
            let _ = ui_tx.send(shell::UiMsg::Session(engine.start_session(folder, Some(log)).await));
        });
    }
    let mut term_events = EventStream::new();
    let mut tick = tokio::time::interval(Duration::from_millis(90));
    loop {
        terminal.draw(|f| sh.draw(f))?;
        tokio::select! {
            ev = term_events.next() => match ev {
                #[cfg(windows)]
                Some(Ok(ev)) => {
                    for ev in paste::read_burst(ev, &mut term_events).await? {
                        sh.on_term(ev);
                    }
                }
                #[cfg(not(windows))]
                Some(Ok(ev)) => sh.on_term(ev),
                Some(Err(e)) => return Err(e.into()),
                None => break,
            },
            ev = events.recv() => match ev {
                Some(ev) => {
                    sh.on_engine(ev);
                    while let Ok(ev) = events.try_recv() { sh.on_engine(ev); }
                }
                None => break,
            },
            Some(m) = ui_rx.recv() => sh.on_ui(m),
            _ = tick.tick() => sh.on_tick(),
        }
        if sh.done {
            break;
        }
    }
    drop(guard);
    Ok(())
}
