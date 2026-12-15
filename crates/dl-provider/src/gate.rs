//! Pause switch for all model requests: while paused, new requests wait; started ones finish.

use crate::{ChatRequest, Provider, ProviderError, StreamEvent};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::{mpsc, watch};

pub struct Gate {
    inner: Arc<dyn Provider>,
    ctl: GateControl,
}

#[derive(Clone)]
pub struct GateControl {
    paused: Arc<watch::Sender<bool>>,
    /// Requests streaming now.
    active: Arc<AtomicUsize>,
    /// Requests waiting at the gate.
    waiting: Arc<AtomicUsize>,
}

impl Gate {
    pub fn new(inner: Arc<dyn Provider>, paused: bool) -> (Self, GateControl) {
        let ctl = GateControl { paused: Arc::new(watch::channel(paused).0), active: Default::default(), waiting: Default::default() };
        (Self { inner, ctl: ctl.clone() }, ctl)
    }
}

impl GateControl {
    pub fn set_paused(&self, p: bool) {
        self.paused.send_replace(p);
    }
    pub fn is_paused(&self) -> bool {
        *self.paused.borrow()
    }
    pub fn active(&self) -> usize {
        self.active.load(Ordering::SeqCst)
    }
    pub fn waiting(&self) -> usize {
        self.waiting.load(Ordering::SeqCst)
    }
    /// Wait until no request is streaming (or the timeout passes). Returns true when idle.
    pub async fn wait_idle(&self, timeout: std::time::Duration) -> bool {
        let end = tokio::time::Instant::now() + timeout;
        while self.active() > 0 {
            if tokio::time::Instant::now() >= end {
                return false;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        true
    }
}

struct Count(Arc<AtomicUsize>);
impl Count {
    fn new(c: &Arc<AtomicUsize>) -> Self {
        c.fetch_add(1, Ordering::SeqCst);
        Self(c.clone())
    }
}
impl Drop for Count {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Provider for Gate {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn stream_chat(&self, req: ChatRequest) -> mpsc::Receiver<Result<StreamEvent, ProviderError>> {
        let (tx, rx) = mpsc::channel(256);
        let (inner, ctl) = (self.inner.clone(), self.ctl.clone());
        tokio::spawn(async move {
            let mut w = ctl.paused.subscribe();
            {
                let _waiting = Count::new(&ctl.waiting);
                while *w.borrow_and_update() {
                    tokio::select! {
                        r = w.changed() => if r.is_err() { return },
                        _ = tx.closed() => return,
                    }
                }
            }
            let _active = Count::new(&ctl.active);
            let mut up = inner.stream_chat(req);
            loop {
                tokio::select! {
                    ev = up.recv() => match ev {
                        Some(ev) => if tx.send(ev).await.is_err() { break },
                        None => break,
                    },
                    _ = tx.closed() => break,
                }
            }
        });
        rx
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Message;
    use crate::mock::MockProvider;
    use std::time::Duration;

    fn req() -> ChatRequest {
        ChatRequest { model: "m".into(), messages: vec![Message::user("hello")], tools: vec![], extra: Default::default(), replay_reasoning: false }
    }

    #[tokio::test]
    async fn paused_requests_wait_until_resumed() {
        let (g, ctl) = Gate::new(Arc::new(MockProvider::default()), true);
        let mut rx = g.stream_chat(req());
        assert!(tokio::time::timeout(Duration::from_millis(200), rx.recv()).await.is_err(), "held while paused");
        assert_eq!(ctl.waiting(), 1);
        ctl.set_paused(false);
        let first = tokio::time::timeout(Duration::from_secs(5), rx.recv()).await.unwrap();
        assert!(first.is_some());
        while rx.recv().await.is_some() {}
        assert!(ctl.wait_idle(Duration::from_secs(1)).await);
        assert_eq!(ctl.waiting(), 0);
    }

    #[tokio::test]
    async fn dropped_waiter_leaves_the_gate() {
        let (g, ctl) = Gate::new(Arc::new(MockProvider::default()), true);
        drop(g.stream_chat(req()));
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(ctl.waiting(), 0);
    }
}
