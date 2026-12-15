//! Hook for project tools (team, message) provided by the embedding application.

use dl_provider::ToolDef;
use futures::future::BoxFuture;

/// Tools an agent gets from its project; implemented outside the core.
pub trait PoolPort: Send + Sync + std::fmt::Debug {
    fn definitions(&self) -> Vec<ToolDef>;
    fn handles(&self, tool: &str) -> bool {
        self.definitions().iter().any(|d| d.name == tool)
    }
    /// Run one call; Ok is the tool output, Err an error output.
    fn call(&self, tool: &str, arguments: &str) -> BoxFuture<'static, Result<String, String>>;
}
