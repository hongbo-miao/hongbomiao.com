mod compare;
mod doris;
mod render;
mod server;
mod store;

use std::env;
use std::sync::Arc;

use anyhow::Result;
use axum::routing::get;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use tokio_util::sync::CancellationToken;
use tracing_subscriber::EnvFilter;

use crate::doris::{Doris, DorisConfig};
use crate::server::ComparisonServer;
use crate::store::{Store, StoreConfig};

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    // Used while building the image, so the container needs no network to load extensions
    if env::args().any(|argument| argument == "--install-extensions") {
        return store::install_extensions();
    }

    let store = Arc::new(Store::open(StoreConfig::from_env())?);
    let doris = DorisConfig::from_env().map(|config| Arc::new(Doris::new(&config)));
    if doris.is_none() {
        tracing::warn!("DORIS_PASSWORD is not set; the query tool is off");
    }
    let cancellation = CancellationToken::new();
    let service = StreamableHttpService::new(
        move || Ok(ComparisonServer::new(store.clone(), doris.clone())),
        LocalSessionManager::default().into(),
        StreamableHttpServerConfig::default().with_cancellation_token(cancellation.child_token()),
    );
    let router = axum::Router::new()
        .route_service("/mcp", service)
        .route("/healthz", get(|| async { "ok" }));

    let address = env::var("BIND_ADDRESS").unwrap_or_else(|_| "0.0.0.0:8080".to_string());
    let listener = tokio::net::TcpListener::bind(&address).await?;
    tracing::info!(%address, "MCP server listening on /mcp");
    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            let _ = tokio::signal::ctrl_c().await;
            cancellation.cancel();
        })
        .await?;
    Ok(())
}
