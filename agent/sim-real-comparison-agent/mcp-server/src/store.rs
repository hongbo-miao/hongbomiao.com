//! DuckDB over the Lance tables in the store, with one view per table.
//!
//! Each layer folder (canonical/, derived/) is attached as a Lance directory namespace, so tables
//! are found by name; every table found gets a view of the same name for agents' SQL.

use std::env;
use std::sync::Mutex;

use anyhow::{Context, Result, anyhow};
use duckdb::{Connection, ToSql};
use serde_json::Value;

/// Layer folders in the store; each is attached as a Lance namespace of the same name.
pub const LAYERS: [&str; 2] = ["canonical", "derived"];

#[derive(Clone, Debug)]
pub struct StoreConfig {
    pub uri: String,
    pub endpoint: Option<String>,
    pub access_key_id: String,
    pub secret_access_key: String,
    pub region: String,
}

impl StoreConfig {
    pub fn from_env() -> Self {
        Self {
            uri: env::var("STORE_URI")
                .unwrap_or_else(|_| "s3://sim-real-store".to_string())
                .trim_end_matches('/')
                .to_string(),
            endpoint: env::var("AWS_ENDPOINT_URL").ok(),
            access_key_id: env::var("AWS_ACCESS_KEY_ID").unwrap_or_default(),
            secret_access_key: env::var("AWS_SECRET_ACCESS_KEY").unwrap_or_default(),
            region: env::var("AWS_REGION").unwrap_or_else(|_| "us-west-2".to_string()),
        }
    }
}

/// Quote text as a SQL string literal.
pub fn literal(text: &str) -> String {
    format!("'{}'", text.replace('\'', "''"))
}

pub fn install_extensions() -> Result<()> {
    let connection = Connection::open_in_memory()?;
    connection.execute_batch("INSTALL lance;")?;
    Ok(())
}

pub struct Store {
    config: StoreConfig,
    connection: Mutex<Connection>,
}

impl Store {
    pub fn open(config: StoreConfig) -> Result<Self> {
        let connection = Connection::open_in_memory()?;
        // UTC keeps timestamps the same type as the tables the pipeline writes
        connection
            .execute_batch("INSTALL lance; LOAD lance; SET TimeZone = 'UTC';")
            .context("load the lance extension")?;
        if config.uri.starts_with("s3://") {
            let endpoint = config.endpoint.clone().unwrap_or_default();
            let bucket = config
                .uri
                .trim_start_matches("s3://")
                .split('/')
                .next()
                .unwrap_or_default();
            connection.execute_batch(&format!(
                "CREATE OR REPLACE SECRET store (TYPE lance, aws_access_key_id {}, aws_secret_access_key {}, aws_endpoint {}, aws_region {}, allow_http {}, SCOPE {});",
                literal(&config.access_key_id),
                literal(&config.secret_access_key),
                literal(&endpoint),
                literal(&config.region),
                literal(if endpoint.starts_with("http://") { "true" } else { "false" }),
                literal(&format!("s3://{bucket}/")),
            ))?;
        }
        // Queries come from agents: they must not read local files, such as this process's
        // environment, or undo these settings. Lance reads the store through its own client.
        connection.execute_batch(
            "SET disabled_filesystems = 'LocalFileSystem'; SET lock_configuration = true;",
        )?;
        let store = Self {
            config,
            connection: Mutex::new(connection),
        };
        let tables = store.refresh_views()?;
        if tables.is_empty() {
            tracing::warn!("No tables in the store yet; materialize the pipeline assets");
        }
        Ok(store)
    }

    pub fn table_uri(&self, layer: &str, name: &str) -> String {
        format!("{}/{layer}/{name}.lance", self.config.uri)
    }

    /// Attach each layer again, so new tables show, and give every table a view of its name.
    /// Returns the tables found, as (layer, name).
    pub fn refresh_views(&self) -> Result<Vec<(String, String)>> {
        let connection = self.lock()?;
        let mut found = Vec::new();
        for layer in LAYERS {
            connection.execute_batch(&format!("DETACH DATABASE IF EXISTS {layer};"))?;
            let attach = format!(
                "ATTACH {} AS {layer} (TYPE lance);",
                literal(&format!("{}/{layer}", self.config.uri))
            );
            if let Err(error) = connection.execute_batch(&attach) {
                tracing::warn!(%error, layer, "Layer not in the store yet");
                continue;
            }
            let names: Vec<String> = connection
                .prepare(
                    "SELECT table_name FROM duckdb_tables() WHERE database_name = ? ORDER BY 1",
                )?
                .query_map([layer], |row| row.get(0))?
                .collect::<Result<_, _>>()?;
            for name in names {
                connection.execute_batch(&format!(
                    "CREATE OR REPLACE VIEW memory.main.\"{name}\" AS SELECT * FROM {layer}.main.\"{name}\";"
                ))?;
                found.push((layer.to_string(), name));
            }
        }
        Ok(found)
    }

    pub fn lock(&self) -> Result<std::sync::MutexGuard<'_, Connection>> {
        self.connection
            .lock()
            .map_err(|_| anyhow!("database connection lock poisoned"))
    }
}

/// Run a query and return its rows as a JSON array of objects.
pub fn rows_json(connection: &Connection, sql: &str, params: &[&dyn ToSql]) -> Result<Value> {
    let wrapped =
        format!("SELECT CAST(coalesce(to_json(list(t)), '[]') AS VARCHAR) FROM ({sql}) t");
    let text: String = connection
        .query_row(&wrapped, params, |row| row.get(0))
        .with_context(|| format!("query failed: {sql}"))?;
    Ok(serde_json::from_str(&text)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn connection() -> Connection {
        let connection = Connection::open_in_memory().unwrap();
        connection
            .execute_batch("CREATE TABLE t AS SELECT 1 AS a, 'x' AS b")
            .unwrap();
        connection
    }

    #[test]
    fn rows_come_back_as_json_objects() {
        let rows = rows_json(&connection(), "SELECT a, b FROM t WHERE a = ?", &[&1]).unwrap();
        assert_eq!(rows, serde_json::json!([{"a": 1, "b": "x"}]));
        let none = rows_json(&connection(), "SELECT a FROM t WHERE a = 2", &[]).unwrap();
        assert_eq!(none, serde_json::json!([]));
    }

    #[test]
    fn literals_escape_quotes() {
        assert_eq!(literal("it's"), "'it''s'");
    }
}
