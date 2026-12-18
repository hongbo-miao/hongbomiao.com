//! Doris, for agents' ad-hoc SQL over the Lance tables, through Arrow Flight SQL.
//!
//! Doris reads the same Lance tables through one catalog per layer (`canonical.main.episodes`,
//! `derived.main.pairs`), scanning in parallel across its backends, so large queries do not run in
//! this process. The server signs in as `agent`, which can only SELECT from those catalogs and has
//! a query timeout and memory limit.
//!
//! Flight SQL returns Arrow record batches with their real types, so results are not round-tripped
//! through text. The frontend plans the query and returns tickets; each ticket names the backend
//! that holds that part of the result, and the batches are fetched from it directly.

use std::env;

use anyhow::{Context, Result, anyhow};
use arrow_array::RecordBatch;
use arrow_flight::sql::client::FlightSqlServiceClient;
use arrow_flight::{FlightEndpoint, FlightInfo};
use arrow_json::writer::{JsonArray, WriterBuilder};
use futures::TryStreamExt;
use serde_json::Value;
use tonic::transport::{Channel, Endpoint};

#[derive(Clone, Debug)]
pub struct DorisConfig {
    pub host: String,
    pub flight_port: u16,
    pub user: String,
    pub password: String,
}

impl DorisConfig {
    /// None when DORIS_PASSWORD is unset, such as in local development without Doris.
    pub fn from_env() -> Option<Self> {
        let password = env::var("DORIS_PASSWORD").ok().filter(|p| !p.is_empty())?;
        Some(Self {
            host: env::var("DORIS_HOST")
                .unwrap_or_else(|_| "doris.doris.svc.cluster.local".to_string()),
            flight_port: env::var("DORIS_FLIGHT_PORT")
                .ok()
                .and_then(|port| port.parse().ok())
                .unwrap_or(8070),
            user: env::var("DORIS_USER").unwrap_or_else(|_| "agent".to_string()),
            password,
        })
    }
}

pub struct Doris {
    config: DorisConfig,
}

impl Doris {
    /// Connections open per query, so the server starts even while Doris is still starting.
    pub fn new(config: &DorisConfig) -> Self {
        Self {
            config: config.clone(),
        }
    }

    /// Run one SELECT and return at most `limit` rows as JSON objects.
    pub async fn select(&self, sql: &str, limit: u32) -> Result<Value> {
        let sql = sql.trim().trim_end_matches(';').trim();
        if sql.is_empty() {
            return Err(anyhow!("send one SELECT"));
        }
        // Only a single SELECT is valid inside the parentheses, so this also refuses other statements
        let wrapped = format!("SELECT * FROM ({sql}) AS q LIMIT {limit}");
        let batches = self.fetch(&wrapped).await?;
        batches_json(&batches)
    }

    async fn fetch(&self, sql: &str) -> Result<Vec<RecordBatch>> {
        let frontend = connect(&format!(
            "http://{}:{}",
            self.config.host, self.config.flight_port
        ))
        .await
        .context("connect to Doris Arrow Flight SQL")?;
        let mut client = FlightSqlServiceClient::new(frontend);
        client
            .handshake(&self.config.user, &self.config.password)
            .await
            .map_err(|error| anyhow!("Doris refused the sign-in: {error}"))?;
        let info: FlightInfo = client
            .execute(sql.to_string(), None)
            .await
            .map_err(|error| {
                anyhow!(
                    "Doris refused the query: {}",
                    doris_message(&error.to_string())
                )
            })?;
        let mut batches = Vec::new();
        for endpoint in info.endpoint {
            batches.extend(read_endpoint(&mut client, endpoint).await?);
        }
        Ok(batches)
    }
}

async fn connect(uri: &str) -> Result<Channel> {
    Ok(Endpoint::from_shared(uri.to_string())?.connect().await?)
}

/// Fetch one endpoint's batches: from the backend it names, or from the frontend if it names none.
async fn read_endpoint(
    frontend: &mut FlightSqlServiceClient<Channel>,
    endpoint: FlightEndpoint,
) -> Result<Vec<RecordBatch>> {
    let ticket = endpoint
        .ticket
        .ok_or_else(|| anyhow!("Doris returned an endpoint without a ticket"))?;
    let stream = match endpoint.location.first() {
        None => frontend.do_get(ticket).await,
        Some(location) => {
            let channel = connect(&http_uri(&location.uri))
                .await
                .with_context(|| format!("connect to the Doris backend at {}", location.uri))?;
            let mut backend = FlightSqlServiceClient::new(channel);
            if let Some(token) = frontend.token() {
                backend.set_token(token.clone());
            }
            backend.do_get(ticket).await
        }
    }
    .map_err(|error| anyhow!("Doris could not return the result: {error}"))?;
    stream
        .try_collect()
        .await
        .map_err(|error| anyhow!("Doris result stream failed: {error}"))
}

/// Doris's own reason, without the gRPC and Java wrapping around it.
pub fn doris_message(error: &str) -> String {
    match error.rsplit_once("detailMessage = ") {
        Some((_, detail)) => detail
            .replace("\\n", " ")
            .trim()
            .trim_end_matches('"')
            .trim()
            .to_string(),
        None => error.to_string(),
    }
}

/// Flight locations use grpc schemes; the gRPC client connects over plain HTTP/2 inside the cluster.
pub fn http_uri(location: &str) -> String {
    for scheme in ["grpc+tcp://", "grpc://"] {
        if let Some(rest) = location.strip_prefix(scheme) {
            return format!("http://{rest}");
        }
    }
    location.to_string()
}

/// Record batches as a JSON array of objects, keeping nulls so every row has every column.
pub fn batches_json(batches: &[RecordBatch]) -> Result<Value> {
    if batches.iter().all(|batch| batch.num_rows() == 0) {
        return Ok(Value::Array(Vec::new()));
    }
    let mut writer = WriterBuilder::new()
        .with_explicit_nulls(true)
        .build::<_, JsonArray>(Vec::new());
    let batches: Vec<&RecordBatch> = batches.iter().collect();
    writer.write_batches(&batches)?;
    writer.finish()?;
    Ok(serde_json::from_slice(&writer.into_inner())?)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::builder::{ListBuilder, StringBuilder};
    use arrow_array::{Float64Array, Int64Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use serde_json::json;

    use super::*;

    #[test]
    fn batches_keep_their_types() {
        let mut signals = ListBuilder::new(StringBuilder::new());
        signals.values().append_value("a");
        signals.values().append_value("b");
        signals.append(true);
        signals.append(false);
        let schema = Arc::new(Schema::new(vec![
            Field::new("name", DataType::Utf8, true),
            Field::new("episodes", DataType::Int64, true),
            Field::new("mean_s", DataType::Float64, true),
            Field::new(
                "signals",
                DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
                true,
            ),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec![Some("x"), None])),
                Arc::new(Int64Array::from(vec![400, 3])),
                Arc::new(Float64Array::from(vec![2.16, 0.5])),
                Arc::new(signals.finish()),
            ],
        )
        .unwrap();
        assert_eq!(
            batches_json(&[batch]).unwrap(),
            json!([
                {"name": "x", "episodes": 400, "mean_s": 2.16, "signals": ["a", "b"]},
                {"name": null, "episodes": 3, "mean_s": 0.5, "signals": null},
            ])
        );
        assert_eq!(batches_json(&[]).unwrap(), json!([]));
    }

    #[test]
    fn doris_reason_is_kept() {
        let error = "Tonic error: code: 'Internal error', message: \"get flight info statement failed, \
                     error msg: errCode = 2, detailMessage = Unknown column 'nope' in 'table list'\"";
        assert_eq!(
            doris_message(error),
            "Unknown column 'nope' in 'table list'"
        );
        assert_eq!(
            doris_message(r"error msg: detailMessage = \nmissing ')' at ';'\n"),
            "missing ')' at ';'"
        );
        assert_eq!(doris_message("connection reset"), "connection reset");
    }

    #[test]
    fn timestamps_with_a_named_zone() {
        use arrow_array::{Array, TimestampMicrosecondArray};
        let times =
            TimestampMicrosecondArray::from(vec![1_766_016_000_000_000]).with_timezone("UTC");
        let schema = Arc::new(Schema::new(vec![Field::new(
            "t",
            times.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(times)]).unwrap();
        assert_eq!(
            batches_json(&[batch]).unwrap(),
            json!([{"t": "2025-12-18T00:00:00Z"}])
        );
    }

    #[test]
    fn flight_locations_become_http() {
        assert_eq!(http_uri("grpc+tcp://10.0.0.5:8050"), "http://10.0.0.5:8050");
        assert_eq!(http_uri("grpc://be:8050"), "http://be:8050");
    }
}
