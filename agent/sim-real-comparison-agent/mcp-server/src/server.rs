//! MCP tools that let an agent find, align and compare real and sim episodes.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use base64::Engine;
use duckdb::Connection;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{CallToolResult, ContentBlock, Implementation, ServerCapabilities, ServerConfig};
use rmcp::{ErrorData as McpError, ServerHandler, schemars, tool, tool_handler, tool_router};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::compare::{self, AlignedPhase, PhaseSpan, Series};
use crate::doris::Doris;
use crate::render;
use crate::store::{Store, literal, rows_json};

const PHASE_SAMPLES: usize = 50;
const MAX_ROWS: u32 = 1000;

const INSTRUCTIONS: &str = "Compare real and simulated episodes from any platform (robot arm, car, \
drone, ...). The store holds one or more experiments (a platform, a task setup and its real and sim \
data). An experiment has an experiment_id (a UUID) and a name for people; every table has an \
experiment_id column and every episode id starts with it: {experiment_id}/{domain}/{dataset}/ep_{index}. \
Tools that filter by experiment take its id or its name; talk to people about experiments by name. \
Start with list_experiments. If the user's question does not say which experiment and more than one \
could fit, ask, or answer per experiment; never mix experiments in one aggregate unless asked. \
Signals, cameras and phase names differ between experiments: describe_schema lists them per experiment, \
with each signal's quantity (position, joint_position, linear_velocity, actuator, ...). \
query runs SQL on Doris (MySQL dialect) and names tables by layer: canonical.main.episodes, \
derived.main.pairs; describe_schema gives each table's name and columns. \
Find episodes with search_episodes or query, get sim counterparts of a real episode with \
find_counterparts, then align, compare_signals, compare_video or find_divergence. render_overlay draws \
one signal for a pair. open_in_rerun gives a person a link that opens episodes in the Rerun \
viewer, with video, signals and phases. Record what you conclude with save_finding.";

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct QueryParams {
    /// One SELECT in Doris's MySQL dialect, naming tables as describe_schema lists them, e.g. canonical.main.episodes
    pub sql: String,
    /// Maximum rows to return (default 200, at most 1000)
    pub limit: Option<u32>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct SearchEpisodesParams {
    /// Only episodes of this experiment: its id or its name (see list_experiments)
    pub experiment_id: Option<String>,
    /// Words to match in episode descriptions (full-text search), e.g. "screw holdout"
    pub text: Option<String>,
    /// real or sim
    pub domain: Option<String>,
    /// Task family, as listed per experiment by describe_schema
    pub task_family: Option<String>,
    /// train or holdout
    pub split: Option<String>,
    /// Maximum episodes to return (default 10)
    pub limit: Option<u32>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct EpisodeParams {
    /// Episode id, e.g. lekiwi-paraflex/real/paraflex-seperate/ep_0025
    pub episode_id: String,
    /// find_similar only: also return episodes of other experiments (default false)
    pub across_experiments: Option<bool>,
    /// Only return episodes of this domain: real or sim
    pub domain: Option<String>,
    /// Maximum episodes to return (default 5)
    pub limit: Option<u32>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct PairParams {
    /// Real episode id, e.g. lekiwi-paraflex/real/paraflex-seperate/ep_0025
    pub real_episode_id: String,
    /// Sim episode id, e.g. lekiwi-paraflex/sim/paraflex_grab_cube_even100_setC_v3/ep_0007
    pub sim_episode_id: String,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct OpenInRerunParams {
    /// Real episode id; alone, it is shown with its closest sim episode, or alone if it has none
    pub real_episode_id: Option<String>,
    /// Sim episode id; alone, it is shown by itself
    pub sim_episode_id: Option<String>,
    /// Signal columns to plot (default: the experiment's comparison signals)
    pub signals: Option<Vec<String>>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct CompareSignalsParams {
    pub real_episode_id: String,
    pub sim_episode_id: String,
    /// Signal columns to compare (default: the experiment's comparison signals)
    pub signals: Option<Vec<String>>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct DivergenceParams {
    pub real_episode_id: String,
    pub sim_episode_id: String,
    /// Phase RMSE above which a signal diverges, in the signal's unit (default 10)
    pub signal_threshold: Option<f64>,
    /// Cosine distance between DINOv2 keyframe embeddings above which a camera diverges
    /// (default: the phase and camera's 90th percentile over all closest real and sim pairs)
    pub video_threshold: Option<f64>,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct OverlayParams {
    pub real_episode_id: String,
    pub sim_episode_id: String,
    /// Signal column, e.g. shoulder_lift_deg or cmd_gripper_open_pct
    pub signal: String,
}

#[derive(Debug, Deserialize, schemars::JsonSchema)]
pub struct FindingParams {
    /// Short headline
    pub title: String,
    /// What was found and the evidence
    pub body: String,
    /// info, minor or major
    pub severity: String,
    pub real_episode_id: Option<String>,
    pub sim_episode_id: Option<String>,
    pub phase: Option<String>,
    pub signal: Option<String>,
    /// Pointer to evidence, e.g. episode://lekiwi-paraflex/real/paraflex-seperate/ep_0025@3.10-4.20
    pub evidence_uri: Option<String>,
    /// Who is saving it (default "agent")
    pub author: Option<String>,
}

fn json_result(value: &Value) -> CallToolResult {
    let text = serde_json::to_string_pretty(value).unwrap_or_else(|error| error.to_string());
    CallToolResult::success(vec![ContentBlock::text(text)])
}

fn error_result(error: &anyhow::Error) -> CallToolResult {
    CallToolResult::error(vec![ContentBlock::text(format!("{error:#}"))])
}

fn phases(connection: &Connection, episode_id: &str) -> Result<Vec<PhaseSpan>> {
    let mut statement = connection.prepare(
        "SELECT phase, t0_s, t1_s FROM phases WHERE episode_id = ? ORDER BY phase_index",
    )?;
    let spans = statement
        .query_map([episode_id], |row| {
            Ok(PhaseSpan {
                phase: row.get(0)?,
                t0_s: row.get(1)?,
                t1_s: row.get(2)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    if spans.is_empty() {
        bail!("no phases for episode {episode_id}; check the id with search_episodes");
    }
    Ok(spans)
}

/// What the comparison tools need to know about an episode's experiment.
struct ExperimentInfo {
    id: String,
    comparison_signals: Vec<String>,
    idle_phases: Vec<String>,
}

fn experiment_of(connection: &Connection, episode_id: &str) -> Result<ExperimentInfo> {
    let rows = rows_json(
        connection,
        "SELECT x.experiment_id, x.comparison_signals, x.idle_phases \
         FROM episodes e JOIN experiments x USING (experiment_id) WHERE e.episode_id = ?",
        &[&episode_id],
    )?;
    let row = rows.get(0).ok_or_else(|| {
        anyhow!("unknown episode {episode_id}; check the id with search_episodes")
    })?;
    let strings = |value: &Value| -> Vec<String> {
        value
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect()
    };
    Ok(ExperimentInfo {
        id: row["experiment_id"]
            .as_str()
            .unwrap_or_default()
            .to_string(),
        comparison_signals: strings(&row["comparison_signals"]),
        idle_phases: strings(&row["idle_phases"]),
    })
}

/// Percent-encode a query parameter value.
fn encode_query_value(value: &str) -> String {
    value
        .bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (byte as char).to_string()
            }
            _ => format!("%{byte:02X}"),
        })
        .collect()
}

/// Link to the recording service, which builds the recording when the link is opened.
fn rerun_link(base: &str, params: &OpenInRerunParams) -> String {
    let mut query = Vec::new();
    if let Some(real) = &params.real_episode_id {
        query.push(format!("real={}", encode_query_value(real)));
    }
    if let Some(sim) = &params.sim_episode_id {
        query.push(format!("sim={}", encode_query_value(sim)));
    }
    if let Some(signals) = params
        .signals
        .as_ref()
        .filter(|signals| !signals.is_empty())
    {
        query.push(format!(
            "signals={}",
            encode_query_value(&signals.join(","))
        ));
    }
    format!("{}/open?{}", base.trim_end_matches('/'), query.join("&"))
}

/// Unit of a signal column in an episode's experiment, which also proves the episode has it.
fn signal_unit(connection: &Connection, episode_id: &str, signal: &str) -> Result<String> {
    let experiment = experiment_of(connection, episode_id)?;
    connection
        .query_row(
            "SELECT unit FROM signal_dictionary WHERE experiment_id = ? AND \"column\" = ?",
            [&experiment.id, signal],
            |row| row.get(0),
        )
        .map_err(|_| {
            anyhow!(
                "experiment {} has no signal {signal}; describe_schema lists its signals",
                experiment.id
            )
        })
}

fn series(connection: &Connection, episode_id: &str, signal: &str) -> Result<Series> {
    signal_unit(connection, episode_id, signal)?;
    let sql = format!(
        "SELECT t_s, CAST(\"{signal}\" AS DOUBLE) FROM frames WHERE episode_id = ? ORDER BY frame_index"
    );
    let mut statement = connection.prepare(&sql)?;
    let mut result = Series::default();
    for row in statement.query_map([episode_id], |row| {
        Ok((row.get::<_, f64>(0)?, row.get::<_, f64>(1)?))
    })? {
        let (t_s, value) = row?;
        result.t_s.push(t_s);
        result.values.push(value);
    }
    Ok(result)
}

fn alignment(connection: &Connection, real: &str, sim: &str) -> Result<Vec<AlignedPhase>> {
    let aligned = compare::align(&phases(connection, real)?, &phases(connection, sim)?);
    if aligned.is_empty() {
        bail!("{real} and {sim} share no phases");
    }
    Ok(aligned)
}

fn compare_signals(
    connection: &Connection,
    real: &str,
    sim: &str,
    signals: &[String],
) -> Result<Value> {
    let aligned = alignment(connection, real, sim)?;
    let mut results = Vec::new();
    for signal in signals {
        let unit = signal_unit(connection, real, signal)?;
        signal_unit(connection, sim, signal)?;
        let (real_series, sim_series) = (
            series(connection, real, signal)?,
            series(connection, sim, signal)?,
        );
        let mut per_phase = Vec::new();
        let mut squared = Vec::new();
        for phase in &aligned {
            if let Some(metrics) =
                compare::compare_phase(&real_series, &sim_series, phase, PHASE_SAMPLES)
            {
                squared.push(metrics.rmse * metrics.rmse);
                per_phase.push(json!({"phase": phase.phase, "metrics": metrics}));
            }
        }
        let overall = (squared.iter().sum::<f64>() / squared.len().max(1) as f64).sqrt();
        results.push(json!({"signal": signal, "unit": unit, "rmse": overall, "phases": per_phase}));
    }
    results.sort_by(|a, b| {
        b["rmse"]
            .as_f64()
            .partial_cmp(&a["rmse"].as_f64())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let (real_experiment, sim_experiment) = (
        experiment_of(connection, real)?.id,
        experiment_of(connection, sim)?.id,
    );
    Ok(json!({
        "real_episode_id": real,
        "sim_episode_id": sim,
        "experiments": if real_experiment == sim_experiment {
            json!(real_experiment)
        } else {
            json!({"real": real_experiment, "sim": sim_experiment, "note": "episodes come from different experiments"})
        },
        "method": format!("phases matched by name, each resampled at {PHASE_SAMPLES} points of progress; bias is sim minus real"),
        "alignment": aligned,
        "signals": results,
    }))
}

fn compare_video(connection: &Connection, real: &str, sim: &str) -> Result<Value> {
    // Sim never looks exactly like real, so each distance comes with how far apart
    // the closest real and sim pairs usually are in the same phase and camera
    rows_json(
        connection,
        "WITH pair_distances AS ( \
           SELECT p.experiment_id, r.phase, r.camera, \
                  array_cosine_distance(r.embedding, s.embedding) AS distance \
           FROM pairs p \
           JOIN phase_embeddings r ON r.episode_id = p.real_episode_id \
           JOIN phase_embeddings s ON s.episode_id = p.sim_episode_id AND s.phase = r.phase AND s.camera = r.camera \
           WHERE p.rank = 1), \
         baseline AS ( \
           SELECT experiment_id, phase, camera, quantile_cont(distance, 0.5) AS typical_pair_distance, \
                  quantile_cont(distance, 0.9) AS unusual_above \
           FROM pair_distances GROUP BY ALL) \
         SELECT r.phase, r.camera, array_cosine_distance(r.embedding, s.embedding) AS cosine_distance, \
                b.typical_pair_distance, b.unusual_above, r.t_s AS real_t_s, s.t_s AS sim_t_s \
         FROM phase_embeddings r \
         JOIN phase_embeddings s ON r.phase = s.phase AND r.camera = s.camera \
         LEFT JOIN baseline b ON b.experiment_id = r.experiment_id AND b.phase = r.phase AND b.camera = r.camera \
         WHERE r.episode_id = ? AND s.episode_id = ? \
         ORDER BY r.phase_index, r.camera",
        &[&real, &sim],
    )
}

fn find_divergence(connection: &Connection, params: &DivergenceParams) -> Result<Value> {
    let (real, sim) = (
        params.real_episode_id.as_str(),
        params.sim_episode_id.as_str(),
    );
    let signal_threshold = params.signal_threshold.unwrap_or(10.0);
    let experiment = experiment_of(connection, real)?;
    let signal_report = compare_signals(connection, real, sim, &experiment.comparison_signals)?;
    let video_report = compare_video(connection, real, sim)?;

    let mut by_phase: BTreeMap<String, Value> = BTreeMap::new();
    let order: Vec<String> = signal_report["alignment"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| p["phase"].as_str().map(str::to_string))
        .collect();
    for phase in signal_report["alignment"].as_array().into_iter().flatten() {
        let name = phase["phase"].as_str().unwrap_or_default().to_string();
        let scale = phase["time_scale"].as_f64().unwrap_or(1.0);
        let mut reasons = Vec::new();
        // How long the platform idles before and after the task says little about the sim
        if !experiment.idle_phases.contains(&name) && !(0.67..=1.5).contains(&scale) {
            reasons.push(json!({"kind": "timing", "time_scale": scale}));
        }
        by_phase.insert(
            name.clone(),
            json!({"phase": name, "time_scale": scale, "reasons": reasons}),
        );
    }
    for signal in signal_report["signals"].as_array().into_iter().flatten() {
        for phase in signal["phases"].as_array().into_iter().flatten() {
            let metrics = &phase["metrics"];
            if metrics["rmse"].as_f64().unwrap_or(0.0) > signal_threshold
                && let Some(entry) = by_phase.get_mut(phase["phase"].as_str().unwrap_or_default())
            {
                entry["reasons"].as_array_mut().unwrap().push(json!({
                    "kind": "signal",
                    "signal": signal["signal"],
                    "unit": signal["unit"],
                    "rmse": metrics["rmse"],
                    "bias": metrics["bias"],
                    "worst_real_t_s": metrics["worst_real_t_s"],
                }));
            }
        }
    }
    for row in video_report.as_array().into_iter().flatten() {
        let threshold = params
            .video_threshold
            .or_else(|| row["unusual_above"].as_f64())
            .unwrap_or(f64::INFINITY);
        if row["cosine_distance"].as_f64().unwrap_or(0.0) > threshold
            && let Some(entry) = by_phase.get_mut(row["phase"].as_str().unwrap_or_default())
        {
            entry["reasons"].as_array_mut().unwrap().push(json!({
                "kind": "video",
                "camera": row["camera"],
                "cosine_distance": row["cosine_distance"],
                "threshold": threshold,
            }));
        }
    }
    let phases: Vec<Value> = order
        .iter()
        .filter_map(|name| by_phase.remove(name))
        .collect();
    let reason_count = |phase: &Value| phase["reasons"].as_array().map_or(0, Vec::len);
    let first = phases.iter().find(|p| reason_count(p) > 0);
    let most = phases
        .iter()
        .filter(|p| reason_count(p) > 0)
        .max_by_key(|p| reason_count(p));
    Ok(json!({
        "real_episode_id": real,
        "sim_episode_id": sim,
        "thresholds": {
            "signal_rmse": signal_threshold,
            "video_cosine_distance": params.video_threshold.map_or_else(
                || json!("90th percentile of closest pairs, per phase and camera"),
                |t| json!(t),
            ),
            "time_scale": [0.67, 1.5],
            "time_scale_skipped_for": experiment.idle_phases,
        },
        "signals": experiment.comparison_signals,
        "first_divergent_phase": first.map(|p| p["phase"].clone()),
        "most_divergent_phase": most.map(|p| p["phase"].clone()),
        "phases": phases,
        "video": video_report,
    }))
}

fn search_episodes(
    store: &Store,
    connection: &Connection,
    params: &SearchEpisodesParams,
) -> Result<Value> {
    let limit = params.limit.unwrap_or(10).min(MAX_ROWS);
    let mut filters = Vec::new();
    let mut values: Vec<String> = Vec::new();
    if let Some(experiment) = &params.experiment_id {
        filters.push(
            "experiment_id IN (SELECT experiment_id FROM experiments WHERE experiment_id = ? OR name = ?)"
                .to_string(),
        );
        values.push(experiment.clone());
        values.push(experiment.clone());
    }
    for (column, value) in [
        ("domain", &params.domain),
        ("task_family", &params.task_family),
        ("split", &params.split),
    ] {
        if let Some(value) = value {
            filters.push(format!("{column} = ?"));
            values.push(value.clone());
        }
    }
    let where_clause = if filters.is_empty() {
        String::new()
    } else {
        format!("WHERE {}", filters.join(" AND "))
    };
    let sql = match params.text.as_deref().filter(|t| !t.trim().is_empty()) {
        Some(text) => format!(
            "SELECT experiment_id, episode_id, domain, task_family, split, description, _score AS score \
             FROM lance_fts({}, 'description', {}, k := {}) {where_clause} ORDER BY score DESC LIMIT {limit}",
            literal(&store.table_uri("derived", "episode_cards")),
            literal(text),
            // Filters apply after the search, so ask for more hits than needed
            limit * 20,
        ),
        None => format!(
            "SELECT experiment_id, episode_id, domain, task_family, split, description FROM episode_cards {where_clause} \
             ORDER BY episode_id LIMIT {limit}"
        ),
    };
    let params: Vec<&dyn duckdb::ToSql> = values.iter().map(|v| v as &dyn duckdb::ToSql).collect();
    rows_json(connection, &sql, &params)
}

fn find_similar(store: &Store, connection: &Connection, params: &EpisodeParams) -> Result<Value> {
    let limit = params.limit.unwrap_or(5).min(MAX_ROWS);
    let embedding: String = connection
        .query_row(
            "SELECT CAST(embedding AS VARCHAR) FROM episode_cards WHERE episode_id = ?",
            [&params.episode_id],
            |row| row.get(0),
        )
        .map_err(|_| anyhow!("no embedding for {}", params.episode_id))?;
    // Filter inside the search, so filters still return `limit` episodes
    let mut filters = String::new();
    if let Some(domain) = params.domain.as_deref() {
        filters.push_str(&format!(" AND domain = {}", literal(domain)));
    }
    if !params.across_experiments.unwrap_or(false) {
        let experiment = experiment_of(connection, &params.episode_id)?;
        filters.push_str(&format!(" AND experiment_id = {}", literal(&experiment.id)));
    }
    let sql = format!(
        "SELECT experiment_id, episode_id, domain, task_family, split, _distance AS distance, description \
         FROM lance_vector_search({}, 'embedding', {}::FLOAT[384], k := {}, prefilter := true) \
         WHERE episode_id <> {}{filters} ORDER BY distance LIMIT {limit}",
        literal(&store.table_uri("derived", "episode_cards")),
        literal(&embedding),
        limit + 1,
        literal(&params.episode_id),
    );
    rows_json(connection, &sql, &[])
}

fn save_finding(store: &Store, connection: &Connection, params: &FindingParams) -> Result<Value> {
    if !["info", "minor", "major"].contains(&params.severity.as_str()) {
        bail!("severity must be info, minor or major");
    }
    let optional = |value: &Option<String>| value.as_deref().map_or("NULL".to_string(), literal);
    let finding_id: String =
        connection.query_row("SELECT CAST(uuid() AS VARCHAR)", [], |row| row.get(0))?;
    let experiment_id = match params
        .real_episode_id
        .as_ref()
        .or(params.sim_episode_id.as_ref())
    {
        Some(episode) => Some(experiment_of(connection, episode)?.id),
        None => None,
    };
    let sql = format!(
        "COPY (SELECT {} AS finding_id, now() AS created_at, {} AS author, \
         CAST({} AS VARCHAR) AS experiment_id, CAST({} AS VARCHAR) AS real_episode_id, CAST({} AS VARCHAR) AS sim_episode_id, \
         CAST({} AS VARCHAR) AS phase, CAST({} AS VARCHAR) AS signal, {} AS severity, \
         {} AS title, {} AS body, CAST({} AS VARCHAR) AS evidence_uri) \
         TO {} (FORMAT lance, MODE 'append')",
        literal(&finding_id),
        literal(params.author.as_deref().unwrap_or("agent")),
        optional(&experiment_id),
        optional(&params.real_episode_id),
        optional(&params.sim_episode_id),
        optional(&params.phase),
        optional(&params.signal),
        literal(&params.severity),
        literal(&params.title),
        literal(&params.body),
        optional(&params.evidence_uri),
        literal(&store.table_uri("derived", "findings")),
    );
    connection.execute_batch(&sql)?;
    Ok(json!({"finding_id": finding_id, "saved_to": store.table_uri("derived", "findings")}))
}

fn overlay(connection: &Connection, params: &OverlayParams) -> Result<(Vec<u8>, Value)> {
    let (real, sim) = (
        params.real_episode_id.as_str(),
        params.sim_episode_id.as_str(),
    );
    let unit = signal_unit(connection, real, &params.signal)?;
    let aligned = alignment(connection, real, sim)?;
    let real_series = series(connection, real, &params.signal)?;
    let sim_series = series(connection, sim, &params.signal)?;
    let real_points: Vec<(f64, f64)> = real_series
        .t_s
        .iter()
        .copied()
        .zip(real_series.values.iter().copied())
        .collect();
    let sim_points: Vec<(f64, f64)> = sim_series
        .t_s
        .iter()
        .zip(&sim_series.values)
        .filter_map(|(t, v)| compare::sim_to_real_time(&aligned, *t).map(|x| (x, *v)))
        .collect();
    let title = format!("{}: {real} vs {sim}", params.signal);
    let chart = render::svg(&render::Overlay {
        title: &title,
        y_label: &format!("{} ({unit})", params.signal),
        real: &real_points,
        sim: &sim_points,
        phases: &aligned,
    });
    Ok((
        render::png(&chart)?,
        json!({"signal": params.signal, "unit": unit, "alignment": aligned}),
    ))
}

#[derive(Clone)]
pub struct ComparisonServer {
    store: Arc<Store>,
    doris: Option<Arc<Doris>>,
}

impl ComparisonServer {
    /// Run blocking DuckDB work off the async runtime and turn errors into tool errors.
    async fn run<F>(&self, work: F) -> Result<CallToolResult, McpError>
    where
        F: FnOnce(&Store, &Connection) -> Result<CallToolResult> + Send + 'static,
    {
        let store = self.store.clone();
        let outcome = tokio::task::spawn_blocking(move || {
            let connection = store.lock()?;
            work(&store, &connection)
        })
        .await
        .map_err(|error| McpError::internal_error(error.to_string(), None))?;
        Ok(outcome.unwrap_or_else(|error| error_result(&error)))
    }
}

#[tool_router]
impl ComparisonServer {
    pub fn new(store: Arc<Store>, doris: Option<Arc<Doris>>) -> Self {
        Self { store, doris }
    }

    #[tool(
        description = "List the experiments in the store: platform and its category (e.g. arm, car, drone), description, sources and raw formats, signals, cameras, segmentation, and episode counts per domain. Call this first."
    )]
    async fn list_experiments(&self) -> Result<CallToolResult, McpError> {
        self.store.refresh_views().unwrap_or_default();
        self.run(move |_, connection| {
            let rows = rows_json(
                connection,
                "SELECT x.experiment_id, x.name, x.platform, x.platform_category, x.description, x.sources, x.signals, x.cameras, \
                        x.segmentation, x.comparison_signals, x.idle_phases, \
                        count(e.episode_id) FILTER (e.domain = 'real') AS real_episodes, \
                        count(e.episode_id) FILTER (e.domain = 'sim') AS sim_episodes \
                 FROM experiments x LEFT JOIN episodes e USING (experiment_id) \
                 GROUP BY ALL ORDER BY x.name",
                &[],
            )?;
            Ok(json_result(&rows))
        })
        .await
    }

    #[tool(
        description = "List the tables (as SQL views) with their columns, and per experiment its signals, phase names and task families."
    )]
    async fn describe_schema(&self) -> Result<CallToolResult, McpError> {
        let found = self.store.refresh_views().unwrap_or_default();
        self.run(move |_, connection| {
            let mut tables = serde_json::Map::new();
            for (layer, name) in &found {
                let columns = rows_json(
                    connection,
                    "SELECT column_name, data_type FROM information_schema.columns WHERE table_name = ? ORDER BY ordinal_position",
                    &[name],
                )?;
                tables.insert(
                    name.clone(),
                    json!({"layer": layer, "sql_name": format!("{layer}.main.{name}"), "columns": columns}),
                );
            }
            let has = |table: &str| found.iter().any(|(_, name)| name == table);
            let signals = if has("signal_dictionary") {
                rows_json(connection, "SELECT experiment_id, \"column\", kind, unit, quantity, description FROM signal_dictionary ORDER BY experiment_id, kind DESC, \"column\"", &[])?
            } else {
                json!([])
            };
            let phases = if has("phases") {
                rows_json(connection, "SELECT experiment_id, phase, min(phase_index) AS usual_index FROM phases GROUP BY ALL ORDER BY experiment_id, usual_index", &[])?
            } else {
                json!([])
            };
            let task_families = if has("episodes") {
                rows_json(connection, "SELECT experiment_id, list(DISTINCT task_family ORDER BY task_family) AS task_families FROM episodes GROUP BY ALL ORDER BY ALL", &[])?
            } else {
                json!([])
            };
            Ok(json_result(&json!({
                "tables": tables,
                "signals_by_experiment": signals,
                "phases_by_experiment": phases,
                "task_families_by_experiment": task_families,
                "note": "frames has one column per signal of every experiment; a column is null for experiments without that signal",
                "episode_id_format": "{experiment_id}/{domain}/{dataset}/ep_{index:04d}",
                "evidence_uri_format": "episode://{episode_id}@{t0_s}-{t1_s}",
            })))
        })
        .await
    }

    #[tool(
        description = "Run one read-only SELECT on Doris (MySQL dialect), which scans the Lance tables in parallel. Name tables by layer: canonical.main.experiments, canonical.main.episodes, canonical.main.frames, canonical.main.video_refs, canonical.main.signal_dictionary, derived.main.phases, derived.main.events, derived.main.pairs, derived.main.phase_embeddings, derived.main.episode_cards, derived.main.phase_stats, derived.main.signal_stats, derived.main.findings. phase_stats and signal_stats hold per-experiment aggregates (phase durations; signal distributions per phase); prefer them to scanning frames. Every table has experiment_id; filter or group by it. Queries time out after 60 s. Returns rows as JSON."
    )]
    async fn query(
        &self,
        Parameters(params): Parameters<QueryParams>,
    ) -> Result<CallToolResult, McpError> {
        let Some(doris) = self.doris.clone() else {
            return Ok(error_result(&anyhow::anyhow!(
                "query needs Doris, which this server is not configured for (DORIS_PASSWORD)"
            )));
        };
        let limit = params.limit.unwrap_or(200).min(MAX_ROWS);
        Ok(match doris.select(&params.sql, limit).await {
            Ok(rows) => json_result(&rows),
            Err(error) => error_result(&error),
        })
    }

    #[tool(
        description = "Find episodes by full-text search over their descriptions (platform, task, phases, timing) and by experiment, domain, task family and split."
    )]
    async fn search_episodes(
        &self,
        Parameters(params): Parameters<SearchEpisodesParams>,
    ) -> Result<CallToolResult, McpError> {
        self.run(move |store, connection| {
            Ok(json_result(&search_episodes(store, connection, &params)?))
        })
        .await
    }

    #[tool(
        description = "Find episodes that look most alike on camera (DINOv2 embedding of phase keyframes), within the episode's experiment unless across_experiments, optionally only real or only sim."
    )]
    async fn find_similar(
        &self,
        Parameters(params): Parameters<EpisodeParams>,
    ) -> Result<CallToolResult, McpError> {
        self.run(move |store, connection| {
            Ok(json_result(&find_similar(store, connection, &params)?))
        })
        .await
    }

    #[tool(
        description = "Get the closest episodes from the other domain for a real or sim episode, ranked by the distance between their pairing signals."
    )]
    async fn find_counterparts(
        &self,
        Parameters(params): Parameters<EpisodeParams>,
    ) -> Result<CallToolResult, McpError> {
        self.run(move |_, connection| {
            let limit = params.limit.unwrap_or(3).min(MAX_ROWS);
            let rows = rows_json(
                connection,
                &format!(
                    "SELECT experiment_id, real_episode_id, sim_episode_id, \"group\", rank, trajectory_rmse, duration_ratio, method \
                     FROM pairs WHERE real_episode_id = ? OR sim_episode_id = ? ORDER BY trajectory_rmse LIMIT {limit}"
                ),
                &[&params.episode_id, &params.episode_id],
            )?;
            Ok(json_result(&rows))
        })
        .await
    }

    #[tool(
        description = "Get a link that opens a real and/or sim episode in the Rerun viewer: each camera's video, the signals overlaid on a shared phase-aligned clock, and the phases. Give it to the person; the recording is built when the link is opened, which takes a few seconds the first time."
    )]
    async fn open_in_rerun(
        &self,
        Parameters(params): Parameters<OpenInRerunParams>,
    ) -> Result<CallToolResult, McpError> {
        self.run(move |_, connection| {
            let episodes: Vec<&String> = [&params.real_episode_id, &params.sim_episode_id]
                .into_iter()
                .flatten()
                .collect();
            if episodes.is_empty() {
                bail!("give real_episode_id, sim_episode_id or both");
            }
            for episode_id in episodes {
                experiment_of(connection, episode_id)?;
            }
            let base = std::env::var("RECORDINGS_URL")
                .unwrap_or_else(|_| "http://localhost:8090".to_string());
            Ok(json_result(&json!({"url": rerun_link(&base, &params)})))
        })
        .await
    }

    #[tool(
        description = "Align a real and a sim episode by their phases: start and end of each shared phase in both, and the sim/real time scale."
    )]
    async fn align(
        &self,
        Parameters(params): Parameters<PairParams>,
    ) -> Result<CallToolResult, McpError> {
        self.run(move |_, connection| {
            let aligned = alignment(connection, &params.real_episode_id, &params.sim_episode_id)?;
            Ok(json_result(&json!({"alignment": aligned})))
        })
        .await
    }

    #[tool(
        description = "Compare signals of a real and a sim episode phase by phase after time alignment: RMSE, max difference, bias and when the worst difference happens."
    )]
    async fn compare_signals(
        &self,
        Parameters(params): Parameters<CompareSignalsParams>,
    ) -> Result<CallToolResult, McpError> {
        self.run(move |_, connection| {
            let signals = match params.signals.clone() {
                Some(signals) => signals,
                None => experiment_of(connection, &params.real_episode_id)?.comparison_signals,
            };
            Ok(json_result(&compare_signals(
                connection,
                &params.real_episode_id,
                &params.sim_episode_id,
                &signals,
            )?))
        })
        .await
    }

    #[tool(
        description = "Compare how a real and a sim episode look, per phase and camera: cosine distance between DINOv2 embeddings of each phase's middle frame (0 same, higher is more different), with the typical distance and the 90th percentile over all closest real and sim pairs."
    )]
    async fn compare_video(
        &self,
        Parameters(params): Parameters<PairParams>,
    ) -> Result<CallToolResult, McpError> {
        self.run(move |_, connection| {
            Ok(json_result(&compare_video(
                connection,
                &params.real_episode_id,
                &params.sim_episode_id,
            )?))
        })
        .await
    }

    #[tool(
        description = "Find where a sim episode stops matching its real counterpart: per phase, which signals, cameras or timing exceed thresholds, and the first divergent phase."
    )]
    async fn find_divergence(
        &self,
        Parameters(params): Parameters<DivergenceParams>,
    ) -> Result<CallToolResult, McpError> {
        self.run(move |_, connection| Ok(json_result(&find_divergence(connection, &params)?)))
            .await
    }

    #[tool(
        description = "Draw one signal of a real episode and its sim counterpart on the real timeline (sim time-warped by phase), with phase boundaries. Returns a PNG."
    )]
    async fn render_overlay(
        &self,
        Parameters(params): Parameters<OverlayParams>,
    ) -> Result<CallToolResult, McpError> {
        self.run(move |_, connection| {
            let (image, summary) = overlay(connection, &params)?;
            let encoded = base64::engine::general_purpose::STANDARD.encode(image);
            Ok(CallToolResult::success(vec![
                ContentBlock::image(encoded, "image/png"),
                ContentBlock::text(serde_json::to_string(&summary)?),
            ]))
        })
        .await
    }

    #[tool(
        description = "Save a finding about a real and sim comparison so people and other agents can find it later (appends to the findings table)."
    )]
    async fn save_finding(
        &self,
        Parameters(params): Parameters<FindingParams>,
    ) -> Result<CallToolResult, McpError> {
        self.run(move |store, connection| {
            Ok(json_result(&save_finding(store, connection, &params)?))
        })
        .await
    }
}

#[tool_handler]
impl ServerHandler for ComparisonServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::from_build_env())
            .with_instructions(INSTRUCTIONS.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rerun_link_encodes_episode_ids_and_signals() {
        let params = OpenInRerunParams {
            real_episode_id: Some("x/real/a b/ep_0001".to_string()),
            sim_episode_id: None,
            signals: Some(vec!["s1".to_string(), "s2".to_string()]),
        };
        assert_eq!(
            rerun_link("http://localhost:8090/", &params),
            "http://localhost:8090/open?real=x%2Freal%2Fa%20b%2Fep_0001&signals=s1%2Cs2"
        );
    }
}
