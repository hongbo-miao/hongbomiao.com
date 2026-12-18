# Sim-Real Comparison Agent

Lets AI agents compare videos and timeseries from any platform (robot arm, car, drone) between simulation and the real world: find counterpart episodes, align them in time, measure where they diverge, and record findings.

The store holds any number of **experiments**: a platform (named, with a category such as `mobile_manipulator`, `car` or `drone`) and task setup with its real and sim data. Each experiment is one YAML file that says where the raw data comes from, which format it is in, and how to name, segment, pair and compare it; the code knows no platform, source or format. The first experiment, named [`lekiwi-paraflex`](pipeline/experiments/lekiwi-paraflex.yaml), is [Maxwell-HSU/sim-real-cotrain-data](https://huggingface.co/datasets/Maxwell-HSU/sim-real-cotrain-data): a LeKiwi arm with the ParaFlex gripper, 100 real episodes and 300 Isaac Sim episodes of the same three tasks, in LeRobot v3 format.

Storage is Lance tables in a [RustFS](https://rustfs.com) bucket that stands in for object storage, queried with SQL through Apache Doris for dashboards and agents' ad-hoc questions, and with DuckDB inside the MCP server for its per-episode lookups. Everything runs in a kind cluster through Tilt, so nothing depends on the host beyond `kind`, `tilt` and Docker.

## Setup

```bash
brew install just kind helm tilt
just kind-up
just tilt-up
```

Tilt starts RustFS with a `sim-real-store` bucket, builds the pipeline image and loads it into kind, installs Dagster with the pipeline as its code location, builds and deploys the MCP server, builds the recording service image and deploys the recording service and the Rerun viewer from it, and starts Grafana and Doris. Changing a file under `pipeline/`, `recording-service/` or `mcp-server/` rebuilds and restarts what uses it.

Then fill the store: in Dagster, open **Assets** and **Materialize all**. The first run downloads the dataset (about 1 GB) into the raw layer, builds Canonical and Derived, and embeds about 4,000 keyframes on CPU; it takes several minutes.

| UI or endpoint | URL |
| --- | --- |
| Dagster | <http://localhost:3000> |
| RustFS console | <http://localhost:9001> (`rustfs_admin` / `passw0rd`) |
| MCP server (streamable HTTP) | <http://localhost:8080/mcp> |
| Grafana dashboards | <http://localhost:3001> (anyone can view; `admin` / `passw0rd` to edit) |
| Recording service: open an episode in Rerun | <http://localhost:8090/open?real=01a286ac-5d92-7220-ac43-f87c81911d9a%2Freal%2Fparaflex-seperate%2Fep_0082>, or `?experiment=lekiwi-paraflex` for its top pair |
| Doris (MySQL protocol; Arrow Flight SQL on 8070 inside the cluster) | `mysql -h 127.0.0.1 -P 9030 -u root`; web UI <http://localhost:8030> |
| Rerun viewer, for live streams only (empty unless something streams to the relay; open recordings through the recording service or Grafana's episode links) | <http://localhost:9090/?url=rerun%2Bhttp%3A%2F%2Flocalhost%3A9876%2Frelay> |

To use the tools from Claude Code:

```bash
claude mcp add --transport http sim-real-comparison http://localhost:8080/mcp
```

`just store-list` lists the objects in the bucket, and `just kubernetes-resources` lists what runs in the cluster. Each component has its own namespace: `rustfs`, `dagster`, `kuberay` (the operator), `ray` (Ray jobs), `mcp-server`, `rerun` (the viewer and the recording service), `grafana` and `doris`; they reach each other by full in-cluster addresses such as `rustfs-svc.rustfs.svc.cluster.local`.

## Components

| Component | Language | Runs as | Does |
| --- | --- | --- | --- |
| RustFS | | Helm chart, as in [postgres-to-paimon](../../data-processing/flink/applications/postgres-to-paimon/Tiltfile) | S3-compatible storage for the Lance tables and the MP4 videos |
| Dagster | | Helm chart | Orchestrates the batch pipeline: webserver, daemon, and one pod per run through the Kubernetes run launcher |
| KubeRay | | Helm chart | Operator that turns each heavy step's `RayJob` into a short-lived Ray cluster, deleted when the job ends |
| [`pipeline`](pipeline) | Python | Dagster code location | The assets that write Raw, Canonical and Derived, described in [Pipeline](#pipeline), the `review_pair` job and store maintenance |
| [`mcp-server`](mcp-server) | Rust | Deployment | The agent gateway: MCP tools over the store, with [rmcp](https://github.com/modelcontextprotocol/rust-sdk); `query` runs on Doris, and the per-episode tools and `save_finding` use the `duckdb` crate with the `lance` extension |
| [`recording-service`](recording-service) | Python | Deployment | An HTTP server, not part of Dagster: builds a Rerun recording from the Lance tables when someone opens a link, caches it in the store, and serves it to the viewer |
| Rerun | | Deployment, from the recording service image | Review UI for people: video, signals and phases of a real episode and its sim counterpart, side by side. Sharing the image keeps the viewer and the recordings on one Rerun version |
| Grafana | | Deployment | Dashboards over the Lance tables through Doris; each episode links to the recording service |
| Apache Doris | | Deployment (all-in-one image) | The shared SQL engine: read-only, distributed SQL over the Lance tables through its Lance catalog, for Grafana, people and agents' `query` |

The pipeline is Python because LeRobot data, video decoding and the embedding model are easiest there. The MCP server only reads the store and does arithmetic: Doris answers open-ended SQL, and DuckDB with its `lance` extension covers its indexed per-episode lookups, full-text and vector search, so it does not need Python.

```text
sim-real-comparison-agent/
├── Tiltfile
├── justfile
├── kubernetes/
│   ├── kind/
│   ├── rustfs/
│   ├── dagster/
│   ├── kuberay/
│   ├── mcp-server/
│   ├── rerun/
│   ├── grafana/
│   └── doris/
├── pipeline/
│   ├── experiments/
│   │   └── lekiwi-paraflex.yaml one file per experiment
│   └── src/
│       ├── definitions.py       Dagster definitions
│       ├── compute.py           where heavy steps run: a KubeRay RayJob, or a local process
│       ├── jobs/                job modules for heavy steps: canonical, embeddings
│       ├── assets.py            Raw, Canonical and Derived assets and checks, one partition per experiment
│       ├── experiments.py       experiment config schema and validation
│       ├── fetchers/            where raw data comes from: huggingface, object_store, store
│       ├── formats/             raw format readers: lerobot_v3
│       ├── segmentation.py      phase segmentation methods: gripper_cycle, threshold, whole_episode
│       ├── phases.py            the gripper_cycle rules
│       ├── pairing.py           real-to-sim pairing
│       ├── video_embeddings.py  AV1 decode and DINOv2
│       ├── maintenance.py       store upkeep: compaction, old versions, expired recordings
│       └── review.py            review_pair job: asks the recording service for a recording
├── recording-service/
│   └── src/
│       ├── main.py              HTTP routes: /open, /api/recordings, /recordings/<key>.rrd
│       ├── recordings.py        Rerun recordings: layout, alignment, video clips, cache key
│       └── store.py             read access to the Lance tables, write access to the cache
└── mcp-server/
    └── src/
        ├── server.rs            MCP tools
        ├── store.rs             DuckDB over Lance, for per-episode tools
        ├── doris.rs             Doris over Arrow Flight SQL, for query
        ├── compare.rs           alignment and metrics
        └── render.rs            overlay charts
```

## Experiments, sources and formats

Production data will come from many places and in many raw formats, and the same format will hold many unrelated experiments. So the pipeline separates four things, each chosen per experiment in its YAML file:

| Concern | Config key | Options today | Add one by |
| --- | --- | --- | --- |
| Where raw files come from | `sources[].fetch.kind` | `huggingface` (repository at a pinned revision), `object_store` (an `s3://` prefix), `store` (already uploaded into the raw layer by another system) | a function in [`fetchers/`](pipeline/src/fetchers/__init__.py) |
| How to read them | `sources[].format` | `lerobot_v3` | a module in [`formats/`](pipeline/src/formats) returning `DatasetTables` |
| Which folders are real or sim | `sources[].datasets` | glob per domain, e.g. `real/*` | config only |
| What recorded it | `platform` | name and category, e.g. `lekiwi` / `mobile_manipulator` | config only |
| What the signals are | `signals` | name, unit, quantity (`position`, `orientation`, `linear_velocity`, `angular_velocity`, `joint_position`, `joint_velocity`, `force`, `actuator`, `other`), description, and the raw field and index for state and command | config only |
| Cameras | `cameras` | name and raw video feature or image dataset | config only |
| Labels and splits | `labels`, `sources[].splits` | task family words, a variant regex on the folder name, split lists in a JSON file | config only |
| Phases | `segmentation.method` | `gripper_cycle` (pick and place), `threshold` (phases where one signal is above or below a level, e.g. drone altitude or car speed), `whole_episode` (no known structure yet) | a function in [`segmentation.py`](pipeline/src/segmentation.py) |
| Pairing | `pairing` | signals to compare trajectories on, the episodes column to group by, pairs per real episode | config only |
| Comparison defaults | `comparison` | default signals for the agent tools and Rerun, phases whose length is not compared | config only |

An experiment can have several sources in different formats, for example real data in LeRobot and sim data in another format once it has a reader. Configs are validated when the code location loads: unknown signals, a Hugging Face source without a pinned revision or a missing version fail before anything runs.

Each experiment has an `id` and a `name`. The id is a UUIDv7 (`just experiment-new` in `pipeline/` prints one): generated once, never changed, and time-ordered. It goes into every row, episode id and Dagster partition, so the same setup can be run as many experiments, for example the same dataset with another segmentation. The name is free text for people and agents, unique among the configs; Grafana shows names, and the MCP tools, the recording service and `review_pair` accept a name wherever they take an experiment.

To add an experiment, add a YAML file under `pipeline/experiments/` (any file name) with a new id, deploy, and materialize its partition in Dagster. Its rows go into the same tables as every other experiment, tagged with `experiment_id`, and only its partition is rewritten.

## Architecture

```mermaid
flowchart LR
    subgraph sources["Sources"]
        huggingFace["Hugging Face<br/>pinned revision"]
        objectStore["Other buckets<br/>s3:// prefix"]
        uploads["Direct uploads<br/>into the raw layer"]
    end

    subgraph cluster["kind cluster (Tilt)"]
        subgraph dagsterNamespace["namespace: dagster"]
            daemon["Webserver + daemon<br/>Postgres"]
            codeServer["Code location: pipeline<br/>experiments/*.yaml"]
            runPod["Run pod per run (K8sRunLauncher)<br/>raw/files: fetchers<br/>derived/phases, events: segmentation<br/>derived/pairs, episode_cards, findings<br/>review_pair job"]
        end

        subgraph kuberayNamespace["namespace: kuberay"]
            operator["KubeRay operator"]
        end

        subgraph rayNamespace["namespace: ray"]
            rayJob["RayJob per heavy step<br/>(dagster-ray Pipes)<br/>cluster deleted when done"]
            canonicalJob["jobs.canonical<br/>Ray task per dataset folder<br/>format readers: lerobot_v3"]
            embeddingsJob["jobs.embeddings<br/>Ray task per video file<br/>DINOv2 (ONNX)"]
        end

        subgraph rustfsNamespace["namespace: rustfs — s3://sim-real-store"]
            raw["raw/&lt;raw key&gt;/<br/>raw files and MP4s, unchanged,<br/>shared across experiments"]
            canonical["canonical/*.lance<br/>experiments, episodes, frames,<br/>video_refs, signal_dictionary"]
            derived["derived/*.lance<br/>phases, events, phase_stats, signal_stats,<br/>pairs, phase_embeddings, episode_cards, findings"]
        end

        subgraph mcpNamespace["namespace: mcp-server"]
            tools["MCP server (Rust, rmcp)<br/>13 tools: list_experiments, query, search_episodes,<br/>find_similar, find_counterparts, align, compare_signals,<br/>compare_video, find_divergence, render_overlay,<br/>open_in_rerun, save_finding, describe_schema"]
            duckdb["DuckDB in-process + lance<br/>per-episode tools, findings"]
        end

        subgraph rerunNamespace["namespace: rerun"]
            recordingService["Recording service :8090 (recording-service/)<br/>builds .rrd from Lance on demand,<br/>caches in derived/recordings/"]
            rerun["Rerun web viewer :9090<br/>(+ gRPC relay :9876 for live streams)"]
        end

        subgraph grafanaNamespace["namespace: grafana"]
            grafana["Grafana :3001<br/>MySQL data source, user reader"]
        end

        subgraph dorisNamespace["namespace: doris"]
            doris["Doris :9030 MySQL, :8070 Flight SQL<br/>Lance catalogs, read-only<br/>users reader, agent"]
        end
    end

    subgraph consumers["Consumers"]
        agents["LLM agents<br/>(Claude Code over HTTP /mcp)"]
        people["People<br/>(browser)"]
        training["Training<br/>(pylance, pinned version)"]
    end

    huggingFace & objectStore & uploads --> runPod
    daemon --> runPod
    codeServer -.-> daemon
    runPod --> raw
    runPod -- "submit RayJob" --> rayJob
    operator -- "creates and deletes clusters" --> rayJob
    rayJob --> canonicalJob & embeddingsJob
    raw --> canonicalJob --> canonical
    raw --> embeddingsJob --> derived
    runPod --> derived
    tools --> duckdb
    duckdb -- "attach namespaces" --> canonical & derived
    duckdb -- "append findings" --> derived
    agents <--> tools
    canonical & derived & raw --> runPod
    canonical & derived --> recordingService
    recordingService -- "cached .rrd" --> derived
    runPod -- "review_pair: HTTP /api/recordings" --> recordingService
    grafana -- "SQL" --> doris
    tools -- "query: Arrow Flight SQL" --> doris
    doris -- "Lance catalog" --> canonical & derived
    people --> grafana & daemon
    grafana -- "episode link /open" --> recordingService
    agents -. "open_in_rerun link" .-> recordingService
    recordingService -- "redirect, ?url=.rrd" --> rerun
    people --> rerun
    canonical & derived --> training
```


Formats matter only at ingest. Each source format gets an adapter that writes the Canonical tables; nothing downstream knows whether data came from LeRobot, MCAP or anything else.

## Store

Every table is a Lance dataset at `s3://sim-real-store/<layer>/<table>.lance`, shared by all experiments. Each layer folder is also a Lance directory namespace, so DuckDB (`ATTACH ... (TYPE lance)`) and Doris (a `filesystem` Lance catalog) find its tables by name, such as `canonical.episodes` and `derived.pairs`, with no list to keep in step. In every table every row has `experiment_id`, and every episode id starts with it. Experiments with different signals share `frames`: it has one column per signal of any experiment, null where an experiment does not have that signal, so the same signal name (`gripper_open_pct`) can be compared across platforms. Each write is a new Lance version, so a training run or a finding can pin the version it saw. DuckDB's `lance` extension reads them with SQL, full-text and vector search; `pylance` reads the same files directly for training.

| Layer | Table | One row per |
| --- | --- | --- |
| Raw | `raw/<raw key>/` | A source's raw files at one version, unchanged, shared by every experiment that reads them: `huggingface/<repository>/<revision>`, `object_store/<bucket>/<prefix>/<version>`, or `<upload path>/<version>` |
| Canonical | `experiments` | Experiment: platform and category, description, sources and formats, signals, cameras, comparison defaults, and its full config |
| | `episodes` | Episode: experiment, domain, source, format, dataset, task, task family, variant, length, split |
| | `frames` | Frame: time and the experiment's named signals (18 for LeKiwi: 9 measured, 9 commanded) |
| | `video_refs` | Episode and camera: MP4 URI and the episode's time range in it |
| | `signal_dictionary` | Experiment and signal column: unit, quantity, meaning and the raw field it came from |
| Derived | `phases` | Episode phase, named by the experiment's segmentation (`rest`, `reach`, `grasp`, `retract`, `settle` for LeKiwi), with times and an `episode://` URI |
| | `events` | Event from the segmentation, e.g. gripper open and close commands, retract start, grip hold |
| | `pairs` | Real episode and one of its closest sim episodes in the same group |
| | `phase_embeddings` | Phase and camera: DINOv2-small embedding of the phase's middle frame |
| | `episode_cards` | Episode: a text description with a full-text index, and a mean embedding |
| | `phase_stats` | Experiment, domain and phase: episode count and mean, median, 90th percentile, shortest and longest duration |
| | `signal_stats` | Experiment, domain, phase and signal: frame count, mean, standard deviation, min and max |
| | `findings` | Conclusion an agent saved through `save_finding` |
| | `recordings/<key>.rrd` | Cached Rerun recording of one or two episodes; not a Lance table, and safe to delete |

```mermaid
erDiagram
    EXPERIMENTS ||--o{ EPISODES : contains
    EXPERIMENTS ||--o{ SIGNAL_DICTIONARY : defines
    EPISODES ||--o{ FRAMES : contains
    EPISODES ||--o{ VIDEO_REFS : has
    EPISODES ||--o{ PHASES : "segmented into"
    EPISODES ||--o{ EVENTS : has
    EPISODES ||--|| EPISODE_CARDS : "described by"
    PHASES ||--o{ PHASE_EMBEDDINGS : "keyframe per camera"
    EPISODES ||--o{ PAIRS : "real side"
    EPISODES ||--o{ PAIRS : "sim side"
    PAIRS }o--o{ FINDINGS : "evidence for"
    SIGNAL_DICTIONARY ||--o{ FRAMES : "describes columns"

    EXPERIMENTS {
        string experiment_id PK
        string platform
        string platform_category
        string description
        list sources "name, format, fetch, version"
        list signals
        list comparison_signals
        string config "full YAML as JSON"
    }
    EPISODES {
        string episode_id PK "experiment/domain/dataset/ep_index"
        string experiment_id FK
        string domain "real | sim"
        string source
        string platform
        string platform_category "e.g. mobile_manipulator, car, drone"
        string format "e.g. lerobot_v3"
        string dataset
        string task
        string task_family "from labels config"
        string variant "from labels config"
        int length_frames
        float duration_s
        string split "train | holdout"
    }
    FRAMES {
        string experiment_id
        string episode_id FK
        int frame_index
        float t_s
        float shoulder_lift_deg "null for platforms without it"
        float gripper_open_pct
        float cmd_gripper_open_pct
    }
    VIDEO_REFS {
        string episode_id FK
        string camera "from cameras config"
        string uri
        float from_s
        float to_s
    }
    PHASES {
        string episode_id FK
        string phase
        float t0_s
        float t1_s
        string uri
    }
    EVENTS {
        string episode_id FK
        string event
        float t_s
        float value
    }
    PAIRS {
        string pair_id PK
        string real_episode_id FK
        string sim_episode_id FK
        int rank
        float trajectory_rmse
    }
    PHASE_EMBEDDINGS {
        string episode_id FK
        string phase
        string camera
        vector embedding "FLOAT[384]"
    }
    EPISODE_CARDS {
        string episode_id PK
        string description "full-text index"
        vector embedding "FLOAT[384]"
    }
    FINDINGS {
        string finding_id PK
        string experiment_id
        string real_episode_id
        string sim_episode_id
        string phase
        string signal
        string severity
        string body
        string evidence_uri
    }
    SIGNAL_DICTIONARY {
        string experiment_id PK
        string column PK
        string kind "state | command"
        string unit
        string quantity "position | joint_position | actuator | ..."
        string description
    }
```

Choices that make the store easy to query in language, search and train on:

- Columns have names and units (`gripper_open_pct`), not positions (`observation.state[5]`). The experiment config defines them, `signal_dictionary` describes them per experiment, and agents read it before writing SQL.
- `phases` and `events` turn hundreds of frames into a handful of rows, so most questions are aggregations over small tables instead of raw frames.
- Videos stay in their MP4 files. `video_refs` stores each episode's time range, since LeRobot v3 puts many episodes in one file.
- Splits are data: `episodes.split` follows split files the config names, such as LeKiwi's `holdout_eval.json`.
- Every Derived row records `producer` and `producer_version`, the Dagster code version of the asset that wrote it.
- Columns readers look rows up by (`experiment_id`, `episode_id`, `real_episode_id`, `sim_episode_id`) have BTREE indexes, created and updated on every write, so a lookup reads one experiment's or episode's rows instead of the whole table.
- Dashboards read `phase_stats` and `signal_stats`, a few rows per experiment, instead of scanning `frames`.
- Cached recordings are keyed by a hash of exactly the rows they show, so rewriting other episodes or experiments keeps them valid.

Each consumer has its own RustFS user with the least access it needs, created by the `rustfs-bucket-initialize` job; only that job holds the root key:

| User | Used by | Can |
| --- | --- | --- |
| `store-pipeline` | Dagster runs and Ray jobs | read and write the bucket |
| `store-mcp-server` | MCP server | read; write `derived/findings.lance/` |
| `store-recordings` | Recording service | read; write `derived/recordings/` |
| `store-doris` | Doris | read |

Everything an agent points at is addressed with one URI, which `phases`, findings and the tools use:

```text
episode://01a286ac-5d92-7220-ac43-f87c81911d9a/real/paraflex-seperate/ep_0025@3.10-4.20
```

## Pipeline

Dagster runs the batch pipeline. Every asset is partitioned by experiment id, one partition per YAML file, so experiments are materialized, backfilled and marked stale independently. Each Lance table is a Dagster asset, so lineage and staleness come from Dagster; changing an asset's `code_version` marks it and what depends on it stale. The heavy steps, `canonical/*` (one Ray task per dataset folder) and `derived/phase_embeddings` (one Ray task per video file), run their module in [`jobs/`](pipeline/src/jobs) as a KubeRay `RayJob` through [dagster-ray](https://github.com/danielgafni/dagster-ray)'s Pipes client: KubeRay starts a Ray cluster for the job in the `ray` namespace and deletes it when the job ends, and the job's logs and materializations stream back into Dagster. Ray's token authentication stays on: every job cluster uses the token in the `ray-auth-token` Secret, and Dagster runs get it as `RAY_AUTH_TOKEN`. Light steps run in the run pod. Tests and `dagster dev` run the same modules as local processes, without Ray. Asset checks verify that frame times increase, that every episode has both cameras, and that phases cover each episode without gaps.

```mermaid
flowchart LR
    config["experiments/&lt;id&gt;.yaml"] --> raw
    raw["raw/files<br/>fetchers"] --> canonical["canonical/experiments, episodes,<br/>frames, video_refs, signal_dictionary<br/>format readers"]
    config --> canonical
    canonical --> phases["derived/phases<br/>derived/events"]
    phases --> stats["derived/phase_stats<br/>derived/signal_stats"]
    canonical --> pairs["derived/pairs"]
    phases --> embeddings["derived/phase_embeddings"]
    canonical --> embeddings
    phases & embeddings --> cards["derived/episode_cards"]
    findings["derived/findings"]
```

| Asset | How |
| --- | --- |
| `raw/files` | Runs each source's fetcher into `raw/<raw key>/`; skips data already there, so experiments reading the same data share one copy and new data arrives as a new version instead of overwriting. It notes each raw key in `raw/_index/`, so upkeep never lists all of `raw/` |
| `canonical/*` | Finds each source's real and sim folders, reads them with the source's format reader, names signals and cameras from the config, and adds labels and splits |
| `derived/phases`, `derived/events` | The experiment's segmentation method. LeKiwi's `gripper_cycle`: the commanded gripper opening marks `reach` (opens past 20%) and `grasp` (closes); the shoulder marks `retract` (leaves its peak after the grasp) and `settle` (back within 5° of its start) |
| `derived/phase_stats`, `derived/signal_stats` | Phase durations, and each signal's distribution over the frames inside each phase, per domain |
| `derived/pairs` | For each real episode, the closest sim episodes in the same group (LeKiwi: 3 per task family) by RMS distance between the pairing signals resampled to 64 points |
| `derived/phase_embeddings` | Decodes the middle frame of every phase from each camera's AV1 video and embeds it with DINOv2-small (ONNX, CPU) |
| `derived/episode_cards` | A description per episode (task, split, phase times, grip) with a full-text index, and the mean of its keyframe embeddings |
| `derived/findings` | Creates the table agents append to, shared by all experiments; keeps existing rows |

A partition run deletes that experiment's rows and appends the new ones, adding any new signal columns first, so other experiments are untouched. Very large experiments would switch to Lance `merge_insert` keyed on row identity and `producer_version`.

The `store_maintenance` job, scheduled daily at 03:00, keeps the store fast and bounded: it compacts each table's small files and updates its indexes, removes table versions older than 14 days (a tagged version is kept, so a training run that must read an old version should tag it), deletes cached recordings not written for 30 days, and reports raw data no experiment config reads any more, deleting it only when run with `delete_unused_raw`.

## Agent tools

| Tool | Does |
| --- | --- |
| `list_experiments` | The experiments: platform and category, description, sources and formats, signals, cameras, segmentation, and episode counts per domain |
| `describe_schema` | Lists the tables found in the store, each with its Doris name for `query` and its columns, and per experiment its signals, phase names and task families |
| `query` | One `SELECT` on Doris (MySQL dialect), over Arrow Flight SQL, over `canonical.main.*` and `derived.main.*`, as Doris's `agent` user: SELECT only, 60 s timeout, 1 GiB memory, 20 connections |
| `search_episodes` | Full-text search over episode descriptions, filtered by experiment (id or name), domain, task family and split |
| `find_similar` | Episodes that look alike on camera, by vector search over episode embeddings, within the episode's experiment unless asked otherwise |
| `find_counterparts` | Closest episodes from the other domain, from `pairs` |
| `align` | Matches the two episodes' phases by name: start and end of each in both, and the sim/real time scale |
| `compare_signals` | Per phase and signal after alignment: RMSE, largest difference and when it happens, and bias (sim minus real) |
| `compare_video` | Per phase and camera: cosine distance between the two keyframe embeddings, next to the typical and 90th percentile distance of the experiment's closest pairs |
| `find_divergence` | Combines timing, signal and video differences against thresholds, per phase, and names the first and the most divergent phase; signals and idle phases come from the experiment |
| `render_overlay` | PNG of one signal for both episodes on the real timeline, sim time-warped by phase |
| `open_in_rerun` | A link that opens a real and/or sim episode in Rerun through the recording service, for the agent to hand to a person |
| `save_finding` | Appends a finding, with severity and an evidence URI, to `findings` |

The server's instructions tell agents to start with `list_experiments`, and to ask which experiment, or answer per experiment, when a question could match more than one; comparisons default to the signals of the episodes' own experiment. Alignment and comparison run in the MCP server when an agent asks, since they take milliseconds on two episodes.

```mermaid
sequenceDiagram
    actor user as User
    participant agent as Agent
    participant mcp as MCP server
    participant store as Lance tables

    user->>agent: Where does sim stop matching real for the cube task?
    agent->>mcp: list_experiments()
    mcp-->>agent: experiments, platforms, signals
    agent->>mcp: describe_schema()
    mcp-->>agent: tables, signals and phase names per experiment
    agent->>mcp: search_episodes(experiment_id, task_family=cube, domain=real, split=holdout)
    mcp->>store: lance_fts over episode_cards
    mcp-->>agent: real episodes
    agent->>mcp: find_counterparts(real episode)
    mcp-->>agent: closest sim episodes
    agent->>mcp: find_divergence(real, sim)
    mcp->>store: phases, frames, phase_embeddings
    mcp-->>agent: first divergent phase, signals and cameras over threshold
    agent->>mcp: render_overlay(real, sim, signal)
    mcp-->>agent: PNG
    agent->>mcp: save_finding(...)
    agent-->>user: answer, chart and evidence URIs
```

Agents never hold storage credentials: the MCP server is their only path to the data. `query` wraps the agent's SQL as a subquery, so only one `SELECT` fits, and runs it as a Doris user that can only read; the server's one write is `save_finding`. Its DuckDB cannot read local files (such as the process environment) or change its own settings, and its RustFS user can write only the findings table. Per-caller roles and row filters would go here too.

## Dashboards

Grafana reads the Lance tables through Doris, with no copy and no storage key: its MySQL data source signs in as Doris's read-only `reader` user. The starter dashboard, **Sim-real overview**, picks an experiment by name and has the experiments with their ids, episode counts and hours, mean phase duration real vs sim (from `phase_stats`), and a filterable episode list whose episode ids open the episode in Rerun.

The data source and the dashboard are provisioned from [grafana.yaml](kubernetes/grafana/grafana.yaml). A dashboard changed in the UI is lost when the pod restarts unless its JSON is copied there.

## SQL engines

Lance is the source of truth; the engines hold no copy and read the same files.

| Engine | Who uses it | Why |
| --- | --- | --- |
| Doris | Grafana and people over the MySQL protocol; agents' `query` and bulk readers over Arrow Flight SQL | Shared and distributed: scans run in parallel across backends with predicate pushdown, users and limits are central, and one cache serves everyone |
| DuckDB in the MCP server | `search_episodes`, `find_similar`, `align`, `compare_*`, `find_divergence`, `render_overlay`, `save_finding` | Indexed reads of one or two episodes, faster in-process than a round trip, and Doris's Lance catalog cannot write `findings` |
| pylance | Pipeline, recording service, training | Writes tables, and reads whole episodes or pinned versions |

[Apache Doris](https://doris.apache.org/docs/dev/lakehouse/catalogs/lance-catalog) 4.1.5 reads the Lance tables through its Lance catalog (experimental, read-only). The `doris-catalog-initialize` job creates one `filesystem` catalog per layer, so `canonical.main.episodes` and `derived.main.pairs` are the tables in `canonical/` and `derived/`, scanned by Lance fragment with predicate pushdown; Doris also offers vector and full-text search over Lance indexes. `derived` re-reads table versions after 5 s rather than the default 60 s, so findings show up quickly. The job also creates the read-only users `reader` (Grafana, people) and `agent` (the MCP server, with limits). It runs as one all-in-one pod here; production runs several FEs and BEs.

Doris speaks two protocols. The MySQL protocol (9030) suits Grafana and people: small results, any MySQL client. Arrow Flight SQL suits programs: the FE (8070) signs the client in and plans the query, and each BE (8050) streams its part of the result as Arrow record batches straight to the client, with real types and no conversion to text, many times faster on large results. The MCP server's `query` uses it, and so should notebooks or jobs that pull large results, for example with Python's ADBC Flight SQL driver:

```python
import adbc_driver_flightsql.dbapi as flight_sql

with flight_sql.connect(
    "grpc://doris.doris.svc.cluster.local:8070",
    db_kwargs={"username": "reader", "password": "..."},
) as connection:
    cursor = connection.cursor()
    cursor.execute("SELECT * FROM canonical.main.episodes")
    table = cursor.fetch_arrow_table()
```

Each BE names its pod IP as `public_host`, so clients inside the cluster reach it directly. Clients outside the cluster would need a proxy in front of the BEs, with `public_host` and `arrow_flight_sql_proxy_port` set to it.

```sql
SELECT e.task_family, p.phase, round(avg(p.t1_s - p.t0_s), 2) AS mean_s
FROM derived.main.phases p JOIN canonical.main.episodes e ON e.episode_id = p.episode_id
WHERE e.experiment_id = '01a286ac-5d92-7220-ac43-f87c81911d9a'
GROUP BY e.task_family, p.phase ORDER BY e.task_family, p.phase;
```

## Review in Rerun

People look at episodes in the Rerun viewer. Nothing is converted ahead of time: the recording service builds a Rerun recording from the Lance tables when someone opens it, caches it in the store, and the viewer loads it by URL. Lance stays the only source of truth; recordings are a cache.

```mermaid
sequenceDiagram
    actor person as Person
    participant grafana as Grafana or an agent's link
    participant service as Recording service
    participant store as RustFS
    participant viewer as Rerun web viewer

    person->>grafana: click an episode
    grafana->>service: /open?real=<episode>
    service->>store: cached derived/recordings/<key>.rrd?
    alt not cached
        service->>store: frames, phases, video_refs (this episode's rows)
        service->>store: MP4 byte ranges around the episode
        service->>service: cut the clips at keyframes, no re-encoding; build the .rrd
        service->>store: write derived/recordings/<key>.rrd
    end
    service-->>person: redirect to the viewer with ?url=<recording>
    viewer->>service: /recordings/<key>.rrd
    service-->>viewer: the recording
```

- **Who builds it:** the recording service, in the request of whoever opens the link; no scheduled job builds recordings. Grafana and the MCP server only make links, and the `review_pair` Dagster job calls the service's `/api/recordings` over HTTP.
- **Open one:** click an episode in Grafana, use the link from the MCP `open_in_rerun` tool, run the `review_pair` Dagster job (it logs the link), or open `http://localhost:8090/open?real=<episode>`. A real episode comes with its closest sim episode, or alone if it has none; `sim=<episode>` alone shows that sim episode; `real` and `sim` together show that pair; `experiment=<id>` alone shows its top pair; `signals=a,b` picks the plots. `/api/recordings` takes the same parameters and answers with the links as JSON.
- **Layout, from the experiment's config:** each camera, real next to sim, when the experiment has cameras; one tab per signal quantity (joint position, actuator, linear velocity, ...) with a plot per signal, real (blue) and sim (orange) overlaid; the phase starts of both. Two timelines: `aligned_time` (the default) stretches the sim episode phase by phase onto the real one's clock; `episode_time` keeps each on its own clock.
- **Video:** a LeRobot MP4 holds many episodes, so the service copies only the packets from the keyframe before the episode to its end into a new MP4, without decoding or re-encoding.
- **Where it is cached:** `s3://sim-real-store/derived/recordings/<key>.rrd`, written with the `store-recordings` user, which can write nothing else.
- **Cache key:** a hash of the episodes, the signals, `RECORDING_VERSION` in [recordings.py](recording-service/src/recordings.py), and the rows the recording is built from (these episodes' rows in `episodes`, `frames`, `video_refs` and `phases`, and the experiment's rows in `experiments` and `signal_dictionary`). Changing those rows or the code gives a new recording; rewriting other episodes or experiments does not.
- **Expiry:** the daily `store_maintenance` Dagster job deletes recordings written more than `recording_cache_days` ago; they are rebuilt on the next open.

The viewer's gRPC relay on port 9876 is kept for live streams, such as watching a simulation while it runs.

## Development

```bash
cd pipeline
uv sync --dev
uv run poe test
```

The pipeline tests define two toy experiments: an arm with two cameras and `gripper_cycle` phases, and a drone with other signals, no cameras and `threshold` phases, which keeps arm-only assumptions out of the generic code. They write their raw files to a temporary store, and check that they land in the same tables without touching each other, without network access. Another test validates every file in `experiments/`.

```bash
cd recording-service
uv sync --dev
uv run poe test
```

The recording service tests write a small store straight to Lance tables, with only the columns the service reads, then build, cache and serve a recording through the HTTP routes.

```bash
cd mcp-server
cargo test
```

## Later

- Captions from a VLM per phase, so search can use text embeddings.
- Population comparison: distributions of phase durations and signals across all pairs, not one pair at a time.
- Export of a filtered, versioned training set back to LeRobot format.
- More format readers (MCAP, rosbag) and segmentation methods.
- Experiment configs registered through an API with Dagster dynamic partitions, so adding an experiment needs no deploy.
- A long `frames` table (one row per frame and signal) once many platforms make the wide one sparse.
- GPU Ray workers for embeddings and captions.
- Per-caller roles in the MCP server and Doris.
- `search_episodes` and `find_similar` on Doris's `full_text_search()` and `vector_search()`, once Doris's Lance support leaves experimental.
- A Lance REST namespace in front of the store, for access control by table rather than by prefix.
