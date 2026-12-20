# Convert Robot Data to Lance

## Data Flow

```mermaid
flowchart LR
  subgraph Sources["Source data"]
    LeRobotFiles["LeRobot v3<br/>Parquet + MP4"]
    McapFiles["MCAP<br/>ROS 2, Protobuf, JSON"]
    RrdFiles["Rerun RRD"]
  end

  subgraph Converters["Converters: read one format each"]
    LeRobotConverter["LeRobot converter"]
    McapConverter["MCAP converter"]
    RrdConverter["RRD converter"]
  end

  subgraph Library["Shared library"]
    Session["Session flow<br/>IDs, episodes, session row"]
    Video["Video encoder<br/>AV1 clips, keyframe aligned"]
    Writer["Table writer<br/>the only code that writes tables"]
    Core["Rust core<br/>image decode, pixel conversion,<br/>Arrow batches"]
  end

  subgraph Output["Lance tables"]
    Tables["sessions, episodes, signals,<br/>timeseries, video_segments, video_frames"]
  end

  LeRobotFiles --> LeRobotConverter
  McapFiles --> McapConverter
  RrdFiles --> RrdConverter
  LeRobotConverter --> Session
  McapConverter --> Session
  RrdConverter --> Session
  Session --> Video
  Session --> Writer
  Video --> Writer
  Core -.-> Video
  Core -.-> Writer
  Writer --> Tables
```

## Table Layout

```mermaid
erDiagram
    sessions ||--o{ episodes : "has"
    sessions ||--o{ signals : "declares"
    episodes ||--o{ timeseries : "has samples"
    signals ||--o{ timeseries : "describes"
    episodes ||--o{ video_segments : "has clips"
    video_segments ||--|{ video_frames : "holds frames"

    sessions {
        string session_id PK
        string source_format "lerobot_v3, mcap or rrd"
        string source_uri
        string origin "simulation or real_world"
        string platform_id
        string platform_type
        string recording_id
        float64 frame_rate_hz
        int64 start_timestamp_ns
        int64 end_timestamp_ns
        string schema_version
        timestamp ingested_at "UTC, ns"
        string metadata_json
    }
    episodes {
        string episode_id PK "session_id/000000"
        string session_id FK
        int64 episode_index
        string task
        int64 start_timestamp_ns
        int64 end_timestamp_ns
        int64 frame_count
    }
    signals {
        string session_id PK, FK
        string signal PK
        string source_message_type
        list_string value_names "e.g. joint names"
    }
    timeseries {
        string session_id FK
        string episode_id FK
        string signal FK
        int64 timestamp_ns "ns, source clock"
        int64 source_frame_index "LeRobot only"
        list_float64 values
    }
    video_segments {
        string segment_id PK
        string session_id FK
        string episode_id FK
        string camera
        int64 segment_index
        int64 start_timestamp_ns
        int64 end_timestamp_ns
        int64 frame_count
        string container "mp4"
        string codec "av1"
        int32 width_px
        int32 height_px
        blob clip "MP4 bytes"
    }
    video_frames {
        string session_id FK
        string episode_id FK
        string camera
        int64 frame_index
        int64 timestamp_ns "ns, source clock"
        string segment_id FK
        int64 frame_index_in_segment "position in clip"
        int64 presentation_timestamp_us "presentation time in clip, us"
        bool is_keyframe
    }
```
