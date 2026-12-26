//! Publishes the camera images to a LiveKit room as live video.

use std::env;
use std::time::Duration;

use anyhow::{Context, Result};
use image::DynamicImage;
use livekit::options::{TrackPublishOptions, VideoEncoding};
use livekit::prelude::*;
use livekit::webrtc::native::yuv_helper::abgr_to_i420;
use livekit::webrtc::video_frame::{I420Buffer, VideoFrame, VideoRotation};
use livekit::webrtc::video_source::native::NativeVideoSource;
use livekit::webrtc::video_source::{RtcVideoSource, VideoResolution};
use livekit_api::access_token::{AccessToken, VideoGrants};
use tokio::runtime::Runtime;

use crate::unreal_renderer::{Camera, CameraImage};

const ROOM: &str = "mujoco-unreal";
/// Enough for a clear picture of a moving arm.
const BITS_PER_PIXEL: f64 = 0.1;
const VIEWER_PASS_LIFETIME: Duration = Duration::from_hours(12);

pub struct LiveStream {
    sources: Vec<NativeVideoSource>,
    // Dropping these ends the stream.
    _room: Room,
    _runtime: Runtime,
}

impl LiveStream {
    /// Reads `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET`.
    pub fn connect(cameras: &[Camera], fps: f64) -> Result<Self> {
        let url = env::var("LIVEKIT_URL").context("LIVEKIT_URL is not set")?;
        let runtime = Runtime::new()?;
        let (room, sources) = runtime.block_on(async {
            let (room, _) =
                Room::connect(&url, &pass("simulation", true)?, RoomOptions::default()).await?;
            let mut sources = Vec::new();
            for camera in cameras {
                let resolution = VideoResolution {
                    width: camera.width,
                    height: camera.height,
                };
                let source = NativeVideoSource::new(resolution, false);
                let track = LocalVideoTrack::create_video_track(
                    camera.name,
                    RtcVideoSource::Native(source.clone()),
                );
                let pixels_per_second = f64::from(camera.width * camera.height) * fps;
                let options = TrackPublishOptions {
                    source: TrackSource::Camera,
                    // The defaults limit small videos to 25 images per second and large ones to 30.
                    video_encoding: Some(VideoEncoding {
                        max_bitrate: (pixels_per_second * BITS_PER_PIXEL) as u64,
                        max_framerate: fps,
                    }),
                    ..Default::default()
                };
                room.local_participant()
                    .publish_track(LocalTrack::Video(track), options)
                    .await?;
                sources.push(source);
            }
            anyhow::Ok((room, sources))
        })?;
        Ok(Self {
            sources,
            _room: room,
            _runtime: runtime,
        })
    }

    /// Takes an image per camera, in the order given to `connect`.
    pub fn publish(&self, images: &[CameraImage], time: Duration) {
        for (source, image) in self.sources.iter().zip(images) {
            let (width, height) = image.color.dimensions();
            let rgba = DynamicImage::ImageRgb8(image.color.clone()).into_rgba8();
            let mut buffer = I420Buffer::new(width, height);
            let (stride_y, stride_u, stride_v) = buffer.strides();
            let (y, u, v) = buffer.data_mut();
            // libyuv names formats by their bytes in reverse, so ABGR is RGBA in memory.
            abgr_to_i420(
                &rgba,
                width * 4,
                y,
                stride_y,
                u,
                stride_u,
                v,
                stride_v,
                width as i32,
                height as i32,
            );
            source.capture_frame(&VideoFrame {
                rotation: VideoRotation::VideoRotation0,
                timestamp_us: time.as_micros() as i64,
                frame_metadata: None,
                buffer,
            });
        }
    }
}

/// A signed pass that lets one person watch but not publish.
pub fn viewer_pass(identity: &str) -> Result<String> {
    pass(identity, false)
}

fn pass(identity: &str, can_publish: bool) -> Result<String> {
    let key = env::var("LIVEKIT_API_KEY").context("LIVEKIT_API_KEY is not set")?;
    let secret = env::var("LIVEKIT_API_SECRET").context("LIVEKIT_API_SECRET is not set")?;
    Ok(AccessToken::with_api_key(&key, &secret)
        .with_identity(identity)
        .with_ttl(VIEWER_PASS_LIFETIME)
        .with_grants(VideoGrants {
            room_join: true,
            room: ROOM.to_owned(),
            can_publish: Some(can_publish),
            can_publish_data: Some(false),
            can_subscribe: Some(!can_publish),
            ..Default::default()
        })
        .to_jwt()?)
}
