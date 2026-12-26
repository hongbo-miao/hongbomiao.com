//! Records a run to an MCAP file with the Foxglove message types.

use std::fs::File;
use std::io::{BufWriter, Cursor};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context as _, Result};
use foxglove::messages::{
    CameraCalibration, CompressedImage, CompressedVideo, JointState, JointStates, Pose,
    PoseInFrame, Quaternion, Timestamp, Vector3,
};
use foxglove::{Channel, Context, McapWriter, McapWriterHandle};
use image::ImageFormat;
use mujoco_rs::prelude::*;
use rayon::prelude::*;

use crate::unreal_renderer::{Camera, CameraImage, DepthImage};
use crate::video_encoder::{VideoEncoder, VideoFrame};

/// The arm joints and both fingers. They come first in MuJoCo's state.
const JOINTS: usize = 9;
const ARM_JOINTS: usize = 7;
/// The gripper takes 0 (closed) to 255 (open), which moves each finger by up to 4 cm.
const METERS_PER_GRIPPER_UNIT: f64 = 0.04 / 255.0;

pub struct Recorder {
    /// The channels only keep a weak reference, and record nothing once this is gone.
    _context: Arc<Context>,
    file: McapWriterHandle<BufWriter<File>>,
    cameras: Vec<CameraRecorder>,
    /// When each image was taken.
    frame_times: Vec<u64>,
    joint_states: Channel<JointStates>,
    joint_targets: Channel<JointStates>,
    cube_pose: Channel<PoseInFrame>,
    joint_names: Vec<String>,
    cube: usize,
}

struct CameraRecorder {
    name: &'static str,
    encoder: VideoEncoder,
    video: Channel<CompressedVideo>,
    depth: Channel<CompressedImage>,
}

impl Recorder {
    /// Replaces the file if it exists.
    pub fn create(path: &Path, model: &MjModel, cameras: &[Camera], fps: u32) -> Result<Self> {
        let context = Context::new();
        let file = McapWriter::new()
            .context(&context)
            .create(BufWriter::new(File::create(path)?))?;
        let joint_names = (0..JOINTS)
            .map(|joint| {
                let name = model.id_to_name(MjtObjBase::mjOBJ_JOINT, joint);
                Ok(name.context("A joint has no name")?.to_owned())
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            file,
            cameras: cameras
                .iter()
                .map(|camera| {
                    let topic = |kind| format!("/camera/{}/{kind}", camera.name);
                    context
                        .channel_builder(topic("calibration"))
                        .build()
                        .log_with_time(&calibration(model, camera)?, 0u64);
                    Ok(CameraRecorder {
                        name: camera.name,
                        encoder: VideoEncoder::new(camera, fps)?,
                        video: context.channel_builder(topic("video")).build(),
                        depth: context.channel_builder(topic("depth")).build(),
                    })
                })
                .collect::<Result<_>>()?,
            frame_times: Vec::new(),
            joint_states: context.channel_builder("/joint_states").build(),
            joint_targets: context.channel_builder("/joint_targets").build(),
            cube_pose: context.channel_builder("/cube/pose").build(),
            joint_names,
            _context: context,
            cube: model
                .name_to_id(MjtObjBase::mjOBJ_BODY, "cube")
                .context("No cube")?,
        })
    }

    /// Records the joints. Call after the controller and before the simulation step.
    pub fn record_joints(&self, data: &MjData<&MjModel>) {
        let states = (0..JOINTS).map(|joint| JointState {
            name: self.joint_names[joint].clone(),
            position: Some(data.qpos()[joint]),
            velocity: Some(data.qvel()[joint]),
            effort: Some(data.qfrc_actuator()[joint] + data.qfrc_applied()[joint]),
            ..Default::default()
        });
        let targets = (0..JOINTS).map(|joint| JointState {
            name: self.joint_names[joint].clone(),
            position: Some(if joint < ARM_JOINTS {
                data.ctrl()[joint]
            } else {
                data.ctrl()[ARM_JOINTS] * METERS_PER_GRIPPER_UNIT
            }),
            ..Default::default()
        });
        let (timestamp, nanoseconds) = timestamp(data);
        for (channel, joints) in [
            (&self.joint_states, states.collect()),
            (&self.joint_targets, targets.collect()),
        ] {
            let message = JointStates {
                timestamp: Some(timestamp),
                joints,
            };
            channel.log_with_time(&message, nanoseconds);
        }
    }

    /// Records an image per camera, in the order given to `create`, and the cube's pose.
    pub fn record_frame(&mut self, data: &MjData<&MjModel>, images: &[CameraImage]) -> Result<()> {
        let (timestamp, nanoseconds) = timestamp(data);
        self.frame_times.push(nanoseconds);
        self.cameras
            .par_iter_mut()
            .zip(images)
            .try_for_each(|(camera, image)| -> Result<()> {
                if let Some(depth) = &image.depth {
                    camera.write_depth(depth, nanoseconds)?;
                }
                let frames = camera.encoder.encode(&image.color)?;
                camera.write_video(frames, &self.frame_times);
                Ok(())
            })?;
        let [x, y, z] = data.xpos()[self.cube];
        let position = Vector3 { x, y, z };
        let [w, x, y, z] = data.xquat()[self.cube];
        let pose = Pose {
            position: Some(position),
            orientation: Some(Quaternion { x, y, z, w }),
        };
        let message = PoseInFrame {
            timestamp: Some(timestamp),
            frame_id: "world".to_owned(),
            pose: Some(pose),
        };
        self.cube_pose.log_with_time(&message, nanoseconds);
        Ok(())
    }

    /// Completes the videos and the file.
    pub fn close(mut self) -> Result<()> {
        for camera in &mut self.cameras {
            let frames = camera.encoder.finish()?;
            camera.write_video(frames, &self.frame_times);
        }
        self.file.close()?.into_inner()?.sync_all()?;
        Ok(())
    }
}

impl CameraRecorder {
    fn write_video(&self, frames: Vec<VideoFrame>, times: &[u64]) {
        for frame in frames {
            let nanoseconds = times[frame.index as usize];
            let message = CompressedVideo {
                timestamp: Some(to_timestamp(nanoseconds)),
                frame_id: self.name.to_owned(),
                data: frame.data.into(),
                format: "av1".to_owned(),
            };
            self.video.log_with_time(&message, nanoseconds);
        }
    }

    fn write_depth(&self, depth: &DepthImage, nanoseconds: u64) -> Result<()> {
        let mut png = Cursor::new(Vec::new());
        depth.write_to(&mut png, ImageFormat::Png)?;
        let message = CompressedImage {
            timestamp: Some(to_timestamp(nanoseconds)),
            frame_id: self.name.to_owned(),
            data: png.into_inner().into(),
            format: "png".to_owned(),
        };
        self.depth.log_with_time(&message, nanoseconds);
        Ok(())
    }
}

/// The numbers that turn a pixel and its depth into a 3D point. Unreal's lens has no distortion.
fn calibration(model: &MjModel, camera: &Camera) -> Result<CameraCalibration> {
    let id = model
        .name_to_id(MjtObjBase::mjOBJ_CAMERA, camera.name)
        .context("No camera")?;
    let (width, height) = (f64::from(camera.width), f64::from(camera.height));
    let focal = height / 2.0 / (model.cam_fovy()[id].to_radians() / 2.0).tan();
    // The center of the first pixel is at 0.
    let (x, y) = ((width - 1.0) / 2.0, (height - 1.0) / 2.0);
    Ok(CameraCalibration {
        timestamp: Some(to_timestamp(0)),
        frame_id: camera.name.to_owned(),
        width: camera.width,
        height: camera.height,
        distortion_model: "plumb_bob".to_owned(),
        d: vec![0.0; 5],
        k: vec![focal, 0.0, x, 0.0, focal, y, 0.0, 0.0, 1.0],
        r: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        p: vec![focal, 0.0, x, 0.0, 0.0, focal, y, 0.0, 0.0, 0.0, 1.0, 0.0],
    })
}

/// Simulation time, so the recording starts at zero.
fn timestamp(data: &MjData<&MjModel>) -> (Timestamp, u64) {
    let nanoseconds = (data.time() * 1e9).round() as u64;
    (to_timestamp(nanoseconds), nanoseconds)
}

fn to_timestamp(nanoseconds: u64) -> Timestamp {
    let seconds = (nanoseconds / 1_000_000_000) as u32;
    let rest = (nanoseconds % 1_000_000_000) as u32;
    Timestamp::new(seconds, rest)
}
