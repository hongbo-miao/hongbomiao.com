mod geometry;
#[cfg(test)]
mod geometry_test;
#[cfg(feature = "stream")]
pub mod live_stream;
mod pick_task;
#[cfg(test)]
mod pick_task_test;
pub mod recorder;
#[cfg(test)]
mod recorder_test;
mod scene;
mod unreal_renderer;
mod video_encoder;

mod renderer_capnp {
    include!(concat!(env!("OUT_DIR"), "/renderer_capnp.rs"));
}

use std::time::{Duration, Instant};

use anyhow::Result;
use mujoco_rs::prelude::{MjData, MjModel};

use crate::pick_task::PickTask;
use crate::scene::{OVERVIEW_CAMERA, WRIST_CAMERA, load_model};
pub use crate::unreal_renderer::{Camera, CameraImage, DepthImage, UnrealRenderer};

const PORT: u16 = 5555;
pub const CAMERAS: [Camera; 2] = [
    Camera {
        name: OVERVIEW_CAMERA,
        width: 1280,
        height: 720,
        depth: false,
    },
    Camera {
        name: WRIST_CAMERA,
        width: 640,
        height: 480,
        depth: true,
    },
];

/// Loads the scene in both MuJoCo and Unreal.
pub fn connect(cameras: &[Camera]) -> Result<(MjModel, UnrealRenderer)> {
    let model = load_model()?;
    let renderer =
        UnrealRenderer::connect(PORT, Duration::from_secs(300), &model, cameras.to_vec())?;
    Ok((model, renderer))
}

/// Runs the pick task once. Calls `on_step` before every simulation step, and `on_images` with
/// the images of each frame. Returns the render times.
pub fn run_pick(
    model: &MjModel,
    renderer: &mut UnrealRenderer,
    fps: f64,
    mut on_step: impl FnMut(&MjData<&MjModel>),
    mut on_images: impl FnMut(&MjData<&MjModel>, &[CameraImage]) -> Result<()>,
) -> Result<Vec<Duration>> {
    let mut data = model.make_data();
    let mut task = PickTask::new(model, &mut data)?;
    let frames = (task.seconds() * fps) as usize;
    let mut render_times = Vec::new();
    for frame in 0..frames {
        while data.time() < frame as f64 / fps {
            task.control(&mut data)?;
            on_step(&data);
            data.step();
        }
        // A step moves the joints last, so update the poses to match them.
        data.forward();
        let start = Instant::now();
        let images = renderer.render(&data)?;
        render_times.push(start.elapsed());
        // A perception model or policy would use the images here.
        on_images(&data, &images)?;
    }
    Ok(render_times)
}
