mod geometry;
#[cfg(test)]
mod geometry_test;
mod pick_task;
#[cfg(test)]
mod pick_task_test;
mod scene;
mod unreal_renderer;

mod renderer_capnp {
    include!(concat!(env!("OUT_DIR"), "/renderer_capnp.rs"));
}

use std::fs::create_dir_all;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Result;

use crate::pick_task::PickTask;
use crate::scene::{OVERVIEW_CAMERA, WRIST_CAMERA, load_model};
use crate::unreal_renderer::{Camera, UnrealRenderer};

const PORT: u16 = 5555;
const CAMERA_FPS: f64 = 30.0;

fn main() -> Result<()> {
    let model = load_model()?;
    let mut data = model.make_data();
    let mut task = PickTask::new(&model, &mut data)?;
    let names = [OVERVIEW_CAMERA, WRIST_CAMERA];
    let cameras = vec![
        Camera {
            name: names[0],
            width: 1280,
            height: 720,
        },
        Camera {
            name: names[1],
            width: 640,
            height: 480,
        },
    ];
    let mut renderer = UnrealRenderer::connect(PORT, Duration::from_secs(300), &model, cameras)?;
    let output = Path::new("output");
    create_dir_all(output)?;

    let frames = (task.seconds() * CAMERA_FPS) as usize;
    let mut render_times = Vec::new();
    for frame in 0..frames {
        while data.time() < frame as f64 / CAMERA_FPS {
            task.control(&mut data)?;
            data.step();
        }
        // A step moves the joints last, so update the poses to match them.
        data.forward();
        let start = Instant::now();
        let images = renderer.render(&data)?;
        render_times.push(start.elapsed());
        // A perception model or policy would use the images here.
        for (name, image) in names.iter().zip(&images) {
            image.save(output.join(format!("{name}-{frame:04}.png")))?;
        }
    }
    render_times.sort();
    println!(
        "{frames} frames, render time: median {:.1?}, 99th percentile {:.1?}",
        render_times[frames / 2],
        render_times[frames * 99 / 100]
    );
    Ok(())
}
