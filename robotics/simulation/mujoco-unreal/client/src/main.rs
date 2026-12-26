use std::fs::create_dir_all;
use std::path::Path;

use anyhow::Result;
use mujoco_unreal_client::{CAMERAS, connect, run_pick};

const CAMERA_FPS: f64 = 30.0;

fn main() -> Result<()> {
    let output = Path::new("output");
    create_dir_all(output)?;
    let (model, mut renderer) = connect()?;
    let mut render_times = run_pick(&model, &mut renderer, CAMERA_FPS, |frame, images| {
        for (camera, image) in CAMERAS.iter().zip(images) {
            image.save(output.join(format!("{}-{frame:04}.png", camera.name)))?;
        }
        Ok(())
    })?;
    render_times.sort();
    let frames = render_times.len();
    println!(
        "{frames} frames, render time: median {:.1?}, 99th percentile {:.1?}",
        render_times[frames / 2],
        render_times[frames * 99 / 100]
    );
    Ok(())
}
