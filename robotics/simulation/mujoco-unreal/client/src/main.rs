use std::fs::{create_dir_all, write};
use std::io::Cursor;
use std::path::Path;

use anyhow::Result;
use bytes::Bytes;
use image::{ImageFormat, RgbImage};
use mujoco_unreal_client::recorder::Recorder;
use mujoco_unreal_client::{CAMERAS, connect, run_pick};

const CAMERA_FPS: f64 = 30.0;

fn main() -> Result<()> {
    let output = Path::new("output");
    create_dir_all(output)?;
    let (model, mut renderer) = connect()?;
    let recorder = Recorder::create(&output.join("pick.mcap"), &model, &CAMERAS)?;
    let mut frame = 0;
    let mut render_times = run_pick(
        &model,
        &mut renderer,
        CAMERA_FPS,
        |data| recorder.record_joints(data),
        |data, images| {
            let images = images.iter().map(png).collect::<Result<Vec<_>>>()?;
            for (camera, image) in CAMERAS.iter().zip(&images) {
                write(
                    output.join(format!("{}-{frame:04}.png", camera.name)),
                    image,
                )?;
            }
            recorder.record_frame(data, &images);
            frame += 1;
            Ok(())
        },
    )?;
    recorder.close()?;
    render_times.sort();
    let frames = render_times.len();
    println!(
        "{frames} frames, render time: median {:.1?}, 99th percentile {:.1?}",
        render_times[frames / 2],
        render_times[frames * 99 / 100]
    );
    Ok(())
}

fn png(image: &RgbImage) -> Result<Bytes> {
    let mut file = Cursor::new(Vec::new());
    image.write_to(&mut file, ImageFormat::Png)?;
    Ok(file.into_inner().into())
}
