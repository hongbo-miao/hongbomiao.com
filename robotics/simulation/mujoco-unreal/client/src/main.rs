use std::cell::RefCell;
use std::fs::create_dir_all;
use std::path::Path;

use anyhow::Result;
use mujoco_unreal_client::recorder::Recorder;
use mujoco_unreal_client::{CAMERAS, connect, run_pick};

const CAMERA_FPS: u32 = 30;

fn main() -> Result<()> {
    let output = Path::new("output");
    create_dir_all(output)?;
    let (model, mut renderer) = connect(&CAMERAS)?;
    let recorder = Recorder::create(&output.join("pick.mcap"), &model, &CAMERAS, CAMERA_FPS)?;
    // Both callbacks use it.
    let recorder = RefCell::new(recorder);
    let mut render_times = run_pick(
        &model,
        &mut renderer,
        CAMERA_FPS.into(),
        |data| recorder.borrow().record_joints(data),
        |data, images| recorder.borrow_mut().record_frame(data, images),
    )?;
    recorder.into_inner().close()?;
    render_times.sort();
    let frames = render_times.len();
    println!(
        "{frames} frames, render time: median {:.1?}, 99th percentile {:.1?}",
        render_times[frames / 2],
        render_times[frames * 99 / 100]
    );
    Ok(())
}
