//! Repeats the pick task and streams it live, or prints a viewer pass if `VIEWER_NAME` is set.

use std::env;
use std::num::NonZeroU32;
use std::thread::sleep;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use mujoco_unreal_client::live_stream::{LiveStream, viewer_pass};
use mujoco_unreal_client::{CAMERAS, Camera, connect, run_pick};

fn main() -> Result<()> {
    if let Ok(name) = env::var("VIEWER_NAME") {
        println!("{}", viewer_pass(&name)?);
        return Ok(());
    }
    let fps: NonZeroU32 = env::var("CAMERA_FPS")
        .context("CAMERA_FPS is not set")?
        .parse()
        .context("CAMERA_FPS must be a whole number above zero")?;
    let fps = f64::from(fps.get());
    let cameras = CAMERAS.map(|camera| Camera {
        depth: false,
        ..camera
    });
    let (model, mut renderer) = connect(&cameras)?;
    let stream = LiveStream::connect(&cameras, fps)?;
    println!("Streaming, press Ctrl-C to stop");
    let frame_time = Duration::from_secs_f64(1.0 / fps);
    let start = Instant::now();
    let mut next = start;
    loop {
        let mut render_times = run_pick(
            &model,
            &mut renderer,
            fps,
            |_| {},
            |_, images| {
                // The simulation runs faster than real time, so wait for the clock.
                sleep(next.saturating_duration_since(Instant::now()));
                // Catch up after a short delay, but not after a long one.
                next = (next + frame_time).max(Instant::now() - frame_time);
                stream.publish(images, start.elapsed());
                Ok(())
            },
        )?;
        render_times.sort();
        println!(
            "Pick done, median render time {:.1?}",
            render_times[render_times.len() / 2]
        );
    }
}
