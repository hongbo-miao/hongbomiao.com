//! Loads the scene and adds the wrist camera and grasp point, which the robot's own file lacks.

use std::path::Path;

use anyhow::{Context, Result};
use mujoco_rs::prelude::*;

pub const GRASP_SITE: &str = "grasp";
pub const OVERVIEW_CAMERA: &str = "overview";
pub const WRIST_CAMERA: &str = "wrist";

pub fn load_model() -> Result<MjModel> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("scene.xml");
    let mut spec =
        MjSpec::from_xml(&path).context("Cannot load the scene, run `just prepare-robot`")?;
    let hand = spec
        .body_mut("panda/hand")
        .context("The robot has no hand")?;
    // Between the fingertips
    hand.add_site()
        .with_name(GRASP_SITE)
        .with_pos([0.0, 0.0, 0.1034]);
    // In front of the hand, tilted 20 degrees towards the fingertips
    hand.add_camera()
        .with_name(WRIST_CAMERA)
        .with_pos([0.08, 0.0, 0.02])
        .with_quat([0.12279, 0.69636, 0.69636, 0.12279])
        .with_fovy(65.0);
    Ok(spec.compile()?)
}
