use std::path::Path;

use anyhow::{Result, bail};
use image::RgbImage;

use crate::question::{Answer, Question};

/// Takes the place of the model where MLX cannot run, so that the rest still compiles.
pub enum VisionModel {}

impl VisionModel {
    pub fn new(_directory: &Path) -> Result<Self> {
        bail!("the model only runs on a Mac")
    }

    pub fn read_instructions(&mut self, _instructions: &str) -> Result<()> {
        match *self {}
    }

    pub fn answer(
        &mut self,
        _image: &RgbImage,
        _question: &Question,
        _is_finished: impl FnMut(&str) -> Result<bool>,
    ) -> Result<Answer> {
        match *self {}
    }
}
