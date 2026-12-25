use std::time::Duration;

use anyhow::Result;

use crate::board::{all_cells, draw, is_hit, middle, to_half_size};
use crate::click::parse_click;
use crate::evaluation::Options;
use crate::vision_model::VisionModel;

#[derive(Default)]
pub struct ModelResult {
    pub looks: Vec<Duration>,
    pub reads: Vec<Duration>,
    pub writes: Vec<Duration>,
    pub totals: Vec<Duration>,
    /// From the click to the middle of the square, in screen pixels
    pub distances: Vec<f64>,
    pub hit_count: usize,
}

/// Time the model alone, on every position of the square.
pub fn run(model: &mut VisionModel, options: Options) -> Result<ModelResult> {
    // The first answer warms up the model and is not counted
    model.answer(&to_half_size(&draw((0, 0))), options, |_| Ok(()))?;

    let mut result = ModelResult::default();
    for cell in all_cells() {
        let answer = model.answer(&to_half_size(&draw(cell)), options, |_| Ok(()))?;
        result.looks.push(answer.look);
        result.reads.push(answer.read);
        result.writes.push(answer.write);
        result.totals.push(answer.look + answer.read + answer.write);
        let click = parse_click(&answer.text);
        result.hit_count += usize::from(click.is_some_and(|click| is_hit(cell, click)));
        result.distances.push(click.map_or(f64::INFINITY, |(x, y)| {
            let (middle_x, middle_y) = middle(cell);
            (x - middle_x).hypot(y - middle_y)
        }));
    }
    Ok(result)
}
