use anyhow::Result;

use crate::board::{all_cells, draw, is_hit, to_half_size};
use crate::click::{median_ms, parse_click};
use crate::vision_model::{ANSWER_PREFIX, VisionModel};

/// Time the model alone, on every position of the square.
pub fn run(vision_model: &mut VisionModel) -> Result<()> {
    // The first answer warms up the model and is not counted
    let warm_up = vision_model.answer(&to_half_size(&draw((0, 0))))?;
    println!(
        "Example answer: {ANSWER_PREFIX}{}, {} tokens written",
        warm_up.text, warm_up.token_count
    );

    let (mut looks, mut reads, mut writes, mut totals) = (vec![], vec![], vec![], vec![]);
    let mut misses = vec![];
    for cell in all_cells() {
        let image = to_half_size(&draw(cell));
        let answer = vision_model.answer(&image)?;
        looks.push(answer.look);
        reads.push(answer.read);
        writes.push(answer.write);
        totals.push(answer.look + answer.read + answer.write);
        if !parse_click(&answer.text).is_some_and(|position| is_hit(cell, position)) {
            misses.push((cell, answer.text));
        }
    }

    let cell_count = totals.len();
    println!("Picture tokens: {}", warm_up.picture_token_count);
    println!(
        "Median of {cell_count}: look {:.0} ms, read {:.0} ms, write {:.0} ms, total {:.0} ms, hits {}/{cell_count}",
        median_ms(looks),
        median_ms(reads),
        median_ms(writes),
        median_ms(totals),
        cell_count - misses.len(),
    );
    println!("Misses: {misses:?}");
    Ok(())
}
