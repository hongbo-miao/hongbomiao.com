use std::time::Duration;

use crate::board::{SCREEN_HEIGHT, SCREEN_WIDTH};

const COORDINATE_RANGE: f64 = 1000.0;

/// Turn the "left, top, right, bottom]" that the model wrote, on its 0 to 1000 scale, into the middle
/// of that box in screen pixels.
pub fn parse_click(text: &str) -> Option<(f64, f64)> {
    let mut numbers = text
        .split(|character: char| !character.is_ascii_digit())
        .filter_map(|part| part.parse::<f64>().ok());
    let (left, top) = (numbers.next()?, numbers.next()?);
    let (right, bottom) = (numbers.next()?, numbers.next()?);
    Some((
        f64::midpoint(left, right) / COORDINATE_RANGE * f64::from(SCREEN_WIDTH),
        f64::midpoint(top, bottom) / COORDINATE_RANGE * f64::from(SCREEN_HEIGHT),
    ))
}

pub fn median_ms(mut durations: Vec<Duration>) -> f64 {
    durations.sort();
    durations[durations.len() / 2].as_secs_f64() * 1000.0
}
