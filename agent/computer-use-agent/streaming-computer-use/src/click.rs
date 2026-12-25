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

/// Nothing is larger than 1000, so a number above 100 cannot get another digit.
fn is_number_complete(number: &str) -> bool {
    number.parse::<u32>().is_ok_and(|number| number > 100)
}

/// What has to follow the unfinished answer, or nothing if the model has to decide.
pub fn certain_text(text: &str) -> &'static str {
    let last_part = text.rsplit(' ').next().unwrap_or_default();
    if is_box_complete(text) {
        ""
    } else if last_part.ends_with(',') {
        " "
    } else if is_number_complete(last_part) {
        ", "
    } else {
        ""
    }
}

pub fn is_box_complete(text: &str) -> bool {
    text.contains(']') || text.split(", ").nth(3).is_some_and(is_number_complete)
}

/// The left top corner of the box, as soon as the unfinished answer has it.
pub fn parse_corner(text: &str) -> Option<(f64, f64)> {
    let mut parts = text.split(", ");
    let (left, top) = (parts.next()?, parts.next()?);
    // Without a separator behind it, the number may still get another digit
    parts.next()?;
    Some((
        left.parse::<f64>().ok()? / COORDINATE_RANGE * f64::from(SCREEN_WIDTH),
        top.parse::<f64>().ok()? / COORDINATE_RANGE * f64::from(SCREEN_HEIGHT),
    ))
}

pub fn median_ms(mut durations: Vec<Duration>) -> f64 {
    durations.sort();
    durations[durations.len() / 2].as_secs_f64() * 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skips_only_what_can_only_come_next() {
        for (text, expected) in [
            ("45", ""),
            ("450", ", "),
            // This may still become 1000
            ("100", ""),
            ("1000", ", "),
            ("41,", " "),
            ("41, ", ""),
            ("41, 16, 149, 158", ""),
        ] {
            assert_eq!(certain_text(text), expected, "{text}");
        }
    }

    #[test]
    fn knows_when_the_box_is_complete() {
        assert!(is_box_complete("41, 16, 149, 158"));
        assert!(is_box_complete("0, 0, 100, 100],"));
        assert!(!is_box_complete("0, 0, 100, 100"));
        assert!(!is_box_complete("41, 16, 149, "));
    }

    #[test]
    fn finds_the_corner_before_the_answer_is_finished() {
        assert_eq!(parse_corner("500, 50"), None);
        assert_eq!(parse_corner("500, 500, "), Some((640.0, 360.0)));
    }

    #[test]
    fn clicks_the_middle_of_the_box() {
        assert_eq!(parse_click("400, 400, 600, 600]"), Some((640.0, 360.0)));
        assert_eq!(parse_click("400, 400"), None);
    }
}
