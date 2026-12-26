use std::fs;
use std::sync::Mutex;

use ab_glyph::{Font, FontVec, ScaleFont, point};
use anyhow::Result;
use image::{Rgb, RgbImage};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::{IndexedRandom, SliceRandom};

use crate::board::{Position, SCREEN_HEIGHT, SCREEN_WIDTH};
use crate::video::Screen;

#[cfg(target_os = "macos")]
const FONT_PATH: &str = "/System/Library/Fonts/Helvetica.ttc";
#[cfg(not(target_os = "macos"))]
const FONT_PATH: &str = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf";
const FONT_SIZE: f32 = 32.0;
const FIELD_COUNT: usize = 4;
/// Controls are the fields from top to bottom, and then the button
pub const SUBMIT: usize = FIELD_COUNT;
pub const SUBMIT_LABEL: &str = "Submit";
const LABEL_LEFT: u32 = 230;
const CONTROL_LEFT: u32 = 420;
const CONTROL_TOP: u32 = 110;
const CONTROL_DISTANCE: u32 = 110;
const FIELD_WIDTH: u32 = 600;
const BUTTON_WIDTH: u32 = 220;
const CONTROL_HEIGHT: u32 = 60;
const BORDER: u32 = 2;
const PADDING: u32 = 14;
const WHITE: Rgb<u8> = Rgb([255, 255, 255]);
const BLACK: Rgb<u8> = Rgb([0, 0, 0]);
const GRAY: Rgb<u8> = Rgb([128, 128, 128]);
const BLUE: Rgb<u8> = Rgb([0, 90, 220]);

const POSSIBLE_FIELDS: [(&str, [&str; 3]); 6] = [
    ("Name", ["Ada Lovelace", "Grace Hopper", "Alan Turing"]),
    ("City", ["Paris", "Tokyo", "Berlin"]),
    ("Email", ["ada@mail.com", "grace@post.org", "info@lab.net"]),
    ("Phone", ["555 0134", "555 0187", "555 0162"]),
    ("Company", ["Acme", "Globex", "Initech"]),
    ("Country", ["France", "Japan", "Spain"]),
];

struct FormState {
    values: [String; FIELD_COUNT],
    submit_count: usize,
    picture: RgbImage,
}

/// A pretend screen with a form. The same seed gives the same form and the same task.
pub struct Form {
    /// The field names from top to bottom, and then the button
    pub labels: Vec<&'static str>,
    /// What to fill in where, in another order than on the screen
    pub wanted: Vec<(&'static str, &'static str)>,
    font: FontVec,
    state: Mutex<FormState>,
}

impl Form {
    pub fn new(seed: u64) -> Result<Self> {
        let mut random = StdRng::seed_from_u64(seed);
        let mut wanted: Vec<_> = POSSIBLE_FIELDS
            .sample(&mut random, FIELD_COUNT)
            .collect::<Vec<_>>()
            .into_iter()
            .map(|(name, values)| {
                (
                    *name,
                    *values.choose(&mut random).expect("there are values"),
                )
            })
            .collect();
        let mut labels: Vec<_> = wanted.iter().map(|(name, _)| *name).collect();
        labels.shuffle(&mut random);
        wanted.shuffle(&mut random);
        labels.push(SUBMIT_LABEL);
        let mut form = Self {
            labels,
            wanted,
            font: FontVec::try_from_vec_and_index(fs::read(FONT_PATH)?, 0)?,
            state: Mutex::new(FormState {
                values: Default::default(),
                submit_count: 0,
                picture: RgbImage::new(0, 0),
            }),
        };
        let picture = form.paint(&Default::default());
        form.state.get_mut().unwrap().picture = picture;
        Ok(form)
    }

    pub fn middle(control: usize) -> Position {
        let (width, top) = (width_of(control), top_of(control));
        (
            f64::from(CONTROL_LEFT + width / 2),
            f64::from(top + CONTROL_HEIGHT / 2),
        )
    }

    fn control_at((x, y): Position) -> Option<usize> {
        (0..=SUBMIT).find(|control| {
            let (left, top) = (f64::from(CONTROL_LEFT), f64::from(top_of(*control)));
            (left..left + f64::from(width_of(*control))).contains(&x)
                && (top..top + f64::from(CONTROL_HEIGHT)).contains(&y)
        })
    }

    /// Click on a control and type into it. Typing on a button or outside does nothing.
    pub fn act(&self, position: Position, text: &str) {
        let mut state = self.state.lock().unwrap();
        match Self::control_at(position) {
            Some(SUBMIT) => state.submit_count += 1,
            Some(field) if !text.is_empty() => {
                text.clone_into(&mut state.values[field]);
                state.picture = self.paint(&state.values);
            }
            _ => {}
        }
    }

    /// Only the end result counts: every field has the wanted text, and the form was sent once.
    pub fn is_correct(&self) -> bool {
        let state = self.state.lock().unwrap();
        state.submit_count == 1
            && self.wanted.iter().all(|(name, value)| {
                self.labels
                    .iter()
                    .position(|label| label == name)
                    .is_some_and(|field| state.values[field] == *value)
            })
    }

    fn paint(&self, values: &[String; FIELD_COUNT]) -> RgbImage {
        let mut picture = RgbImage::from_pixel(SCREEN_WIDTH, SCREEN_HEIGHT, WHITE);
        for (control, label) in self.labels.iter().enumerate() {
            let (width, top) = (width_of(control), top_of(control));
            let is_button = control == SUBMIT;
            for y in 0..CONTROL_HEIGHT {
                for x in 0..width {
                    let is_border =
                        x.min(width - 1 - x) < BORDER || y.min(CONTROL_HEIGHT - 1 - y) < BORDER;
                    if is_button {
                        picture.put_pixel(CONTROL_LEFT + x, top + y, BLUE);
                    } else if is_border {
                        picture.put_pixel(CONTROL_LEFT + x, top + y, GRAY);
                    }
                }
            }
            if is_button {
                self.write(
                    &mut picture,
                    label,
                    (CONTROL_LEFT + PADDING * 4, top),
                    WHITE,
                );
            } else {
                self.write(&mut picture, label, (LABEL_LEFT, top), BLACK);
                let value_left = CONTROL_LEFT + PADDING;
                self.write(&mut picture, &values[control], (value_left, top), BLACK);
            }
        }
        picture
    }

    fn write(&self, picture: &mut RgbImage, text: &str, (left, top): (u32, u32), color: Rgb<u8>) {
        let font = self.font.as_scaled(FONT_SIZE);
        let baseline = (top + PADDING) as f32 + font.ascent();
        let mut x = left as f32;
        for character in text.chars() {
            let glyph = font
                .glyph_id(character)
                .with_scale_and_position(FONT_SIZE, point(x, baseline));
            x += font.h_advance(glyph.id);
            let Some(outline) = font.outline_glyph(glyph) else {
                continue;
            };
            let corner = outline.px_bounds().min;
            outline.draw(|dx, dy, coverage| {
                let (x, y) = (corner.x as u32 + dx, corner.y as u32 + dy);
                if let Some(pixel) = picture.get_pixel_mut_checked(x, y) {
                    for (channel, ink) in pixel.0.iter_mut().zip(color.0) {
                        let old = f32::from(*channel);
                        *channel = (old + (f32::from(ink) - old) * coverage.min(1.0)) as u8;
                    }
                }
            });
        }
    }
}

impl Screen for Form {
    fn draw(&self) -> RgbImage {
        self.state.lock().unwrap().picture.clone()
    }
}

fn width_of(control: usize) -> u32 {
    if control == SUBMIT {
        BUTTON_WIDTH
    } else {
        FIELD_WIDTH
    }
}

fn top_of(control: usize) -> u32 {
    CONTROL_TOP + control as u32 * CONTROL_DISTANCE
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Do every step right, except that `change` can spoil the list of steps.
    fn play(change: impl Fn(&mut Vec<(usize, String)>)) -> bool {
        let form = Form::new(1).unwrap();
        let mut steps: Vec<_> = form
            .wanted
            .iter()
            .map(|(name, value)| {
                let field = form.labels.iter().position(|label| label == name);
                (field.unwrap(), (*value).to_owned())
            })
            .collect();
        steps.push((SUBMIT, String::new()));
        change(&mut steps);
        for (control, text) in steps {
            form.act(Form::middle(control), &text);
        }
        form.is_correct()
    }

    #[test]
    fn accepts_a_perfect_run() {
        assert!(play(|_| {}));
    }

    #[test]
    fn rejects_wrong_runs() {
        assert!(!play(|steps| drop(steps.pop())), "not sent");
        assert!(!play(|steps| drop(steps.remove(0))), "field left out");
        assert!(
            !play(|steps| steps.push((SUBMIT, String::new()))),
            "sent twice"
        );
        assert!(!play(|steps| steps[0].1.push('x')), "wrong text");
        assert!(
            !play(|steps| {
                let first_field = steps[0].0;
                steps[0].0 = steps[1].0;
                steps[1].0 = first_field;
            }),
            "two fields mixed up"
        );
    }
}
