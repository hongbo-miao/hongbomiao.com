use std::sync::Mutex;
use std::time::{Duration, Instant};

use image::{Rgb, RgbImage, imageops};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::video::Screen;

pub const SCREEN_WIDTH: u32 = 1280;
pub const SCREEN_HEIGHT: u32 = 720;
// About half the size of the screen. The model needs multiples of 32, and would shrink others again.
pub const PICTURE_WIDTH: u32 = 640;
pub const PICTURE_HEIGHT: u32 = 352;
const CELL_SIZE: u32 = 80;
const COLUMN_COUNT: u32 = SCREEN_WIDTH / CELL_SIZE;
const ROW_COUNT: u32 = SCREEN_HEIGHT / CELL_SIZE;
const WHITE: Rgb<u8> = Rgb([255, 255, 255]);
const LIGHT_GRAY: Rgb<u8> = Rgb([211, 211, 211]);
const BLUE: Rgb<u8> = Rgb([0, 0, 255]);

// Chosen, not measured
pub const MOUSE_TRAVEL: Duration = Duration::from_millis(400);

pub type Cell = (u32, u32);
pub type Position = (f64, f64);

pub fn all_cells() -> impl Iterator<Item = Cell> {
    (0..ROW_COUNT).flat_map(|row| (0..COLUMN_COUNT).map(move |column| (column, row)))
}

/// Draw the pretend screen: a grid with one blue square.
pub fn draw(target: Cell) -> RgbImage {
    RgbImage::from_fn(SCREEN_WIDTH, SCREEN_HEIGHT, |x, y| {
        if (x / CELL_SIZE, y / CELL_SIZE) == target {
            BLUE
        } else if x % CELL_SIZE == 0 || y % CELL_SIZE == 0 {
            LIGHT_GRAY
        } else {
            WHITE
        }
    })
}

pub fn to_half_size(screen: &RgbImage) -> RgbImage {
    imageops::resize(
        screen,
        PICTURE_WIDTH,
        PICTURE_HEIGHT,
        imageops::FilterType::CatmullRom,
    )
}

pub fn is_hit(cell: Cell, (x, y): Position) -> bool {
    let is_inside = |position: f64, index: u32| {
        let start = f64::from(index * CELL_SIZE);
        (start..start + f64::from(CELL_SIZE)).contains(&position)
    };
    is_inside(x, cell.0) && is_inside(y, cell.1)
}

pub fn middle(cell: Cell) -> Position {
    let middle_of = |index: u32| f64::from(index * CELL_SIZE + CELL_SIZE / 2);
    (middle_of(cell.0), middle_of(cell.1))
}

/// Check a picture that video compression may have changed slightly.
pub fn is_target_visible(target: Cell, screen: &RgbImage) -> bool {
    let Rgb([red, green, blue]) = *screen.get_pixel(
        target.0 * CELL_SIZE + CELL_SIZE / 2,
        target.1 * CELL_SIZE + CELL_SIZE / 2,
    );
    blue > 180 && red.max(green) < 80
}

impl Screen for Board {
    fn draw(&self) -> RgbImage {
        draw(self.target())
    }
}

/// A mouse move that takes the same time for every distance.
struct MouseMove {
    from: Position,
    to: Position,
    started_at: Instant,
    arrives_at: Instant,
}

impl MouseMove {
    fn position(&self) -> Position {
        let travel = self.arrives_at - self.started_at;
        // Without a travel time, the mouse is already there
        let progress = if travel.is_zero() {
            1.0
        } else {
            (self.started_at.elapsed().as_secs_f64() / travel.as_secs_f64()).min(1.0)
        };
        (
            self.from.0 + (self.to.0 - self.from.0) * progress,
            self.from.1 + (self.to.1 - self.from.1) * progress,
        )
    }
}

struct BoardState {
    target: Cell,
    mouse_move: MouseMove,
    clicked_position: Option<Position>,
    random: StdRng,
}

/// The pretend screen and its mouse. The video films the square, and the window shows everything.
pub struct Board {
    state: Mutex<BoardState>,
}

impl Board {
    pub fn new(seed: u64) -> Self {
        let center = (
            f64::from(SCREEN_WIDTH) / 2.0,
            f64::from(SCREEN_HEIGHT) / 2.0,
        );
        Self {
            state: Mutex::new(BoardState {
                target: (8, 4),
                mouse_move: MouseMove {
                    from: center,
                    to: center,
                    started_at: Instant::now(),
                    arrives_at: Instant::now(),
                },
                clicked_position: None,
                random: StdRng::seed_from_u64(seed),
            }),
        }
    }

    pub fn target(&self) -> Cell {
        self.state.lock().unwrap().target
    }

    pub fn mouse_position(&self) -> Position {
        self.state.lock().unwrap().mouse_move.position()
    }

    pub fn clicked_position(&self) -> Option<Position> {
        self.state.lock().unwrap().clicked_position
    }

    pub fn move_target(&self) {
        let mut state = self.state.lock().unwrap();
        let previous = state.target;
        while state.target == previous {
            state.target = (
                state.random.random_range(0..COLUMN_COUNT),
                state.random.random_range(0..ROW_COUNT),
            );
        }
        state.clicked_position = None;
    }

    /// Move the mouse from where it is now, so that it arrives at the given time.
    pub fn move_mouse(&self, to: Position, arrives_at: Instant) {
        let now = Instant::now();
        let mut state = self.state.lock().unwrap();
        state.mouse_move = MouseMove {
            from: state.mouse_move.position(),
            to,
            started_at: now,
            arrives_at: arrives_at.max(now),
        };
    }

    pub fn stop_mouse(&self) {
        let position = self.mouse_position();
        self.move_mouse(position, Instant::now());
    }

    /// Click and return whether the square was hit.
    pub fn click(&self, position: Position) -> bool {
        let mut state = self.state.lock().unwrap();
        state.clicked_position = Some(position);
        is_hit(state.target, position)
    }
}
