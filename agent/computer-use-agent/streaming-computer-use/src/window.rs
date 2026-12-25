use std::sync::mpsc::{Receiver, TryRecvError};

use anyhow::Result;
use image::{Rgb, RgbImage};
use minifb::{Window, WindowOptions};

use crate::board::{Board, SCREEN_HEIGHT, SCREEN_WIDTH, draw};

const FRAMES_PER_SECOND: usize = 60;
const DOT_RADIUS: i32 = 10;
const RED: Rgb<u8> = Rgb([255, 0, 0]);
const BLACK: Rgb<u8> = Rgb([0, 0, 0]);
const WHITE: Rgb<u8> = Rgb([255, 255, 255]);
/// X is the edge of the mouse arrow and o is its inside
const ARROW: [&str; 17] = [
    "X",
    "XX",
    "XoX",
    "XooX",
    "XoooX",
    "XooooX",
    "XoooooX",
    "XooooooX",
    "XoooooooX",
    "XooooooooX",
    "XoooooXXXXX",
    "XooXooX",
    "XoX XooX",
    "XX  XooX",
    "X    XooX",
    "     XooX",
    "      XX",
];
const ARROW_SCALE: i32 = 2;

/// Pixels outside the screen are left out.
fn set_pixel(screen: &mut RgbImage, x: i32, y: i32, color: Rgb<u8>) {
    if let (Ok(x), Ok(y)) = (u32::try_from(x), u32::try_from(y))
        && let Some(pixel) = screen.get_pixel_mut_checked(x, y)
    {
        *pixel = color;
    }
}

fn draw_dot(screen: &mut RgbImage, (x, y): (f64, f64)) {
    for dy in -DOT_RADIUS..=DOT_RADIUS {
        for dx in -DOT_RADIUS..=DOT_RADIUS {
            if dx * dx + dy * dy <= DOT_RADIUS * DOT_RADIUS {
                set_pixel(screen, x as i32 + dx, y as i32 + dy, RED);
            }
        }
    }
}

fn draw_arrow(screen: &mut RgbImage, (x, y): (f64, f64)) {
    for dy in 0..ARROW.len() as i32 * ARROW_SCALE {
        let row = ARROW[(dy / ARROW_SCALE) as usize].as_bytes();
        for dx in 0..row.len() as i32 * ARROW_SCALE {
            let color = match row[(dx / ARROW_SCALE) as usize] {
                b'X' => BLACK,
                b'o' => WHITE,
                _ => continue,
            };
            set_pixel(screen, x as i32 + dx, y as i32 + dy, color);
        }
    }
}

/// Show the pretend screen until the window is closed or the captions end. The real mouse never moves.
pub fn show(board: &Board, captions: &Receiver<String>) -> Result<()> {
    let mut window = Window::new(
        "Loading the model",
        SCREEN_WIDTH as usize,
        SCREEN_HEIGHT as usize,
        WindowOptions::default(),
    )?;
    window.set_target_fps(FRAMES_PER_SECOND);
    while window.is_open() {
        match captions.try_recv() {
            Ok(caption) => window.set_title(&caption),
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => break,
        }
        let mut screen = draw(board.target());
        if let Some(position) = board.clicked_position() {
            draw_dot(&mut screen, position);
        }
        draw_arrow(&mut screen, board.mouse_position());
        let pixels: Vec<u32> = screen
            .pixels()
            .map(|Rgb([red, green, blue])| u32::from_be_bytes([0, *red, *green, *blue]))
            .collect();
        window.update_with_buffer(&pixels, SCREEN_WIDTH as usize, SCREEN_HEIGHT as usize)?;
    }
    Ok(())
}
