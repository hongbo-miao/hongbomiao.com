use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use std::{ptr, thread};

use anyhow::Result;
use image::RgbImage;
use openh264::OpenH264API;
use openh264::decoder::Decoder;
use openh264::encoder::{BitRate, Encoder, EncoderConfig, FrameRate, UsageType};
use openh264::formats::{RgbSliceU8, YUVBuffer, YUVSource};

use crate::board::{SCREEN_HEIGHT, SCREEN_WIDTH};
use crate::peer::Outgoing;

pub const FRAME_INTERVAL: Duration = Duration::from_nanos(1_000_000_000 / 30);
const BITS_PER_SECOND: u32 = 3_000_000;

/// A pretend screen that can be filmed
pub trait Screen: Sync {
    fn draw(&self) -> RgbImage;
}

/// Film the pretend screen at 30 frames per second, until told to stop.
pub fn film(
    screen: &impl Screen,
    needs_keyframe: &AtomicBool,
    is_stopped: &AtomicBool,
    outgoing: &Sender<Outgoing>,
) -> Result<()> {
    let config = EncoderConfig::new()
        .bitrate(BitRate::from_bps(BITS_PER_SECOND))
        .max_frame_rate(FrameRate::from_hz(30.0))
        .usage_type(UsageType::ScreenContentRealTime)
        .skip_frames(false);
    let mut encoder = Encoder::with_api_config(OpenH264API::from_source(), config)?;
    let size = (SCREEN_WIDTH as usize, SCREEN_HEIGHT as usize);
    let mut yuv = YUVBuffer::new(size.0, size.1);
    let mut next_frame_at = Instant::now();
    while !is_stopped.load(Ordering::Relaxed) {
        yuv.read_rgb8(RgbSliceU8::new(screen.draw().as_raw(), size));
        if needs_keyframe.swap(false, Ordering::Relaxed) {
            encoder.force_intra_frame();
        }
        let data = encoder.encode(&yuv)?.to_vec();
        if !data.is_empty() && outgoing.send(Outgoing::Video(data)).is_err() {
            break;
        }
        next_frame_at = (next_frame_at + FRAME_INTERVAL).max(Instant::now());
        thread::sleep(next_frame_at - Instant::now());
    }
    Ok(())
}

pub struct VideoDecoder {
    decoder: Decoder,
}

impl VideoDecoder {
    pub fn new() -> Result<Self> {
        Ok(Self {
            decoder: Decoder::new()?,
        })
    }

    pub fn decode(&mut self, data: &[u8]) -> Result<Option<RgbImage>> {
        let Some(yuv) = self.decoder.decode(data)? else {
            return Ok(None);
        };
        let (width, height) = yuv.dimensions();
        let mut image = RgbImage::new(width as u32, height as u32);
        yuv.write_rgb8(&mut image);
        Ok(Some(image))
    }
}

/// Holds only the newest frame, so that old frames never queue up.
#[derive(Default)]
pub struct NewestFrame {
    frame: Mutex<Option<Arc<RgbImage>>>,
    has_changed: Condvar,
}

impl NewestFrame {
    pub fn set(&self, frame: RgbImage) {
        *self.frame.lock().unwrap() = Some(Arc::new(frame));
        self.has_changed.notify_all();
    }

    /// Wait until the given number of newer frames has arrived.
    pub fn wait_for_newer(&self, count: usize, timeout: Duration) -> Option<Arc<RgbImage>> {
        let mut newest = self.frame.lock().unwrap().clone();
        for _ in 0..count {
            newest = Some(self.wait_for(timeout, |frame| {
                newest.as_deref().is_none_or(|old| !ptr::eq(old, frame))
            })?);
        }
        newest
    }

    pub fn wait_for(
        &self,
        timeout: Duration,
        is_wanted: impl Fn(&RgbImage) -> bool,
    ) -> Option<Arc<RgbImage>> {
        let (frame, result) = self
            .has_changed
            .wait_timeout_while(self.frame.lock().unwrap(), timeout, |frame| {
                !frame.as_deref().is_some_and(&is_wanted)
            })
            .unwrap();
        if result.timed_out() {
            None
        } else {
            frame.clone()
        }
    }
}
