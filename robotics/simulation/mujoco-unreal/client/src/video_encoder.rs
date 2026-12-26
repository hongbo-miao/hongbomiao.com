//! Encodes camera images as AV1 video.

use anyhow::Result;
use image::RgbImage;
use rav1e::prelude::*;
use yuv::{
    YuvChromaSubsampling, YuvConversionMode, YuvPlanarImageMut, YuvRange, YuvStandardMatrix,
    rgb_to_yuv420,
};

use crate::unreal_renderer::Camera;

/// 0 (best) to 10 (fastest)
const SPEED: u8 = 10;
/// 0 (best) to 255 (smallest)
const QUANTIZER: usize = 60;

pub struct VideoEncoder {
    context: Context<u8>,
}

/// One encoded image, and its position in the video.
pub struct VideoFrame {
    pub index: u64,
    pub data: Vec<u8>,
}

impl VideoEncoder {
    pub fn new(camera: &Camera, fps: u32) -> Result<Self> {
        let config = EncoderConfig {
            width: camera.width as usize,
            height: camera.height as usize,
            time_base: Rational::new(1, fps.into()),
            // Foxglove needs the images in order, without B-frames.
            low_latency: true,
            // A full image every second makes it quick to jump to any time.
            max_key_frame_interval: fps.into(),
            quantizer: QUANTIZER,
            pixel_range: PixelRange::Limited,
            color_description: Some(ColorDescription {
                color_primaries: ColorPrimaries::BT709,
                transfer_characteristics: TransferCharacteristics::BT709,
                matrix_coefficients: MatrixCoefficients::BT709,
            }),
            ..EncoderConfig::with_speed_preset(SPEED)
        };
        Ok(Self {
            context: Config::new().with_encoder_config(config).new_context()?,
        })
    }

    /// Returns the images that are ready, which can be earlier ones.
    pub fn encode(&mut self, image: &RgbImage) -> Result<Vec<VideoFrame>> {
        let (width, height) = image.dimensions();
        let mut yuv = YuvPlanarImageMut::alloc(width, height, YuvChromaSubsampling::Yuv420);
        rgb_to_yuv420(
            &mut yuv,
            image,
            width * 3,
            YuvRange::Limited,
            YuvStandardMatrix::Bt709,
            YuvConversionMode::Balanced,
        )?;
        let mut frame = self.context.new_frame();
        let planes = [
            (yuv.y_plane.borrow(), yuv.y_stride),
            (yuv.u_plane.borrow(), yuv.u_stride),
            (yuv.v_plane.borrow(), yuv.v_stride),
        ];
        for (target, (source, stride)) in frame.planes.iter_mut().zip(planes) {
            target.copy_from_raw_u8(source, stride as usize, 1);
        }
        self.context.send_frame(frame)?;
        self.receive()
    }

    /// Returns the remaining images.
    pub fn finish(&mut self) -> Result<Vec<VideoFrame>> {
        self.context.flush();
        self.receive()
    }

    fn receive(&mut self) -> Result<Vec<VideoFrame>> {
        let mut frames = Vec::new();
        loop {
            match self.context.receive_packet() {
                Ok(packet) => frames.push(VideoFrame {
                    index: packet.input_frameno,
                    data: packet.data,
                }),
                Err(EncoderStatus::Encoded) => {}
                Err(EncoderStatus::NeedMoreData | EncoderStatus::LimitReached) => {
                    return Ok(frames);
                }
                Err(error) => return Err(error.into()),
            }
        }
    }
}
