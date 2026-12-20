from recording_lance._core import decode_encoded_image, raw_image_to_rgb

# Both run in Rust (rust/images.rs):
# - decode_encoded_image(data) decodes JPEG, PNG, BMP, GIF, TIFF or WebP to RGB uint8
# - raw_image_to_rgb(data, width_px, height_px, encoding, row_stride_bytes) converts raw rgb8, rgba8, bgr8, bgra8,
#   mono8, 8uc1 or 8uc3 buffers to RGB uint8
__all__ = ["decode_encoded_image", "raw_image_to_rgb"]
