use numpy::ndarray::Array3;
use numpy::{IntoPyArray, PyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub fn rgb_array(
    py: Python<'_>,
    height_px: usize,
    width_px: usize,
    pixels: Vec<u8>,
) -> PyResult<Bound<'_, PyArray3<u8>>> {
    let array = Array3::from_shape_vec((height_px, width_px, 3), pixels)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(array.into_pyarray(py))
}

/// Decode a JPEG, PNG, BMP, GIF, TIFF or WebP image to an RGB uint8 array of shape (height_px, width_px, 3).
#[pyfunction]
pub fn decode_encoded_image<'py>(
    py: Python<'py>,
    data: &[u8],
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let (width_px, height_px, pixels) = py
        .detach(|| {
            image::load_from_memory(data).map(|decoded| {
                let rgb = decoded.to_rgb8();
                (rgb.width() as usize, rgb.height() as usize, rgb.into_raw())
            })
        })
        .map_err(|error| PyValueError::new_err(format!("Cannot decode image: {error}")))?;
    rgb_array(py, height_px, width_px, pixels)
}

/// Byte count per pixel and which source bytes become R, G and B.
fn raw_layout(encoding: &str) -> Option<(usize, [usize; 3])> {
    match encoding.to_lowercase().as_str() {
        "rgb8" => Some((3, [0, 1, 2])),
        "rgba8" => Some((4, [0, 1, 2])),
        "bgr8" | "8uc3" => Some((3, [2, 1, 0])),
        "bgra8" => Some((4, [2, 1, 0])),
        "mono8" | "8uc1" => Some((1, [0, 0, 0])),
        _ => None,
    }
}

fn convert_raw(
    data: &[u8],
    width_px: usize,
    height_px: usize,
    channels: usize,
    order: [usize; 3],
    row_bytes: usize,
) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(width_px * height_px * 3);
    for row in data.chunks_exact(row_bytes).take(height_px) {
        for pixel in row[..width_px * channels].chunks_exact(channels) {
            pixels.extend_from_slice(&[pixel[order[0]], pixel[order[1]], pixel[order[2]]]);
        }
    }
    pixels
}

/// Convert a raw 8-bit image buffer (ROS sensor_msgs/Image, Foxglove RawImage) to RGB uint8.
#[pyfunction]
#[pyo3(signature = (data, width_px, height_px, encoding, row_stride_bytes=None))]
pub fn raw_image_to_rgb<'py>(
    py: Python<'py>,
    data: &[u8],
    width_px: usize,
    height_px: usize,
    encoding: &str,
    row_stride_bytes: Option<usize>,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let (channels, order) = raw_layout(encoding).ok_or_else(|| {
        PyValueError::new_err(format!("Unsupported raw image encoding {encoding:?}"))
    })?;
    let row_bytes = row_stride_bytes
        .filter(|stride| *stride > 0)
        .unwrap_or(width_px * channels);
    if row_bytes < width_px * channels || data.len() < row_bytes * height_px {
        return Err(PyValueError::new_err(format!(
            "Raw {encoding} image of {width_px}x{height_px} with row_stride_bytes {row_bytes} needs {} bytes, got {}",
            row_bytes * height_px,
            data.len()
        )));
    }
    let pixels = py.detach(|| convert_raw(data, width_px, height_px, channels, order, row_bytes));
    rgb_array(py, height_px, width_px, pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bgra_with_row_padding_becomes_rgb() {
        // 2x1 BGRA image with 2 bytes of padding at the end of the row
        let data = [3, 2, 1, 255, 6, 5, 4, 255, 0, 0];
        let (channels, order) = raw_layout("BGRA8").unwrap();
        assert_eq!(
            convert_raw(&data, 2, 1, channels, order, 10),
            vec![1, 2, 3, 4, 5, 6]
        );
    }

    #[test]
    fn mono_is_repeated_into_three_channels() {
        let (channels, order) = raw_layout("mono8").unwrap();
        assert_eq!(
            convert_raw(&[7, 9], 2, 1, channels, order, 2),
            vec![7, 7, 7, 9, 9, 9]
        );
    }

    #[test]
    fn unknown_encoding_has_no_layout() {
        assert!(raw_layout("16uc1").is_none());
    }
}
