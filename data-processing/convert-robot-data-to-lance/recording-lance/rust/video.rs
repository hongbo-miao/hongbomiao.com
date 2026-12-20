use std::collections::HashSet;
use std::sync::Arc;

use arrow_array::{ArrayRef, BooleanArray, Int64Array, RecordBatch, StringArray};
use numpy::ndarray::{Array3, s};
use numpy::{IntoPyArray, PyArray3, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::{PyRecordBatch, PySchema};

const NANOSECONDS_PER_MICROSECOND: i64 = 1_000;

/// Grow an odd height or width by one, repeating the edge pixels, since yuv420p needs even sizes.
#[pyfunction]
pub fn pad_to_even<'py>(
    py: Python<'py>,
    image: PyReadonlyArray3<'py, u8>,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let source = image.as_array();
    let (height, width, channels) = source.dim();
    let (padded_height, padded_width) = (height + height % 2, width + width % 2);
    let row_bytes = width * channels;
    let padded_row_bytes = padded_width * channels;
    let mut padded = Vec::with_capacity(padded_height * padded_row_bytes);
    let contiguous = source.as_slice();
    for row in 0..height {
        // Copy whole rows; only fall back to element-wise copying for non-contiguous arrays
        match contiguous {
            Some(pixels) => {
                padded.extend_from_slice(&pixels[row * row_bytes..(row + 1) * row_bytes])
            }
            None => padded.extend(source.slice(s![row, .., ..]).iter()),
        }
        if width % 2 == 1 {
            let last_pixel = padded.len() - channels;
            padded.extend_from_within(last_pixel..last_pixel + channels);
        }
    }
    if height % 2 == 1 && height > 0 {
        let last_row = padded.len() - padded_row_bytes;
        padded.extend_from_within(last_row..);
    }
    let array = Array3::from_shape_vec((padded_height, padded_width, channels), padded)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(array.into_pyarray(py))
}

/// Timestamps and keyframe flags of the frames in one video clip.
#[pyclass(module = "recording_lance._core")]
pub struct SegmentFrames {
    start_timestamp_ns: i64,
    last_presentation_timestamp_us: i64,
    timestamp_ns: Vec<i64>,
    presentation_timestamp_us: Vec<i64>,
    keyframe_presentation_timestamp_us: HashSet<i64>,
}

#[pymethods]
impl SegmentFrames {
    #[new]
    fn new(start_timestamp_ns: i64) -> Self {
        Self {
            start_timestamp_ns,
            last_presentation_timestamp_us: -1,
            timestamp_ns: Vec::new(),
            presentation_timestamp_us: Vec::new(),
            keyframe_presentation_timestamp_us: HashSet::new(),
        }
    }

    /// Record a frame and return its presentation time in microseconds from the clip start.
    /// MP4 needs strictly increasing timestamps, so duplicates are nudged forward by 1 microsecond.
    fn add(&mut self, timestamp_ns: i64) -> i64 {
        let presentation_timestamp_us = ((timestamp_ns - self.start_timestamp_ns)
            .div_euclid(NANOSECONDS_PER_MICROSECOND))
        .max(self.last_presentation_timestamp_us + 1);
        self.last_presentation_timestamp_us = presentation_timestamp_us;
        self.timestamp_ns.push(timestamp_ns);
        self.presentation_timestamp_us
            .push(presentation_timestamp_us);
        presentation_timestamp_us
    }

    fn mark_keyframe(&mut self, presentation_timestamp_us: i64) {
        self.keyframe_presentation_timestamp_us
            .insert(presentation_timestamp_us);
    }

    #[getter]
    fn last_timestamp_ns(&self) -> i64 {
        self.timestamp_ns
            .last()
            .copied()
            .unwrap_or(self.start_timestamp_ns)
    }

    #[getter]
    fn timestamp_ns(&self) -> Vec<i64> {
        self.timestamp_ns.clone()
    }

    #[getter]
    fn presentation_timestamp_us(&self) -> Vec<i64> {
        self.presentation_timestamp_us.clone()
    }

    #[getter]
    fn is_keyframe(&self) -> Vec<bool> {
        self.keyframe_flags()
    }

    fn __len__(&self) -> usize {
        self.timestamp_ns.len()
    }

    /// Build this clip's video_frames rows as a pyarrow RecordBatch with the given schema.
    // Mirrors a Python keyword signature
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (schema, session_id, episode_id, camera, segment_id, first_frame_index))]
    fn to_video_frames_batch<'py>(
        &self,
        py: Python<'py>,
        schema: PySchema,
        session_id: &str,
        episode_id: &str,
        camera: &str,
        segment_id: &str,
        first_frame_index: i64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let frame_count = self.timestamp_ns.len();
        let positions = 0..frame_count as i64;
        let columns: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from(vec![session_id; frame_count])),
            Arc::new(StringArray::from(vec![episode_id; frame_count])),
            Arc::new(StringArray::from(vec![camera; frame_count])),
            Arc::new(Int64Array::from_iter_values(
                positions
                    .clone()
                    .map(|position| first_frame_index + position),
            )),
            Arc::new(Int64Array::from(self.timestamp_ns.clone())),
            Arc::new(StringArray::from(vec![segment_id; frame_count])),
            Arc::new(Int64Array::from_iter_values(positions)),
            Arc::new(Int64Array::from(self.presentation_timestamp_us.clone())),
            Arc::new(BooleanArray::from(self.keyframe_flags())),
        ];
        let batch = RecordBatch::try_new(schema.into_inner(), columns)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        PyRecordBatch::new(batch).into_pyarrow(py)
    }
}

impl SegmentFrames {
    fn keyframe_flags(&self) -> Vec<bool> {
        self.presentation_timestamp_us
            .iter()
            .map(|presentation_timestamp_us| {
                self.keyframe_presentation_timestamp_us
                    .contains(presentation_timestamp_us)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_timestamps_are_nudged_forward() {
        let mut frames = SegmentFrames::new(1_000_000);
        assert_eq!(frames.add(1_000_000), 0);
        assert_eq!(frames.add(1_000_000), 1);
        assert_eq!(frames.add(1_100_000), 100);
        assert_eq!(frames.add(1_000_500), 101);
        assert_eq!(frames.last_timestamp_ns(), 1_000_500);
    }

    #[test]
    fn keyframes_are_matched_by_presentation_time() {
        let mut frames = SegmentFrames::new(0);
        frames.add(0);
        frames.add(33_000_000);
        frames.mark_keyframe(0);
        assert_eq!(frames.keyframe_flags(), vec![true, false]);
    }
}
