use std::sync::Arc;

use arrow_array::{ArrayRef, Float64Array, Int64Array, ListArray, RecordBatch, StringArray};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType, Field};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_arrow::{PyRecordBatch, PySchema};

/// One row of values per timestamp, flattened.
struct ValueRows {
    flat: Vec<f64>,
    lengths: Vec<usize>,
}

impl ValueRows {
    fn extract(values: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(matrix) = values.extract::<PyReadonlyArray2<f64>>() {
            let matrix = matrix.as_array();
            let (num_rows, width) = matrix.dim();
            return Ok(Self {
                flat: matrix.iter().copied().collect(),
                lengths: vec![width; num_rows],
            });
        }
        if let Ok(column) = values.extract::<PyReadonlyArray1<f64>>() {
            let column = column.as_array();
            return Ok(Self {
                flat: column.iter().copied().collect(),
                lengths: vec![1; column.len()],
            });
        }
        let rows: Vec<Vec<f64>> = values.extract()?;
        Ok(Self {
            lengths: rows.iter().map(Vec::len).collect(),
            flat: rows.into_iter().flatten().collect(),
        })
    }

    fn into_list_array(self) -> ListArray {
        ListArray::new(
            Arc::new(Field::new_list_field(DataType::Float64, true)),
            OffsetBuffer::from_lengths(self.lengths),
            Arc::new(Float64Array::from(self.flat)),
            None,
        )
    }
}

/// Build one signal's timeseries rows as a pyarrow RecordBatch with the given schema.
///
/// `values` is a float64 matrix (one row per timestamp), a float64 vector, or a list of rows
/// that may differ in length.
// Mirrors a Python keyword signature
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (schema, session_id, episode_id, signal, timestamp_ns, values, source_frame_index=None))]
pub fn build_timeseries_batch<'py>(
    py: Python<'py>,
    schema: PySchema,
    session_id: &str,
    episode_id: &str,
    signal: &str,
    timestamp_ns: PyReadonlyArray1<'py, i64>,
    values: &Bound<'py, PyAny>,
    source_frame_index: Option<PyReadonlyArray1<'py, i64>>,
) -> PyResult<Bound<'py, PyAny>> {
    let timestamps = timestamp_ns.as_array().to_vec();
    let num_rows = timestamps.len();
    let rows = ValueRows::extract(values)?;
    if rows.lengths.len() != num_rows {
        return Err(PyValueError::new_err(format!(
            "Signal {signal:?} has {num_rows} timestamps but {} value rows",
            rows.lengths.len()
        )));
    }
    let frame_index_array = match source_frame_index {
        Some(source_frame_index) => {
            let source_frame_index = source_frame_index.as_array().to_vec();
            if source_frame_index.len() != num_rows {
                return Err(PyValueError::new_err(format!(
                    "Signal {signal:?} has {num_rows} timestamps but {} source frame indexes",
                    source_frame_index.len()
                )));
            }
            Int64Array::from(source_frame_index)
        }
        None => Int64Array::new_null(num_rows),
    };
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(vec![session_id; num_rows])),
        Arc::new(StringArray::from(vec![episode_id; num_rows])),
        Arc::new(StringArray::from(vec![signal; num_rows])),
        Arc::new(Int64Array::from(timestamps)),
        Arc::new(frame_index_array),
        Arc::new(rows.into_list_array()),
    ];
    let batch = RecordBatch::try_new(schema.into_inner(), columns)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    PyRecordBatch::new(batch).into_pyarrow(py)
}
