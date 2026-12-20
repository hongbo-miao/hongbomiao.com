//! Native core of recording-lance: image decoding, frame bookkeeping and Arrow batch building.
//!
//! The Python package keeps the public API and the table schemas; this module does the per-pixel
//! and per-row work.

mod batches;
mod images;
mod video;

use pyo3::prelude::*;

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(images::decode_encoded_image, module)?)?;
    module.add_function(wrap_pyfunction!(images::raw_image_to_rgb, module)?)?;
    module.add_function(wrap_pyfunction!(video::pad_to_even, module)?)?;
    module.add_class::<video::SegmentFrames>()?;
    module.add_function(wrap_pyfunction!(batches::build_timeseries_batch, module)?)?;
    Ok(())
}
