//! Python arrays to Rust.

use numpy::PyReadonlyArray1;

/// The array's values in an owned buffer, whatever its stride, so the GIL can be released while the crate reads it.
pub fn owned(array: PyReadonlyArray1<'_, f64>) -> Vec<f64> {
    array.as_array().to_vec()
}
