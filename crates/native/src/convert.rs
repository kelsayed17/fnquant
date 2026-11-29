//! Python arrays to Rust.

use numpy::{PyArray1, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;

/// The array's values in an owned buffer, so the GIL can be released while the crate reads it.
///
/// rust-numpy reads an array through strides counted in whole elements, so an array numpy does not flag as aligned
/// would be read wrong: a field of a packed record array (`[("t", "<i4"), ("close", "<f8")]`, a byte stride of 12)
/// gave other numbers, and an unaligned start is no valid Rust slice. numpy copies such an array first.
///
/// The copy takes no borrow: rust-numpy's borrow checking locks one process-wide table twice per input, which made
/// four threads on 3.14t run a short call slower than one thread did.
pub fn owned(array: &Bound<'_, PyArray1<f64>>) -> PyResult<Vec<f64>> {
    let copy;
    let array = if array.is_aligned() {
        array
    } else {
        copy = array.call_method0("copy")?.cast_into::<PyArray1<f64>>()?;
        &copy
    };
    // A contiguous array is one copy; a strided one is read in its order, through an owned array.
    Ok(array
        .to_vec()
        .unwrap_or_else(|_| array.to_owned_array().to_vec()))
}
