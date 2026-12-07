//! Python arrays to Rust.

use numpy::{PyArray1, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::prelude::*;

/// The array's values in an owned buffer, so the GIL can be released while the crate reads it.
///
/// rust-numpy reads an array through strides counted in whole elements, so an array numpy does not flag as aligned
/// would be read wrong: a field of a packed record array (`[("t", "<i4"), ("close", "<f8")]`, a byte stride of 12)
/// gave other numbers, and an unaligned start is no valid Rust slice. numpy copies such an array first. The stride is
/// checked too: numpy aligns a float64 to 8 bytes on every platform with a wheel, but to 4 on 32-bit x86, where a
/// 12-byte stride would pass as aligned.
///
/// The copy takes no borrow: rust-numpy's borrow checking locks one process-wide table twice per input, which made
/// four threads on 3.14t run a short call slower than one thread did.
pub fn owned(array: &Bound<'_, PyArray1<f64>>) -> PyResult<Vec<f64>> {
    let copy;
    let array = if array.is_aligned() && array.strides().iter().all(|stride| stride % 8 == 0) {
        array
    } else {
        #[cfg(feature = "testkit")]
        COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        copy = array.call_method0("copy")?.cast_into::<PyArray1<f64>>()?;
        &copy
    };
    if let Ok(values) = array.to_vec() {
        return Ok(values); // contiguous
    }
    // A strided view, in one copy: its owned array is in standard layout, or reversed for a reversed contiguous view.
    let owned = array.to_owned_array();
    let reversed = owned.strides()[0] < 0;
    let mut values = owned.into_raw_vec_and_offset().0;
    if reversed {
        values.reverse();
    }
    Ok(values)
}

/// How many inputs numpy has copied first, for the tests to check which layouts take the copy.
#[cfg(feature = "testkit")]
pub static COPIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
