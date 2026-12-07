//! fnquant's native module: TA-Lib's official Rust crate (`ta-lib`) behind `PyO3`.
//!
//! **A panic is an `Exception`.** `PyO3` raises a Rust panic as `PanicException`, a `BaseException`, which
//! `except Exception` does not catch. Every export runs its body under [`guarded`], which raises `KernelPanic`
//! (a `RuntimeError`) instead. `_panic` exists to test the path.

use std::panic::{AssertUnwindSafe, catch_unwind};

use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyTuple;
use ta_lib::RetCode;

mod call;
mod convert;
mod generated;
#[cfg(feature = "testkit")]
mod generated_testkit;
mod settings;
mod stream;
#[cfg(feature = "testkit")]
mod testkit;

/// `body()`, with a panic raised as `fnquant.KernelPanic` rather than `PyO3`'s `PanicException`.
fn guarded<T>(body: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    catch_unwind(AssertUnwindSafe(body)).unwrap_or_else(|payload| {
        let message = payload
            .downcast_ref::<&str>()
            .map(|text| (*text).to_owned())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "the native module panicked".to_owned());
        Err(Python::attach(|py| {
            python_exception(py, "KernelPanic", &[message])
        }))
    })
}

/// A new `fnquant._errors.<name>` built from string `args`, as an exception ready to raise. The module is imported
/// once; if it cannot be, that `ImportError` is what the caller sees.
fn python_exception(py: Python<'_>, name: &str, args: &[String]) -> PyErr {
    static MODULE: PyOnceLock<Py<PyModule>> = PyOnceLock::new();
    let built = MODULE
        .get_or_try_init(py, || py.import("fnquant._errors").map(Bound::unbind))
        .and_then(|module| {
            module
                .bind(py)
                .getattr(name)?
                .call1(PyTuple::new(py, args)?)
        });
    match built {
        Ok(exception) => PyErr::from_value(exception),
        Err(err) => err,
    }
}

/// `fnquant.TALibError` for a call TA-Lib refused: `function`, the name of `code`, and `message`.
fn talib_error(py: Python<'_>, function: &str, code: RetCode, message: String) -> PyErr {
    python_exception(
        py,
        "TALibError",
        &[message, function.to_owned(), format!("{code:?}")],
    )
}

/// Test hook: a panic, to be raised as `KernelPanic`.
#[pyfunction]
#[pyo3(name = "_panic")]
fn panic_hook() -> PyResult<()> {
    guarded(|| panic!("test panic"))
}

/// Test hook: the error a rejected TA-Lib call raises.
#[pyfunction]
#[pyo3(name = "_bad_param")]
fn bad_param_hook(py: Python<'_>) -> PyResult<()> {
    guarded(|| {
        Err(talib_error(
            py,
            "TEST",
            RetCode::BadParam,
            "bad parameter".to_owned(),
        ))
    })
}

#[pymodule(gil_used = false)]
#[pyo3(name = "_native")]
fn native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(panic_hook, m)?)?;
    m.add_function(wrap_pyfunction!(bad_param_hook, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?; // the wheel's version: maturin takes it from Cargo.toml
    generated::register(m)?;
    #[cfg(feature = "testkit")]
    testkit::register(m)?;
    Ok(())
}
