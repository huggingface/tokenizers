use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::inspect::PyStaticExpr;
use pyo3::prelude::*;
use pyo3::types::PyBool;
use pyo3::{Borrowed, FromPyObject};

/// A positive thread count (`>= 1`), rejecting `bool` so `True`/`False` are not silently
/// accepted as `1`/`0`.
pub(crate) struct MaxThreads(usize);

impl FromPyObject<'_, '_> for MaxThreads {
    type Error = PyErr;

    const INPUT_TYPE: PyStaticExpr = <usize as FromPyObject<'static, 'static>>::INPUT_TYPE;

    fn extract(ob: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        if ob.is_instance_of::<PyBool>() {
            return Err(PyTypeError::new_err("max_threads must be an int or None"));
        }
        let value = ob.extract::<isize>()?;
        if value < 1 {
            return Err(PyValueError::new_err(
                "max_threads must be at least 1, or None to restore the default",
            ));
        }
        Ok(Self(value as usize))
    }
}

/// Returns the maximum number of threads a single encode call uses, the calling thread included.
///
/// `1` means serial encoding. Defaults to `RAYON_NUM_THREADS` if set, else the number of available CPU cores, or the value set
/// with `set_max_threads`.
///
/// A child process forked after the worker pool has already been created encodes serially
/// regardless of this setting.
///
/// Returns:
///     int
#[pyfunction]
pub(crate) fn get_max_threads() -> usize {
    tk::parallelism::max_threads()
}

/// Sets the maximum number of threads a single encode call uses, for the whole process.
///
/// The count includes the calling thread, so `1` disables the worker pool and encodes serially.
/// Pass `None` to restore the default (`RAYON_NUM_THREADS` if set, else every available CPU core).
///
/// Args:
///     max_threads: int or None
///         Maximum number of threads (`>= 1`), or `None` to restore the default.
#[pyfunction]
pub(crate) fn set_max_threads(max_threads: Option<MaxThreads>) {
    tk::parallelism::set_max_threads(max_threads.map_or(0, |n| n.0));
}
