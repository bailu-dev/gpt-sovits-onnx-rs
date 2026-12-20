use gpt_sovits_onnx_rs::GSVError;
use ort::environment::Environment;
use std::path::Path;
use std::sync::{Arc, OnceLock};

pub fn init(library: &Path) -> Result<(), GSVError> {
    static PROCESS_ORT: OnceLock<Arc<Environment>> = OnceLock::new();
    if PROCESS_ORT.get().is_some() {
        return Ok(());
    }
    let ort = ort::init_from(library).map_err(|error| {
        GSVError::from(format!("Load Android ORT {}: {error}", library.display()))
    })?;
    #[cfg(feature = "shared-ort-pool")]
    let ort = ort.with_global_thread_pool(
        ort::environment::GlobalThreadPoolOptions::default()
            .with_intra_threads(4)?
            .with_inter_threads(1)?
            .with_spin_control(false)?,
    );
    ort.commit();
    // The Android dynamic runtime can destroy its C++ mutex before ort's
    // process-exit hook. Keep the environment alive until OS cleanup.
    let _ = PROCESS_ORT.set(Environment::current()?);
    Ok(())
}
