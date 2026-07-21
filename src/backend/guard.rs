//! Making sure `llama-server` can never outlive the orchestrator.
//!
//! `kill_on_drop` handles the graceful cases, but it cannot help if llamux is
//! force-killed or crashes — the child survives, keeps several GB of VRAM and
//! the model file mapped, and goes on answering on the backend port. A later
//! llamux then health-checks that stranger and believes its own spawn
//! succeeded.
//!
//! On Windows a job object with `KILL_ON_JOB_CLOSE` fixes this at the OS
//! level: when our process handle closes, for any reason, the kernel
//! terminates every process in the job.

/// Put `child` in a kill-on-close job object. Idempotent, and a no-op on
/// platforms without an equivalent primitive.
#[cfg(windows)]
pub fn tie_to_parent(child: &tokio::process::Child) -> anyhow::Result<()> {
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JobObjectExtendedLimitInformation,
        SetInformationJobObject,
    };

    /// The job handle must stay open for the lifetime of the process: closing
    /// it is precisely what kills the children.
    struct Job(HANDLE);
    // Safe: a job handle is just a kernel handle, valid from any thread.
    unsafe impl Send for Job {}
    unsafe impl Sync for Job {}

    static JOB: OnceLock<Option<Job>> = OnceLock::new();

    let job = JOB.get_or_init(|| {
        // Safe: creating an anonymous job object and setting a documented
        // limit on it. Both calls are checked below.
        unsafe {
            let handle = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if handle.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                handle,
                JobObjectExtendedLimitInformation,
                std::ptr::addr_of!(info).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 { None } else { Some(Job(handle)) }
        }
    });

    let Some(job) = job else {
        // Not fatal: we simply fall back to `kill_on_drop` semantics.
        tracing::warn!("could not create a job object; llama-server may outlive a crash");
        return Ok(());
    };

    let Some(handle) = child.raw_handle() else {
        return Ok(()); // Already exited.
    };

    // Safe: both handles are valid and owned by this process.
    let assigned = unsafe { AssignProcessToJobObject(job.0, handle as HANDLE) };
    if assigned == 0 {
        tracing::warn!(
            "could not assign llama-server to the job object: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn tie_to_parent(_child: &tokio::process::Child) -> anyhow::Result<()> {
    // `kill_on_drop` plus the explicit shutdown path covers the normal cases.
    // A POSIX equivalent would be prctl(PR_SET_PDEATHSIG) in a pre_exec hook.
    Ok(())
}

/// Fail early if something is already listening on the backend port.
///
/// Without this, a leftover `llama-server` answers our health check and we
/// report a successful load while serving a different model entirely.
pub async fn ensure_port_free(host: &str, port: u16) -> anyhow::Result<()> {
    match tokio::net::TcpListener::bind((host, port)).await {
        // Binding proves it is free; dropping the listener releases it again.
        Ok(listener) => {
            drop(listener);
            Ok(())
        }
        Err(err) => Err(anyhow::anyhow!(
            "backend port {host}:{port} is already in use ({err}).\n\
             A previous llama-server may still be running — stop it, or set a \
             different `backend.port` in the config."
        )),
    }
}
