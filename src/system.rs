//! Host resource detection: system RAM and GPU VRAM.
//!
//! VRAM discovery is best-effort and deliberately dependency-free — we shell
//! out to the vendor tools that ship with the driver rather than linking CUDA
//! or the Windows display APIs.

use std::process::Command;
use std::sync::Mutex;

use serde::Serialize;
use sysinfo::{MemoryRefreshKind, ProcessRefreshKind, ProcessesToUpdate, System};

#[derive(Debug, Clone, Copy, Serialize)]
pub struct MemoryInfo {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub used_bytes: u64,
    /// Resident set size of the orchestrator itself.
    pub orchestrator_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuInfo {
    pub name: String,
    pub vendor: &'static str,
    pub total_vram_bytes: u64,
    /// `None` when the vendor tool reports capacity but not live usage.
    pub free_vram_bytes: Option<u64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SystemSnapshot {
    pub memory: MemoryInfo,
    pub gpus: Vec<GpuInfo>,
    pub cpu_cores: usize,
    pub os: String,
}

static SYS: Mutex<Option<System>> = Mutex::new(None);

pub fn memory() -> MemoryInfo {
    let mut guard = SYS.lock().unwrap_or_else(|e| e.into_inner());
    let sys = guard.get_or_insert_with(System::new);
    sys.refresh_memory_specifics(MemoryRefreshKind::nothing().with_ram());

    let orchestrator_bytes = sysinfo::get_current_pid()
        .ok()
        .map(|pid| {
            sys.refresh_processes_specifics(
                ProcessesToUpdate::Some(&[pid]),
                true,
                ProcessRefreshKind::nothing().with_memory(),
            );
            sys.process(pid).map(|p| p.memory()).unwrap_or(0)
        })
        .unwrap_or(0);

    MemoryInfo {
        total_bytes: sys.total_memory(),
        available_bytes: sys.available_memory(),
        used_bytes: sys.used_memory(),
        orchestrator_bytes,
    }
}

pub fn snapshot() -> SystemSnapshot {
    SystemSnapshot {
        memory: memory(),
        gpus: gpus(),
        cpu_cores: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        os: format!(
            "{} {}",
            System::name().unwrap_or_else(|| std::env::consts::OS.to_string()),
            System::os_version().unwrap_or_default()
        )
        .trim()
        .to_string(),
    }
}

/// Enumerate GPUs, preferring vendor tools that report live free VRAM.
pub fn gpus() -> Vec<GpuInfo> {
    let nvidia = nvidia_gpus();
    if !nvidia.is_empty() {
        return nvidia;
    }
    let amd = amd_gpus();
    if !amd.is_empty() {
        return amd;
    }
    #[cfg(windows)]
    {
        return windows_gpus();
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

/// Free VRAM on the primary GPU, used to size `-ngl`.
pub fn primary_gpu_free_bytes() -> Option<u64> {
    let gpus = gpus();
    let gpu = gpus.first()?;
    // Where live usage is unavailable, assume most of the card is free but stay
    // conservative — a wrong guess here means an out-of-memory load failure.
    gpu.free_vram_bytes
        .or_else(|| Some((gpu.total_vram_bytes as f64 * 0.85) as u64))
}

fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let out = new_command(cmd).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Build a `Command` that never flashes a console window on Windows.
pub fn new_command(program: &str) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

fn nvidia_gpus() -> Vec<GpuInfo> {
    let Some(out) = run(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
    ) else {
        return Vec::new();
    };

    out.lines()
        .filter_map(|line| {
            let mut parts = line.split(',').map(str::trim);
            let name = parts.next()?.to_string();
            let total_mib: u64 = parts.next()?.parse().ok()?;
            let free_mib: u64 = parts.next()?.parse().ok()?;
            Some(GpuInfo {
                name,
                vendor: "nvidia",
                total_vram_bytes: total_mib * 1024 * 1024,
                free_vram_bytes: Some(free_mib * 1024 * 1024),
            })
        })
        .collect()
}

fn amd_gpus() -> Vec<GpuInfo> {
    // `rocm-smi --showmeminfo vram --json` shape varies across releases, so we
    // read the two fields we need defensively.
    let Some(out) = run("rocm-smi", &["--showmeminfo", "vram", "--json"]) else {
        return Vec::new();
    };
    let Ok(json) = serde_json::from_str::<serde_json::Value>(&out) else {
        return Vec::new();
    };
    let Some(cards) = json.as_object() else {
        return Vec::new();
    };

    cards
        .iter()
        .filter_map(|(card, v)| {
            let get = |suffix: &str| -> Option<u64> {
                v.as_object()?
                    .iter()
                    .find(|(k, _)| k.to_ascii_lowercase().ends_with(suffix))
                    .and_then(|(_, val)| val.as_str())
                    .and_then(|s| s.trim().parse().ok())
            };
            let total = get("vram total memory (b)")?;
            let used = get("vram total used memory (b)");
            Some(GpuInfo {
                name: card.clone(),
                vendor: "amd",
                total_vram_bytes: total,
                free_vram_bytes: used.map(|u| total.saturating_sub(u)),
            })
        })
        .collect()
}

/// Fallback for non-NVIDIA/ROCm setups: the driver records the true adapter
/// size in the registry. `Win32_VideoController.AdapterRAM` is a 32-bit field
/// that saturates at 4 GB, so we read `qwMemorySize` instead.
#[cfg(windows)]
fn windows_gpus() -> Vec<GpuInfo> {
    const SCRIPT: &str = r#"
$ErrorActionPreference='SilentlyContinue'
Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' |
  Where-Object { $_.'HardwareInformation.qwMemorySize' -ne $null } |
  ForEach-Object { "$($_.DriverDesc)|$($_.'HardwareInformation.qwMemorySize')" }
"#;
    let Some(out) = run(
        "powershell",
        &["-NoProfile", "-NonInteractive", "-Command", SCRIPT],
    ) else {
        return Vec::new();
    };

    out.lines()
        .filter_map(|line| {
            let (name, size) = line.trim().split_once('|')?;
            let total: u64 = size.trim().parse().ok()?;
            if total == 0 {
                return None;
            }
            let lower = name.to_ascii_lowercase();
            let vendor = if lower.contains("nvidia") {
                "nvidia"
            } else if lower.contains("amd") || lower.contains("radeon") {
                "amd"
            } else if lower.contains("intel") {
                "intel"
            } else {
                "unknown"
            };
            Some(GpuInfo {
                name: name.trim().to_string(),
                vendor,
                total_vram_bytes: total,
                free_vram_bytes: None,
            })
        })
        .collect()
}

/// Human-readable byte size, e.g. `4.36 GB`.
pub fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.2} {}", UNITS[unit])
    }
}
