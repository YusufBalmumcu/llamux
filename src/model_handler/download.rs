//! Streaming GGUF downloads from HuggingFace, with resume and live progress.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use serde::Serialize;
use tokio::io::AsyncWriteExt;

/// A pull request, either resolved from the catalog or given directly.
#[derive(Debug, Clone)]
pub struct PullSpec {
    pub repo: String,
    pub file: String,
}

impl PullSpec {
    pub fn url(&self) -> String {
        format!(
            "https://huggingface.co/{}/resolve/main/{}?download=true",
            self.repo, self.file
        )
    }

    pub fn source(&self) -> String {
        format!("{}/{}", self.repo, self.file)
    }
}

/// Resolve a user-supplied reference into a concrete repo + file.
///
/// Accepts a catalog id (`qwen2.5-7b-instruct`) or a HuggingFace repo
/// (`bartowski/Some-Model-GGUF`) with an explicit `--file`.
pub fn resolve_spec(reference: &str, file: Option<&str>) -> Result<PullSpec> {
    if let Some(entry) = super::catalog::find(reference) {
        return Ok(PullSpec {
            repo: entry.repo.to_string(),
            file: file.unwrap_or(entry.file).to_string(),
        });
    }

    if reference.contains('/') {
        let Some(file) = file else {
            bail!(
                "'{reference}' looks like a HuggingFace repo — pass the GGUF filename with --file"
            );
        };
        return Ok(PullSpec {
            repo: reference.to_string(),
            file: file.to_string(),
        });
    }

    let hints = super::catalog::suggestions(reference);
    if hints.is_empty() {
        bail!("unknown model '{reference}'; run `llamux catalog` to see available names");
    }
    bail!("unknown model '{reference}'; did you mean: {}", hints.join(", "));
}

#[derive(Debug, Clone, Serialize)]
pub struct DownloadProgress {
    pub id: String,
    pub repo: String,
    pub file: String,
    pub downloaded_bytes: u64,
    /// `None` when the server does not send `Content-Length`.
    pub total_bytes: Option<u64>,
    pub bytes_per_sec: f64,
    pub status: DownloadStatus,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DownloadStatus {
    Starting,
    Downloading,
    Complete,
    Failed,
}

/// Shared progress table read by `GET /models/pull/status` and the web UI.
#[derive(Debug, Clone, Default)]
pub struct Downloads(Arc<RwLock<HashMap<String, DownloadProgress>>>);

impl Downloads {
    pub fn list(&self) -> Vec<DownloadProgress> {
        self.0.read().map(|m| m.values().cloned().collect()).unwrap_or_default()
    }

    pub fn get(&self, id: &str) -> Option<DownloadProgress> {
        self.0.read().ok()?.get(id).cloned()
    }

    /// True if this file already has an in-flight download.
    pub fn is_active(&self, id: &str) -> bool {
        self.get(id).is_some_and(|p| {
            matches!(p.status, DownloadStatus::Starting | DownloadStatus::Downloading)
        })
    }

    fn set(&self, progress: DownloadProgress) {
        if let Ok(mut map) = self.0.write() {
            map.insert(progress.id.clone(), progress);
        }
    }

    fn update(&self, id: &str, f: impl FnOnce(&mut DownloadProgress)) {
        if let Ok(mut map) = self.0.write()
            && let Some(p) = map.get_mut(id)
        {
            f(p);
        }
    }
}

/// Download `spec` into `models_dir`, resuming a partial `.part` file if one
/// exists. Progress is published to `downloads` under the target filename.
pub async fn fetch(
    client: &reqwest::Client,
    spec: &PullSpec,
    models_dir: &Path,
    downloads: &Downloads,
    mut on_chunk: impl FnMut(u64, Option<u64>),
) -> Result<PathBuf> {
    let id = spec.file.clone();
    let dest = models_dir.join(&spec.file);
    let part = models_dir.join(format!("{}.part", spec.file));

    if dest.exists() {
        return Ok(dest);
    }
    tokio::fs::create_dir_all(models_dir).await?;

    downloads.set(DownloadProgress {
        id: id.clone(),
        repo: spec.repo.clone(),
        file: spec.file.clone(),
        downloaded_bytes: 0,
        total_bytes: None,
        bytes_per_sec: 0.0,
        status: DownloadStatus::Starting,
        error: None,
    });

    let result = fetch_inner(client, spec, &dest, &part, downloads, &id, &mut on_chunk).await;

    match &result {
        Ok(_) => downloads.update(&id, |p| p.status = DownloadStatus::Complete),
        Err(err) => {
            let msg = format!("{err:#}");
            downloads.update(&id, |p| {
                p.status = DownloadStatus::Failed;
                p.error = Some(msg);
            });
        }
    }
    result
}

async fn fetch_inner(
    client: &reqwest::Client,
    spec: &PullSpec,
    dest: &Path,
    part: &Path,
    downloads: &Downloads,
    id: &str,
    on_chunk: &mut impl FnMut(u64, Option<u64>),
) -> Result<PathBuf> {
    // Resume from whatever we already have.
    let resume_from = tokio::fs::metadata(part).await.map(|m| m.len()).unwrap_or(0);

    let mut req = client.get(spec.url());
    if resume_from > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={resume_from}-"));
    }

    let resp = req.send().await.with_context(|| format!("requesting {}", spec.url()))?;
    let status = resp.status();
    if status == reqwest::StatusCode::NOT_FOUND {
        bail!(
            "{} not found in {} — check the filename on huggingface.co/{}/tree/main",
            spec.file,
            spec.repo,
            spec.repo
        );
    }
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        bail!("{} is gated; accept the licence on huggingface.co/{}", spec.repo, spec.repo);
    }
    if !status.is_success() {
        bail!("download failed with HTTP {status}");
    }

    // A 200 to a ranged request means the server ignored the range: start over.
    let appending = resume_from > 0 && status == reqwest::StatusCode::PARTIAL_CONTENT;
    let already = if appending { resume_from } else { 0 };
    let total = resp.content_length().map(|len| len + already);

    downloads.update(id, |p| {
        p.status = DownloadStatus::Downloading;
        p.downloaded_bytes = already;
        p.total_bytes = total;
    });

    let mut file = tokio::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(appending)
        .truncate(!appending)
        .open(part)
        .await
        .with_context(|| format!("opening {}", part.display()))?;

    let mut downloaded = already;
    let mut stream = resp.bytes_stream();
    let started = Instant::now();
    let mut last_report = Instant::now();

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.context("network error mid-download")?;
        file.write_all(&chunk).await?;
        downloaded += chunk.len() as u64;

        // Throttle progress publishing; the UI polls a few times a second.
        if last_report.elapsed().as_millis() >= 200 {
            last_report = Instant::now();
            let rate = (downloaded - already) as f64 / started.elapsed().as_secs_f64().max(0.001);
            downloads.update(id, |p| {
                p.downloaded_bytes = downloaded;
                p.bytes_per_sec = rate;
            });
            on_chunk(downloaded, total);
        }
    }

    file.flush().await?;
    drop(file);

    downloads.update(id, |p| p.downloaded_bytes = downloaded);
    on_chunk(downloaded, total);

    if let Some(total) = total
        && downloaded < total
    {
        bail!("download truncated at {downloaded} of {total} bytes; re-run to resume");
    }

    tokio::fs::rename(part, dest)
        .await
        .with_context(|| format!("moving {} into place", part.display()))?;
    Ok(dest.to_path_buf())
}
