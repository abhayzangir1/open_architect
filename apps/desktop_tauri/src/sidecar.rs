//! Sidecar Process Lifecycle, Windows Security Hardening & Approved File I/O for Agentic AEC Studio.

use serde::Serialize;
use std::collections::{HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;
use tauri::{AppHandle, Manager};

#[cfg(windows)]
use std::os::windows::io::AsRawHandle;
#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(unix)]
use std::os::unix::process::CommandExt;

/// Hardens Windows DLL search path against DLL hijacking before loading WebView2 / sidecars.
#[cfg(windows)]
pub fn harden_windows_dll_search_path() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{
        SetDefaultDllDirectories, LOAD_LIBRARY_SEARCH_SYSTEM32, LOAD_LIBRARY_SEARCH_USER_DIRS,
    };
    let ok = unsafe {
        SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_SYSTEM32 | LOAD_LIBRARY_SEARCH_USER_DIRS)
    };
    ok != 0
}

#[cfg(not(windows))]
pub fn harden_windows_dll_search_path() -> bool {
    true
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendStatus {
    pub ready: bool,
    pub base_url: String,
    pub token: String,
    pub workspace_dir: String,
    pub data_dir: String,
    pub logs_dir: String,
    pub pid: Option<u32>,
    pub mode: String,
    pub error: Option<String>,
}

#[cfg(windows)]
struct JobObjectGuard {
    handle: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(windows)]
unsafe impl Send for JobObjectGuard {}
#[cfg(windows)]
unsafe impl Sync for JobObjectGuard {}

#[cfg(windows)]
impl Drop for JobObjectGuard {
    fn drop(&mut self) {
        if !self.handle.is_null()
            && self.handle != windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE
        {
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(self.handle);
            }
        }
    }
}

#[cfg(windows)]
fn attach_job_object(child: &Child) -> Option<JobObjectGuard> {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() || job == INVALID_HANDLE_VALUE {
            return None;
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok_set = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const std::ffi::c_void,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        if ok_set == 0 {
            windows_sys::Win32::Foundation::CloseHandle(job);
            return None;
        }
        let proc_handle = child.as_raw_handle() as windows_sys::Win32::Foundation::HANDLE;
        if AssignProcessToJobObject(job, proc_handle) == 0 {
            windows_sys::Win32::Foundation::CloseHandle(job);
            return None;
        }
        Some(JobObjectGuard { handle: job })
    }
}

pub struct SidecarRuntime {
    pub child: Option<Child>,
    pub base_url: String,
    pub port: u16,
    pub token: String,
    pub workspace_dir: PathBuf,
    pub data_dir: PathBuf,
    pub logs_dir: PathBuf,
    pub pid: Option<u32>,
    pub mode: String,
    pub error: Option<String>,
    #[cfg(windows)]
    _job: Option<JobObjectGuard>,
}

impl SidecarRuntime {
    pub fn to_status(&self) -> BackendStatus {
        BackendStatus {
            ready: self.error.is_none() && self.port > 0,
            base_url: self.base_url.clone(),
            token: self.token.clone(),
            workspace_dir: self.workspace_dir.to_string_lossy().to_string(),
            data_dir: self.data_dir.to_string_lossy().to_string(),
            logs_dir: self.logs_dir.to_string_lossy().to_string(),
            pid: self.pid,
            mode: self.mode.clone(),
            error: self.error.clone(),
        }
    }

    pub fn shutdown(&mut self) {
        if self.port > 0 && !self.token.is_empty() {
            let addr: SocketAddr = format!("127.0.0.1:{}", self.port)
                .parse()
                .unwrap_or_else(|_| ([127, 0, 0, 1], self.port).into());
            if let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(300)) {
                let req = format!(
                    "POST /api/internal/shutdown HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-Architect-Token: {}\r\nAuthorization: Bearer {}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    self.port, self.token, self.token
                );
                let _ = stream.write_all(req.as_bytes());
                let _ = stream.flush();
            }
        }

        if let Some(mut child) = self.child.take() {
            for _ in 0..8 {
                if let Ok(Some(_)) = child.try_wait() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            #[cfg(unix)]
            {
                let pid = child.id() as libc::pid_t;
                if pid > 0 {
                    unsafe {
                        libc::kill(-pid, libc::SIGTERM);
                    }
                    std::thread::sleep(Duration::from_millis(200));
                    unsafe {
                        libc::kill(-pid, libc::SIGKILL);
                    }
                }
            }
            let _ = child.kill();
            let _ = child.wait();
        }
        #[cfg(windows)]
        {
            self._job = None;
        }
        self.port = 0;
        self.pid = None;
    }
}

impl Drop for SidecarRuntime {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Generates a 256-bit CSPRNG hex bearer token for localhost IPC authentication.
pub fn generate_session_token() -> String {
    let mut buf = [0u8; 32];
    if getrandom::getrandom(&mut buf).is_err() {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(1);
        for (i, b) in buf.iter_mut().enumerate() {
            *b = ((now >> ((i % 16) * 4)) as u8) ^ (std::process::id() as u8).wrapping_add(i as u8);
        }
    }
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

#[allow(dead_code)]
pub fn verify_session_ipc_token(expected: &str, provided: &str) -> bool {
    if expected.len() != provided.len() || expected.is_empty() {
        return false;
    }
    let mut diff: u8 = 0;
    for (a, b) in expected.bytes().zip(provided.bytes()) {
        diff |= a ^ b;
    }
    diff == 0
}

pub fn parse_ready_line(line: &str) -> Option<(u16, u32)> {
    let trimmed = line.trim();
    let json_part = trimmed.strip_prefix("AEC_READY:")?;
    let val: serde_json::Value = serde_json::from_str(json_part).ok()?;
    let port = val.get("port")?.as_u64()? as u16;
    let pid = val.get("pid").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
    if port == 0 {
        return None;
    }
    Some((port, pid))
}

struct LaunchSpec {
    program: PathBuf,
    args: Vec<String>,
    cwd: PathBuf,
    packs_dir: Option<PathBuf>,
    mode: String,
}

fn serve_args(ws_dir: &Path) -> Vec<String> {
    vec![
        "serve".into(),
        "--workspace".into(),
        ws_dir.to_string_lossy().to_string(),
        "--transport".into(),
        "streamable-http".into(),
        "--port".into(),
        "0".into(),
    ]
}

fn resolve_launch_spec(app: &AppHandle, ws_dir: &Path) -> Result<LaunchSpec, String> {
    if let Ok(env_p) = std::env::var("AEC_CLI_EXE") {
        let p = PathBuf::from(env_p);
        if p.exists() {
            let cwd = p
                .parent()
                .map(|d| d.to_path_buf())
                .unwrap_or_else(|| ws_dir.to_path_buf());
            return Ok(LaunchSpec {
                program: p,
                args: serve_args(ws_dir),
                cwd,
                packs_dir: None,
                mode: "env_override".into(),
            });
        }
    }

    let exe_name = if cfg!(windows) {
        "aec_sidecar.exe"
    } else {
        "aec_sidecar"
    };

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cur_exe) = std::env::current_exe() {
        if let Some(exe_dir) = cur_exe.parent() {
            candidates.push(exe_dir.join("aec_sidecar").join(exe_name));
            candidates.push(exe_dir.join("resources").join("aec_sidecar").join(exe_name));
        }
    }
    if let Ok(res_dir) = app.path().resource_dir() {
        candidates.push(res_dir.join("aec_sidecar").join(exe_name));
        candidates.push(res_dir.join("resources").join("aec_sidecar").join(exe_name));
    }

    for bundled_exe in candidates {
        if bundled_exe.exists() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if let Ok(meta) = std::fs::metadata(&bundled_exe) {
                    let mut perms = meta.permissions();
                    if perms.mode() & 0o111 == 0 {
                        perms.set_mode(perms.mode() | 0o755);
                        let _ = std::fs::set_permissions(&bundled_exe, perms);
                    }
                }
            }
            let base_dir = bundled_exe
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf();
            let packs_in_internal = base_dir.join("_internal").join("packs");
            let packs_beside = base_dir.join("packs");
            let res_packs = app
                .path()
                .resource_dir()
                .map(|r| r.join("packs"))
                .unwrap_or_else(|_| base_dir.join("packs"));
            let packs_dir = if packs_in_internal.exists() {
                Some(packs_in_internal)
            } else if packs_beside.exists() {
                Some(packs_beside)
            } else if res_packs.exists() {
                Some(res_packs)
            } else {
                None
            };
            return Ok(LaunchSpec {
                program: bundled_exe,
                args: serve_args(ws_dir),
                cwd: base_dir,
                packs_dir,
                mode: "frozen_sidecar".into(),
            });
        }
    }

    #[cfg(debug_assertions)]
    {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        if let Some(repo_root) = manifest_dir.parent().and_then(|p| p.parent()) {
            let packs_dir = repo_root.join("packs");
            let packs_opt = if packs_dir.exists() {
                Some(packs_dir)
            } else {
                None
            };
            let venv_aec = if cfg!(windows) {
                repo_root.join(".venv").join("Scripts").join("aec.exe")
            } else {
                repo_root.join(".venv").join("bin").join("aec")
            };
            if venv_aec.exists() {
                return Ok(LaunchSpec {
                    program: venv_aec,
                    args: serve_args(ws_dir),
                    cwd: repo_root.to_path_buf(),
                    packs_dir: packs_opt,
                    mode: "dev_venv".into(),
                });
            }
            let venv_python = if cfg!(windows) {
                repo_root.join(".venv").join("Scripts").join("python.exe")
            } else {
                repo_root.join(".venv").join("bin").join("python")
            };
            if venv_python.exists() {
                let mut args = vec!["-m".into(), "aec_cli.main".into()];
                args.extend(serve_args(ws_dir));
                return Ok(LaunchSpec {
                    program: venv_python,
                    args,
                    cwd: repo_root.to_path_buf(),
                    packs_dir: packs_opt,
                    mode: "dev_venv_python".into(),
                });
            }
        }
    }

    Err("Bundled aec_sidecar executable was not found in application resources.".to_string())
}

fn append_log_line(log_writer: &Arc<Mutex<Option<BufWriter<File>>>>, stream_tag: &str, line: &str) {
    if let Ok(mut guard) = log_writer.lock() {
        if let Some(ref mut w) = *guard {
            let _ = writeln!(w, "[{stream_tag}] {line}");
            let _ = w.flush();
        }
    }
}

pub fn spawn_sidecar(app: &AppHandle) -> SidecarRuntime {
    let data_dir = app
        .path()
        .app_local_data_dir()
        .unwrap_or_else(|_| std::env::temp_dir().join("agentic_aec_studio"));
    let ws_dir = data_dir.join("workspace");
    let logs_dir = data_dir.join("logs");
    let _ = std::fs::create_dir_all(&data_dir);
    let _ = std::fs::create_dir_all(&ws_dir);
    let _ = std::fs::create_dir_all(&logs_dir);

    let log_path = logs_dir.join("sidecar.log");
    let log_file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&log_path)
        .ok()
        .map(BufWriter::new);
    let log_writer = Arc::new(Mutex::new(log_file));

    let spec = match resolve_launch_spec(app, &ws_dir) {
        Ok(s) => s,
        Err(e) => {
            append_log_line(&log_writer, "host", &e);
            return SidecarRuntime {
                child: None,
                base_url: String::new(),
                port: 0,
                token: String::new(),
                workspace_dir: ws_dir,
                data_dir,
                logs_dir,
                pid: None,
                mode: "error".into(),
                error: Some(e),
                #[cfg(windows)]
                _job: None,
            };
        }
    };

    append_log_line(
        &log_writer,
        "host",
        &format!(
            "Launching sidecar mode={} exe={}",
            spec.mode,
            spec.program.display()
        ),
    );

    let token = generate_session_token();
    let mut cmd = Command::new(&spec.program);
    cmd.args(&spec.args)
        .current_dir(&spec.cwd)
        .env("AEC_IPC_TOKEN", &token)
        .env("AEC_STUDIO_WORKSPACE", &ws_dir)
        .env("PYTHONUNBUFFERED", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    if let Some(ref packs) = spec.packs_dir {
        cmd.env("AEC_PACKS_DIR", packs);
    }

    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    #[cfg(unix)]
    unsafe {
        cmd.pre_exec(|| {
            libc::setpgid(0, 0);
            Ok(())
        });
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            let msg = format!("Failed to launch sidecar process '{}': {e}", spec.program.display());
            append_log_line(&log_writer, "host", &msg);
            return SidecarRuntime {
                child: None,
                base_url: String::new(),
                port: 0,
                token: String::new(),
                workspace_dir: ws_dir,
                data_dir,
                logs_dir,
                pid: None,
                mode: spec.mode,
                error: Some(msg),
                #[cfg(windows)]
                _job: None,
            };
        }
    };

    #[cfg(windows)]
    let job_guard = attach_job_object(&child);

    let stderr_tail = Arc::new(Mutex::new(VecDeque::<String>::with_capacity(32)));
    if let Some(stderr) = child.stderr.take() {
        let tail_ref = Arc::clone(&stderr_tail);
        let lw_err = Arc::clone(&log_writer);
        std::thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                append_log_line(&lw_err, "stderr", &line);
                if let Ok(mut q) = tail_ref.lock() {
                    if q.len() >= 32 {
                        q.pop_front();
                    }
                    q.push_back(line);
                }
            }
        });
    }

    let (tx, rx) = mpsc::channel::<Result<(u16, u32), String>>();
    if let Some(stdout) = child.stdout.take() {
        let lw_out = Arc::clone(&log_writer);
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            let mut signaled = false;
            for line in reader.lines().map_while(Result::ok) {
                append_log_line(&lw_out, "stdout", &line);
                if !signaled {
                    if let Some(ready) = parse_ready_line(&line) {
                        let _ = tx.send(Ok(ready));
                        signaled = true;
                    }
                }
            }
            if !signaled {
                let _ = tx.send(Err("Sidecar exited before reporting AEC_READY port".into()));
            }
        });
    } else {
        let _ = tx.send(Err("Failed to capture sidecar stdout".into()));
    }

    match rx.recv_timeout(Duration::from_secs(45)) {
        Ok(Ok((port, ready_pid))) => {
            let pid = if ready_pid > 0 {
                Some(ready_pid)
            } else {
                Some(child.id())
            };
            SidecarRuntime {
                child: Some(child),
                base_url: format!("http://127.0.0.1:{port}"),
                port,
                token,
                workspace_dir: ws_dir,
                data_dir,
                logs_dir,
                pid,
                mode: spec.mode,
                error: None,
                #[cfg(windows)]
                _job: job_guard,
            }
        }
        Ok(Err(reason)) => {
            let logs = stderr_tail
                .lock()
                .map(|q| q.iter().cloned().collect::<Vec<_>>().join("\n"))
                .unwrap_or_default();
            let _ = child.kill();
            let _ = child.wait();
            SidecarRuntime {
                child: None,
                base_url: String::new(),
                port: 0,
                token: String::new(),
                workspace_dir: ws_dir,
                data_dir,
                logs_dir,
                pid: None,
                mode: spec.mode,
                error: Some(if logs.is_empty() {
                    reason
                } else {
                    format!("{reason}\n{logs}")
                }),
                #[cfg(windows)]
                _job: None,
            }
        }
        Err(_) => {
            let logs = stderr_tail
                .lock()
                .map(|q| q.iter().cloned().collect::<Vec<_>>().join("\n"))
                .unwrap_or_default();
            let _ = child.kill();
            let _ = child.wait();
            SidecarRuntime {
                child: None,
                base_url: String::new(),
                port: 0,
                token: String::new(),
                workspace_dir: ws_dir,
                data_dir,
                logs_dir,
                pid: None,
                mode: spec.mode,
                error: Some(format!(
                    "Timed out waiting for AEC sidecar startup (45s).\n{logs}"
                )),
                #[cfg(windows)]
                _job: None,
            }
        }
    }
}

pub const READ_ALLOWED_EXTS: &[&str] = &[
    "archproj", "dxf", "png", "jpg", "jpeg", "webp", "pdf", "ifc", "glb", "gltf", "obj", "stl",
    "bmp", "tif", "tiff",
];
pub const WRITE_ALLOWED_EXTS: &[&str] = &[
    "archproj", "pdf", "dxf", "ifc", "glb", "step", "stp", "xlsx", "csv", "svg", "png", "bcf",
];
pub const MAX_DESKTOP_FILE_BYTES: u64 = 50 * 1024 * 1024;

pub fn decode_hex_utf8(hex: &str) -> Result<String, String> {
    let clean = hex.trim();
    if clean.is_empty() || clean.len() % 2 != 0 {
        return Err("Invalid hex path header".into());
    }
    let mut out = Vec::with_capacity(clean.len() / 2);
    for chunk in clean.as_bytes().chunks_exact(2) {
        let s = std::str::from_utf8(chunk).map_err(|_| "Non-ASCII hex digit".to_string())?;
        let b = u8::from_str_radix(s, 16).map_err(|_| "Invalid hex byte".to_string())?;
        out.push(b);
    }
    String::from_utf8(out).map_err(|_| "Invalid UTF-8 path header".into())
}

pub fn validate_extension(path: &Path, allowed: &[&str]) -> Result<String, String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if ext.is_empty() || !allowed.iter().any(|a| *a == ext) {
        return Err(format!("Disallowed file extension '.{ext}'"));
    }
    Ok(ext)
}

pub fn enforce_extension(path: PathBuf, expected_ext: &str) -> PathBuf {
    let clean_ext = expected_ext.trim_start_matches('.').to_ascii_lowercase();
    let matches = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case(&clean_ext))
        .unwrap_or(false);
    if matches {
        path
    } else {
        let mut p = path;
        let cur_name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("export")
            .to_string();
        p.set_file_name(format!("{cur_name}.{clean_ext}"));
        p
    }
}

pub fn approve_canonical_read_path(
    approved: &mut HashSet<PathBuf>,
    candidate: &Path,
) -> Option<PathBuf> {
    if validate_extension(candidate, READ_ALLOWED_EXTS).is_err() {
        return None;
    }
    let canon = std::fs::canonicalize(candidate).ok()?;
    approved.insert(canon.clone());
    Some(canon)
}

pub fn read_approved_file_bytes(
    approved: &HashSet<PathBuf>,
    candidate: &Path,
) -> Result<Vec<u8>, String> {
    validate_extension(candidate, READ_ALLOWED_EXTS)?;
    let canon = std::fs::canonicalize(candidate)
        .map_err(|e| format!("Cannot resolve path '{}': {e}", candidate.display()))?;
    if !approved.contains(&canon) {
        return Err(
            "Access denied: file was not selected via OS dialog, launch argument, or drag-and-drop"
                .into(),
        );
    }
    let meta = std::fs::metadata(&canon).map_err(|e| format!("Cannot read metadata: {e}"))?;
    if meta.len() > MAX_DESKTOP_FILE_BYTES {
        return Err("File exceeds 50 MB desktop limit".into());
    }
    std::fs::read(&canon).map_err(|e| format!("Failed reading file: {e}"))
}

pub fn write_bytes_atomically(dest: &Path, data: &[u8]) -> Result<(), String> {
    let parent = dest
        .parent()
        .ok_or_else(|| "Invalid destination path".to_string())?;
    std::fs::create_dir_all(parent).map_err(|e| format!("Failed creating folder: {e}"))?;
    let file_name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("export.bin");
    let tmp = parent.join(format!(".{file_name}.{}.tmp", std::process::id()));
    {
        let mut f =
            std::fs::File::create(&tmp).map_err(|e| format!("Create temp failed: {e}"))?;
        f.write_all(data)
            .map_err(|e| format!("Write failed: {e}"))?;
        f.sync_all()
            .map_err(|e| format!("Flush sync failed: {e}"))?;
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::{
            MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
        };
        let tmp_w: Vec<u16> = tmp.as_os_str().encode_wide().chain(Some(0)).collect();
        let dest_w: Vec<u16> = dest.as_os_str().encode_wide().chain(Some(0)).collect();
        let ok = unsafe {
            MoveFileExW(
                tmp_w.as_ptr(),
                dest_w.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        };
        if ok == 0 {
            let err = std::io::Error::last_os_error();
            let _ = std::fs::remove_file(&tmp);
            return Err(format!(
                "Atomic replace failed (destination may be open in another app): {err}"
            ));
        }
    }
    #[cfg(not(windows))]
    {
        std::fs::rename(&tmp, dest).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("Atomic rename failed: {e}")
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_harden_windows_dll_search_path() {
        assert!(harden_windows_dll_search_path());
    }

    #[test]
    fn test_parse_ready_line() {
        assert_eq!(
            parse_ready_line("AEC_READY:{\"port\":54321,\"pid\":9988,\"token_required\":true}"),
            Some((54321, 9988))
        );
        assert_eq!(
            parse_ready_line("  AEC_READY:{\"port\":8765,\"pid\":42}  "),
            Some((8765, 42))
        );
        assert_eq!(parse_ready_line("INFO: starting"), None);
        assert_eq!(parse_ready_line("AEC_READY:{\"port\":0}"), None);
        assert_eq!(
            parse_ready_line("ARCHITECT_READY:{\"port\":54321,\"pid\":9988}"),
            None
        );
    }

    #[test]
    fn test_generate_token_length_and_uniqueness() {
        let t1 = generate_session_token();
        let t2 = generate_session_token();
        assert_eq!(t1.len(), 64);
        assert_ne!(t1, t2);
        assert!(t1.chars().all(|c| c.is_ascii_hexdigit()));
        assert!(verify_session_ipc_token(&t1, &t1));
        assert!(!verify_session_ipc_token(&t1, &t2));
        assert!(!verify_session_ipc_token("", ""));
    }

    #[test]
    fn test_atomic_file_write_and_overwrite() {
        let dir = std::env::temp_dir().join(format!("aec_atomic_test_{}", std::process::id()));
        let target = dir.join("sample.archproj");
        write_bytes_atomically(&target, b"v1-bytes").expect("initial atomic write");
        assert_eq!(std::fs::read(&target).unwrap(), b"v1-bytes");
        write_bytes_atomically(&target, b"v2-bytes-longer").expect("overwrite atomic write");
        assert_eq!(std::fs::read(&target).unwrap(), b"v2-bytes-longer");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_extension_and_approved_read_security() {
        let dir = std::env::temp_dir().join(format!("aec_sec_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let ok_file = dir.join("villa.archproj");
        let bad_file = dir.join("secret.txt");
        std::fs::write(&ok_file, b"{}").unwrap();
        std::fs::write(&bad_file, b"secret").unwrap();

        for ext in READ_ALLOWED_EXTS {
            assert!(
                validate_extension(&dir.join(format!("sample.{ext}")), READ_ALLOWED_EXTS).is_ok(),
                "expected read extension {ext} to be allowed"
            );
        }
        assert!(validate_extension(&bad_file, READ_ALLOWED_EXTS).is_err());

        for ext in WRITE_ALLOWED_EXTS {
            assert!(
                validate_extension(&dir.join(format!("export.{ext}")), WRITE_ALLOWED_EXTS).is_ok(),
                "expected write extension {ext} to be allowed"
            );
        }
        assert!(validate_extension(&dir.join("bad.exe"), WRITE_ALLOWED_EXTS).is_err());

        let sample_utf8 = "D:\\Projects\\Villa — 30×40.xlsx";
        let hex: String = sample_utf8
            .as_bytes()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(decode_hex_utf8(&hex).unwrap(), sample_utf8);
        assert!(decode_hex_utf8("").is_err());
        assert!(decode_hex_utf8("abc").is_err());
        assert!(decode_hex_utf8("zzzz").is_err());

        let enforced = enforce_extension(dir.join("plan"), "dxf");
        assert_eq!(enforced.extension().and_then(|s| s.to_str()), Some("dxf"));

        let mut approved = HashSet::new();
        assert!(read_approved_file_bytes(&approved, &ok_file).is_err());
        assert!(approve_canonical_read_path(&mut approved, &bad_file).is_none());
        assert!(approve_canonical_read_path(&mut approved, &ok_file).is_some());
        assert_eq!(read_approved_file_bytes(&approved, &ok_file).unwrap(), b"{}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn test_atomic_write_preserves_existing_file_when_locked() {
        use std::os::windows::fs::OpenOptionsExt;

        let dir = std::env::temp_dir().join(format!("aec_lock_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let target = dir.join("locked_boq.xlsx");
        std::fs::write(&target, b"ORIGINAL_DO_NOT_LOSE").unwrap();

        let guard = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .share_mode(0)
            .open(&target)
            .expect("open exclusive lock");

        let res = write_bytes_atomically(&target, b"OVERWRITE_ATTEMPT");
        assert!(res.is_err(), "Locked target must fail cleanly");
        drop(guard);

        assert_eq!(std::fs::read(&target).unwrap(), b"ORIGINAL_DO_NOT_LOSE");
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "Temp staging files must be removed on failure"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
