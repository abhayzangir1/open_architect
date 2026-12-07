//! Desktop Tauri v2 Host, Sidecar Lifecycle & Security Hardening for Agentic AEC Studio.

mod sidecar;

use serde::Serialize;
use sidecar::{
    approve_canonical_read_path, enforce_extension, harden_windows_dll_search_path,
    read_approved_file_bytes, spawn_sidecar, validate_extension, write_bytes_atomically,
    BackendStatus, SidecarRuntime, MAX_DESKTOP_FILE_BYTES, READ_ALLOWED_EXTS, WRITE_ALLOWED_EXTS,
};
use std::collections::HashSet;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::{AppHandle, DragDropEvent, Emitter, Manager, RunEvent, State, WebviewEvent};
use tauri_plugin_dialog::DialogExt;

struct AppState {
    runtime: Mutex<SidecarRuntime>,
    pending_open_file: Mutex<Option<String>>,
    approved_read_paths: Mutex<HashSet<PathBuf>>,
    approved_write_paths: Mutex<HashSet<PathBuf>>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct PickedFilePayload {
    name: String,
    bytes: Vec<u8>,
}

#[tauri::command]
fn get_backend_config(state: State<'_, AppState>) -> Result<BackendStatus, String> {
    let guard = state
        .runtime
        .lock()
        .map_err(|_| "Sidecar state lock poisoned".to_string())?;
    Ok(guard.to_status())
}

#[tauri::command]
fn restart_backend(app: AppHandle, state: State<'_, AppState>) -> Result<BackendStatus, String> {
    let mut guard = state
        .runtime
        .lock()
        .map_err(|_| "Sidecar state lock poisoned".to_string())?;
    guard.shutdown();
    let fresh = spawn_sidecar(&app);
    let status = fresh.to_status();
    *guard = fresh;
    Ok(status)
}

#[tauri::command]
async fn pick_open_file_native(
    app: AppHandle,
    state: State<'_, AppState>,
    title: String,
    filter_name: String,
    extensions: Vec<String>,
) -> Result<Option<PickedFilePayload>, String> {
    let safe_exts: Vec<String> = extensions
        .into_iter()
        .map(|e| e.trim_start_matches('.').to_ascii_lowercase())
        .filter(|e| READ_ALLOWED_EXTS.contains(&e.as_str()))
        .collect();
    if safe_exts.is_empty() {
        return Err("No valid readable architectural extensions requested".into());
    }

    let picked = tauri::async_runtime::spawn_blocking(move || -> Result<Option<(PathBuf, PickedFilePayload)>, String> {
        let ext_refs: Vec<&str> = safe_exts.iter().map(|s| s.as_str()).collect();
        let chosen = app
            .dialog()
            .file()
            .set_title(&title)
            .add_filter(&filter_name, &ext_refs)
            .blocking_pick_file();
        let Some(fp) = chosen else {
            return Ok(None);
        };
        let path = fp
            .into_path()
            .map_err(|e| format!("Invalid selected path: {e}"))?;
        validate_extension(&path, READ_ALLOWED_EXTS)?;
        let meta =
            std::fs::metadata(&path).map_err(|e| format!("Cannot inspect file: {e}"))?;
        if meta.len() > MAX_DESKTOP_FILE_BYTES {
            return Err("Selected file exceeds 50 MB desktop limit".into());
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("Failed reading file: {e}"))?;
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("file.bin")
            .to_string();
        Ok(Some((path, PickedFilePayload { name, bytes })))
    })
    .await
    .map_err(|e| format!("Open file dialog task failed: {e}"))??;

    let Some((path, payload)) = picked else {
        return Ok(None);
    };
    if let Ok(mut guard) = state.approved_read_paths.lock() {
        approve_canonical_read_path(&mut guard, &path);
    }
    Ok(Some(payload))
}

#[tauri::command]
async fn pick_save_export_native(
    app: AppHandle,
    state: State<'_, AppState>,
    default_filename: String,
    filter_name: String,
    extension: String,
) -> Result<Option<String>, String> {
    let clean_ext = extension.trim_start_matches('.').to_ascii_lowercase();
    if !WRITE_ALLOWED_EXTS.contains(&clean_ext.as_str()) {
        return Err(format!("Unsupported export format '.{clean_ext}'"));
    }

    let picked_path = tauri::async_runtime::spawn_blocking(move || -> Result<Option<PathBuf>, String> {
        let chosen = app
            .dialog()
            .file()
            .set_title(&format!("Save {filter_name}"))
            .set_file_name(&default_filename)
            .add_filter(&filter_name, &[clean_ext.as_str()])
            .blocking_save_file();
        let Some(fp) = chosen else {
            return Ok(None);
        };
        let raw_path = fp
            .into_path()
            .map_err(|e| format!("Invalid export destination: {e}"))?;
        Ok(Some(enforce_extension(raw_path, &clean_ext)))
    })
    .await
    .map_err(|e| format!("Save file dialog task failed: {e}"))??;

    let Some(final_path) = picked_path else {
        return Ok(None);
    };
    let path_str = final_path.to_string_lossy().to_string();
    if let Ok(mut guard) = state.approved_write_paths.lock() {
        guard.insert(final_path);
    }
    Ok(Some(path_str))
}

#[tauri::command]
fn write_approved_export_native(
    request: tauri::ipc::Request<'_>,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let path_hex = request
        .headers()
        .get("x-export-path-hex")
        .and_then(|h| h.to_str().ok())
        .ok_or_else(|| "Missing export destination header".to_string())?;
    let path = sidecar::decode_hex_utf8(path_hex)?;
    let bytes: Vec<u8> = match request.body() {
        tauri::ipc::InvokeBody::Raw(raw) => raw.clone(),
        tauri::ipc::InvokeBody::Json(val) => serde_json::from_value::<Vec<u8>>(val.clone())
            .map_err(|_| "Expected raw binary export payload".to_string())?,
    };
    if bytes.len() as u64 > MAX_DESKTOP_FILE_BYTES {
        return Err("Export payload exceeds 50 MB desktop limit".into());
    }
    let target = PathBuf::from(&path);
    validate_extension(&target, WRITE_ALLOWED_EXTS)?;
    let allowed = {
        let mut guard = state
            .approved_write_paths
            .lock()
            .map_err(|_| "Write scope lock poisoned".to_string())?;
        guard.remove(&target)
    };
    if !allowed {
        return Err("Access denied: export destination was not selected in OS Save dialog".into());
    }
    write_bytes_atomically(&target, &bytes)
}

#[tauri::command]
fn read_approved_file(path: String, state: State<'_, AppState>) -> Result<Vec<u8>, String> {
    let guard = state
        .approved_read_paths
        .lock()
        .map_err(|_| "Read scope lock poisoned".to_string())?;
    read_approved_file_bytes(&guard, PathBuf::from(path).as_path())
}

#[tauri::command]
fn consume_launch_file(state: State<'_, AppState>) -> Option<String> {
    state
        .pending_open_file
        .lock()
        .ok()
        .and_then(|mut g| g.take())
}

#[tauri::command]
fn open_logs_folder(state: State<'_, AppState>) -> Result<(), String> {
    let logs_dir = state
        .runtime
        .lock()
        .map_err(|_| "Lock poisoned".to_string())?
        .logs_dir
        .clone();
    std::fs::create_dir_all(&logs_dir).map_err(|e| e.to_string())?;
    #[cfg(target_os = "windows")]
    let status = Command::new("explorer.exe").arg(&logs_dir).spawn();
    #[cfg(target_os = "macos")]
    let status = Command::new("open").arg(&logs_dir).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let status = Command::new("xdg-open").arg(&logs_dir).spawn();
    status
        .map(|_| ())
        .map_err(|e| format!("Failed opening logs folder: {e}"))
}

fn build_app_menu(app: &AppHandle) -> tauri::Result<Menu<tauri::Wry>> {
    let new_item = MenuItem::with_id(
        app,
        "menu-new-project",
        "New Project",
        true,
        Some("CmdOrCtrl+N"),
    )?;
    let open_item = MenuItem::with_id(
        app,
        "menu-open-project",
        "Open .archproj / Import...",
        true,
        Some("CmdOrCtrl+O"),
    )?;
    let save_item = MenuItem::with_id(
        app,
        "menu-save-project",
        "Save Project Archive (.archproj)...",
        true,
        Some("CmdOrCtrl+S"),
    )?;
    let file_menu = Submenu::with_items(
        app,
        "File",
        true,
        &[
            &new_item,
            &open_item,
            &save_item,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::quit(app, Some("Exit"))?,
        ],
    )?;

    let undo_item = MenuItem::with_id(
        app,
        "menu-undo",
        "Undo Last Design Edit",
        true,
        Some("CmdOrCtrl+Z"),
    )?;
    let edit_menu = Submenu::with_items(
        app,
        "Edit",
        true,
        &[
            &undo_item,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::cut(app, None)?,
            &PredefinedMenuItem::copy(app, None)?,
            &PredefinedMenuItem::paste(app, None)?,
            &PredefinedMenuItem::select_all(app, None)?,
        ],
    )?;

    let studio_item = MenuItem::with_id(
        app,
        "menu-toggle-studio",
        "Toggle Studio Pro Mode",
        true,
        Some("F2"),
    )?;
    let stage_2d = MenuItem::with_id(
        app,
        "menu-stage-2d",
        "2D CAD & Elevations",
        true,
        Some("CmdOrCtrl+2"),
    )?;
    let stage_3d = MenuItem::with_id(
        app,
        "menu-stage-3d",
        "3D Walkthrough Viewport",
        true,
        Some("CmdOrCtrl+3"),
    )?;
    let stage_design = MenuItem::with_id(
        app,
        "menu-stage-design",
        "Exterior & Interior Studio",
        true,
        Some("CmdOrCtrl+4"),
    )?;
    let stage_docs = MenuItem::with_id(
        app,
        "menu-stage-docs",
        "Exports & Two-Tier BoQ",
        true,
        Some("CmdOrCtrl+5"),
    )?;
    let view_menu = Submenu::with_items(
        app,
        "View",
        true,
        &[
            &studio_item,
            &PredefinedMenuItem::separator(app)?,
            &stage_2d,
            &stage_3d,
            &stage_design,
            &stage_docs,
            &PredefinedMenuItem::separator(app)?,
            &PredefinedMenuItem::fullscreen(app, None)?,
        ],
    )?;

    let logs_item = MenuItem::with_id(
        app,
        "menu-open-logs",
        "Open Diagnostics & Logs Folder",
        true,
        None::<&str>,
    )?;
    let restart_item = MenuItem::with_id(
        app,
        "menu-restart-engine",
        "Restart BIM Solver Engine",
        true,
        None::<&str>,
    )?;
    let help_menu = Submenu::with_items(app, "Help", true, &[&logs_item, &restart_item])?;

    Menu::with_items(app, &[&file_menu, &edit_menu, &view_menu, &help_menu])
}

fn find_archproj_arg(args: &[String]) -> Option<String> {
    args.iter()
        .skip(1)
        .find(|a| a.to_lowercase().ends_with(".archproj"))
        .cloned()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let _ = harden_windows_dll_search_path();
    let cli_args: Vec<String> = std::env::args().collect();
    let mut initial_approved = HashSet::new();
    let initial_file = find_archproj_arg(&cli_args).and_then(|raw| {
        approve_canonical_read_path(&mut initial_approved, PathBuf::from(&raw).as_path())
            .map(|c| c.to_string_lossy().to_string())
    });

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_single_instance::init(|app, argv, _cwd| {
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.unminimize();
                let _ = win.set_focus();
            }
            if let Some(file_path) = find_archproj_arg(&argv) {
                if let Some(st) = app.try_state::<AppState>() {
                    let approved_opt = st
                        .approved_read_paths
                        .lock()
                        .ok()
                        .and_then(|mut g| {
                            approve_canonical_read_path(&mut g, PathBuf::from(&file_path).as_path())
                        })
                        .map(|c| c.to_string_lossy().to_string());
                    if let Some(canon_str) = approved_opt {
                        if let Ok(mut pending) = st.pending_open_file.lock() {
                            *pending = Some(canon_str.clone());
                        }
                        let _ = app.emit("desktop-open-file", canon_str);
                    }
                }
            }
        }))
        .setup(move |app| {
            let handle = app.handle().clone();
            if let Ok(menu) = build_app_menu(&handle) {
                let _ = app.set_menu(menu);
            }
            let runtime = spawn_sidecar(&handle);
            app.manage(AppState {
                runtime: Mutex::new(runtime),
                pending_open_file: Mutex::new(initial_file),
                approved_read_paths: Mutex::new(initial_approved),
                approved_write_paths: Mutex::new(HashSet::new()),
            });
            Ok(())
        })
        .on_webview_event(|webview, event| {
            if let WebviewEvent::DragDrop(DragDropEvent::Drop { paths, .. }) = event {
                let app = webview.app_handle();
                if let Some(st) = app.try_state::<AppState>() {
                    if let Ok(mut guard) = st.approved_read_paths.lock() {
                        for p in paths {
                            approve_canonical_read_path(&mut guard, p);
                        }
                    }
                }
            }
        })
        .on_menu_event(|app, event| {
            let id = event.id().as_ref();
            match id {
                "menu-open-logs" => {
                    if let Some(st) = app.try_state::<AppState>() {
                        let _ = open_logs_folder(st);
                    }
                }
                "menu-restart-engine" => {
                    let _ = app.emit("desktop-menu-action", "restart-engine");
                }
                other if other.starts_with("menu-") => {
                    let _ = app.emit("desktop-menu-action", other);
                }
                _ => {}
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_backend_config,
            restart_backend,
            pick_open_file_native,
            pick_save_export_native,
            write_approved_export_native,
            read_approved_file,
            consume_launch_file,
            open_logs_folder
        ])
        .build(tauri::generate_context!())
        .expect("Failed building Open Architect desktop shell");

    app.run(|app_handle, event| {
        if matches!(event, RunEvent::Exit | RunEvent::ExitRequested { .. }) {
            if let Some(st) = app_handle.try_state::<AppState>() {
                if let Ok(mut runtime) = st.runtime.lock() {
                    runtime.shutdown();
                }
            }
        }
    });
}
