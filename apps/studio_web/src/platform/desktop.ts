import { invoke, isTauri } from '@tauri-apps/api/core';
import { listen, type UnlistenFn } from '@tauri-apps/api/event';
import { getCurrentWebview } from '@tauri-apps/api/webview';
import { open as openDialog, save as saveDialog } from '@tauri-apps/plugin-dialog';

export interface BackendStatus {
  ready: boolean;
  baseUrl: string;
  token: string;
  workspaceDir?: string;
  dataDir?: string;
  logsDir?: string;
  pid?: number | null;
  mode?: string;
  error: string | null;
}

interface PickedFilePayload {
  name: string;
  bytes: number[];
}

export function isDesktopApp(): boolean {
  try {
    return isTauri();
  } catch {
    return false;
  }
}

export async function getBackendStatus(): Promise<BackendStatus | null> {
  if (!isDesktopApp()) return null;
  return await invoke<BackendStatus>('get_backend_config');
}

export async function restartDesktopBackend(): Promise<BackendStatus | null> {
  if (!isDesktopApp()) return null;
  try {
    return await invoke<BackendStatus>('restart_backend');
  } catch {
    return await getBackendStatus();
  }
}

export async function openLogsFolder(): Promise<void> {
  if (!isDesktopApp()) return;
  try {
    await invoke('open_logs_folder');
  } catch {
    // Graceful no-op if pre-M7 desktop binary does not expose open_logs_folder
  }
}

export async function consumeLaunchFile(): Promise<string | null> {
  if (!isDesktopApp()) return null;
  try {
    return await invoke<string | null>('consume_launch_file');
  } catch {
    return null;
  }
}

export async function readLocalPathAsFile(filePath: string): Promise<File> {
  const bytes = await invoke<number[]>('read_approved_file', { path: filePath });
  const parts = filePath.split(/[/\\]/);
  const name = parts[parts.length - 1] || 'file.bin';
  return new File([new Uint8Array(bytes)], name);
}

export async function pickLocalFile(
  title: string,
  filterName: string,
  extensions: string[]
): Promise<File | null> {
  if (!isDesktopApp()) return null;
  try {
    const picked = await invoke<PickedFilePayload | null>('pick_open_file_native', {
      title,
      filterName,
      extensions,
    });
    if (!picked) return null;
    return new File([new Uint8Array(picked.bytes)], picked.name);
  } catch {
    const selected = await openDialog({
      title,
      multiple: false,
      filters: [{ name: filterName, extensions }],
    });
    if (typeof selected === 'string') {
      return await readLocalPathAsFile(selected);
    }
    return null;
  }
}

function stringToHex(input: string): string {
  const utf8 = new TextEncoder().encode(input);
  let out = '';
  for (let i = 0; i < utf8.length; i += 1) {
    out += utf8[i].toString(16).padStart(2, '0');
  }
  return out;
}

export async function saveExportBytes(
  defaultFilename: string,
  filterName: string,
  extension: string,
  loader: () => Promise<Uint8Array>
): Promise<boolean> {
  if (isDesktopApp()) {
    try {
      const dest = await invoke<string | null>('pick_save_export_native', {
        defaultFilename,
        filterName,
        extension,
      });
      if (!dest) return false;
      const data = await loader();
      await invoke('write_approved_export_native', data, {
        headers: { 'x-export-path-hex': stringToHex(dest) },
      });
      return true;
    } catch {
      const dest = await saveDialog({
        defaultPath: defaultFilename,
        filters: [{ name: filterName, extensions: [extension] }],
      });
      if (!dest) return false;
      const data = await loader();
      try {
        await invoke('write_approved_export_native', data, {
          headers: { 'x-export-path-hex': stringToHex(dest) },
        });
        return true;
      } catch {
        // Fallback to browser blob download if native write command unavailable
      }
    }
  }

  const data = await loader();
  const copy = new Uint8Array(data.byteLength);
  copy.set(data);
  const blob = new Blob([copy.buffer]);
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = defaultFilename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
  return true;
}

export async function subscribeDesktopEvents(handlers: {
  onMenuAction?: (id: string) => void;
  onOpenFile?: (path: string) => void;
  onFileDrop?: (paths: string[]) => void;
}): Promise<() => void> {
  if (!isDesktopApp()) return () => {};
  const unlisteners: UnlistenFn[] = [];
  if (handlers.onMenuAction) {
    unlisteners.push(
      await listen<string>('desktop-menu-action', (ev) => handlers.onMenuAction?.(ev.payload))
    );
  }
  if (handlers.onOpenFile) {
    unlisteners.push(
      await listen<string>('desktop-open-file', (ev) => handlers.onOpenFile?.(ev.payload))
    );
  }
  if (handlers.onFileDrop) {
    unlisteners.push(
      await getCurrentWebview().onDragDropEvent((ev) => {
        if (ev.payload.type === 'drop' && ev.payload.paths.length > 0) {
          handlers.onFileDrop?.(ev.payload.paths);
        }
      })
    );
  }
  return () => {
    for (const u of unlisteners) {
      u();
    }
  };
}
