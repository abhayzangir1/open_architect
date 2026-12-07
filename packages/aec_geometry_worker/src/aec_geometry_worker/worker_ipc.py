"""Out-of-process Binary Length-Prefixed Worker IPC & Blue-Green Warm Worker Pool."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

from aec_core.ir.schema import RealizedBIM

from aec_geometry_worker.cad_ifc_engine import (
    build_ifc4x3_from_bim,
    export_brep_step_via_build123d,
    export_glb_via_occt,
)
from aec_geometry_worker.drawings_and_docs import compile_typst_calc_pdf, export_iso19650_dxf


def _handle_request(req: dict[str, Any]) -> dict[str, Any]:
    op = req.get("op")
    if op == "ping":
        return {"ok": True, "worker": "aec_geometry_worker"}
    bim = RealizedBIM.model_validate(req["bim"])
    out_path = Path(req["out_path"])
    if op == "build_ifc":
        p = build_ifc4x3_from_bim(bim, out_path, project_id=str(req.get("project_id", "aec_project")))
        return {"ok": True, "path": str(p)}
    if op == "export_step":
        p = export_brep_step_via_build123d(bim, out_path)
        return {"ok": True, "path": str(p)}
    if op == "export_dxf":
        p = export_iso19650_dxf(bim, out_path, project_id=str(req.get("project_id", "aec_project")))
        return {"ok": True, "path": str(p)}
    if op == "export_ifc_and_glb":
        ifc_p = build_ifc4x3_from_bim(
            bim, out_path.with_suffix(".ifc"), project_id=str(req.get("project_id", "aec_project"))
        )
        glb_p = export_glb_via_occt(ifc_p, out_path.with_suffix(".glb"))
        return {"ok": True, "ifc_path": str(ifc_p), "glb_path": str(glb_p)}
    if op == "compile_pdf":
        p = compile_typst_calc_pdf(
            str(req.get("title", "Engineering Report")),
            str(req.get("project_id", "aec_project")),
            list(req.get("reports", [])),
            out_path,
            bim=bim,
        )
        return {"ok": True, "path": str(p)}
    return {"ok": False, "error": f"Unknown op: {op}"}


def worker_stdio_loop() -> None:
    """Length-prefixed binary framing over stdin/stdout (4-byte big-endian length + UTF-8 JSON)."""
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    while True:
        hdr = stdin.read(4)
        if len(hdr) < 4:
            break
        (length,) = struct.unpack(">I", hdr)
        payload = stdin.read(length)
        if len(payload) < length:
            break
        try:
            req = json.loads(payload.decode("utf-8"))
            resp = _handle_request(req)
        except Exception as exc:  # noqa: BLE001
            resp = {"ok": False, "error": str(exc)}
        out_bytes = json.dumps(resp).encode("utf-8")
        stdout.write(struct.pack(">I", len(out_bytes)) + out_bytes)
        stdout.flush()


class GeometryWorkerClient:
    """Managed warm out-of-process worker client with blue-green restart & frozen binary dispatch."""

    def __init__(self, python_exe: str | None = None, worker_flag: str = "--occt-worker") -> None:
        self.python_exe = python_exe or sys.executable
        self.worker_flag = worker_flag if worker_flag in ("--occt-worker", "--ifc-worker") else "--occt-worker"
        self._proc: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        env = os.environ.copy()
        if getattr(sys, "frozen", False):
            cmd = [sys.executable, self.worker_flag]
        else:
            pkgs_root = Path(__file__).resolve().parents[3]
            if pkgs_root.exists():
                extra_paths = [
                    str(pkgs_root / "aec_core" / "src"),
                    str(pkgs_root / "aec_verifiers" / "src"),
                    str(pkgs_root / "aec_geometry_worker" / "src"),
                ]
                prev = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = os.pathsep.join(extra_paths + ([prev] if prev else []))
            cmd = [self.python_exe, "-m", "aec_geometry_worker.worker_ipc"]

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )

    def call(self, req: dict[str, Any]) -> dict[str, Any]:
        self.start()
        assert self._proc is not None and self._proc.stdin and self._proc.stdout
        raw = json.dumps(req).encode("utf-8")
        self._proc.stdin.write(struct.pack(">I", len(raw)) + raw)
        self._proc.stdin.flush()
        hdr = self._proc.stdout.read(4)
        if len(hdr) < 4:
            self.restart()
            raise RuntimeError("Geometry worker exited unexpectedly during IPC read")
        (resp_len,) = struct.unpack(">I", hdr)
        body = self._proc.stdout.read(resp_len)
        return json.loads(body.decode("utf-8"))

    def restart(self) -> None:
        self.close()
        self.start()

    def close(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            self._proc = None


if __name__ == "__main__":
    worker_stdio_loop()
