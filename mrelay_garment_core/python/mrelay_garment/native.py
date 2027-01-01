"""Thin ctypes FFI binding to Rust `libgarment_ffi.so` with zero-copy solver views & MD CAD ops."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

STATUS_NAMES: dict[int, str] = {
    0: "Ok",
    1: "NullPtr",
    2: "InvalidUtf8",
    3: "JsonParse",
    4: "MeshError",
    5: "SeamError",
    6: "ArrangeError",
    7: "SolverError",
    8: "BufferTooSmall",
    9: "NonFiniteInput",
    10: "PatternError",
    99: "PanicCaught",
}


class GarmentFfiError(RuntimeError):
    """Explicit FFI error raised when Rust core returns a non-zero status code."""

    def __init__(self, code: int, message: str) -> None:
        self.code = code
        self.status_name = STATUS_NAMES.get(code, f"Unknown({code})")
        super().__init__(f"[{self.status_name} ({code})] {message}")


def _default_lib_path() -> Path:
    env = os.environ.get("MRELAY_GARMENT_FFI_LIB")
    if env:
        return Path(env)
    # mrelay_garment_core/python/mrelay_garment/native.py -> mrelay_garment_core/rust/build/libgarment_ffi.so
    core_root = Path(__file__).resolve().parents[2]
    candidates = [
        core_root / "rust" / "build" / "libgarment_ffi.so",
        core_root / "rust" / "target" / "release" / "libgarment_ffi.so",
        Path("/tmp/mrelay_garment_target/release/libgarment_ffi.so"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


class NativeGarmentSession:
    """Persistent Rust solver session with zero-copy NumPy views into live simulation buffers."""

    def __init__(self, bridge: GarmentNativeBridge, request: dict[str, Any]) -> None:
        self._bridge = bridge
        self._lib = bridge._lib
        self._handle = ctypes.c_void_p(0)
        self._closed = False

        req_bytes = json.dumps(request).encode("utf-8")
        err_cap = 262_144
        err_buf = ctypes.create_string_buffer(err_cap)
        err_len = ctypes.c_size_t(0)
        rc = self._lib.mrelay_solver_create(
            req_bytes,
            ctypes.byref(self._handle),
            ctypes.byref(err_buf),
            err_cap,
            ctypes.byref(err_len),
        )
        payload = err_buf.raw[: err_len.value].decode("utf-8", errors="replace") if err_len.value > 0 else ""
        if rc != 0:
            msg = payload or "mrelay_solver_create failed"
            try:
                parsed = json.loads(payload)
                if isinstance(parsed, dict) and "error" in parsed:
                    msg = str(parsed["error"])
            except Exception:
                pass
            raise GarmentFfiError(rc, msg)
        self.meta: dict[str, Any] = json.loads(payload) if payload else {}

    def _require_open(self) -> ctypes.c_void_p:
        if self._closed or not self._handle.value:
            raise RuntimeError("NativeGarmentSession has already been closed.")
        return self._handle

    @property
    def num_verts(self) -> int:
        h = self._require_open()
        return int(self._lib.mrelay_solver_num_verts(h))

    @property
    def num_tris(self) -> int:
        h = self._require_open()
        return int(self._lib.mrelay_solver_num_tris(h))

    def positions_view(self) -> np.ndarray:
        """Zero-copy read-only (V, 3) float32 NumPy view directly backed by Rust solver memory."""
        h = self._require_open()
        n = int(self._lib.mrelay_solver_num_verts(h))
        ptr = self._lib.mrelay_solver_positions_ptr(h)
        if n == 0 or not ptr:
            return np.zeros((0, 3), dtype=np.float32)
        arr = np.ctypeslib.as_array(ptr, shape=(n, 3))
        arr.setflags(write=False)
        return arr

    def triangles_view(self) -> np.ndarray:
        """Zero-copy read-only (T, 3) uint32 NumPy view directly backed by Rust solver memory."""
        h = self._require_open()
        n = int(self._lib.mrelay_solver_num_tris(h))
        ptr = self._lib.mrelay_solver_triangles_ptr(h)
        if n == 0 or not ptr:
            return np.zeros((0, 3), dtype=np.uint32)
        arr = np.ctypeslib.as_array(ptr, shape=(n, 3))
        arr.setflags(write=False)
        return arr

    def uv_view(self) -> np.ndarray:
        """Zero-copy read-only (V, 2) float32 NumPy view directly backed by Rust solver memory."""
        h = self._require_open()
        n = int(self._lib.mrelay_solver_num_verts(h))
        ptr = self._lib.mrelay_solver_uv_ptr(h)
        if n == 0 or not ptr:
            return np.zeros((0, 2), dtype=np.float32)
        arr = np.ctypeslib.as_array(ptr, shape=(n, 2))
        arr.setflags(write=False)
        return arr

    def layers_view(self) -> np.ndarray:
        """Zero-copy read-only (V,) int32 NumPy view directly backed by Rust solver memory."""
        h = self._require_open()
        n = int(self._lib.mrelay_solver_num_verts(h))
        ptr = self._lib.mrelay_solver_layers_ptr(h)
        if n == 0 or not ptr:
            return np.zeros((0,), dtype=np.int32)
        arr = np.ctypeslib.as_array(ptr, shape=(n,))
        arr.setflags(write=False)
        return arr

    def step(
        self,
        frames: int = 1,
        weld_stage: int = 0,
        inflate_progress: float = 1.0,
    ) -> dict[str, Any]:
        h = self._require_open()
        return self._bridge._call_json_out(
            self._lib.mrelay_solver_step,
            h,
            ctypes.c_uint32(max(1, int(frames))),
            ctypes.c_uint32(int(weld_stage)),
            ctypes.c_float(float(inflate_progress)),
            initial_cap=65_536,
        )

    def weld(self, tol_m: float = 0.015, bend_stiff: float = 0.015) -> int:
        h = self._require_open()
        added = ctypes.c_size_t(0)
        rc = self._lib.mrelay_solver_weld(
            h,
            ctypes.c_float(float(tol_m)),
            ctypes.c_float(float(bend_stiff)),
            ctypes.byref(added),
        )
        if rc != 0:
            raise GarmentFfiError(rc, "mrelay_solver_weld failed")
        return int(added.value)

    def apply_steam(
        self,
        panel_id: str | None = None,
        u: float = 0.0,
        v: float = 0.0,
        radius_m: float = 0.05,
        relax_strength: float = 0.6,
        shrink_scale: float = 1.0,
    ) -> int:
        h = self._require_open()
        pid_bytes = panel_id.encode("utf-8") if panel_id else None
        affected = ctypes.c_size_t(0)
        rc = self._lib.mrelay_solver_apply_steam(
            h,
            pid_bytes,
            ctypes.c_float(float(u)),
            ctypes.c_float(float(v)),
            ctypes.c_float(float(radius_m)),
            ctypes.c_float(float(relax_strength)),
            ctypes.c_float(float(shrink_scale)),
            ctypes.byref(affected),
        )
        if rc != 0:
            raise GarmentFfiError(rc, "mrelay_solver_apply_steam failed")
        return int(affected.value)

    def apply_solidify(self, panel_id: str, strength: float = 0.8) -> int:
        h = self._require_open()
        affected = ctypes.c_size_t(0)
        rc = self._lib.mrelay_solver_apply_solidify(
            h,
            panel_id.encode("utf-8"),
            ctypes.c_float(float(strength)),
            ctypes.byref(affected),
        )
        if rc != 0:
            raise GarmentFfiError(rc, "mrelay_solver_apply_solidify failed")
        return int(affected.value)

    def close(self) -> None:
        if not self._closed and self._handle.value:
            self._lib.mrelay_solver_destroy(self._handle)
            self._handle = ctypes.c_void_p(0)
            self._closed = True

    def __enter__(self) -> NativeGarmentSession:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class GarmentNativeBridge:
    """Thread-safe wrapper over `libgarment_ffi.so`."""

    def __init__(self, lib_path: str | Path | None = None) -> None:
        path = Path(lib_path) if lib_path is not None else _default_lib_path()
        if not path.exists():
            raise FileNotFoundError(
                f"Rust FFI shared library not found at {path}. "
                "Build with `cargo build --release -p garment-ffi`."
            )
        self.lib_path = path
        self._lib = ctypes.CDLL(str(path))
        self._configure_signatures()

    def _configure_signatures(self) -> None:
        self._lib.mrelay_garment_version.argtypes = []
        self._lib.mrelay_garment_version.restype = ctypes.c_char_p

        self._lib.mrelay_garment_check_finite.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        self._lib.mrelay_garment_check_finite.restype = ctypes.c_int32

        self._lib.mrelay_garment_presets_json.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.mrelay_garment_presets_json.restype = ctypes.c_int32

        self._lib.mrelay_garment_mesh_panel_json.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.mrelay_garment_mesh_panel_json.restype = ctypes.c_int32

        self._lib.mrelay_pattern_op_json.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.mrelay_pattern_op_json.restype = ctypes.c_int32

        self._lib.mrelay_garment_run_pipeline_json.argtypes = [
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.mrelay_garment_run_pipeline_json.restype = ctypes.c_int32

        # Stateful zero-copy solver handle API
        self._lib.mrelay_solver_create.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.mrelay_solver_create.restype = ctypes.c_int32

        self._lib.mrelay_solver_step.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.mrelay_solver_step.restype = ctypes.c_int32

        self._lib.mrelay_solver_weld.argtypes = [
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.mrelay_solver_weld.restype = ctypes.c_int32

        self._lib.mrelay_solver_apply_steam.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.mrelay_solver_apply_steam.restype = ctypes.c_int32

        self._lib.mrelay_solver_apply_solidify.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.mrelay_solver_apply_solidify.restype = ctypes.c_int32

        self._lib.mrelay_solver_num_verts.argtypes = [ctypes.c_void_p]
        self._lib.mrelay_solver_num_verts.restype = ctypes.c_size_t

        self._lib.mrelay_solver_num_tris.argtypes = [ctypes.c_void_p]
        self._lib.mrelay_solver_num_tris.restype = ctypes.c_size_t

        self._lib.mrelay_solver_positions_ptr.argtypes = [ctypes.c_void_p]
        self._lib.mrelay_solver_positions_ptr.restype = ctypes.POINTER(ctypes.c_float)

        self._lib.mrelay_solver_triangles_ptr.argtypes = [ctypes.c_void_p]
        self._lib.mrelay_solver_triangles_ptr.restype = ctypes.POINTER(ctypes.c_uint32)

        self._lib.mrelay_solver_uv_ptr.argtypes = [ctypes.c_void_p]
        self._lib.mrelay_solver_uv_ptr.restype = ctypes.POINTER(ctypes.c_float)

        self._lib.mrelay_solver_layers_ptr.argtypes = [ctypes.c_void_p]
        self._lib.mrelay_solver_layers_ptr.restype = ctypes.POINTER(ctypes.c_int32)

        self._lib.mrelay_solver_destroy.argtypes = [ctypes.c_void_p]
        self._lib.mrelay_solver_destroy.restype = None

    def version(self) -> str:
        raw = self._lib.mrelay_garment_version()
        return raw.decode("utf-8") if raw else ""

    def check_finite(self, arr: np.ndarray) -> bool:
        buf = np.ascontiguousarray(arr, dtype=np.float32)
        ptr = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        rc = self._lib.mrelay_garment_check_finite(ptr, buf.size)
        if rc == 0:
            return True
        if rc == 9:
            return False
        raise GarmentFfiError(rc, "Unexpected FFI failure in mrelay_garment_check_finite")

    def _call_json_out(self, fn: Any, *prefix_args: Any, initial_cap: int = 262_144) -> Any:
        out_len = ctypes.c_size_t(0)
        buf = ctypes.create_string_buffer(initial_cap)
        rc = fn(*prefix_args, ctypes.byref(buf), initial_cap, ctypes.byref(out_len))
        if rc == 8:  # BufferTooSmall -> exact re-allocation
            needed = max(out_len.value + 64, initial_cap * 2)
            buf = ctypes.create_string_buffer(needed)
            rc = fn(*prefix_args, ctypes.byref(buf), needed, ctypes.byref(out_len))
        payload = buf.raw[: out_len.value].decode("utf-8", errors="replace") if out_len.value > 0 else ""
        if rc != 0:
            msg = payload or "Rust FFI returned error with empty body"
            try:
                parsed = json.loads(payload)
                if isinstance(parsed, dict) and "error" in parsed:
                    msg = str(parsed["error"])
            except Exception:
                pass
            raise GarmentFfiError(rc, msg)
        return json.loads(payload)

    def presets(self) -> list[dict[str, Any]]:
        return self._call_json_out(self._lib.mrelay_garment_presets_json, initial_cap=65_536)

    def mesh_panel(self, panel_spec: dict[str, Any]) -> dict[str, Any]:
        req_bytes = json.dumps(panel_spec).encode("utf-8")
        return self._call_json_out(
            self._lib.mrelay_garment_mesh_panel_json,
            req_bytes,
            initial_cap=262_144,
        )

    def pattern_op(self, request: dict[str, Any]) -> Any:
        req_bytes = json.dumps(request).encode("utf-8")
        return self._call_json_out(
            self._lib.mrelay_pattern_op_json,
            req_bytes,
            initial_cap=524_288,
        )

    def run_pipeline(self, request: dict[str, Any]) -> dict[str, Any]:
        req_bytes = json.dumps(request).encode("utf-8")
        return self._call_json_out(
            self._lib.mrelay_garment_run_pipeline_json,
            req_bytes,
            initial_cap=2_097_152,
        )

    def create_solver_session(self, request: dict[str, Any]) -> NativeGarmentSession:
        return NativeGarmentSession(self, request)


_SINGLETON: GarmentNativeBridge | None = None


def get_bridge() -> GarmentNativeBridge:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = GarmentNativeBridge()
    return _SINGLETON


def check_finite(arr: np.ndarray) -> bool:
    return get_bridge().check_finite(arr)


def mesh_panel(panel_spec: dict[str, Any]) -> dict[str, Any]:
    return get_bridge().mesh_panel(panel_spec)


def pattern_op(request: dict[str, Any]) -> Any:
    return get_bridge().pattern_op(request)


def run_pipeline(request: dict[str, Any]) -> dict[str, Any]:
    return get_bridge().run_pipeline(request)


def create_solver_session(request: dict[str, Any]) -> NativeGarmentSession:
    return get_bridge().create_solver_session(request)
