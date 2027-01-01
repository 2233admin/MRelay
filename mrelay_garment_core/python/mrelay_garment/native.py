"""Thin ctypes FFI binding to Rust `libgarment_ffi.so` with zero-copy solver views, v0.3.0 B-Rep/CAD, seam remap, mesh quality & AVBD-Schur-PAA + Adjoint."""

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


class DiagnosticsPodC(ctypes.Structure):
    """Exact 64-byte #[repr(C)] layout matching `garment_ir::DiagnosticsPod`."""

    _fields_ = [
        ("max_penetration_mm", ctypes.c_float),
        ("penetrating_verts", ctypes.c_uint32),
        ("max_seam_gap_mm", ctypes.c_float),
        ("layer_inversions", ctypes.c_uint32),
        ("max_strain_pct", ctypes.c_float),
        ("mean_stress_kpa", ctypes.c_float),
        ("max_stress_kpa", ctypes.c_float),
        ("fit_tight_ratio", ctypes.c_float),
        ("contact_overflow_count", ctypes.c_uint32),
        ("multipass_retries", ctypes.c_uint32),
        ("solve_time_ms", ctypes.c_float),
        ("active_backend", ctypes.c_uint32),
        ("self_intersections", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32 * 3),
    ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_penetration_mm": float(self.max_penetration_mm),
            "penetrating_verts": int(self.penetrating_verts),
            "max_seam_gap_mm": float(self.max_seam_gap_mm),
            "layer_inversions": int(self.layer_inversions),
            "max_strain_pct": float(self.max_strain_pct),
            "mean_stress_kpa": float(self.mean_stress_kpa),
            "max_stress_kpa": float(self.max_stress_kpa),
            "fit_tight_ratio": float(self.fit_tight_ratio),
            "contact_overflow_count": int(self.contact_overflow_count),
            "multipass_retries": int(self.multipass_retries),
            "solve_time_ms": float(self.solve_time_ms),
            "active_backend": "cuda" if int(self.active_backend) == 1 else "cpu_rayon",
            "self_intersections": int(self.self_intersections),
        }


assert ctypes.sizeof(DiagnosticsPodC) == 64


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
    core_root = Path(__file__).resolve().parents[2]
    candidates = [
        core_root / "rust" / "build" / "libgarment_ffi.so",
        core_root / "rust" / "target" / "release" / "libgarment_ffi.so",
        Path("/tmp/mrelay_t5/release/libgarment_ffi.so"),
        Path("/tmp/mrelay_garment_target/release/libgarment_ffi.so"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


# All dedicated v0.3.0 JSON-in/JSON-out C ABI symbols
_DEDICATED_JSON_FFI_SYMBOLS: tuple[str, ...] = (
    "garment_pattern_promote_to_brep",
    "garment_pattern_tessellate_brep",
    "garment_pattern_compute_cut_loop",
    "garment_pattern_propagate_symmetry",
    "garment_pattern_walk_pattern",
    "garment_pattern_cut_by_polyline",
    "garment_pattern_cut_and_sew",
    "garment_pattern_merge",
    "garment_pattern_unfold",
    "garment_pattern_add_edge_dart",
    "garment_pattern_rotate_dart",
    "garment_pattern_slash_and_spread",
    "garment_pattern_set_edge_seam_allowance",
    "garment_pattern_trace_internal_shape",
    "garment_pattern_convert_line_to_hole",
    "garment_pattern_add_notch",
    "garment_pattern_add_internal_dart",
    "garment_pattern_grade_pointwise",
    "garment_pattern_export_rul",
    "garment_pattern_import_rul",
    "garment_seam_remap_after_edit",
    "garment_seam_sync_anchors_from_notches",
    "garment_mesh_inspect_quality",
    # v0.4.0 MD Core & Pattern Healing exports
    "garment_pattern_heal_dxf_json",
    "garment_seam_auto_infer_json",
    "garment_seam_check_lengths_json",
    "garment_uv_pack_json",
    "garment_mesh_export_thick_obj",
    "garment_topstitch_polylines_json",
)


class NativeGarmentSession:
    """Persistent Rust solver session with zero-copy NumPy views, AVBD-Schur-PAA v3 stepping, and Adjoint gradients."""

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

    def set_config_v3(self, config_v3: dict[str, Any]) -> None:
        """Apply a `SolverConfigV3` configuration onto this live solver handle."""
        h = self._require_open()
        cfg_bytes = json.dumps(config_v3).encode("utf-8")
        rc = self._lib.garment_solver_set_config_v3(h, cfg_bytes)
        if rc != 0:
            raise GarmentFfiError(rc, "garment_solver_set_config_v3 failed")

    def step_v3(self) -> dict[str, Any]:
        """Advance one frame with the 2026-2027 `AvbdSchurPaa` solver core."""
        h = self._require_open()
        diag = DiagnosticsPodC()
        rc = self._lib.garment_solver_step_v3(h, ctypes.byref(diag))
        if rc != 0:
            raise GarmentFfiError(rc, "garment_solver_step_v3 failed")
        return diag.to_dict()

    def drape_v3(self, frames: int = 1) -> dict[str, Any]:
        """Run multi-frame (and multi-layer ordered) draping with the `AvbdSchurPaa` solver core."""
        h = self._require_open()
        diag = DiagnosticsPodC()
        rc = self._lib.garment_solver_drape_v3(
            h,
            ctypes.c_uint32(max(1, int(frames))),
            ctypes.byref(diag),
        )
        if rc != 0:
            raise GarmentFfiError(rc, "garment_solver_drape_v3 failed")
        return diag.to_dict()

    def compute_adjoint_sensitivity(
        self,
        target_positions: np.ndarray | list[list[float]],
        vertex_weights: np.ndarray | list[float] | None = None,
    ) -> dict[str, Any]:
        """Compute implicit-function-theorem adjoint sensitivities against `target_positions`."""
        h = self._require_open()
        targets = np.ascontiguousarray(target_positions, dtype=np.float32)
        if targets.ndim != 2 or targets.shape[1] != 3:
            raise ValueError(f"target_positions must have shape (V, 3), got {targets.shape}")
        n_verts = int(targets.shape[0])
        t_ptr = targets.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        if vertex_weights is not None:
            weights = np.ascontiguousarray(vertex_weights, dtype=np.float32)
            if weights.ndim != 1 or weights.shape[0] != n_verts:
                raise ValueError(f"vertex_weights must have shape ({n_verts},), got {weights.shape}")
            w_ptr = weights.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            w_ptr = ctypes.POINTER(ctypes.c_float)()

        return self._bridge._call_json_out(
            self._lib.garment_solver_adjoint_sensitivity,
            h,
            t_ptr,
            w_ptr,
            ctypes.c_size_t(n_verts),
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

        for sym in (
            "mrelay_garment_mesh_panel_json",
            "mrelay_pattern_op_json",
            "mrelay_garment_run_pipeline_json",
            *_DEDICATED_JSON_FFI_SYMBOLS,
        ):
            fn = getattr(self._lib, sym)
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            fn.restype = ctypes.c_int32

        # Stateful zero-copy solver handle API (legacy + v0.3.0 aliases)
        for sym in ("mrelay_solver_create", "garment_solver_create"):
            fn = getattr(self._lib, sym)
            fn.argtypes = [
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            fn.restype = ctypes.c_int32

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

        for sym in ("mrelay_solver_destroy", "garment_solver_destroy"):
            fn = getattr(self._lib, sym)
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = None

        # v0.3.0 Solver V3 & Differentiable Adjoint C ABI
        self._lib.garment_solver_set_config_v3.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self._lib.garment_solver_set_config_v3.restype = ctypes.c_int32

        self._lib.garment_solver_step_v3.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(DiagnosticsPodC),
        ]
        self._lib.garment_solver_step_v3.restype = ctypes.c_int32

        self._lib.garment_solver_drape_v3.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(DiagnosticsPodC),
        ]
        self._lib.garment_solver_drape_v3.restype = ctypes.c_int32

        self._lib.garment_solver_adjoint_sensitivity.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.garment_solver_adjoint_sensitivity.restype = ctypes.c_int32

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

    def _call_dedicated_json(self, symbol: str, payload: dict[str, Any], initial_cap: int = 524_288) -> Any:
        fn = getattr(self._lib, symbol)
        req_bytes = json.dumps(payload).encode("utf-8")
        return self._call_json_out(fn, req_bytes, initial_cap=initial_cap)

    def presets(self) -> list[dict[str, Any]]:
        return self._call_json_out(self._lib.mrelay_garment_presets_json, initial_cap=65_536)

    def mesh_panel(self, panel_spec: dict[str, Any]) -> dict[str, Any]:
        req_bytes = json.dumps(panel_spec).encode("utf-8")
        return self._call_json_out(
            self._lib.mrelay_garment_mesh_panel_json,
            req_bytes,
            initial_cap=262_144,
        )

    def inspect_mesh_quality(self, panel_spec: dict[str, Any]) -> dict[str, Any]:
        return self._call_dedicated_json("garment_mesh_inspect_quality", {"panel": panel_spec}, initial_cap=65_536)

    def pattern_op(self, request: dict[str, Any]) -> Any:
        req_bytes = json.dumps(request).encode("utf-8")
        return self._call_json_out(
            self._lib.mrelay_pattern_op_json,
            req_bytes,
            initial_cap=524_288,
        )

    # --- Dedicated v0.3.0 Pattern B-Rep & CAD wrappers ---

    def promote_to_brep(self, panel: dict[str, Any]) -> dict[str, Any]:
        return self._call_dedicated_json("garment_pattern_promote_to_brep", {"panel": panel})

    def tessellate_brep(self, panel: dict[str, Any], chord_tol_m: float = 0.001) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_tessellate_brep",
            {"panel": panel, "chord_tol_m": float(chord_tol_m)},
        )

    def compute_cut_loop(self, panel: dict[str, Any]) -> dict[str, Any]:
        return self._call_dedicated_json("garment_pattern_compute_cut_loop", {"panel": panel})

    def set_edge_seam_allowance(
        self, panel: dict[str, Any], edge_name: str, allowance_mm: float
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_set_edge_seam_allowance",
            {"panel": panel, "edge_name": edge_name, "allowance_mm": float(allowance_mm)},
        )

    def propagate_symmetry(
        self,
        panels: list[dict[str, Any]],
        seams: list[dict[str, Any]],
        edited_panel_id: str,
        links: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_propagate_symmetry",
            {
                "panels": panels,
                "seams": seams,
                "edited_panel_id": edited_panel_id,
                "links": links,
            },
        )

    def walk_pattern(
        self,
        stationary: dict[str, Any],
        stat_edge: str,
        mobile: dict[str, Any],
        mob_edge: str,
        u_walk: float = 0.5,
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_walk_pattern",
            {
                "stationary": stationary,
                "stat_edge": stat_edge,
                "mobile": mobile,
                "mob_edge": mob_edge,
                "u_walk": float(u_walk),
            },
        )

    def cut_by_polyline(
        self,
        panel: dict[str, Any],
        polyline: list[list[float]],
        new_id_a: str,
        new_id_b: str,
        seam_id: str,
        sew: bool = True,
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_cut_by_polyline",
            {
                "panel": panel,
                "polyline": [[float(p[0]), float(p[1])] for p in polyline],
                "new_id_a": new_id_a,
                "new_id_b": new_id_b,
                "seam_id": seam_id,
                "sew": bool(sew),
            },
        )

    def cut_and_sew(
        self,
        panel: dict[str, Any],
        cut_p0: list[float],
        cut_p1: list[float],
        new_id_a: str,
        new_id_b: str,
        seam_id: str,
        sew: bool = True,
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_cut_and_sew",
            {
                "panel": panel,
                "cut_p0": [float(cut_p0[0]), float(cut_p0[1])],
                "cut_p1": [float(cut_p1[0]), float(cut_p1[1])],
                "new_id_a": new_id_a,
                "new_id_b": new_id_b,
                "seam_id": seam_id,
                "sew": bool(sew),
            },
        )

    def merge_panels(
        self,
        panel_a: dict[str, Any],
        edge_a: str,
        panel_b: dict[str, Any],
        edge_b: str,
        merged_id: str,
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_merge",
            {
                "panel_a": panel_a,
                "edge_a": edge_a,
                "panel_b": panel_b,
                "edge_b": edge_b,
                "merged_id": merged_id,
            },
        )

    def unfold_panel(
        self, panel: dict[str, Any], fold_edge_name: str, new_id: str
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_unfold",
            {"panel": panel, "fold_edge_name": fold_edge_name, "new_id": new_id},
        )

    def add_edge_dart(
        self,
        panel: dict[str, Any],
        edge_name: str,
        center_u: float,
        dart_width_m: float,
        dart_depth_m: float,
        dart_name: str,
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_add_edge_dart",
            {
                "panel": panel,
                "edge_name": edge_name,
                "center_u": float(center_u),
                "dart_width_m": float(dart_width_m),
                "dart_depth_m": float(dart_depth_m),
                "dart_name": dart_name,
            },
        )

    def add_internal_dart(
        self,
        panel: dict[str, Any],
        center_xy: list[float],
        length_m: float,
        width_m: float,
        dart_id: str = "internal_dart",
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_add_internal_dart",
            {
                "panel": panel,
                "center_xy": [float(center_xy[0]), float(center_xy[1])],
                "length_m": float(length_m),
                "width_m": float(width_m),
                "dart_id": dart_id,
            },
        )

    def rotate_dart(
        self,
        panel: dict[str, Any],
        dart_leg_a: str,
        dart_leg_b: str,
        pivot_xy: list[float],
        target_edge_name: str,
        target_u: float = 0.5,
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_rotate_dart",
            {
                "panel": panel,
                "dart_leg_a": dart_leg_a,
                "dart_leg_b": dart_leg_b,
                "pivot_xy": [float(pivot_xy[0]), float(pivot_xy[1])],
                "target_edge_name": target_edge_name,
                "target_u": float(target_u),
            },
        )

    def slash_and_spread(
        self,
        panel: dict[str, Any],
        slash_edge_name: str,
        slash_u: float,
        hinge_xy: list[float],
        amount: float,
        mode: str = "pivot_angle_deg",
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_slash_and_spread",
            {
                "panel": panel,
                "slash_edge_name": slash_edge_name,
                "slash_u": float(slash_u),
                "hinge_xy": [float(hinge_xy[0]), float(hinge_xy[1])],
                "amount": float(amount),
                "mode": mode,
            },
        )

    def trace_internal_shape(
        self, panel: dict[str, Any], line_ids: list[str], new_panel_id: str
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_trace_internal_shape",
            {"panel": panel, "line_ids": list(line_ids), "new_panel_id": new_panel_id},
        )

    def convert_line_to_hole(self, panel: dict[str, Any], line_id: str) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_convert_line_to_hole",
            {"panel": panel, "line_id": line_id},
        )

    def add_notch(self, panel: dict[str, Any], notch: dict[str, Any]) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_add_notch",
            {"panel": panel, "notch": notch},
        )

    def grade_pointwise(
        self,
        panel: dict[str, Any],
        rules: list[dict[str, Any]],
        size_steps: float = 1.0,
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_grade_pointwise",
            {"panel": panel, "rules": rules, "size_steps": float(size_steps)},
        )

    def export_rul(self, panel_id: str, table: dict[str, Any]) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_export_rul",
            {"panel_id": panel_id, "table": table},
        )

    def import_rul(self, rul_text: str) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_pattern_import_rul",
            {"rul_text": rul_text},
        )

    # --- Seam Topology Remapping & Notch Sync ---

    def remap_topology_after_edit(
        self,
        seams: list[dict[str, Any]],
        elastics: list[dict[str, Any]],
        trims: list[dict[str, Any]],
        remap_report: dict[str, Any],
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_seam_remap_after_edit",
            {
                "seams": seams,
                "elastics": elastics,
                "trims": trims,
                "remap_report": remap_report,
            },
        )

    def sync_seam_anchors_from_notches(
        self,
        panels: list[dict[str, Any]],
        seam: dict[str, Any] | None = None,
        seams: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"panels": panels}
        if seam is not None:
            payload["seam"] = seam
        else:
            payload["seams"] = list(seams or [])
        return self._call_dedicated_json("garment_seam_sync_anchors_from_notches", payload)

    # --- v0.4.0 MD Core, Pattern Healing, Auto-Sew, UV Packing & Thick OBJ ---

    def heal_dxf(
        self,
        dxf_text: str,
        unit_override: str | None = None,
        rdp_eps_mm: float = 0.0,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "dxf_text": dxf_text,
            "rdp_eps_mm": float(rdp_eps_mm),
        }
        if unit_override is not None:
            payload["unit_override"] = str(unit_override)
        return self._call_dedicated_json("garment_pattern_heal_dxf_json", payload, initial_cap=1_048_576)

    def layer_clone_panel(
        self,
        panel: dict[str, Any],
        offset_direction: str = "over",
        new_id: str = "",
    ) -> dict[str, Any]:
        return self.pattern_op(
            {
                "op": "layer_clone",
                "panel": panel,
                "offset_direction": str(offset_direction),
                "new_id": str(new_id),
            }
        )

    def auto_infer_seams(
        self,
        panels: list[dict[str, Any]],
        length_tol_pct: float = 0.15,
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_seam_auto_infer_json",
            {"panels": panels, "length_tol_pct": float(length_tol_pct)},
        )

    def check_sewing_lengths(
        self,
        panels: list[dict[str, Any]],
        seams: list[dict[str, Any]],
        threshold_mm: float = 25.4,
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_seam_check_lengths_json",
            {"panels": panels, "seams": seams, "threshold_mm": float(threshold_mm)},
        )

    def pack_panel_uvs(
        self,
        panels: list[dict[str, Any]],
        margin: float = 0.01,
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_uv_pack_json",
            {"panels": panels, "margin": float(margin)},
        )

    def export_thick_obj(
        self,
        verts: Any,
        tris: Any,
        panel_ids: list[str] | None = None,
        panel_vertex_offsets: list[int] | None = None,
        panel_thickness_mm: list[float] | None = None,
        uvs: Any | None = None,
    ) -> dict[str, Any]:
        v_list = verts.tolist() if isinstance(verts, np.ndarray) else list(verts)
        t_list = tris.tolist() if isinstance(tris, np.ndarray) else list(tris)
        payload: dict[str, Any] = {
            "verts": v_list,
            "tris": t_list,
            "panel_ids": list(panel_ids or []),
            "panel_vertex_offsets": [int(x) for x in (panel_vertex_offsets or [])],
            "panel_thickness_mm": [float(x) for x in (panel_thickness_mm or [])],
        }
        if uvs is not None:
            payload["uvs"] = uvs.tolist() if isinstance(uvs, np.ndarray) else list(uvs)
        return self._call_dedicated_json(
            "garment_mesh_export_thick_obj",
            payload,
            initial_cap=2_097_152,
        )

    def topstitch_polylines(
        self,
        panel: dict[str, Any],
        spec: dict[str, Any],
    ) -> dict[str, Any]:
        return self._call_dedicated_json(
            "garment_topstitch_polylines_json",
            {"panel": panel, "spec": spec},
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


def inspect_mesh_quality(panel_spec: dict[str, Any]) -> dict[str, Any]:
    return get_bridge().inspect_mesh_quality(panel_spec)


def pattern_op(request: dict[str, Any]) -> Any:
    return get_bridge().pattern_op(request)


def promote_to_brep(panel: dict[str, Any]) -> dict[str, Any]:
    return get_bridge().promote_to_brep(panel)


def tessellate_brep(panel: dict[str, Any], chord_tol_m: float = 0.001) -> dict[str, Any]:
    return get_bridge().tessellate_brep(panel, chord_tol_m=chord_tol_m)


def compute_cut_loop(panel: dict[str, Any]) -> dict[str, Any]:
    return get_bridge().compute_cut_loop(panel)


def set_edge_seam_allowance(panel: dict[str, Any], edge_name: str, allowance_mm: float) -> dict[str, Any]:
    return get_bridge().set_edge_seam_allowance(panel, edge_name, allowance_mm)


def propagate_symmetry(
    panels: list[dict[str, Any]],
    seams: list[dict[str, Any]],
    edited_panel_id: str,
    links: list[dict[str, Any]],
) -> dict[str, Any]:
    return get_bridge().propagate_symmetry(panels, seams, edited_panel_id, links)


def walk_pattern(
    stationary: dict[str, Any],
    stat_edge: str,
    mobile: dict[str, Any],
    mob_edge: str,
    u_walk: float = 0.5,
) -> dict[str, Any]:
    return get_bridge().walk_pattern(stationary, stat_edge, mobile, mob_edge, u_walk=u_walk)


def cut_by_polyline(
    panel: dict[str, Any],
    polyline: list[list[float]],
    new_id_a: str,
    new_id_b: str,
    seam_id: str,
    sew: bool = True,
) -> dict[str, Any]:
    return get_bridge().cut_by_polyline(panel, polyline, new_id_a, new_id_b, seam_id, sew=sew)


def cut_and_sew(
    panel: dict[str, Any],
    cut_p0: list[float],
    cut_p1: list[float],
    new_id_a: str,
    new_id_b: str,
    seam_id: str,
    sew: bool = True,
) -> dict[str, Any]:
    return get_bridge().cut_and_sew(panel, cut_p0, cut_p1, new_id_a, new_id_b, seam_id, sew=sew)


def merge_panels(
    panel_a: dict[str, Any],
    edge_a: str,
    panel_b: dict[str, Any],
    edge_b: str,
    merged_id: str,
) -> dict[str, Any]:
    return get_bridge().merge_panels(panel_a, edge_a, panel_b, edge_b, merged_id)


def unfold_panel(panel: dict[str, Any], fold_edge_name: str, new_id: str) -> dict[str, Any]:
    return get_bridge().unfold_panel(panel, fold_edge_name, new_id)


def add_edge_dart(
    panel: dict[str, Any],
    edge_name: str,
    center_u: float,
    dart_width_m: float,
    dart_depth_m: float,
    dart_name: str,
) -> dict[str, Any]:
    return get_bridge().add_edge_dart(panel, edge_name, center_u, dart_width_m, dart_depth_m, dart_name)


def add_internal_dart_native(
    panel: dict[str, Any],
    center_xy: list[float],
    length_m: float,
    width_m: float,
    dart_id: str = "internal_dart",
) -> dict[str, Any]:
    return get_bridge().add_internal_dart(panel, center_xy, length_m, width_m, dart_id=dart_id)


def rotate_dart(
    panel: dict[str, Any],
    dart_leg_a: str,
    dart_leg_b: str,
    pivot_xy: list[float],
    target_edge_name: str,
    target_u: float = 0.5,
) -> dict[str, Any]:
    return get_bridge().rotate_dart(panel, dart_leg_a, dart_leg_b, pivot_xy, target_edge_name, target_u=target_u)


def slash_and_spread(
    panel: dict[str, Any],
    slash_edge_name: str,
    slash_u: float,
    hinge_xy: list[float],
    amount: float,
    mode: str = "pivot_angle_deg",
) -> dict[str, Any]:
    return get_bridge().slash_and_spread(panel, slash_edge_name, slash_u, hinge_xy, amount, mode=mode)


def trace_internal_shape(panel: dict[str, Any], line_ids: list[str], new_panel_id: str) -> dict[str, Any]:
    return get_bridge().trace_internal_shape(panel, line_ids, new_panel_id)


def convert_line_to_hole(panel: dict[str, Any], line_id: str) -> dict[str, Any]:
    return get_bridge().convert_line_to_hole(panel, line_id)


def add_notch(panel: dict[str, Any], notch: dict[str, Any]) -> dict[str, Any]:
    return get_bridge().add_notch(panel, notch)


def grade_pointwise(
    panel: dict[str, Any],
    rules: list[dict[str, Any]],
    size_steps: float = 1.0,
) -> dict[str, Any]:
    return get_bridge().grade_pointwise(panel, rules, size_steps=size_steps)


def export_rul(panel_id: str, table: dict[str, Any]) -> dict[str, Any]:
    return get_bridge().export_rul(panel_id, table)


def import_rul(rul_text: str) -> dict[str, Any]:
    return get_bridge().import_rul(rul_text)


def remap_topology_after_edit(
    seams: list[dict[str, Any]],
    elastics: list[dict[str, Any]],
    trims: list[dict[str, Any]],
    remap_report: dict[str, Any],
) -> dict[str, Any]:
    return get_bridge().remap_topology_after_edit(seams, elastics, trims, remap_report)


def sync_seam_anchors_from_notches(
    panels: list[dict[str, Any]],
    seam: dict[str, Any] | None = None,
    seams: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return get_bridge().sync_seam_anchors_from_notches(panels, seam=seam, seams=seams)


def heal_dxf(
    dxf_text: str,
    unit_override: str | None = None,
    rdp_eps_mm: float = 0.0,
) -> dict[str, Any]:
    return get_bridge().heal_dxf(dxf_text, unit_override=unit_override, rdp_eps_mm=rdp_eps_mm)


def layer_clone_panel(
    panel: dict[str, Any],
    offset_direction: str = "over",
    new_id: str = "",
) -> dict[str, Any]:
    return get_bridge().layer_clone_panel(panel, offset_direction=offset_direction, new_id=new_id)


def auto_infer_seams(
    panels: list[dict[str, Any]],
    length_tol_pct: float = 0.15,
) -> dict[str, Any]:
    return get_bridge().auto_infer_seams(panels, length_tol_pct=length_tol_pct)


def check_sewing_lengths(
    panels: list[dict[str, Any]],
    seams: list[dict[str, Any]],
    threshold_mm: float = 25.4,
) -> dict[str, Any]:
    return get_bridge().check_sewing_lengths(panels, seams, threshold_mm=threshold_mm)


def pack_panel_uvs(
    panels: list[dict[str, Any]],
    margin: float = 0.01,
) -> dict[str, Any]:
    return get_bridge().pack_panel_uvs(panels, margin=margin)


def export_thick_obj(
    verts: Any,
    tris: Any,
    panel_ids: list[str] | None = None,
    panel_vertex_offsets: list[int] | None = None,
    panel_thickness_mm: list[float] | None = None,
    uvs: Any | None = None,
) -> dict[str, Any]:
    return get_bridge().export_thick_obj(
        verts,
        tris,
        panel_ids=panel_ids,
        panel_vertex_offsets=panel_vertex_offsets,
        panel_thickness_mm=panel_thickness_mm,
        uvs=uvs,
    )


def topstitch_polylines(panel: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    return get_bridge().topstitch_polylines(panel, spec)


def run_pipeline(request: dict[str, Any]) -> dict[str, Any]:
    return get_bridge().run_pipeline(request)


def create_solver_session(request: dict[str, Any]) -> NativeGarmentSession:
    return get_bridge().create_solver_session(request)
