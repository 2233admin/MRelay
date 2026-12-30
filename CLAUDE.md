# MRelay Coding Agent Guardrails & Protected Fitting Zone

> Applies to all automated coding agents (including Claude Code / `claudeMaster/*` branches).

## 1. Protected Numerical Fitting & Guard Zone (DO NOT OVERWRITE OR WEAKEN)

The following paths contain empirically benchmarked, pure-NumPy numerical solvers and their CI tamper-evident guard:

- `src/mrelay/fitting/` (`robust_lm.py`, `surface_opt.py`, `turnaround.py`, `topology.py`, `__init__.py`)
- `# PROTECTED-FITTING-HOOK: BEGIN ... END` regions inside:
  - `src/mrelay/lookdev/picture_camera.py`
  - `src/mrelay/character/plate.py`
  - `src/mrelay/character/head.py`
  - `src/mrelay/character/trace.py`
- `tests/unit/test_fitting_guard.py`
- `tests/unit/fitting_golden.json`
- `tools/reseal_fitting_guard.py`
- `.github/CODEOWNERS` and `.github/workflows/unit.yml`

### Hard Prohibitions
1. **NEVER simplify or revert** Huber-IRLS Levenberg-Marquardt, vectorized PSOR draping, SVD-guarded RBF, Gauss-Newton sphere fitting, admissible A* pathing, epipolar turnaround reconciliation, or zero-drift PUCT-MCTS repair back to naive L2 / Jacobi / unguarded `np.linalg.solve` / Dijkstra.
2. **NEVER loosen tolerances, delete assertions, or skip tests** in `tests/unit/test_fitting_guard.py`.
3. **NEVER run `tools/reseal_fitting_guard.py` or edit `tests/unit/fitting_golden.json`** unless the human maintainer (`@2233admin`) has explicitly instructed you in writing to update the golden seal for a specific reviewed change.
4. **NEVER introduce `bpy`, `scipy`, `subprocess`, `urllib`, `requests`, or dynamic execution (`eval`/`exec`/`importlib`)** into `src/mrelay/fitting/`.

## 2. Mandatory Pre-PR Verification

Before opening or updating any pull request, run:

```bash
uv run --python 3.13 --with pytest --with pytest-timeout --with numpy pytest tests/unit/test_fitting_guard.py tests/unit/test_boundaries.py
uvx ruff check . && uvx ruff format --check .
```

If `test_fitting_tamper_evident_sha256_seal` fails, stop and revert unintended edits to protected files instead of bypassing the check.
