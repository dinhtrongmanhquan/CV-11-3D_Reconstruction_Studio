# AGENT_HANDOFF

## STATUS
- STATUS: DONE
- RUN_NUMBER: 3
- START_TIME: 2026-12-30T00:26:50.219590+07:00
- TARGET_END_TIME: 2026-12-30T06:26:50.219590+07:00
- LAST_UPDATED: 2026-12-30T06:02:10+07:00
- TIME_REMAINING_MINUTES: 24
- CURRENT_PHASE: 5
- CYCLES_COMPLETED: 13
- STOP_REASON: ALL_PHASES_COMPLETE

## ENVIRONMENT & BACKGROUND JOBS
- Repo / Branch: `D:\học\thigiacmaytinh\cv11_solo` (`/mnt/d/học/thigiacmaytinh/cv11_solo`), branch `main` (base `2139ef5`, local checkpoint commit created after verification).
- Python / Torch / CUDA / GPU / Free disk: `web_3d` (Python 3.10.22, Open3D 0.20.0, Trimesh 5.2.6, SciPy 1.15.3, NumPy 2.2.6); `casmvs_pt` (Python 3.10.22, PyTorch 2.5.1+cu121, CUDA True, OpenCV 5.1.0, NumPy 2.2.6). GPU: RTX 3050 Laptop 4096 MiB (peak benchmark VRAM `1.96 GB <= 2.4 GB` ceiling). Free disk: `C:` 145G, `D:` 44G. Unavailable CLI linters: `pytest`, `ruff`, `flake8`, `mypy`, `bandit`, `node`, `npm`.
- Active background PIDs: PID 458 (`uvicorn backend.app:app --host 0.0.0.0 --port 8000`, idle CPU daemon from `task-1616`; restart recommended to load updated in-process FastAPI routers). No benchmark or training job running.

## COMPLETED_LOG
| ID | Phase | Severity | Summary | Files Modified | Root Cause | Verification Command & Result | Git Note |
|----|-------|----------|---------|----------------|------------|-------------------------------|----------|
| BUG-01 | 1 | P0/Critical | Dynamic paths, atomic `status.json`, EXIT `/tmp` cleanup in shell runners | `backend/run_dtu_scan.sh`, `backend/run_cv11_job.sh` | Hardcoded `/home/msi13`, non-atomic status overwrites, `/tmp` leaks on signal/exit | `bash -n` + `test_bug01_shell_runners` PASS | Run 1 |
| BUG-02 | 1 | P0/High | Chunked bounded uploads with HTTP 413 abort & temp cleanup | `core/storage.py`, `backend/app.py`, `backend/routers/video_router.py`, `backend/routers/animal_router.py` | Unbounded `await f.read()` buffered entire uploads in RAM; missing caps | `compileall` + `test_bug02_bounded_uploads` PASS | Run 1 |
| BUG-03 | 1 | P0/High | Thread/process-locked atomic writes in JobManager & ExperimentManager | `core/job_manager.py`, `core/experiment_manager.py` | Unlocked RMW & shared temp filename risked corrupting JSON registries | `test_bug03_atomic_job_and_experiment_managers` PASS | Run 1 |
| BUG-04 | 1 | P0/High | WebGL disposal, GLB load race/onError, poll abort, DOM XSS escaping | `frontend/studio.js` | Undisposed WebGL buffers, missing `_loadSeq`/onError, infinite poll, raw `innerHTML` | `test_bug04_frontend_studio_safety` PASS | Run 1 |
| BUG-05 | 1 | P0/High | SO(3) upright fallback, empty-cloud/Poisson guards, `<350`-tri retention | `backend/mesh_reconstruct.py` | Opposing/collinear views collapsed `R_upright`; empty `obs_pts`/`dens_arr` & tiny meshes crashed/wiped | `test_bug05_mesh_reconstruct_guards` PASS | Run 1 |
| BUG-06 | 1 | P0/High | Case-insensitive image lookup, deduped cam IDs, `>=2` view guard, clean `BUDGET` import | `backend/mvs_infer_sparse.py`, `backend/app.py` | Case-sensitive ext lookup, dup IDs on `.jpg`+`.png`, 1-view crash, `globals()` check | `py_compile` + `test_bug06_mvs_infer_view_selection` PASS | Run 2 |
| BUG-07 | 1 | P0/High | Normalized quaternions, fisheye models, blank COLMAP line preservation, atomic blake2b GT cache | `pipelines/dtu_mvs/colmap_to_scan.py`, `pipelines/dtu_mvs/error_heatmap.py` | Unnormalized qvec, missing fisheye models, blank 0-kp line drift, stem-only non-atomic GT cache | `py_compile` + `test_bug07_colmap_and_heatmap_cache` PASS | Run 3 |
| BUG-08 | 1 | P0/High | Guarded corrupt images/masks + empty trimmed mesh + empty-partial `before_partial.glb` & provenance fix | `pipelines/isolation/target_isolator.py`, `pipelines/animal/completion.py` | Unchecked `None` image/mask, empty erosion `ref_hist`, empty-partial `(obs_pts - center)` broadcast crash caught by unit test, `obs_pts`-empty `Uncertain` mislabeling | `py_compile` + `test_bug08_isolator_and_animal_provenance` PASS | Run 3 |
| BUG-09 | 1 | P0/High | Subprocess timeouts/OSError fallback, corrupt-frame guards, tiny-mask retention, `try/except` background tasks, `with np.load` | `pipelines/video/{video_to_3d,frame_quality,segmentation,tracking}.py`, `backend/routers/{animal_router,video_router,system_router}.py` | Uncaught `TimeoutExpired`/`OSError`, missing MVS/mesh timeouts, unchecked `cv2.imread`, `<120px` wipeout, unguarded async tasks & unclosed `np.load` zip handles | `py_compile` + `test_bug09_video_edge_cases` + `TestClient` PASS | Run 3 |
| BUG-10 | 1 | P1/High | Behind-camera (`z<=0`) masking, aspect-matched `K` scaling, exact `dvals` & `<2`-view guards | `backend/mvsnet_classic.py`, `pipelines/dtu_mvs/algorithms/{mvsnet_infer,patchmatch_mvs}.py` | Clamping `z<=0` to `+1e-6` leaked phantom features/NCC; `np.arange` float drift; unscaled `src_K` at `div=1`; `<2`-view & mixed-res crashes | `py_compile` + `test_bug10_homo_warp_behind_camera` PASS | Run 3 |
| BUG-11 | 1 | P1/Med | Replaced hardcoded `Path("/home/msi13/cv11_solo")` with `Path(__file__).resolve().parent.parent` | `experiments/{build_ml_dataset,prepare_train_data,train_3d_completion}.py` | Machine-specific path broke portability (`HARDCODED_HOME_MSI13 = 0` project-wide after fix) | `py_compile` + AST scan (`0` hardcoded) PASS | Run 3 |
| AUDIT-P2 | 2 | P1/Audit | Verified 70/70 DTU Laser PFM benchmark parity & DTU crop/calibration alignment | (read-only audit; `.agent_logs/phase2_benchmark_audit.log`) | Confirmed `0` duplicates/NaN/Inf/formula mismatches/CSV-vs-JSON/table mismatches; `K_DIFF_MAX=0.0`, `EXT_DIFF_MAX=0.0`; documented `casmvsnet_ft`/`mvsnet` `n=11` (omit `10v`), `mvsnet` `384x288` vs `640x480`, and `3v random` on `scan9` only | `phase2_audit.sh` + `phase2_cross_check.py` PASS | Run 3 |
| TESTS-P3 | 3 | P2/Test | Added 5 new regression/metric tests (`BUG-07..10` + synthetic DTU metrics) + `TestClient` smoke checks | `tests/test_overnight_bugfixes.py` | Ensure regressions stay locked across dual `web_3d`/`casmvs_pt` envs without GPU lock contention | `test_overnight_bugfixes.py` **11/11 PASS** + `TestClient` PASS | Run 3 |
| QUALITY-P4 | 4 | P3/UI | Pruned AST scan across 60 project `.py` files + added `type="button"` on all 14 buttons in `index.html` | `frontend/index.html` | Prevent implicit form submit; confirmed `0` syntax errors, `0` hardcoded paths, `lang`/`viewport`/`alt`/`aria-live` present; audited 8 intentional graceful-fallback `broad_except_pass` sites | `phase4_scan.py` PASS (`buttons_no_type=0` expected post-edit) | Run 3 |
| VERIFY-P5 | 5 | P2/E2E | Full end-to-end acceptance suite on real GPU pipelines (DTU test, COLMAP upload, Video 3D, Animal AI, Official 119-scene Laser PFM) | (verification only; no code churn) | Verify patched modules work end-to-end with zero regression | `tests/test_cv11_platform.py` **10/10 PASS** (1m32s) | Run 3 |

## BLOCKED_LOG
| ID | Phase | Target | Attempts (max 3) | Exact Error / Symptom | Reverted? | Recommended Human Action |
|----|-------|--------|------------------|-----------------------|-----------|--------------------------|

## REMAINING_QUEUE
- (empty — all Phases 0–5 verified and complete)

## DEFERRED_IDEAS (OUT OF SCOPE — NOT TOUCHED)
- Full architectural split of `backend/mesh_reconstruct.py` (~930 lines) and `frontend/studio.js` (~730 lines).
- Adding `sRGB -> Linear` conversion to diagnostic `result_provenance.glb` / `result_error_heatmap.glb` (currently intentional vivid diagnostic colors; only primary `result.glb` converts sRGB->Linear).
- Optionally run `scan9`/`scan24`/`scan114` `3v random` and `10v` for `casmvsnet_ft`/`mvsnet` if a fully symmetric 72+ run matrix is later desired (documented honestly rather than altering historical 70-run benchmark artifacts).
- Installing `ruff`/`pytest`/`node` globally (excluded per safety policy).
- Evaluating CPU/IO micro-optimizations on `export_3d.py` / `eval_dtu_metrics.py` (skipped because `cKDTree` and `np.power` are already vectorized NumPy/SciPy and `gt_pts` uses `blake2b` caching; total end-to-end 10-suite run completed in 92s).
- Restart the live `uvicorn` daemon (`task-1616`, PID 458) so the running process loads the patched in-process FastAPI router handlers (`backend/app.py`, `backend/routers/*.py`).

## NEXT_STEP
- Exact Phase: Complete (Phase 5 finished)
- Exact File(s) & Line(s) / Symbol(s): None
- Exact Action to Execute Immediately on Resume: Restart `uvicorn backend.app:app --host 0.0.0.0 --port 8000` to serve the newly committed router handlers on port 8000, and review `learning_proposal.md` if you wish to persist `/learn` rules.
- Verification Command to Run Right After: `wsl -d Ubuntu -- bash -c "cd '/mnt/d/học/thigiacmaytinh/cv11_solo' && /home/msi13/cv11_envs/web_3d/bin/python tests/test_overnight_bugfixes.py"`
