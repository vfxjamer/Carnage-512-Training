# Carnage-512 Training

Compact 1v1 Rocket League PPO trainer (`{512, 512, 256}` policy and critic, **991,085 parameters** vs `13,401,197` in `Carnage-Lite-Training`) built for fast iteration on new training tactics (such as GCO) and reward experiments.

## Key differences from Carnage-Lite-Training

- **Smaller default network:** `{512, 512, 256}` on GPU (`509,292` policy + `481,793` critic = **`991,085` params**, `13.5×` smaller), `{64, 64}` on CPU. Override anytime with `--layers 512,512,256`.
- **50M-only checkpoints:** `LearnerConfig::saveOnlyOnInterval = true`, `tsPerSave = 50,000,000`, and `checkpointsToKeep = -1`. Checkpoints are written **only** when crossing a 50M-timestep boundary (no ad-hoc save folders on stop, quit, or phase exit).
- **No replay bloat:** unused `rlgym_play/replay_chunks/` (587 MB) excluded from this repository.
- **No hardcoded credentials:** `kDefaultWandbApiKey` is empty; pass `--wandb-key` or set `WANDB_API_KEY`.
- **Clean W&B defaults:** project `Carnage-512-Training`, run name/ID `Carnage-512-GCO`.

## Enabled phase settings (1v1, P1–P4)

| Phase | Timesteps | Batch / Iter | Minibatch | Epochs | LR (policy & critic) | Gamma | Old version chance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (Touch) | 0 → 50M | 100,000 | 25,000 | 2 | `2e-4` | `0.990` | `0.00` |
| 1.5 (Score & Defend) | 50M → 100M | 100,000 | 25,000 | 2 | `2e-4` | `0.990` | `0.00` |
| 2 (GCO) | 100M → 1B | 200,000 | 25,000 | 2 | `1e-4` | `0.993` | `0.00` |
| 3 (GCO) | 1B → 10B | 400,000 | 25,000 | 2 | `0.8e-4` | `0.995` | `0.15` |
| 4 (GCO) | 10B → 40B, 40B+ | 1,000,000 | 25,000 | 2 | `0.5e-4` | `0.997` (`0.999` at `40B+`) | `0.15` |

- `DefaultObsPadded(3)` (165 obs), `CarnageAction` (108 actions), tick skip `8`, action delay `7`.
- **Warmup → Pure GCO:**
  - **P1 (`0 → 50M`):** `13.4M` bot touch warmup (`AnyTouch=50`, `SpeedTowardBall=5`, `FaceBall=1`, `InAir=0.099`).
  - **P1.5 (`50M → 100M`):** P1 hyperparameters + exact `13.4M` bot P2 rewards with `InAir=0.099` (`TouchCooldown=2`, `TouchAccel=6`, `StrongTouch=4`, `SpeedTowardBall=1`, `FaceBall=0.25`, `InAir=0.099`, `BallToGoal=3`, `BoostPickup=2.5`, `AirTouch=5`, `GoalAndConcede=30`, `concedeScale=-0.8`).
  - **P2–P4 (`100M+`):** pure GCO — only `GoalAndConcede` (`GoalReward(-0.8)`) active (`30.0` in P2, `40.0` in P3–P4).
- **State setter across P1–P4:** `50% KickoffState` / `50% RandomState(true, true, false)`.
- **Continuous Entropy Controller across P1–P4** (never resets on phase transitions; hard cap `0.65` with brake; `p4_stage` persisted in `entropy_controller.json`):
  - Stage `0`: decay to `0.45` → Stage `1`: slowly bump to `0.60` → Stage `2`: decay to `0.40` → Stage `3`: hold inside `[0.40, 0.50]` indefinitely.
- **Phase 4 (`10B+`):**
  - `gaeGamma` is `0.997` from `10B → 40B`, then steps to `0.999` at `>= 40B`.
  - Policy & critic LR are `0.5e-4` (`2e-4` P1 → `1e-4` P2 → `0.8e-4` P3 → `0.5e-4` P4). Batch size is `1,000,000` (`40` minibatches of `25,000` per epoch).
- Terminals: `NoTouchCondition(10)` + `GoalScoreCondition()`.
- Training is open-ended past `11B` unless `--max-steps` is specified.

## Build on Windows

```powershell
cmake -S . -B build/windows -DCMAKE_BUILD_TYPE=Release
cmake --build build/windows --config Release --parallel 8
```

Run on GPU (default `{512, 512, 256}`):

```powershell
build/windows/Release/Carnage.exe collision_meshes --device cuda --mode 1v1 --phase 1 --auto-phase --games 2248 --save-dir checkpoints --no-render
```

Override architecture (applies to both training and `--arena-host`):

```powershell
build/windows/Release/Carnage.exe collision_meshes --device cuda --layers 512,512,256 --mode 1v1 --phase 1 --save-dir checkpoints --no-render
```

## Checkpoints

- `<save-dir>/<timesteps>/`: written strictly when crossing each `50,000,000` timestep boundary (`~12 MB` per checkpoint for `{512, 512, 256}` with Adam state). All 50M checkpoints are retained (`kCheckpointsToKeep = -1`).
- `<save-dir>/policy_versions/`: policy snapshots for P3 self-play (`100M` in P1–P2, `500M` in P3).
- `<save-dir>/entropy_controller.json`: persisted entropy controller state.

Note: `{512, 512, 256}` checkpoints are shape-incompatible with `{2048, 2048, 1024}` checkpoints in `Carnage-Lite-Training`. Use a matching renderer `--layers` flag or separate checkpoint directory.

## Tests

```powershell
python -m unittest tests/test_kaggle_sync.py tests/test_rlbot_v5_eval.py
```

And compile/run `tests/TrainingScheduleTests.cpp` with `-Isrc` (C++20).
