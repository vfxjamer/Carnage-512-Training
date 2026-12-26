# Carnage-512 Training

Compact 1v1 Rocket League PPO trainer (`{512, 512, 256}` policy and critic, **991,085 parameters** vs `13,401,197` in `Carnage-Lite-Training`) built for fast iteration on new training tactics (such as GCO) and reward experiments.

## Key differences from Carnage-Lite-Training

- **Smaller default network:** `{512, 512, 256}` on GPU (`509,292` policy + `481,793` critic = **`991,085` params**, `13.5×` smaller), `{64, 64}` on CPU. Override anytime with `--layers 512,512,256`.
- **100M-only checkpoints:** `LearnerConfig::saveOnlyOnInterval = true`, `tsPerSave = 100,000,000`, and `checkpointsToKeep = -1`. Checkpoints are written **only** when crossing a 100M-timestep boundary (no ad-hoc save folders on stop, quit, or phase exit).
- **No replay bloat:** unused `rlgym_play/replay_chunks/` (587 MB) excluded from this repository.
- **No hardcoded credentials:** `kDefaultWandbApiKey` is empty; pass `--wandb-key` or set `WANDB_API_KEY`.
- **Clean W&B defaults:** project `Carnage-512-Training`, run name/ID `Carnage-512-GCO`.

## Enabled phase settings (1v1, P1–P4)

| Phase | Timesteps | Batch / Iter | Minibatch | Epochs | LR (policy & critic) | Gamma | Old version chance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 (Touch) | 0 → 100M | 50,000 | 25,000 | 2 | `2e-4` | `0.990` | `0.00` |
| 2 (Score & Defend) | 100M → 1B | 75,000 | 25,000 | 2 | `1.5e-4` | `0.990` | `0.00` |
| 3 (Plat-Diamond Mechs) | 1B → 10B | 100,000 | 25,000 | 2 | `1e-4` | `0.993` | `0.15` |
| 4 (GCO Transition & Pure GCO) | 10B → 11B (ramp), 11B+ (steady) | 600,000 | 25,000 | 2 | `0.8e-4 → 0.5e-4` (10B → 40B, then hold) | `0.990 → 0.999` | `0.15` |

- `DefaultObsPadded(3)` (165 obs), `CarnageAction` (108 actions), tick skip `8`, action delay `7`.
- Zero-sum opponent scale `0.8`, concede scale `-0.8`, aerial goal bonus `40%` of goal weight (height-scaled).
- **Phase 4 (`10B → 11B`):**
  - All non-`GoalAndConcede` rewards (including `AerialGoalBonus`, `GoalSpeed`, touches, boost, aerials, wavedashes, speedflip, demos) linearly strip from `1.0×` at `10B` down to `0.0×` at `11B+`, leaving **only `GoalAndConcede`**.
  - `gaeGamma` ramps linearly live from `0.990` at `10B` to `0.999` at `11B+`.
  - Policy & critic LR start at `0.8e-4` at `10B`, decay linearly to `0.5e-4` at `40B`, and hold at `0.5e-4` thereafter. Batch size is `600,000` (`24` minibatches of `25,000` per epoch).
  - **Entropy controller** (hard cap `0.65` with brake): stage `0` decays to `0.45` → stage `1` slowly bumps to `0.60` → stage `2` decays to `0.40` → stage `3` holds inside `[0.40, 0.50]` indefinitely (`p4_stage` persisted in `entropy_controller.json`).
  - **State setter**: `50% KickoffState` / `50% RandomState(true, true, false)`.
- P1 uses fixed `entropyScale = 0.010`; P2 & P3 use the closed-loop entropy target controller decaying linearly from `0.60` → `0.45`.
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

- `<save-dir>/<timesteps>/`: written strictly when crossing each `100,000,000` timestep boundary (`~12 MB` per checkpoint for `{512, 512, 256}` with Adam state). All 100M checkpoints are retained (`kCheckpointsToKeep = -1`).
- `<save-dir>/policy_versions/`: policy snapshots for P3 self-play (`100M` in P1–P2, `500M` in P3).
- `<save-dir>/entropy_controller.json`: persisted entropy controller state.

Note: `{512, 512, 256}` checkpoints are shape-incompatible with `{2048, 2048, 1024}` checkpoints in `Carnage-Lite-Training`. Use a matching renderer `--layers` flag or separate checkpoint directory.

## Tests

```powershell
python -m unittest tests/test_kaggle_sync.py tests/test_rlbot_v5_eval.py
```

And compile/run `tests/TrainingScheduleTests.cpp` with `-Isrc` (C++20).
