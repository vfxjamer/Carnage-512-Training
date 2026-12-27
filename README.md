# Buta-1M-Training

Standalone **~1M-parameter (`999,259` params)** training repository built on [`ButaMasta/buta-ppo`](https://github.com/ButaMasta/buta-ppo) (`v0.4.0`), configured for **1v1 (`obs = 195`, `actions = 90`)**, **Muon (`86.9%` coverage)**, a five-stage **`P1 → P4b` GCO curriculum**, and **Kaggle T4 x2 (`sm_75`) compatibility**.

## Architecture (`Shared B` — `999,259` Parameters)

| Section | Layers | Params | Optimizer Routing |
|---|---|---:|---|
| Shared | `195 → 512 → 512 → 384` (LN + ReLU) | `562,816` (`56.3%`) | `shared_mlp.0.weight` AdamW (`IOWeight`); `shared_mlp.1-2` **Muon** (`HiddenWeight`) |
| Actor | `384 → 256 → 256 → 90` (LN + ReLU) | `188,506` (`18.9%`) | `actor_mlp.0-1` **Muon** (`HiddenWeight`); `actor_head` AdamW (`IOWeight`) |
| Critic | `384 → 384 → 256 → 1` (LN + ReLU) | `247,937` (`24.8%`) | `critic_mlp.0-1` **Muon** (`HiddenWeight`); `critic_head` AdamW (`IOWeight`) |
| **Total** | `use_layer_norm = true` | **`999,259`** | **`868,352` (`86.9%`) Muon** / `123,136` (`12.3%`) AdamW IO / `7,771` (`0.8%`) AdamW Vector (`wd = 0`) |

- **Optimizer:** `OptimizerConfig::muon(lr, lr, 0.01f)` (`MatchAdamW` scaling `0.2 * sqrt(max(rows, cols))`, `momentum = 0.95`, `nesterov = true`, `ns_steps = 5`).
- **Precision:** Runtime CUDA compute-capability guard (`cuda_supports_native_bf16()` in [`src/rl/ppo_trainer.hpp`](src/rl/ppo_trainer.hpp) and `use_bf16_ns()` in [`src/rl/optimizers.cpp`](src/rl/optimizers.cpp)):
  - **Ampere+ (`sm_80+`):** native `bf16` autocast + `bf16` Newton-Schulz.
  - **Kaggle T4 / Turing (`sm_75`):** automatic **graph-safe FP32** fallback (zero NaN/GradScaler issues).

## Training Curriculum ([`src/main.cpp`](src/main.cpp))

- **Mode:** `1v1` only (`max_players_per_team = 1`)
- **State setters:** `50%` `create_default_kickoff_setter()` / `50%` `create_random_state_setter(true, true, false)`
- **Episode limits (truncations, critic bootstraps):** `no_touch_timeout_seconds = 10.0f`, `episode_time_limit_seconds = 150.0f`
- **PPO:** `epochs = 2`, `entropy_coef = 0.035f` (raw nats), minibatch size fixed at **`25,000`** across every stage
- **Checkpoints & eval:** checkpoints every `50M` steps; Nexto-anchored Bradley-Terry Elo eval every `25M` steps (Nexto = `1500`; model bundled in `src/external/nexto/nexto-model.pt`)

| Stage | Lifetime Steps | Batch (`minibatches`) | LR (Muon / AdamW) | Gamma | PFSP | Rewards |
|---|---:|---:|---:|---:|---|---|
| **P1 (`Score & Defend`)** | `0 → 50M` | `100,000` (`4`) | `2.0e-4` | `0.990` | off | `TouchBall=1.0`, `VelocityToBall=0.1`, `VelocityBallToGoal=3.0`, `Goal=30.0 (opp_scale=0.8)` |
| **P2 (`GCO`)** | `50M → 1B` | `200,000` (`8`) | `1.0e-4` | `0.993` | `0.2`, `2` vers | `Goal=30.0 (opp_scale=0.8)` |
| **P3 (`GCO`)** | `1B → 10B` | `400,000` (`16`) | `0.8e-4` | `0.995` | `0.2`, `2` vers | `Goal=40.0 (opp_scale=0.8)` |
| **P4 (`GCO`)** | `10B → 40B` | `1,000,000` (`40`) | `0.5e-4` | `0.997` | `0.2`, `2` vers | `Goal=40.0 (opp_scale=0.8)` |
| **P4b (`GCO`)** | `40B+` | `1,000,000` (`40`) | `0.5e-4` | `0.999` | `0.2`, `2` vers | `Goal=40.0 (opp_scale=0.8)` |

> `create_goal_reward()` returns `1.0` to the scoring team and `0.0` to the conceding team, so `opp_scale = 0.8f` yields `+weight` on a goal scored and `-0.8 * weight` on a goal conceded.

## Running on Kaggle (T4 x2)

Open [`Buta_1M_Kaggle.ipynb`](Buta_1M_Kaggle.ipynb) in Kaggle with **GPU T4 x2** and **Internet = On**:
1. Hosted on branch **`buta-1m`** of [`https://github.com/vfxjamer/Carnage-512-Training`](https://github.com/vfxjamer/Carnage-512-Training) (leaving `main` intact for `Carnage-512`).
2. `Buta_1M_Kaggle.ipynb` already targets `REPO_URL = "https://github.com/vfxjamer/Carnage-512-Training"` with `REPO_BRANCH = "buta-1m"` and pulls `collision_meshes/` from branch `main`.
3. Optional Kaggle Secrets (**Add-ons → Secrets**): `KAGGLE_USERNAME` and `KAGGLE_KEY` for automatic dataset sync to `jam3r420/buta-1m-checkpoints` and build caching to `jam3r420/buta-1m-build-cache`.
4. Note on CPU throughput: `buta-ppo` steps RocketSim on CPU worker threads via Rust FFI (`3` workers on Kaggle's 4 vCPUs). Run one short pass with `RUN_BENCHMARK = True` in Cell 1 to measure the best `num_envs` / `num_threads` for the VM.

## Building Locally (Linux / Windows)

```bash
export LIBTORCH=/path/to/libtorch   # Windows: setx LIBTORCH C:\path\to\libtorch
# Place RocketSim Soccar collision meshes (16 .cmf files) in assets/collision_meshes/soccar/
cmake -G Ninja -B build
ninja -C build
./build/buta_ppo                    # Windows: build\buta_ppo.exe
```

## Upstream Documentation

- [Training & Plans](docs/training.md)
- [Configuration](docs/configuration.md)
- [Evaluation](docs/evaluation.md)
- [Telemetry](docs/telemetry.md)
- [Performance & Benchmarking](docs/performance.md)
- [Deploying to RLBot](docs/deploying.md)
- [Visualizer Mode](docs/visualizer.md)
- [Windows Setup](docs/windows.md)
