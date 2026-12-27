// buta-ppo/src/main.cpp — Buta-1M-Training (Shared B: 999,259 params, 86.9% Muon, 1v1, Kaggle T4-safe FP32 fallback)
#include "rl/training_plan.hpp"
#include "state/setters.hpp"
#include "reward/rewards.hpp"
#include "metric/metrics.hpp"
#include "external/bots.hpp" // IWYU pragma: keep
#include "platform/process.hpp"
#include "util/console.hpp"

#include <atomic>
#include <cstdint>
#include <iostream>
#include <vector>

namespace ffi = buta_ppo::ffi;
using namespace buta_ppo::rl;
using namespace buta_ppo::env;
using namespace buta_ppo::state;
using namespace buta_ppo::reward;
using namespace buta_ppo::metric;
using namespace buta_ppo::external;

std::atomic<bool> g_stop_training{false};

int main() {
    buta_ppo::util::use_thousands_separators(std::cout);
    buta_ppo::platform::install_stop_handler(g_stop_training);

    if (!ffi::init("assets/collision_meshes", true)) {
        std::cerr << "[ERROR] Failed to initialize RocketSim.\n";
        return 1;
    }
    if (!ffi::init_ball_sim("assets/collision_meshes", true)) {
        std::cerr << "[ERROR] Failed to initialize BallSim.\n";
        return 1;
    }

    // Precision banner so Kaggle logs explicitly confirm whether Ampere BF16 or T4 FP32 is active.
    std::cout << "CUDA BF16 Tensor Cores: "
              << (cuda_supports_native_bf16() ? "enabled (sm_80+ BF16 autocast + BF16 Newton-Schulz)"
                                              : "disabled (pre-Ampere GPU detected; running graph-safe FP32)")
              << "\n";

    RunnerConfig base;
    base.bot_name = "buta_1m";
    base.run_name = "buta_1m";
    base.render = false;
    base.render_best_action = true;

    // Set to true for one short Kaggle run to print the fastest num_threads / num_envs for the VM.
    base.benchmark = false;

    // 1v1 only: obs = 164 + 31 * (2 * 1 - 1) = 195, actions = 90.
    base.match_distributions = {
        {1, 1, 1.0f}
    };
    base.max_players_per_team = 1;

    // 50% standard kickoffs, 50% random ground/air states (no ceiling/car-flip spam).
    base.setter_distributions = {
        {create_default_kickoff_setter(), 0.50f},
        {create_random_state_setter(true, true, false), 0.50f}
    };

    // Both limits are truncations in buta-ppo (critic bootstraps final state value instead of zeroing return).
    base.no_touch_timeout_seconds = 10.0f;
    base.episode_time_limit_seconds = 150.0f;

    base.metric_entries = {
        {"InAirRatio", create_in_air_ratio_metric()}
    };

    // Automatic env/thread sizing (Kaggle T4 VM: 4 vCPUs -> 3 worker threads + 1 main CUDA thread).
    base.num_envs = 0;
    base.num_threads = 0;
    base.target_steps_per_agent = 100;
    base.ticks_per_step = 8;

    // Checkpoints every 50M lifetime steps, TensorBoard logs every 500k steps.
    base.steps_per_checkpoint = 50'000'000;
    base.steps_per_log = 500'000;

    // Shared B architecture (999,259 total params; 868,352 = 86.9% Muon HiddenWeight):
    //   shared_mlp: 195 -> 512 -> 512 -> 384 (562,816 params; shared.0 is AdamW IOWeight, shared.1-2 are Muon)
    //   actor_mlp:  384 -> 256 -> 256 -> 90  (188,506 params; actor.0-1 are Muon, actor_head is AdamW IOWeight)
    //   critic_mlp: 384 -> 384 -> 256 -> 1   (247,937 params; critic.0-1 are Muon, critic_head is AdamW IOWeight)
    base.ac_cfg.obs_size = 0;
    base.ac_cfg.action_size = 0;
    base.ac_cfg.shared_layers = {512, 512, 384};
    base.ac_cfg.actor_layers = {256, 256};
    base.ac_cfg.critic_layers = {384, 256};
    base.ac_cfg.use_layer_norm = true;

    // Base PPO & optimizer config (stages override batch, minibatches, gamma, LR, PFSP, and rewards).
    base.ppo_cfg.optimizer = OptimizerConfig::muon(2e-4f, 2e-4f, 0.01f);
    base.ppo_cfg.epochs = 2;
    base.ppo_cfg.entropy_coef = 0.035f; // Raw nats (buta-ppo default).
    base.ppo_cfg.gae_gamma = 0.990f;

    // PFSP disabled in P1 while learning ball contact/scoring; enabled from P2 onward.
    base.pfsp_cfg.envs = 0.0f;
    base.pfsp_cfg.versions = 2;

    // Periodic Nexto-anchored Bradley-Terry Elo evaluation (bundled model at src/external/nexto/nexto-model.pt).
    base.eval_cfg.steps_per_eval = 25'000'000;

    // Five-stage curriculum (touch-only P1 removed; P1 Score & Defend runs 0 -> 50M, then pure GCO).
    // All stages keep minibatch size = 25,000 for stable T4 VRAM usage.
    // Note: create_goal_reward() returns 1.0 to scoring team and 0.0 to conceding team,
    // so opp_scale = 0.8f gives +weight on goal scored and -0.8 * weight on goal conceded.
    const std::vector<TrainingStage> plan = {
        {
            .name = "P1 Score & Defend (0->50M)",
            .until_steps = 50'000'000LL,
            .apply = [](RunnerConfig& cfg) {
                cfg.target_steps_per_update = 100'000;
                cfg.num_minibatches = 4;
                cfg.ppo_cfg.gae_gamma = 0.990f;
                cfg.ppo_cfg.optimizer = OptimizerConfig::muon(2e-4f, 2e-4f, 0.01f);
                cfg.pfsp_cfg.envs = 0.0f;
                cfg.reward_entries = {
                    {"TouchBall", create_touch_ball_reward(), 1.0f},
                    {"VelocityToBall", create_velocity_to_ball_reward(), 0.1f},
                    {"VelocityBallToGoal", create_velocity_ball_to_goal_reward(), 3.0f},
                    {"Goal", create_goal_reward(), 30.0f, {.opp_scale = 0.8f}}
                };
            }
        },
        {
            .name = "P2 GCO (50M->1B)",
            .until_steps = 1'000'000'000LL,
            .apply = [](RunnerConfig& cfg) {
                cfg.target_steps_per_update = 200'000;
                cfg.num_minibatches = 8;
                cfg.ppo_cfg.gae_gamma = 0.993f;
                cfg.ppo_cfg.optimizer = OptimizerConfig::muon(1e-4f, 1e-4f, 0.01f);
                cfg.pfsp_cfg.envs = 0.2f;
                cfg.pfsp_cfg.versions = 2;
                cfg.reward_entries = {
                    {"Goal", create_goal_reward(), 30.0f, {.opp_scale = 0.8f}}
                };
            }
        },
        {
            .name = "P3 GCO (1B->10B)",
            .until_steps = 10'000'000'000LL,
            .apply = [](RunnerConfig& cfg) {
                cfg.target_steps_per_update = 400'000;
                cfg.num_minibatches = 16;
                cfg.ppo_cfg.gae_gamma = 0.995f;
                cfg.ppo_cfg.optimizer = OptimizerConfig::muon(0.8e-4f, 0.8e-4f, 0.01f);
                cfg.reward_entries = {
                    {"Goal", create_goal_reward(), 40.0f, {.opp_scale = 0.8f}}
                };
            }
        },
        {
            .name = "P4 GCO (10B->40B)",
            .until_steps = 40'000'000'000LL,
            .apply = [](RunnerConfig& cfg) {
                cfg.target_steps_per_update = 1'000'000;
                cfg.num_minibatches = 40;
                cfg.ppo_cfg.gae_gamma = 0.997f;
                cfg.ppo_cfg.optimizer = OptimizerConfig::muon(0.5e-4f, 0.5e-4f, 0.01f);
                cfg.reward_entries = {
                    {"Goal", create_goal_reward(), 40.0f, {.opp_scale = 0.8f}}
                };
            }
        },
        {
            .name = "P4b GCO (40B+)",
            .until_steps = 1'000'000'000'000LL,
            .apply = [](RunnerConfig& cfg) {
                cfg.ppo_cfg.gae_gamma = 0.999f;
            }
        }
    };

    try {
        run_training_plan(base, plan, g_stop_training, "checkpoints");
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 1;
    }

    return 0;
}
