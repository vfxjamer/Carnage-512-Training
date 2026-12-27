#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace Carnage::Training {
	enum class GameMode {
		OneVOne,
		TwoVTwo
	};

	inline constexpr int kMinPhase = 1;
	inline constexpr int kMaxPhase = 4;

	// P1-P4 cumulative step boundaries.
	// P1 (0->50M): 13.4M touch warmup; P1.5 (50M->100M): 13.4M P2 rewards with P1 hyperparams.
	// P2-P4 (100M+): pure GCO (GoalAndConcede only).
	inline constexpr std::uint64_t kPhase1EndTimesteps = 50'000'000ULL;           // 50M (P1 -> P1.5)
	inline constexpr std::uint64_t kPhase15EndTimesteps = 100'000'000ULL;         // 100M (P1.5 -> P2 GCO)
	inline constexpr std::uint64_t kPhase2EndTimesteps = 1'000'000'000ULL;        // 1B
	inline constexpr std::uint64_t kPhase3EndTimesteps = 10'000'000'000ULL;       // 10B
	inline constexpr std::uint64_t kPhase4RampEndTimesteps = 11'000'000'000ULL;   // 11B
	inline constexpr std::uint64_t kPhase4LRDecayEndTimesteps = 40'000'000'000ULL;// 40B (gamma -> 0.999)

	inline constexpr std::uint64_t kOneVOneTimesteps = kPhase4RampEndTimesteps;
	inline constexpr std::uint64_t kTwoVTwoTimesteps = 0ULL;
	inline constexpr std::uint64_t kCurrentRunTimesteps = 0ULL; // Open-ended (runs continuously past 40B).
	inline constexpr std::uint64_t kCheckpointTimesteps = 50'000'000ULL;
	inline constexpr bool kSaveCheckpointsOnlyOnInterval = true;
	inline constexpr int kCheckpointsToKeep = -1; // Keep every 50M checkpoint (~12 MB each for 512x512x256).
	inline constexpr int kMaxOldVersions = 32;
	inline constexpr std::uint64_t kEvalTimesteps = 25'000'000ULL;
	inline constexpr std::uint64_t kRewardMetricsIntervalTimesteps = 5'000'000ULL;

	inline constexpr int kPPOEpochs = 2;
	inline constexpr std::int64_t kPPOMiniBatchSize = 25'000;
	inline constexpr float kPPOClipRange = 0.2f;
	inline constexpr float kGAELambda = 0.95f;
	inline constexpr float kZeroSumOpponentScale = 0.8f;
	inline constexpr float kConcedeScale = -0.8f;
	inline constexpr float kAerialGoalBonusFraction = 0.40f;

	// P1 runs fixed low entropyScale = 0.010; P2 & P3 run the closed-loop entropy target controller.
	inline constexpr float kPhase1EntropyScale = 0.010f;
	inline constexpr float kEntropyTargetMax = 0.60f;
	inline constexpr float kEntropyTargetMin = 0.45f; // Midpoint of [0.42, 0.49].
	inline constexpr float kEntropyScaleMin = 0.001f;
	inline constexpr float kEntropyScaleMax = 0.15f;
	inline constexpr float kEntropyScaleSeedOnClimb = 0.035f;
	inline constexpr float kEntropyControllerDeadband = 0.005f;
	inline constexpr float kEntropyControllerGain = 0.20f;
	inline constexpr float kEntropyControllerOverCapGain = 0.40f;
	inline constexpr float kEntropyControllerMaxDelta = 0.004f;
	inline constexpr float kEntropyControllerEmaDecay = 0.70f;

	// Phase 4 (10B+) batch, LR, gamma, and entropy controller bounds.
	inline constexpr std::int64_t kPhase4BatchSize = 1'000'000;
	inline constexpr float kPhase4LRStart = 0.5e-4f;
	inline constexpr float kPhase4LREnd = 0.5e-4f;
	inline constexpr float kPhase4GammaStart = 0.997f;
	inline constexpr float kPhase4GammaEnd = 0.999f;
	inline constexpr float kP4EntropyHardCap = 0.65f;
	inline constexpr float kP4EntropyFirstFloor = 0.45f;
	inline constexpr float kP4EntropyBumpTarget = 0.60f;
	inline constexpr float kP4EntropyFinalLow = 0.40f;
	inline constexpr float kP4EntropyFinalHigh = 0.50f;
	inline constexpr float kP4EntropyOverCapGain = 0.60f;
	inline constexpr float kP4EntropyBumpGain = 0.10f;
	inline constexpr float kP4EntropyBumpMaxDelta = 0.0015f;

	struct PhaseHyperparameters {
		std::uint64_t startTimesteps;
		std::uint64_t endTimesteps;
		std::int64_t timestepsPerIteration;
		std::int64_t miniBatchSize;
		int epochs;
		float lr;
		float gamma;
		float entropyScale;
		float oldVersionChance;
		float teamSpirit;
		double twoVTwoShare;
		std::uint64_t tsPerVersion;
	};

	struct PhaseRewardWeights {
		float inAir = 0.f;
		float faceBall = 0.f;
		float speedTowardBall = 0.f;
		float anyTouch = 0.f;
		float touchCooldown = 0.f;         // P2: 64-tick cooldown (1.0 / 0.01)
		float touchCooldownStrength = 0.f; // P3: 64-tick cooldown scaled by |dv_ball| / 130 kph
		float touchAccel = 0.f;            // TouchAccelReward
		float strongTouch = 0.f;           // StrongTouchReward (P2)
		float ballToGoal = 0.f;            // VelocityBallToGoalReward (P2 only)
		float airTouch = 0.f;              // AirTouchReward
		float aerialChase = 0.f;           // AirApproachReward
		float waveDash = 0.f;              // WaveDashReward
		float wallWaveDash = 0.f;          // WallWaveDashReward
		float speedFlip = 0.f;             // SpeedFlipReward
		float boostPickup = 0.f;           // CarnageBoostPickupReward
		float saveBoost = 0.f;             // BoostAmountReward (P3)
		float demoBump = 0.f;              // DemoBumpReward (single combined reward)
		float goalSpeed = 0.f;             // GoalSpeedReward
		float aerialGoalBonus = 0.f;       // AerialGoalBonusReward (native concedeScale, height-scaled)
		float goalWeight = 0.f;            // GoalReward (native concedeScale)
		float concedeScale = kConcedeScale;
	};

	struct EntropyControllerState {
		float currentScale = kEntropyScaleSeedOnClimb;
		float emaEntropy = 0.f;
		bool hasEma = false;
		int lastPhase = 0;
		// Continuous 4-stage entropy loop across P1-P4 (never resets on phase transitions):
		// 0 = decay -> 0.45, 1 = slowly bump -> 0.60, 2 = decay -> 0.40, 3 = hold inside [0.40, 0.50].
		int p4Stage = 0;
	};

	constexpr bool IsEnabledPhase(int phase) {
		return phase >= kMinPhase && phase <= kMaxPhase;
	}

	constexpr int ParsePhaseArg(std::string_view arg) {
		if (arg.size() == 1 && arg[0] >= '1' && arg[0] <= '4')
			return static_cast<int>(arg[0] - '0');
		return -1;
	}

	constexpr bool IsPhase15(std::uint64_t totalTimesteps) {
		return totalTimesteps >= kPhase1EndTimesteps && totalTimesteps < kPhase15EndTimesteps;
	}

	constexpr const char* PhaseDisplayName(int phase, std::uint64_t totalTimesteps = 0) {
		switch (phase) {
		case 1: return IsPhase15(totalTimesteps) ? "1.5 (Score & Defend)" : "1 (Touch)";
		case 2: return "2 (GCO)";
		case 3: return "3 (GCO)";
		case 4: return "4 (GCO)";
		default: return "unknown";
		}
	}

	constexpr PhaseHyperparameters GetPhaseHyperparameters(int phase) {
		switch (phase) {
		// Covers both P1 (0->50M) and P1.5 (50M->100M) with identical P1 hyperparameters.
		case 1: return { 0ULL, kPhase15EndTimesteps, 100'000, kPPOMiniBatchSize, kPPOEpochs, 2e-4f, 0.990f, kPhase1EntropyScale, 0.00f, 0.0f, 0.0, 100'000'000ULL };
		case 2: return { kPhase15EndTimesteps, kPhase2EndTimesteps, 200'000, kPPOMiniBatchSize, kPPOEpochs, 1e-4f, 0.993f, kEntropyScaleSeedOnClimb, 0.00f, 0.0f, 0.0, 100'000'000ULL };
		case 3: return { kPhase2EndTimesteps, kPhase3EndTimesteps, 400'000, kPPOMiniBatchSize, kPPOEpochs, 0.8e-4f, 0.995f, kEntropyScaleSeedOnClimb, 0.15f, 0.0f, 0.0, 500'000'000ULL };
		case 4: return { kPhase3EndTimesteps, kPhase4RampEndTimesteps, kPhase4BatchSize, kPPOMiniBatchSize, kPPOEpochs, kPhase4LREnd, kPhase4GammaStart, kEntropyScaleSeedOnClimb, 0.15f, 0.0f, 0.0, 500'000'000ULL };
		default: return {};
		}
	}

	/// Exact Phase 2 reward weights from Carnage-Lite-Training (13.4M bot), used in P1.5 (50M -> 100M).
	constexpr PhaseRewardWeights GetPhase15RewardWeights() {
		PhaseRewardWeights w = {};
		w.concedeScale = kConcedeScale;
		w.touchCooldown = 2.0f;
		w.touchAccel = 6.0f;
		w.strongTouch = 4.0f;
		w.speedTowardBall = 1.0f;
		w.faceBall = 0.25f;
		w.inAir = 0.099f;
		w.ballToGoal = 3.0f;
		w.boostPickup = 2.5f;
		w.airTouch = 5.0f;
		w.goalWeight = 30.0f;
		return w;
	}

	constexpr PhaseRewardWeights GetPhaseRewardWeights(int phase) {
		PhaseRewardWeights w = {};
		w.concedeScale = kConcedeScale;
		switch (phase) {
		case 1: // Touch warmup (0 -> 50M, exact 13.4M P1 weights)
			w.anyTouch = 50.0f;
			w.speedTowardBall = 5.0f;
			w.faceBall = 1.0f;
			w.inAir = 0.099f;
			break;
		case 2: // Pure GCO (100M -> 1B)
			w.goalWeight = 30.0f;
			break;
		case 3: // Pure GCO (1B -> 10B)
		case 4: // Pure GCO (10B+)
			w.goalWeight = 40.0f;
			break;
		default:
			break;
		}
		return w;
	}

	constexpr PhaseRewardWeights GetStageRewardWeights(int phase, std::uint64_t totalTimesteps) {
		if (phase == 1 && IsPhase15(totalTimesteps))
			return GetPhase15RewardWeights();
		return GetPhaseRewardWeights(phase);
	}

	/// Returns requestedTimesteps when positive, or 0 for open-ended training (no cap).
	constexpr std::uint64_t BoundedRunTimesteps(std::int64_t requestedTimesteps) {
		if (requestedTimesteps <= 0)
			return kCurrentRunTimesteps;
		return static_cast<std::uint64_t>(requestedTimesteps);
	}

	/// Maps totalTimesteps to the corresponding 1v1 phase index in [1, 4] (1 covers P1 0->50M and P1.5 50M->100M).
	constexpr int PhaseAtTimesteps(std::uint64_t totalTimesteps) {
		if (totalTimesteps < kPhase15EndTimesteps) return 1;
		if (totalTimesteps < kPhase2EndTimesteps) return 2;
		if (totalTimesteps < kPhase3EndTimesteps) return 3;
		return 4;
	}

	/// Linear multiplier in [0, 1] for non-GoalAndConcede rewards during Phase 4 (1.0 at 10B -> 0.0 at 11B+).
	constexpr float ScheduledPhase4NonGoalRewardMultiplier(std::uint64_t totalTimesteps) {
		if (totalTimesteps <= kPhase3EndTimesteps)
			return 1.0f;
		if (totalTimesteps >= kPhase4RampEndTimesteps)
			return 0.0f;
		const double span = static_cast<double>(kPhase4RampEndTimesteps - kPhase3EndTimesteps);
		const double progress = static_cast<double>(totalTimesteps - kPhase3EndTimesteps) / span;
		return std::clamp(static_cast<float>(1.0 - progress), 0.0f, 1.0f);
	}

	/// Returns effective policy/critic LR per phase: P1=2e-4, P2=1e-4, P3=0.8e-4, P4=0.5e-4.
	constexpr float ScheduledLR(int activePhase, std::uint64_t) {
		return GetPhaseHyperparameters(activePhase).lr;
	}

	/// Returns effective GAE gamma: P1=0.990, P2=0.993, P3=0.995, P4 (10B->40B)=0.997, >=40B=0.999.
	constexpr float ScheduledGamma(int activePhase, std::uint64_t totalTimesteps) {
		if (activePhase < 4)
			return GetPhaseHyperparameters(activePhase).gamma;
		return (totalTimesteps >= kPhase4LRDecayEndTimesteps) ? kPhase4GammaEnd : kPhase4GammaStart;
	}

	/// Returns the active training phase for totalTimesteps when autoPhase is enabled (only advances forward).
	constexpr int EffectivePhaseAt(int requestedPhase, std::uint64_t totalTimesteps, bool autoPhase) {
		if (!autoPhase)
			return requestedPhase;
		const int scheduledPhase = PhaseAtTimesteps(totalTimesteps);
		return scheduledPhase > requestedPhase ? scheduledPhase : requestedPhase;
	}

	/// Caps the active phase at its scheduled end boundary when autoPhase will advance afterward.
	constexpr std::uint64_t PhaseRunLimitTimesteps(
		int activePhase,
		std::uint64_t runMaxTimesteps,
		bool autoPhase
	) {
		if (!autoPhase || !IsEnabledPhase(activePhase))
			return runMaxTimesteps;
		const std::uint64_t phaseEnd = GetPhaseHyperparameters(activePhase).endTimesteps;
		if (activePhase < kMaxPhase && (runMaxTimesteps == 0 || runMaxTimesteps > phaseEnd))
			return phaseEnd;
		return runMaxTimesteps;
	}

	/// Caps the active stage at its scheduled boundary (P1 stops at 50M to enter P1.5, P1.5 stops at 100M to enter P2).
	constexpr std::uint64_t StageRunLimitTimesteps(
		int activePhase,
		std::uint64_t stageStartTimesteps,
		std::uint64_t runMaxTimesteps,
		bool autoPhase
	) {
		if (autoPhase && activePhase == 1 && stageStartTimesteps < kPhase1EndTimesteps) {
			if (runMaxTimesteps == 0 || runMaxTimesteps > kPhase1EndTimesteps)
				return kPhase1EndTimesteps;
			return runMaxTimesteps;
		}
		return PhaseRunLimitTimesteps(activePhase, runMaxTimesteps, autoPhase);
	}

	constexpr bool IsNumericCheckpointName(std::string_view name) {
		if (name.empty())
			return false;
		for (char character : name)
			if (character < '0' || character > '9')
				return false;
		return true;
	}

	constexpr GameMode ModeAt(std::uint64_t) {
		return GameMode::OneVOne;
	}

	constexpr bool CrossedCheckpoint(
		std::uint64_t previousTimesteps,
		std::uint64_t totalTimesteps,
		std::uint64_t checkpointInterval
	) {
		return checkpointInterval > 0 && totalTimesteps > previousTimesteps
			&& totalTimesteps / checkpointInterval > previousTimesteps / checkpointInterval;
	}

	constexpr float ScheduledTeamSpirit(std::uint64_t) {
		return 0.0f;
	}

	constexpr float ScheduledEntropyScale(int activePhase, std::uint64_t) {
		if (activePhase == 1)
			return kPhase1EntropyScale;
		return GetPhaseHyperparameters(activePhase).entropyScale;
	}

	/// Returns target normalized policy entropy in [0.45, 0.60] for P2 and P3, or -1.0f when disabled (P1).
	constexpr float ScheduledTargetEntropy(int activePhase, std::uint64_t totalTimesteps) {
		if (activePhase != 2 && activePhase != 3)
			return -1.f;
		const auto h = GetPhaseHyperparameters(activePhase);
		if (totalTimesteps <= h.startTimesteps)
			return kEntropyTargetMax;
		if (totalTimesteps >= h.endTimesteps)
			return kEntropyTargetMin;
		const double span = static_cast<double>(h.endTimesteps - h.startTimesteps);
		const double progress = static_cast<double>(totalTimesteps - h.startTimesteps) / span;
		const float target = static_cast<float>(kEntropyTargetMax + progress * (kEntropyTargetMin - kEntropyTargetMax));
		return std::clamp(target, kEntropyTargetMin, kEntropyTargetMax);
	}

	/// Continuous 4-stage entropy controller across ALL phases (P1-P4, hard cap 0.65):
	/// stage 0 decay -> 0.45, stage 1 slow bump -> 0.60, stage 2 decay -> 0.40, stage 3 hold [0.40, 0.50].
	/// Never resets stage or scale on phase transitions.
	constexpr float StepEntropyController(
		EntropyControllerState& state,
		int activePhase,
		std::uint64_t,
		float measuredEntropy
	) {
		state.lastPhase = activePhase;
		if (measuredEntropy >= 0.f && measuredEntropy <= 1.0001f) {
			state.emaEntropy = state.hasEma
				? (kEntropyControllerEmaDecay * state.emaEntropy + (1.f - kEntropyControllerEmaDecay) * measuredEntropy)
				: measuredEntropy;
			state.hasEma = true;
		}
		if (!state.hasEma)
			return state.currentScale;

		const float h = state.emaEntropy;
		// Advance stage machine on threshold crossings.
		if (state.p4Stage == 0 && h <= kP4EntropyFirstFloor)
			state.p4Stage = 1;
		else if (state.p4Stage == 1 && h >= kP4EntropyBumpTarget)
			state.p4Stage = 2;
		else if (state.p4Stage == 2 && h <= kP4EntropyFinalLow)
			state.p4Stage = 3;

		// Hard ceiling guard active across every phase and stage.
		if (h > kP4EntropyHardCap) {
			const float error = kP4EntropyHardCap - h;
			const float delta = std::clamp(error * kP4EntropyOverCapGain, -kEntropyControllerMaxDelta, 0.f);
			state.currentScale = std::clamp(state.currentScale + delta, kEntropyScaleMin, kEntropyScaleMax);
			return state.currentScale;
		}

		float error = 0.f;
		float gain = kEntropyControllerGain;
		float maxUp = kEntropyControllerMaxDelta;
		float maxDown = kEntropyControllerMaxDelta;
		if (state.p4Stage == 0) {
			// Decay toward 0.45.
			error = kP4EntropyFirstFloor - h;
		} else if (state.p4Stage == 1) {
			// Slowly bump toward 0.60.
			error = kP4EntropyBumpTarget - h;
			gain = kP4EntropyBumpGain;
			maxUp = kP4EntropyBumpMaxDelta;
		} else if (state.p4Stage == 2) {
			// Decay toward 0.40.
			error = kP4EntropyFinalLow - h;
		} else {
			// Hold steady inside [0.40, 0.50] for the rest of runtime.
			if (h < kP4EntropyFinalLow)
				error = kP4EntropyFinalLow - h;
			else if (h > kP4EntropyFinalHigh)
				error = kP4EntropyFinalHigh - h;
			else
				return state.currentScale;
		}

		const float absError = error < 0.f ? -error : error;
		if (absError > kEntropyControllerDeadband) {
			const float delta = std::clamp(error * gain, -maxDown, maxUp);
			state.currentScale = std::clamp(state.currentScale + delta, kEntropyScaleMin, kEntropyScaleMax);
		}
		return state.currentScale;
	}

	constexpr double MixedMode1v1Fraction(std::uint64_t) {
		return 1.0;
	}
}
