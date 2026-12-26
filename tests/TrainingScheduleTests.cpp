#include "TrainingSchedule.h"

#include <cmath>
#include <iostream>

#define CHECK(expression) do { \
	if (!(expression)) { \
		std::cerr << "Check failed at line " << __LINE__ << ": " #expression << '\n'; \
		return 1; \
	} \
} while (false)

int main() {
	using namespace Carnage::Training;

	for (int p = 1; p <= 4; p++) {
		CHECK(IsEnabledPhase(p));
		const auto h = GetPhaseHyperparameters(p);
		CHECK(h.twoVTwoShare == 0.0);
		CHECK(h.teamSpirit == 0.0f);
		CHECK(h.miniBatchSize == 25'000);
		CHECK(h.timestepsPerIteration % h.miniBatchSize == 0);
	}
	CHECK(!IsEnabledPhase(-1));
	CHECK(!IsEnabledPhase(0));
	CHECK(!IsEnabledPhase(5));

	CHECK(ParsePhaseArg("0") == -1);
	CHECK(ParsePhaseArg("1") == 1);
	CHECK(ParsePhaseArg("2") == 2);
	CHECK(ParsePhaseArg("3") == 3);
	CHECK(ParsePhaseArg("4") == 4);
	CHECK(ParsePhaseArg("5") == -1);
	CHECK(ParsePhaseArg("10") == -1);
	CHECK(ParsePhaseArg("abc") == -1);

	CHECK(kCurrentRunTimesteps == 0ULL);
	CHECK(kPhase3EndTimesteps == 10'000'000'000ULL);
	CHECK(kPhase4RampEndTimesteps == 11'000'000'000ULL);
	CHECK(kCheckpointTimesteps == 100'000'000ULL);
	CHECK(kSaveCheckpointsOnlyOnInterval);
	CHECK(kCheckpointsToKeep == -1);
	CHECK(kMaxOldVersions == 32);
	CHECK(kPPOEpochs == 2);
	CHECK(kPPOMiniBatchSize == 25'000);
	CHECK(std::abs(kPPOClipRange - 0.2f) < 1e-6f);
	CHECK(std::abs(kGAELambda - 0.95f) < 1e-6f);
	CHECK(std::abs(kZeroSumOpponentScale - 0.8f) < 1e-6f);
	CHECK(std::abs(kConcedeScale - (-0.8f)) < 1e-6f);
	CHECK(std::abs(kAerialGoalBonusFraction - 0.40f) < 1e-6f);

	CHECK(BoundedRunTimesteps(0) == 0ULL);
	CHECK(BoundedRunTimesteps(-5) == 0ULL);
	CHECK(BoundedRunTimesteps(500'000'000) == 500'000'000ULL);
	CHECK(BoundedRunTimesteps(50'000'000'000ULL) == 50'000'000'000ULL);

	// Verify P1-P3 hyperparameters.
	const auto p1 = GetPhaseHyperparameters(1);
	CHECK(p1.lr == 2e-4f && p1.gamma == 0.990f && std::abs(p1.entropyScale - 0.010f) < 1e-6f);
	CHECK(p1.timestepsPerIteration == 50'000 && p1.miniBatchSize == 25'000 && p1.oldVersionChance == 0.f);
	CHECK(p1.startTimesteps == 0ULL && p1.endTimesteps == 100'000'000ULL);

	const auto p2 = GetPhaseHyperparameters(2);
	CHECK(p2.lr == 1.5e-4f && p2.gamma == 0.990f);
	CHECK(p2.timestepsPerIteration == 75'000 && p2.miniBatchSize == 25'000 && p2.oldVersionChance == 0.f);
	CHECK(p2.startTimesteps == 100'000'000ULL && p2.endTimesteps == 1'000'000'000ULL);

	const auto p3 = GetPhaseHyperparameters(3);
	CHECK(p3.lr == 1e-4f && p3.gamma == 0.993f);
	CHECK(p3.timestepsPerIteration == 100'000 && p3.miniBatchSize == 25'000 && p3.oldVersionChance == 0.15f);
	CHECK(p3.startTimesteps == 1'000'000'000ULL && p3.endTimesteps == 10'000'000'000ULL);

	const auto p4 = GetPhaseHyperparameters(4);
	CHECK(std::abs(p4.lr - 0.8e-4f) < 1e-7f && std::abs(p4.gamma - 0.990f) < 1e-6f);
	CHECK(p4.timestepsPerIteration == 600'000 && p4.miniBatchSize == 25'000 && p4.oldVersionChance == 0.15f);
	CHECK(p4.startTimesteps == 10'000'000'000ULL && p4.endTimesteps == 11'000'000'000ULL);

	// Verify P1-P3 reward weights.
	const auto r1 = GetPhaseRewardWeights(1);
	CHECK(r1.anyTouch == 50.0f && r1.speedTowardBall == 5.0f && r1.faceBall == 1.0f && r1.inAir == 0.15f);
	CHECK(r1.goalWeight == 0.f && r1.ballToGoal == 0.f && r1.saveBoost == 0.f);

	const auto r2 = GetPhaseRewardWeights(2);
	CHECK(r2.anyTouch == 0.f && r2.touchCooldown == 2.0f && r2.touchCooldownStrength == 0.f);
	CHECK(r2.touchAccel == 6.0f && r2.strongTouch == 4.0f);
	CHECK(r2.ballToGoal == 3.0f && r2.speedTowardBall == 1.0f && r2.ballToGoal > r2.speedTowardBall);
	CHECK(r2.faceBall == 0.25f && r2.inAir == 0.15f);
	CHECK(r2.boostPickup == 2.5f && r2.saveBoost == 0.f);
	CHECK(r2.airTouch == 5.0f && r2.goalWeight == 30.0f && r2.aerialGoalBonus == 0.f);

	const auto r3 = GetPhaseRewardWeights(3);
	CHECK(r3.anyTouch == 0.f && r3.touchCooldown == 0.f && r3.touchCooldownStrength == 12.0f);
	CHECK(r3.touchAccel == 4.0f && r3.strongTouch == 0.f);
	CHECK(r3.speedTowardBall == 0.f && r3.faceBall == 0.f && r3.ballToGoal == 0.f);
	CHECK(r3.inAir == 0.05f && r3.boostPickup == 2.5f && std::abs(r3.saveBoost - 0.12f) < 1e-6f);
	CHECK(r3.airTouch == 12.0f && std::abs(r3.aerialChase - 0.35f) < 1e-6f);
	CHECK(r3.waveDash == 5.0f && r3.wallWaveDash == 5.0f && r3.speedFlip == 2.0f);
	CHECK(r3.demoBump == 5.0f && r3.goalSpeed == 10.0f && r3.goalWeight == 40.0f);
	CHECK(std::abs(r3.aerialGoalBonus - 16.0f) < 1e-5f); // 40% of 40.0 max at ceiling

	// Verify ScheduledTargetEntropy curve (P1 off, P2 0.60 -> 0.45, P3 0.60 -> 0.45).
	CHECK(ScheduledTargetEntropy(1, 0) < 0.f);
	CHECK(ScheduledTargetEntropy(1, kPhase1EndTimesteps - 1) < 0.f);
	CHECK(std::abs(ScheduledTargetEntropy(2, kPhase1EndTimesteps) - 0.60f) < 1e-6f);
	const std::uint64_t p2Mid = kPhase1EndTimesteps + (kPhase2EndTimesteps - kPhase1EndTimesteps) / 2ULL;
	CHECK(std::abs(ScheduledTargetEntropy(2, p2Mid) - 0.525f) < 1e-5f);
	CHECK(std::abs(ScheduledTargetEntropy(2, kPhase2EndTimesteps) - 0.45f) < 1e-6f);
	CHECK(std::abs(ScheduledTargetEntropy(3, kPhase2EndTimesteps) - 0.60f) < 1e-6f);
	const std::uint64_t p3Mid = kPhase2EndTimesteps + (kPhase3EndTimesteps - kPhase2EndTimesteps) / 2ULL;
	CHECK(std::abs(ScheduledTargetEntropy(3, p3Mid) - 0.525f) < 1e-5f);
	CHECK(std::abs(ScheduledTargetEntropy(3, kPhase3EndTimesteps) - 0.45f) < 1e-6f);

	// Verify closed-loop StepEntropyController behavior.
	{
		EntropyControllerState ec = {};
		// P1 stays fixed at 0.010.
		CHECK(std::abs(StepEntropyController(ec, 1, 1000, 0.25f) - 0.010f) < 1e-6f);
		CHECK(std::abs(ec.currentScale - 0.010f) < 1e-6f);

		// Entering P2 seeds scale up to 0.035; low entropy (0.20) raises scale with slew cap +0.004.
		const float sClimb = StepEntropyController(ec, 2, kPhase1EndTimesteps, 0.20f);
		CHECK(std::abs(sClimb - (kEntropyScaleSeedOnClimb + kEntropyControllerMaxDelta)) < 1e-6f);

		// Deadband holds scale steady when |target - ema| <= 0.005.
		EntropyControllerState db = { 0.040f, 0.60f, true, 2 };
		const float sHold = StepEntropyController(db, 2, kPhase1EndTimesteps, 0.60f);
		CHECK(std::abs(sHold - 0.040f) < 1e-6f);

		// Over-cap brake (ema > 0.60) uses 2x downward gain (0.40).
		EntropyControllerState oc = { 0.040f, 0.61f, true, 2 };
		const float sBrake = StepEntropyController(oc, 2, kPhase1EndTimesteps, 0.61f);
		CHECK(std::abs(sBrake - (0.040f - 0.004f)) < 1e-6f);

		// Verify 2x gain magnitude strictly exceeds normal gain below cap for identical error (0.008).
		EntropyControllerState belowCap = { 0.040f, 0.500f, true, 2 };
		const float sUp = StepEntropyController(belowCap, 2, p2Mid /*0.525*/, 0.500f); // err=+0.025 -> +0.004? Check smaller:
		EntropyControllerState mildUp = { 0.040f, 0.517f, true, 2 };
		EntropyControllerState mildOver = { 0.040f, 0.608f, true, 2 };
		const float dUp = StepEntropyController(mildUp, 2, p2Mid /*0.525*/, 0.517f) - 0.040f; // err=+0.008 * 0.20 = +0.0016
		const float dDown = 0.040f - StepEntropyController(mildOver, 2, kPhase1EndTimesteps /*0.600*/, 0.608f); // err=-0.008 * 0.40 = -0.0032
		CHECK(sUp > 0.040f);
		CHECK(std::abs(dDown - 2.f * dUp) < 1e-5f);

		// Min/max clamps.
		EntropyControllerState lo = { kEntropyScaleMin, 0.90f, true, 2 };
		CHECK(std::abs(StepEntropyController(lo, 2, kPhase2EndTimesteps, 0.90f) - kEntropyScaleMin) < 1e-6f);
		EntropyControllerState hi = { kEntropyScaleMax, 0.05f, true, 2 };
		CHECK(std::abs(StepEntropyController(hi, 2, kPhase1EndTimesteps, 0.05f) - kEntropyScaleMax) < 1e-6f);
	}

	// Verify Phase 4 linear non-GoalAndConcede strip (10B -> 11B) and gamma ramp (0.990 -> 0.999).
	const std::uint64_t p4Mid = kPhase3EndTimesteps + (kPhase4RampEndTimesteps - kPhase3EndTimesteps) / 2ULL;
	CHECK(std::abs(ScheduledPhase4NonGoalRewardMultiplier(kPhase3EndTimesteps - 1) - 1.0f) < 1e-6f);
	CHECK(std::abs(ScheduledPhase4NonGoalRewardMultiplier(kPhase3EndTimesteps) - 1.0f) < 1e-6f);
	CHECK(std::abs(ScheduledPhase4NonGoalRewardMultiplier(p4Mid) - 0.5f) < 1e-5f);
	CHECK(std::abs(ScheduledPhase4NonGoalRewardMultiplier(kPhase4RampEndTimesteps) - 0.0f) < 1e-6f);
	CHECK(std::abs(ScheduledPhase4NonGoalRewardMultiplier(kPhase4RampEndTimesteps + 5'000'000'000ULL) - 0.0f) < 1e-6f);

	CHECK(std::abs(ScheduledGamma(3, kPhase3EndTimesteps - 1) - 0.993f) < 1e-6f);
	CHECK(std::abs(ScheduledGamma(4, kPhase3EndTimesteps) - 0.990f) < 1e-6f);
	CHECK(std::abs(ScheduledGamma(4, p4Mid) - 0.9945f) < 1e-5f);
	CHECK(std::abs(ScheduledGamma(4, kPhase4RampEndTimesteps) - 0.999f) < 1e-6f);
	CHECK(std::abs(ScheduledGamma(4, kPhase4RampEndTimesteps + 5'000'000'000ULL) - 0.999f) < 1e-6f);

	// Verify Phase 4 LR linear decay (0.8e-4 -> 0.5e-4 from 10B to 40B, then hold at 0.5e-4).
	const std::uint64_t p4LrMid = kPhase3EndTimesteps + (kPhase4LRDecayEndTimesteps - kPhase3EndTimesteps) / 2ULL; // 25B
	CHECK(std::abs(ScheduledLR(3, kPhase3EndTimesteps - 1) - 1e-4f) < 1e-7f);
	CHECK(std::abs(ScheduledLR(4, kPhase3EndTimesteps) - 0.8e-4f) < 1e-7f);
	CHECK(std::abs(ScheduledLR(4, p4LrMid) - 0.65e-4f) < 1e-7f);
	CHECK(std::abs(ScheduledLR(4, kPhase4LRDecayEndTimesteps) - 0.5e-4f) < 1e-7f);
	CHECK(std::abs(ScheduledLR(4, kPhase4LRDecayEndTimesteps + 20'000'000'000ULL) - 0.5e-4f) < 1e-7f);

	// Verify Phase 4 4-stage entropy controller (hard cap 0.65: decay->0.45, slow bump->0.60, decay->0.40, hold [0.40, 0.50]).
	{
		EntropyControllerState p4ec = { 0.040f, 0.60f, true, 3, 0 };
		// Enters P4 in stage 0, pulls down when above 0.45.
		const float s0 = StepEntropyController(p4ec, 4, kPhase3EndTimesteps, 0.60f);
		CHECK(p4ec.lastPhase == 4 && p4ec.p4Stage == 0 && s0 < 0.040f);

		// Hard cap guard at > 0.65 fires downward strongly.
		p4ec = { 0.040f, 0.68f, true, 4, 1 };
		const float sCap = StepEntropyController(p4ec, 4, p4Mid, 0.68f);
		CHECK(sCap < 0.040f && std::abs(sCap - (0.040f - kEntropyControllerMaxDelta)) < 1e-6f);

		// Crossing down to 0.45 advances stage 0 -> stage 1 and slowly bumps upward (capped at kP4EntropyBumpMaxDelta).
		p4ec = { 0.040f, 0.44f, true, 4, 0 };
		const float sBump = StepEntropyController(p4ec, 4, p4Mid, 0.44f);
		CHECK(p4ec.p4Stage == 1 && sBump > 0.040f);
		CHECK((sBump - 0.040f) <= kP4EntropyBumpMaxDelta + 1e-6f);

		// Crossing up to 0.60 advances stage 1 -> stage 2 and decays downward toward 0.40.
		p4ec = { 0.040f, 0.60f, true, 4, 1 };
		const float sDecay = StepEntropyController(p4ec, 4, p4Mid, 0.60f);
		CHECK(p4ec.p4Stage == 2 && sDecay < 0.040f);

		// Crossing down to 0.40 advances stage 2 -> stage 3 (hold [0.40, 0.50]).
		p4ec = { 0.040f, 0.40f, true, 4, 2 };
		const float sHoldEnter = StepEntropyController(p4ec, 4, kPhase4RampEndTimesteps, 0.40f);
		CHECK(p4ec.p4Stage == 3 && std::abs(sHoldEnter - 0.040f) < 1e-6f);

		// Inside [0.40, 0.50], scale holds flat.
		CHECK(std::abs(StepEntropyController(p4ec, 4, kPhase4RampEndTimesteps, 0.45f) - 0.040f) < 1e-6f);
		// Below 0.40, scale increases; above 0.50, scale decreases.
		p4ec = { 0.040f, 0.35f, true, 4, 3 };
		CHECK(StepEntropyController(p4ec, 4, kPhase4RampEndTimesteps, 0.35f) > 0.040f);
		p4ec = { 0.040f, 0.55f, true, 4, 3 };
		CHECK(StepEntropyController(p4ec, 4, kPhase4RampEndTimesteps, 0.55f) < 0.040f);
	}

	// Phase boundaries and auto-phase advancement (P1-P4).
	CHECK(PhaseAtTimesteps(0) == 1);
	CHECK(PhaseAtTimesteps(kPhase1EndTimesteps - 1) == 1);
	CHECK(PhaseAtTimesteps(kPhase1EndTimesteps) == 2);
	CHECK(PhaseAtTimesteps(kPhase2EndTimesteps - 1) == 2);
	CHECK(PhaseAtTimesteps(kPhase2EndTimesteps) == 3);
	CHECK(PhaseAtTimesteps(kPhase3EndTimesteps - 1) == 3);
	CHECK(PhaseAtTimesteps(kPhase3EndTimesteps) == 4);
	CHECK(PhaseAtTimesteps(kPhase3EndTimesteps + 50'000'000'000ULL) == 4);

	CHECK(EffectivePhaseAt(1, kPhase1EndTimesteps, true) == 2);
	CHECK(EffectivePhaseAt(3, kPhase1EndTimesteps, true) == 3);
	CHECK(EffectivePhaseAt(3, kPhase3EndTimesteps, true) == 4);
	CHECK(EffectivePhaseAt(1, kPhase1EndTimesteps, false) == 1);
	CHECK(PhaseRunLimitTimesteps(1, kCurrentRunTimesteps, true) == kPhase1EndTimesteps);
	CHECK(PhaseRunLimitTimesteps(2, 500'000'000ULL, true) == 500'000'000ULL);
	CHECK(PhaseRunLimitTimesteps(1, kCurrentRunTimesteps, false) == kCurrentRunTimesteps);
	CHECK(PhaseRunLimitTimesteps(3, kCurrentRunTimesteps, true) == kPhase3EndTimesteps);
	CHECK(PhaseRunLimitTimesteps(4, kCurrentRunTimesteps, true) == 0ULL);

	CHECK(ModeAt(0) == GameMode::OneVOne);
	CHECK(ScheduledTeamSpirit(0) == 0.0f);
	CHECK(std::abs(MixedMode1v1Fraction(0) - 1.0) < 1e-9);

	CHECK(IsNumericCheckpointName("100000000"));
	CHECK(!IsNumericCheckpointName("100000000.tmp"));
	CHECK(!IsNumericCheckpointName(""));

	CHECK(!CrossedCheckpoint(0, kCheckpointTimesteps - 1, kCheckpointTimesteps));
	CHECK(CrossedCheckpoint(kCheckpointTimesteps - 1, kCheckpointTimesteps, kCheckpointTimesteps));
	CHECK(CrossedCheckpoint(kCheckpointTimesteps - 100, kCheckpointTimesteps + 100, kCheckpointTimesteps));
	CHECK(!CrossedCheckpoint(kCheckpointTimesteps + 1, kCheckpointTimesteps * 2 - 1, kCheckpointTimesteps));
	return 0;
}
