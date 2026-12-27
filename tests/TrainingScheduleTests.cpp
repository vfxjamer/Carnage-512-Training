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
	CHECK(kCheckpointTimesteps == 50'000'000ULL);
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
	CHECK(p1.timestepsPerIteration == 100'000 && p1.miniBatchSize == 25'000 && p1.oldVersionChance == 0.f);
	CHECK(p1.startTimesteps == 0ULL && p1.endTimesteps == 100'000'000ULL);
	CHECK(kPhase1EndTimesteps == 50'000'000ULL && kPhase15EndTimesteps == 100'000'000ULL);
	CHECK(!IsPhase15(0) && !IsPhase15(kPhase1EndTimesteps - 1) && IsPhase15(kPhase1EndTimesteps) && IsPhase15(kPhase15EndTimesteps - 1) && !IsPhase15(kPhase15EndTimesteps));

	const auto p2 = GetPhaseHyperparameters(2);
	CHECK(std::abs(p2.lr - 1e-4f) < 1e-7f && std::abs(p2.gamma - 0.993f) < 1e-6f);
	CHECK(p2.timestepsPerIteration == 200'000 && p2.miniBatchSize == 25'000 && p2.oldVersionChance == 0.f);
	CHECK(p2.startTimesteps == 100'000'000ULL && p2.endTimesteps == 1'000'000'000ULL);

	const auto p3 = GetPhaseHyperparameters(3);
	CHECK(std::abs(p3.lr - 0.8e-4f) < 1e-7f && std::abs(p3.gamma - 0.995f) < 1e-6f);
	CHECK(p3.timestepsPerIteration == 400'000 && p3.miniBatchSize == 25'000 && p3.oldVersionChance == 0.15f);
	CHECK(p3.startTimesteps == 1'000'000'000ULL && p3.endTimesteps == 10'000'000'000ULL);

	const auto p4 = GetPhaseHyperparameters(4);
	CHECK(std::abs(p4.lr - 0.5e-4f) < 1e-7f && std::abs(p4.gamma - 0.997f) < 1e-6f);
	CHECK(p4.timestepsPerIteration == 1'000'000 && p4.miniBatchSize == 25'000 && p4.oldVersionChance == 0.15f);
	CHECK(p4.startTimesteps == 10'000'000'000ULL && p4.endTimesteps == 11'000'000'000ULL);

	// Verify P1 (0->50M) touch warmup, P1.5 (50M->100M) exact 13.4M P2 rewards, and P2-P4 pure GCO.
	const auto r1 = GetStageRewardWeights(1, 0);
	CHECK(r1.anyTouch == 50.0f && r1.speedTowardBall == 5.0f && r1.faceBall == 1.0f && std::abs(r1.inAir - 0.099f) < 1e-6f && r1.goalWeight == 0.f);

	const auto r15 = GetStageRewardWeights(1, kPhase1EndTimesteps);
	CHECK(r15.anyTouch == 0.f && r15.touchCooldown == 2.0f && r15.touchAccel == 6.0f && r15.strongTouch == 4.0f);
	CHECK(r15.speedTowardBall == 1.0f && r15.faceBall == 0.25f && std::abs(r15.inAir - 0.099f) < 1e-6f);
	CHECK(r15.ballToGoal == 3.0f && r15.boostPickup == 2.5f && r15.airTouch == 5.0f);
	CHECK(r15.goalWeight == 30.0f && std::abs(r15.concedeScale - (-0.8f)) < 1e-6f);
	CHECK(r15.touchCooldownStrength == 0.f && r15.saveBoost == 0.f && r15.waveDash == 0.f && r15.aerialGoalBonus == 0.f);

	for (int p = 2; p <= 4; p++) {
		const auto r = GetPhaseRewardWeights(p);
		CHECK(r.inAir == 0.f && r.faceBall == 0.f && r.speedTowardBall == 0.f);
		CHECK(r.anyTouch == 0.f && r.touchCooldown == 0.f && r.touchCooldownStrength == 0.f);
		CHECK(r.touchAccel == 0.f && r.strongTouch == 0.f && r.ballToGoal == 0.f);
		CHECK(r.airTouch == 0.f && r.aerialChase == 0.f && r.waveDash == 0.f && r.wallWaveDash == 0.f);
		CHECK(r.speedFlip == 0.f && r.boostPickup == 0.f && r.saveBoost == 0.f);
		CHECK(r.demoBump == 0.f && r.goalSpeed == 0.f && r.aerialGoalBonus == 0.f);
		CHECK(r.goalWeight == (p <= 2 ? 30.0f : 40.0f));
		CHECK(std::abs(r.concedeScale - (-0.8f)) < 1e-6f);
	}

	// Verify ScheduledTargetEntropy curve (P1 off, P2 0.60 -> 0.45, P3 0.60 -> 0.45).
	CHECK(ScheduledTargetEntropy(1, 0) < 0.f);
	CHECK(ScheduledTargetEntropy(1, kPhase15EndTimesteps - 1) < 0.f);
	CHECK(std::abs(ScheduledTargetEntropy(2, kPhase15EndTimesteps) - 0.60f) < 1e-6f);
	const std::uint64_t p2Mid = kPhase15EndTimesteps + (kPhase2EndTimesteps - kPhase15EndTimesteps) / 2ULL;
	CHECK(std::abs(ScheduledTargetEntropy(2, p2Mid) - 0.525f) < 1e-5f);
	CHECK(std::abs(ScheduledTargetEntropy(2, kPhase2EndTimesteps) - 0.45f) < 1e-6f);
	CHECK(std::abs(ScheduledTargetEntropy(3, kPhase2EndTimesteps) - 0.60f) < 1e-6f);
	const std::uint64_t p3Mid = kPhase2EndTimesteps + (kPhase3EndTimesteps - kPhase2EndTimesteps) / 2ULL;
	CHECK(std::abs(ScheduledTargetEntropy(3, p3Mid) - 0.525f) < 1e-5f);
	CHECK(std::abs(ScheduledTargetEntropy(3, kPhase3EndTimesteps) - 0.45f) < 1e-6f);

	// Verify unified continuous 4-stage entropy controller across ALL phases (P1-P4).
	// Hard cap 0.65: stage 0 decay->0.45, stage 1 slow bump->0.60, stage 2 decay->0.40, stage 3 hold [0.40, 0.50].
	// Must NOT reset stage or scale when phases advance.
	{
		EntropyControllerState ec = {};
		CHECK(std::abs(ec.currentScale - kEntropyScaleSeedOnClimb) < 1e-6f);

		// Starts in P1 stage 0; pulls down when above 0.45.
		const float s0 = StepEntropyController(ec, 1, 1000, 0.60f);
		CHECK(ec.lastPhase == 1 && ec.p4Stage == 0 && s0 < kEntropyScaleSeedOnClimb);

		// Hard cap guard at > 0.65 fires downward strongly in any phase (stage 0 stays 0; stage 1 advances to 2 at >= 0.60).
		EntropyControllerState cap0 = { 0.040f, 0.68f, true, 1, 0 };
		const float sCap0 = StepEntropyController(cap0, 2, kPhase1EndTimesteps, 0.68f);
		CHECK(cap0.p4Stage == 0 && std::abs(sCap0 - (0.040f - kEntropyControllerMaxDelta)) < 1e-6f);
		EntropyControllerState cap = { 0.040f, 0.68f, true, 1, 1 };
		const float sCap = StepEntropyController(cap, 2, kPhase1EndTimesteps, 0.68f);
		CHECK(cap.p4Stage == 2 && std::abs(sCap - (0.040f - kEntropyControllerMaxDelta)) < 1e-6f);

		// Stage 0 -> stage 1 at <= 0.45; slowly bumps upward (capped at kP4EntropyBumpMaxDelta).
		EntropyControllerState b = { 0.040f, 0.44f, true, 1, 0 };
		const float sBump = StepEntropyController(b, 2, kPhase1EndTimesteps, 0.44f);
		CHECK(b.p4Stage == 1 && sBump > 0.040f);
		CHECK((sBump - 0.040f) <= kP4EntropyBumpMaxDelta + 1e-6f);

		// Stage 1 -> stage 2 at >= 0.60 across P2 -> P3 transition.
		EntropyControllerState d = { 0.040f, 0.60f, true, 2, 1 };
		const float sDecay = StepEntropyController(d, 3, kPhase2EndTimesteps, 0.60f);
		CHECK(d.p4Stage == 2 && sDecay < 0.040f);

		// Stage 2 -> stage 3 at <= 0.40 across P3 -> P4 transition (does NOT reset to 0!).
		EntropyControllerState h = { 0.040f, 0.40f, true, 3, 2 };
		const float sHoldEnter = StepEntropyController(h, 4, kPhase3EndTimesteps, 0.40f);
		CHECK(h.p4Stage == 3 && std::abs(sHoldEnter - 0.040f) < 1e-6f);

		// Inside [0.40, 0.50], scale holds flat indefinitely.
		CHECK(std::abs(StepEntropyController(h, 4, kPhase4RampEndTimesteps, 0.45f) - 0.040f) < 1e-6f);
		// Below 0.40 nudges up; above 0.50 nudges down.
		EntropyControllerState loBand = { 0.040f, 0.35f, true, 4, 3 };
		CHECK(StepEntropyController(loBand, 4, kPhase4RampEndTimesteps, 0.35f) > 0.040f);
		EntropyControllerState hiBand = { 0.040f, 0.55f, true, 4, 3 };
		CHECK(StepEntropyController(hiBand, 4, kPhase4RampEndTimesteps, 0.55f) < 0.040f);

		// Min/max clamps.
		EntropyControllerState lo = { kEntropyScaleMin, 0.90f, true, 4, 3 };
		CHECK(std::abs(StepEntropyController(lo, 4, kPhase4RampEndTimesteps, 0.90f) - kEntropyScaleMin) < 1e-6f);
		EntropyControllerState hi = { kEntropyScaleMax, 0.05f, true, 1, 1 };
		CHECK(std::abs(StepEntropyController(hi, 1, 1000, 0.05f) - kEntropyScaleMax) < 1e-6f);
	}

	// Verify Phase 4 linear non-GoalAndConcede strip (10B -> 11B) and gamma ramp (0.990 -> 0.999).
	const std::uint64_t p4Mid = kPhase3EndTimesteps + (kPhase4RampEndTimesteps - kPhase3EndTimesteps) / 2ULL;
	CHECK(std::abs(ScheduledPhase4NonGoalRewardMultiplier(kPhase3EndTimesteps - 1) - 1.0f) < 1e-6f);
	CHECK(std::abs(ScheduledPhase4NonGoalRewardMultiplier(kPhase3EndTimesteps) - 1.0f) < 1e-6f);
	CHECK(std::abs(ScheduledPhase4NonGoalRewardMultiplier(p4Mid) - 0.5f) < 1e-5f);
	CHECK(std::abs(ScheduledPhase4NonGoalRewardMultiplier(kPhase4RampEndTimesteps) - 0.0f) < 1e-6f);
	CHECK(std::abs(ScheduledPhase4NonGoalRewardMultiplier(kPhase4RampEndTimesteps + 5'000'000'000ULL) - 0.0f) < 1e-6f);

	// Verify gamma schedule: P1=0.990, P2=0.993, P3=0.995, P4 (10B->40B)=0.997, >=40B=0.999.
	CHECK(std::abs(ScheduledGamma(1, 0) - 0.990f) < 1e-6f);
	CHECK(std::abs(ScheduledGamma(2, kPhase1EndTimesteps) - 0.993f) < 1e-6f);
	CHECK(std::abs(ScheduledGamma(3, kPhase2EndTimesteps) - 0.995f) < 1e-6f);
	CHECK(std::abs(ScheduledGamma(4, kPhase3EndTimesteps) - 0.997f) < 1e-6f);
	CHECK(std::abs(ScheduledGamma(4, kPhase4LRDecayEndTimesteps - 1) - 0.997f) < 1e-6f);
	CHECK(std::abs(ScheduledGamma(4, kPhase4LRDecayEndTimesteps) - 0.999f) < 1e-6f);
	CHECK(std::abs(ScheduledGamma(4, kPhase4LRDecayEndTimesteps + 5'000'000'000ULL) - 0.999f) < 1e-6f);

	// Verify per-phase LR schedule: P1=2e-4, P2=1e-4, P3=0.8e-4, P4=0.5e-4.
	CHECK(std::abs(ScheduledLR(1, 0) - 2e-4f) < 1e-7f);
	CHECK(std::abs(ScheduledLR(2, kPhase1EndTimesteps) - 1e-4f) < 1e-7f);
	CHECK(std::abs(ScheduledLR(3, kPhase2EndTimesteps) - 0.8e-4f) < 1e-7f);
	CHECK(std::abs(ScheduledLR(4, kPhase3EndTimesteps) - 0.5e-4f) < 1e-7f);
	CHECK(std::abs(ScheduledLR(4, kPhase4LRDecayEndTimesteps + 20'000'000'000ULL) - 0.5e-4f) < 1e-7f);

	// Phase boundaries and auto-phase advancement (P1 0->50M, P1.5 50M->100M, P2->P4).
	CHECK(PhaseAtTimesteps(0) == 1);
	CHECK(PhaseAtTimesteps(kPhase1EndTimesteps - 1) == 1);
	CHECK(PhaseAtTimesteps(kPhase1EndTimesteps) == 1);
	CHECK(PhaseAtTimesteps(kPhase15EndTimesteps - 1) == 1);
	CHECK(PhaseAtTimesteps(kPhase15EndTimesteps) == 2);
	CHECK(PhaseAtTimesteps(kPhase2EndTimesteps - 1) == 2);
	CHECK(PhaseAtTimesteps(kPhase2EndTimesteps) == 3);
	CHECK(PhaseAtTimesteps(kPhase3EndTimesteps - 1) == 3);
	CHECK(PhaseAtTimesteps(kPhase3EndTimesteps) == 4);
	CHECK(PhaseAtTimesteps(kPhase3EndTimesteps + 50'000'000'000ULL) == 4);

	CHECK(EffectivePhaseAt(1, kPhase15EndTimesteps, true) == 2);
	CHECK(EffectivePhaseAt(3, kPhase15EndTimesteps, true) == 3);
	CHECK(EffectivePhaseAt(3, kPhase3EndTimesteps, true) == 4);
	CHECK(EffectivePhaseAt(1, kPhase15EndTimesteps, false) == 1);
	CHECK(StageRunLimitTimesteps(1, 0, kCurrentRunTimesteps, true) == kPhase1EndTimesteps);
	CHECK(StageRunLimitTimesteps(1, kPhase1EndTimesteps, kCurrentRunTimesteps, true) == kPhase15EndTimesteps);
	CHECK(PhaseRunLimitTimesteps(1, kCurrentRunTimesteps, true) == kPhase15EndTimesteps);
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
