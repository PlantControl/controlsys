package controlsys

import (
	"context"
	"errors"
	"math"
	"testing"
)

func TestSystuneGainRequiresStability(t *testing.T) {
	loop := func(hi float64) *GeneralizedClosedLoop {
		return mustOK(NewGeneralizedClosedLoop("loop", makeSISO(1, 1, 1, 0), tuningGain(t, 0.1, hi), "u"))
	}
	goals := []TuningGoal{mustOK(NewGainGoal("u", "u", 20))}
	unstable := loop(0.9)
	if r, err := Systune(context.Background(), unstable, nil, goals, nil); r != nil || !errors.Is(err, ErrNoTuningCandidate) {
		t.Errorf("all gains unstable: result %+v, err %v, want nil and ErrNoTuningCandidate", r, err)
	}
	if r, err := GridTune(context.Background(), unstable, goals, nil); r != nil || !errors.Is(err, ErrNoTuningCandidate) {
		t.Errorf("soft gain: result %+v, err %v, want nil and ErrNoTuningCandidate", r, err)
	}
	for _, limit := range []float64{20, 0.01} {
		goals[0] = mustOK(NewGainGoal("u", "u", limit))
		r, err := Systune(context.Background(), loop(1.9), nil, goals, &SystuneOptions{GridPoints: 3})
		if limit == 20 && err != nil || limit < 1 && !errors.Is(err, ErrHardGoalsNotMet) {
			t.Fatalf("limit %g: %v", limit, err)
		}
		if r == nil || r.Parameters["K"] != 1.9 || !mustOK(r.ClosedLoop.IsStable()) || r.Pass != (limit == 20) {
			t.Errorf("limit %g: got %+v, want only stable gain 1.9", limit, r)
		}
	}
}

func TestFrequencyGoalsRejectUnstableResponse(t *testing.T) {
	for _, tc := range []struct{ dt, pole float64 }{{0, 1}, {0, 0}, {1, 1}, {1, -1}, {1, -1.25}} {
		sys := mustOK(NewFromSlices(1, 1, 1, []float64{tc.pole}, []float64{1}, []float64{1}, []float64{0}, tc.dt))
		sys.InputName, sys.OutputName = []string{"u"}, []string{"y"}
		eye := mustOK(makeIdentityGain(1, tc.dt))
		for _, g := range []TuningGoal{
			mustOK(NewGainGoal("u", "y", 20)),
			mustOK(NewWeightedGainGoal("u", "y", eye, eye)),
			mustOK(NewTrackingGoal("u", "y", 1, 0, 0)),
			mustOK(NewSensitivityGoal("u", eye)),
			mustOK(NewRejectionGoal("u", eye)),
		} {
			g = mustOK(g.WithFocus(0.1, 1))
			r, err := g.Evaluate(sys)
			if err != nil || r.Pass || !math.IsInf(r.Value, 1) || !math.IsInf(r.Violation, 1) {
				t.Errorf("%s dt=%g pole=%g: %+v, %v, want +Inf", g.Name(), tc.dt, tc.pole, r, err)
			}
			if g.Type() == TuningGoalGain && !math.IsInf(r.Diagnostics["peak_gain"], 1) {
				t.Errorf("unstable peak_gain = %v", r.Diagnostics["peak_gain"])
			}
		}
	}
}

func TestLoopShapeChecksFeedbackStability(t *testing.T) {
	g := mustOK(NewLoopShapeGoalWc("u", []float64{1}))
	for _, gain := range []float64{0.5, 2} {
		r, err := g.Evaluate(makeSISO(1, gain, 1, 0))
		if err != nil || gain < 1 && !math.IsInf(r.Value, 1) || gain > 1 && !isFinite(r.Value) {
			t.Errorf("closed pole %g: %+v, err %v", 1-gain, r, err)
		}
	}
}
