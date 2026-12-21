package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestAutoHorizonDiscreteRateOverflow(t *testing.T) {
	for _, tc := range []struct{ pole, dt float64 }{
		{4, 1e-310},
		{1e20, math.SmallestNonzeroFloat64},
	} {
		sys := poleRangeSystem(t, 1, []float64{tc.pole})
		sys.Dt = tc.dt
		tf, _, growth, err := autoTimeScales(sys)
		if err != nil || tf != 10*tc.dt || growth != tf {
			t.Fatalf("z=%g: horizon=%g growth=%g err=%v", tc.pole, tf, growth, err)
		}
		for api, run := range autoHorizonResponses(sys, mat.NewVecDense(1, nil)) {
			resp, err := run()
			requireAutoHorizon(t, api, resp, valueErr(err), 11, 10*tc.dt, nil)
			if !allZeroDense(resp.Y) {
				t.Errorf("%s: nonzero response with zero drive", api)
			}
		}
	}
}

func TestAutoHorizonMixedRateOverflow(t *testing.T) {
	sys := poleRangeSystem(t, 2, []float64{4, 0.5, 0, 0.875})
	sys.Dt = 1e-310
	sys.B.Set(1, 0, 1)
	sys.C.Set(0, 1, 1)
	tf, _, growth, err := autoTimeScales(sys)
	if err != nil || math.Abs(tf/sys.Dt+7/math.Log(0.875)) > 1e-10 || growth != 10*sys.Dt {
		t.Fatalf("horizon=%g growth=%g err=%v", tf, growth, err)
	}
	want := map[string]float64{"Step": 8 * (1 - math.Pow(0.875, 10)), "Impulse": math.Pow(0.875, 9), "Initial": math.Pow(0.875, 10)}
	for api, run := range autoHorizonResponses(sys, mat.NewVecDense(2, []float64{0, 1})) {
		resp, err := run()
		requireAutoHorizon(t, api, resp, err, 11, 10*sys.Dt, []autoHorizonSample{{10, want[api]}})
	}
	resp, err := Step(sys, 14*sys.Dt)
	requireAutoHorizon(t, "Step explicit", resp, err, 15, 14*sys.Dt, []autoHorizonSample{{14, 8 * (1 - math.Pow(0.875, 14))}})

	// The imaginary part of log(z) must not shorten the growth horizon.
	sys = poleRangeSystem(t, 2, []float64{-1.25, 0.5, 0, 0.999})
	sys.Dt = 1e-310
	sys.B.Set(0, 0, 1)
	sys.C.Set(0, 0, 1)
	resp, err = Step(sys, 0)
	requireAutoHorizon(t, "Step active", resp, err, 32, 31*sys.Dt, []autoHorizonSample{{31, (1 - math.Pow(-1.25, 31)) / 2.25}})
}

func TestAutoHorizonContinuousRateOverflow(t *testing.T) {
	const h = 1.5e308
	for _, re := range []float64{-h, h} {
		sys := poleRangeSystem(t, 2, []float64{re, h, -h, re})
		tf, _, growth, err := autoTimeScales(sys)
		want := 7.0 / h
		wantTf, wantGrowth := float64(want), 0.0
		if re > 0 {
			wantTf, wantGrowth = want/math.Sqrt2, want
		}
		if err != nil || !(math.Abs(tf/wantTf-1) < 1e-12) || !(math.Abs((growth-wantGrowth)/want) < 1e-12) {
			t.Fatalf("re=%g: horizon=%g growth=%g err=%v", re, tf, growth, err)
		}
		grid, dt, err := newTimeResponsePlanner(sys).grid(autoHorizon(sys, 0), 0)
		if err != nil || len(grid) != 199 || !(dt > 0) || !(math.Abs(grid[198]/want-1) < 1e-12) {
			t.Fatalf("re=%g: len=%d dt=%g err=%v", re, len(grid), dt, err)
		}
	}
	sys := poleRangeSystem(t, 1, []float64{-h})
	grid, dt, err := newTimeResponsePlanner(sys).grid(0, 0)
	if err != nil || len(grid) != 141 || !(dt > 0) {
		t.Fatalf("scalar: len=%d dt=%g err=%v", len(grid), dt, err)
	}
}
