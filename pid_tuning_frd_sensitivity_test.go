package controlsys

import (
	"context"
	"errors"
	"math"
	"math/cmplx"
	"slices"
	"strings"
	"testing"
)

// pidExactSensitivityPeak returns max |1/(1+P·C)| of the exact continuous
// model on a dense log grid over [lo, hi] and at ω → ∞.
func pidExactSensitivityPeak(num, den []float64, c PID2, lo, hi float64) float64 {
	peak := 0.
	for k := 0; k <= 20000; k++ {
		w := lo * math.Pow(hi/lo, float64(k)/20000)
		s := complex(0, w)
		peak = math.Max(peak, 1/cmplx.Abs(1+pidPolyAt(num, s)/pidPolyAt(den, s)*pidTuningFeedback(c, w)))
	}
	if c.Kd != 0 && c.Tf == 0 && len(den) == len(num)+1 {
		peak = math.Max(peak, 1/math.Abs(1+c.Kd*num[0]/den[0]))
	}
	return peak
}

func pidSensitivityWarned(r *PIDTuningResult) bool {
	return slices.ContainsFunc(r.Evidence.Warnings, func(w string) bool { return strings.Contains(w, "Sampled sensitivity peak") })
}

// PD designs parked where Kd·CB is just past −1 are stable but have |S| of
// 47 and 139. Under the |S| bound the first finds a design within it on a
// floor band; the second's PD bands have none at the default crossover or
// any lowered or raised one, and as the true peak is at least the sampled
// one the call fails (JW7LKX) rather than keep it with a warning; at an
// explicit crossover it is kept with one. Oracles: closed-loop roots and
// dense exact |S|.
func TestTunePIDFRDBoundsFragileSensitivity(t *testing.T) {
	for i, c := range []struct {
		num, den []float64
		n        int
		pm, wc   float64
		bounded  bool
	}{
		{[]float64{17.66332276886301}, []float64{1, 0.4166065677430895}, 600, 45, 0, true},
		{[]float64{0.06711826191147859, -0.009292143346332136}, []float64{1, 0.580742570603219, 0.08335532261816535}, 100, 60, 0, false},
		{[]float64{0.06711826191147859, -0.009292143346332136}, []float64{1, 0.580742570603219, 0.08335532261816535}, 100, 60, 1, false},
	} {
		frd := pidExactFRD(t, c.num, c.den, 1e-3, 1e3, c.n)
		r, err := pidTuneFRDKept(t, context.Background(), frd, PidtunePD, PIDTuningOptions{PhaseMargin: c.pm, CrossoverFrequency: c.wc})
		if !c.bounded && c.wc == 0 {
			te, ok := errors.AsType[*PIDTuningError](err)
			if !ok || !slices.ContainsFunc(te.Evidence.Warnings, func(w string) bool { return strings.Contains(w, "the true peak is at least the sampled one") }) {
				t.Errorf("case %d: want unattainable over the |S| bound, got %v", i, err)
			}
			continue
		}
		if err != nil {
			t.Errorf("case %d: %v", i, err)
			continue
		}
		k := *r.Controller
		if re := pidClosedLoopMaxRe(c.num, c.den, k); re >= 0 {
			t.Errorf("case %d: %+v closed-loop root at Re %g", i, k, re)
		}
		s, warned := pidExactSensitivityPeak(c.num, c.den, k, 1e-3, 1e3), pidSensitivityWarned(r)
		if c.bounded && (s > 4*1.05 || warned) {
			t.Errorf("case %d: %+v |S| %g, warned %v", i, k, s, warned)
		} else if !c.bounded && (!warned || !pidHasWarning(r, "the true peak is at least the sampled one")) {
			t.Errorf("case %d: %+v |S| %g missing lower bound warning in %v", i, k, s, r.Evidence.Warnings)
		}
		if r.Evidence.AchievedPhaseMargin < c.pm-3-1e-6 {
			t.Errorf("case %d: achieved margin %g", i, r.Evidence.AchievedPhaseMargin)
		}
	}
}
