package controlsys

import (
	"context"
	"errors"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"
)

// Seeded free P on double integrators, bare or with a lag, under a lead
// zero or none: each call returns a stable design with dense |S| ≤ 4 or
// target unattainable. Before the fix a share returned the floor sample's
// nonfinite-response or singular-matrix error.
func TestTunePIDFreePDoubleIntegratorSweep(t *testing.T) {
	t.Parallel()
	skipSlowUnderRace(t)
	rng := rand.New(rand.NewPCG(53, 59))
	designs := 0
	for trial := range 300 {
		k := (2*rng.Float64() - 1) * math.Pow(10, 2*rng.Float64()-1)
		num := []float64{k}
		if trial%3 != 0 {
			num = []float64{k, k * math.Pow(10, 2*rng.Float64()-1.5)}
		}
		den := []float64{1, 0, 0}
		if trial%2 == 1 {
			den = []float64{1, math.Pow(10, 2*rng.Float64()-1), 0, 0}
		}
		r, err := TunePID(context.Background(), makePlant(t, num, den), PidtuneP, PIDTuningOptions{})
		if errors.Is(err, ErrPIDTuningTargetUnattainable) {
			continue
		}
		if err != nil {
			t.Errorf("trial %d %v/%v: %v", trial, num, den, err)
			continue
		}
		designs++
		c := *r.Controller
		if re := pidClosedLoopMaxRe(num, den, c); re >= 0 {
			t.Errorf("trial %d %v/%v: Kp %g closed-loop max Re %g", trial, num, den, c.Kp, re)
		}
		g := func(w float64) complex128 {
			s := complex(0, w)
			return pidPolyAt(num, s) / pidPolyAt(den, s)
		}
		wc := r.Evidence.AchievedCrossover
		L := func(w float64) complex128 { return complex(c.Kp, 0) * g(w) }
		for w := wc / 1e3; w <= wc*1e3; w *= 1.0005 {
			if s := 1 / cmplx.Abs(1+L(w)); s > 4 {
				t.Errorf("trial %d %v/%v: Kp %g |S| %g at ω=%g", trial, num, den, c.Kp, s, w)
				break
			}
		}
	}
	if designs < 100 {
		t.Fatalf("designs %d", designs)
	}
	t.Logf("designs %d", designs)
}
