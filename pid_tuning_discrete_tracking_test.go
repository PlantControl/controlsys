package controlsys

import (
	"context"
	"errors"
	"math"
	"math/cmplx"
	"testing"
)

// GMKK7R: on 0.1/(z-0.9), the lower-scoring PIDF crossed again at 2.03
// and 5.29 rad/s. Its step took 10.5 s to settle instead of 4.7 s.
// Evaluate the forward-Euler loop and its unit step independently.
func TestTunePIDFDiscreteTracking(t *testing.T) {
	const dt = .1
	p := exactMarginCase{a: []float64{.9}, b: []float64{.1}, c: []float64{1}, dt: dt}.system(t)
	tune := func(opts PIDTuningOptions) *PIDTuningResult {
		t.Helper()
		r, err := TunePID(context.Background(), p, PidtunePIDF, opts)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	loop := func(c *PID2) func(float64) complex128 {
		return func(w float64) complex128 {
			z := cmplx.Exp(complex(0, w*dt))
			i := dt / (z - 1)
			k := complex(c.Kp, 0) + complex(c.Ki, 0)*i + complex(c.Kd, 0)/(complex(c.Tf, 0)+i)
			return .1 * k / (z - .9)
		}
	}
	r := tune(PIDTuningOptions{})
	e, k := r.Evidence, r.Controller
	if k.IFormula != ForwardEuler || k.DFormula != ForwardEuler || k.B != 1 || k.C != 1 || !(k.Tf > 0) {
		t.Fatalf("unexpected controller %+v", k)
	}
	if e.Stability != PIDStabilityClosedLoopPoles || len(e.GainCrossovers) != 1 || len(e.PhaseMargins) != 1 ||
		math.Abs(e.AchievedCrossover-1.05208) > 1e-4 || !pidHasWarning(r, "single gain crossover") {
		t.Fatalf("unexpected evidence %+v", e)
	}
	l := loop(k)
	pm, peak := pidtuneSignedMargins(l, 1e-7, math.Pi/dt)
	if len(pm) != 1 || !(math.Abs(pm[0]-60) <= 3.000001) || !(math.Abs(pm[0]-e.AchievedPhaseMargin) < 1e-6) ||
		!(math.Abs(cmplx.Abs(l(e.GainCrossovers[0]))-1) < 1e-10) || !(peak <= 4) {
		t.Fatalf("%+v: margins %v, peak |S| %g, evidence %+v", k, pm, peak, e)
	}
	y, integral, filter, ymax, settled := 0., 0., 0., 0., 0.
	for n := range 4096 {
		if math.Abs(y-1) > .02 {
			settled = float64(n+1) * dt
		}
		ymax = math.Max(ymax, y)
		err := 1 - y
		d := (err - filter) / k.Tf
		u := k.Kp*err + k.Ki*integral + k.Kd*d
		integral += dt * err
		filter += dt * d
		y = .9*y + .1*u
	}
	if !(math.Abs(1-y) < 1e-8 && settled <= 5 && ymax <= 1.13) {
		t.Fatalf("%+v: final value %g, 2%% settling time %gs, peak %g", k, y, settled, ymax)
	}
	first := tune(PIDTuningOptions{CrossoverFrequency: e.RequestedCrossover})
	initial := first.Evidence
	other, initialPeak := pidtuneSignedMargins(loop(first.Controller), 1e-7, math.Pi/dt)
	if len(other) < 2 || len(other) != len(initial.GainCrossovers) || !(peak <= initialPeak) ||
		!(e.Components.Tracking < initial.Components.Tracking && e.Components.Effort <= initial.Components.Effort) ||
		!(e.Objective <= e.SeedObjective) || e.Evaluations <= initial.Evaluations {
		t.Fatalf("default %+v, explicit %+v, peaks %g and %g", e, initial, peak, initialPeak)
	}
	for _, budget := range []int{initial.Evaluations, initial.Evaluations + 1} {
		limited := tune(PIDTuningOptions{MaxEvaluations: budget})
		if *limited.Controller != *first.Controller || limited.Evidence.Evaluations != budget ||
			limited.Evidence.Termination != PIDTerminationEvaluationLimit || pidHasWarning(limited, "single gain crossover") {
			t.Errorf("budget %d returned %+v, %+v", budget, limited.Controller, limited.Evidence)
		}
	}
}

func TestTunePIDFSingleCrossingSearchErrors(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	opts := PIDTuningOptions{CrossoverFrequency: 1}
	if r, err := pidTuningSingleCrossing(ctx, pidTuningPlant{}, opts, &sisoEval{}, &PIDTuningResult{}, 1); r != nil || !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled retry returned %+v, %v", r, err)
	}
	p := pidTuningPlant{
		dt: .1, low: .01, high: 30, gainSign: 1,
		at:     func(w float64) complex128 { return .1 / (cmplx.Exp(complex(0, .1*w)) - .9) },
		stable: func(*PID2) (bool, error) { return false, ErrSingularTransform },
	}
	if r, err := pidTuningSingleCrossing(context.Background(), p, opts, &sisoEval{}, &PIDTuningResult{}, 1); r != nil || !errors.Is(err, ErrSingularTransform) {
		t.Fatalf("stability failure returned %+v, %v", r, err)
	}
}
