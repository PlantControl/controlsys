package controlsys

import (
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// TestDelayNyquistOriginClusterParallelDelays (3NHTS4): s³ with poles at
// 1.3e-3 and -1.4e-6 under a two-delay controller. The integrator
// indentation's growth check failed and IsStable errored; the oracle on
// χ = den + num·K(s)·e^{-(τin+τout)s} counts no RHP root.
func TestDelayNyquistOriginClusterParallelDelays(t *testing.T) {
	num := []float64{4.142627854570593, 1.2271211903141908, 0.11276344373801922, 0.003433033463902915, 3.306252694392361e-05}
	den := []float64{1, -0.0013350213545146655, -1.8267006382290283e-09, 0, 0, 0}
	const tin, tout = 0.030755962059159137, 0.10588402844719585
	k1, t1, k2, t2 := 1.2938430639742877, 0.13168802070035582, 0.07787111691968329, 0.07929680193337156
	chi := func(s complex128) complex128 {
		e := func(tau float64) complex128 { return cmplx.Exp(-s * complex(tau, 0)) }
		k := complex(k1, 0)*e(t1) + complex(k2, 0)*e(t2)
		return polyEval(den, s) + polyEval(num, s)*k*e(tin+tout)
	}
	if n := oracleRHPRoots(t, chi, 200, den, num); n != 0 {
		t.Fatalf("oracle %d RHP roots", n)
	}
	p := makePlant(t, num, den)
	if err := p.SetInputDelay([]float64{tin}); err != nil {
		t.Fatal(err)
	}
	if err := p.SetOutputDelay([]float64{tout}); err != nil {
		t.Fatal(err)
	}
	g := func(k, tau float64) *System {
		s, err := NewGain(mat.NewDense(1, 1, []float64{k}), 0)
		if err != nil {
			t.Fatal(err)
		}
		if err := s.SetInputDelay([]float64{tau}); err != nil {
			t.Fatal(err)
		}
		return s
	}
	k, err := Parallel(g(k1, t1), g(k2, t2))
	if err != nil {
		t.Fatal(err)
	}
	checkStableFeedback(t, p, k)
}

func checkStableFeedback(t *testing.T, p, k *System) {
	t.Helper()
	cl, err := Feedback(p, k, -1)
	if err != nil {
		t.Fatal(err)
	}
	stable, err := cl.IsStable()
	if err != nil || !stable {
		t.Fatalf("IsStable = %v, %v; oracle stable", stable, err)
	}
	peak, _, err := HinfNorm(cl)
	if err != nil || math.IsInf(peak, 0) || math.IsNaN(peak) {
		t.Fatalf("HinfNorm = %g, %v; want finite", peak, err)
	}
}
