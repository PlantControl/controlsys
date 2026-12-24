package controlsys

import (
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// cubeLoop is L = 2^(eb+ec)/(s+1)³ realized with B = [0 0 2^eb]ᵀ and
// C = [2^ec 0 0], on the upper bidiagonal A = −I + N or, dense, on its
// similarity T·A·T⁻¹ by the unimodular T = [1 0 0; 1 1 0; 1 1 1], whose
// integer entries keep the stored model exactly L.
func cubeLoop(t *testing.T, eb, ec int, dense bool) *System {
	t.Helper()
	a := []float64{-1, 1, 0, 0, -1, 1, 0, 0, -1}
	if dense {
		a = []float64{-2, 1, 0, -1, -1, 1, -1, 0, 0}
	}
	sys, err := New(mat.NewDense(3, 3, a), mat.NewDense(3, 1, []float64{0, 0, math.Ldexp(1, eb)}), mat.NewDense(1, 3, []float64{math.Ldexp(1, ec), 0, 0}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// TestSISOEvalIONormalisedSolve: where the double solve of the stored loop
// reads singular at a regular ω (B·C = 2^300 over A ~ 1), sisoEval takes
// 2^k times the solve of its I/O normalisation: L(j√3) = −2^(k−3).
func TestSISOEvalIONormalisedSolve(t *testing.T) {
	for _, dense := range []bool{false, true} {
		sys := cubeLoop(t, 150, 150, dense)
		if err := newFrequencyEvaluator(sys).pointSolver(1).evalInto(newTimeDomain(0).frequencyPoint(math.Sqrt(3)), []complex128{0}); err == nil {
			t.Fatalf("dense=%v: stored-scale solve resolved √3; the test needs the failing solve", dense)
		}
		e, err := newSISOEval(sys)
		if err != nil {
			t.Fatal(err)
		}
		h := e.at(math.Sqrt(3))
		want := -math.Ldexp(1, 297)
		if e.err != nil || cmplx.Abs(h-complex(want, 0)) > 1e-14*-want {
			t.Errorf("dense=%v: L(j√3) = %v (%v), want %v", dense, h, e.err, want)
		}
	}
}

// TestRefineCrossingExtremeFrequency: the bisection midpoint √(lo·hi)
// underflowed to 0 below about 1e-154 and overflowed above 1e154, so a
// crossing at 1.5e-250 refined to 0 and polish dropped it (UZHTIE census,
// time-scaled rows).
func TestRefineCrossingExtremeFrequency(t *testing.T) {
	for _, c := range []float64{1.5e-250, 1.5e250} {
		got := refineCrossing(c/1.5, c*4/3, func(w float64) float64 { return w/c - 1 })
		if math.Abs(got-c) > 1e-14*c {
			t.Errorf("crossing at %g refined to %g", c, got)
		}
	}
}
