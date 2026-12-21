package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestCareRetryFirstStep(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{0, 2, 0, -2})
	b := mat.NewDense(2, 1, []float64{1, 0})
	q := mat.NewDense(2, 2, []float64{1, -1, -1, 5})
	r := mat.NewDense(1, 1, []float64{1})
	s := mat.NewDense(2, 1, []float64{0, 1})
	// X=I solves the equation. At 2I the gain is [2 1], giving
	// a first Kleinman iterate of [40 2; 2 33]/32.
	best := &RiccatiResult{X: eyeDense(2), accuracy: 1, step: 2e-7}
	first := &RiccatiResult{X: mat.NewDense(2, 2, []float64{2, 0, 0, 2}), accuracy: 1, step: 1e-7}
	if d, ok := careRetryStep(a, b, q, r, s, first.X); !ok || !(math.Abs(d-33.0/42) < 1e-15) {
		t.Errorf("first step %g,%t, want 33/42,true", d, ok)
	}
	if d, ok := careRetryStep(a, b, q, r, s, best.X); !ok || !(d < 1e-15) {
		t.Errorf("solution step %g,%t, want zero", d, ok)
	}
	tries := [3]*RiccatiResult{first, best}
	if got := careRetry(a, b, q, r, s, first, tries); got != best || got.accuracy != 1 || !mat.Equal(got.X, eyeDense(2)) {
		t.Fatal("lost unrefined candidate or its warning")
	}
	tries[2] = &RiccatiResult{X: mat.NewDense(2, 2, []float64{-1, 0, 0, -1}), accuracy: 1, step: 1}
	if got := careRetry(a, b, q, r, s, first, tries); got != first {
		t.Fatal("incomplete comparison changed the fallback")
	}
}
