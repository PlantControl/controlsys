package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// exactMarginCase is a SISO loop of a census row (literal data) with the
// crossings and margins of the stored model from an independent exact
// oracle, census/7yccj2/exact/exactmarg.py: Python Fractions,
// Faddeev–LeVerrier on (A, B, C, D), Sturm isolation of the crossing
// polynomials, roots bisected to 2^-200 relative (7YCCJ2).
type exactMarginCase struct {
	name    string
	a, b, c []float64
	d, dt   float64
}

func (c exactMarginCase) system(t *testing.T) *System {
	t.Helper()
	n := len(c.b)
	sys, err := New(mat.NewDense(n, n, append([]float64(nil), c.a...)), mat.NewDense(n, 1, append([]float64(nil), c.b...)), mat.NewDense(1, n, append([]float64(nil), c.c...)), mat.NewDense(1, 1, []float64{c.d}), c.dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}
