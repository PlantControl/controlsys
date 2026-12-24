package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// The boundary pole of nse-rot/1589 edge (ONK6ZI) is computed as exactly 0
// on arm64, so the base indent is 1e-4, but its rounding is about 1 and the
// stored pole is +0.084: the narrow contour encloses it, and main counted
// RHPZerosCL 1 against the exact 2 (closed-loop poles 6.0 and 3.9e14).
func TestNyquistWidenedIndentRoundedBoundaryPole(t *testing.T) {
	sys, err := New(
		mat.NewDense(2, 2, []float64{-0x1.976849e603b0dp+46, -0x1.3c10d2cf7112ep+48, -0x1.3c10d2cf711p+48, -0x1.ea67f800cd8e4p+49}),
		mat.NewDense(2, 1, []float64{-0x1.a7ffdf8db0962p+617, -0x1.48f0170646563p+619}),
		mat.NewDense(1, 2, []float64{0x1.54b4ad82bf388p+443, 0x1.54a1dfcabd864p+443}),
		mat.NewDense(1, 1, []float64{0x1.9bee0fa896248p+1012}), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if err != nil {
		t.Fatalf("Nyquist: %v", err)
	}
	if res.RHPPoles != 0 || res.RHPZerosCL != 2 {
		t.Fatalf("RHPPoles=%d RHPZerosCL=%d, want 0 and 2", res.RHPPoles, res.RHPZerosCL)
	}
}
