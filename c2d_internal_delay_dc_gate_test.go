package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// internalDelayGateSystem is a MIMO continuous descriptor (n = 3, m = 2,
// p = 2) with N = 2 internal delays and the LFT blocks given; nil blocks
// are zero.
func internalDelayGateSystem(t testing.TB, c2, d21, d22 *mat.Dense) *System {
	t.Helper()
	sys, err := NewDescriptor(
		mat.NewDense(3, 3, []float64{-2, 0.7, 0.1, 0.3, -1.5, 0.4, -0.2, 0.5, -3}),
		mat.NewDense(3, 2, []float64{1, 0.2, -0.4, 1, 0.3, 0.6}),
		mat.NewDense(2, 3, []float64{1, -0.5, 0.2, 0.1, 0.8, -1}),
		mat.NewDense(2, 2, []float64{0.1, 0, 0, -0.2}),
		mat.NewDense(3, 3, []float64{1, 0.3, 0, -0.1, 0.9, 0.2, 0.05, 0, 1.2}),
		0)
	if err != nil {
		t.Fatal(err)
	}
	if c2 == nil {
		c2 = mat.NewDense(2, 3, nil)
	}
	if d21 == nil {
		d21 = mat.NewDense(2, 2, nil)
	}
	if d22 == nil {
		d22 = mat.NewDense(2, 2, nil)
	}
	if err := sys.SetInternalDelay([]float64{0.05, 0.12}, mat.NewDense(3, 2, []float64{0.5, -0.2, 0.1, 0.7, -0.3, 0.4}), c2, mat.NewDense(2, 2, []float64{0.3, 0, -0.1, 0.2}), d21, d22); err != nil {
		t.Fatal(err)
	}
	return sys
}
