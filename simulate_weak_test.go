package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func weakStateSystem(t *testing.T) *System {
	t.Helper()
	sys, err := New(mat.NewDense(2, 2, []float64{0, 0x1p-1074, 0, 0}),
		mat.NewDense(2, 1, []float64{0, 1}), mat.NewDense(1, 2, []float64{0x1p1004, 0}),
		mat.NewDense(1, 1, nil), 0.25)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}
