package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func tinyDriveSystem(t *testing.T) *System {
	t.Helper()
	sys, err := New(mat.NewDense(1, 1, []float64{-1}),
		mat.NewDense(1, 1, []float64{0x1p-1074}), mat.NewDense(1, 1, []float64{0x1p1004}),
		mat.NewDense(1, 1, nil), 0.25)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func TestSimulateTinyDriveUnused(t *testing.T) {
	sys := tinyDriveSystem(t)
	sys.C.Set(0, 0, 0x1p-10)
	x0 := mat.NewVecDense(1, []float64{0x1p1023})
	got, err := sys.Simulate(mat.NewDense(1, 2, []float64{0, 0.5}), x0, nil)
	if err != nil || got == nil || got.Y.At(0, 1) != -0x1p1013 {
		t.Fatalf("last sample affected Y: %v, %v", got, err)
	}
	sys.InputDelay = []float64{2}
	got, err = sys.Simulate(mat.NewDense(1, 2, []float64{0.5, 0}), x0, &SimulateOpts{FinalState: true})
	if err != nil || got == nil || got.XFinal.AtVec(0) != 0x1p1023 {
		t.Fatalf("pending input affected XFinal: %v, %v", got, err)
	}
}
