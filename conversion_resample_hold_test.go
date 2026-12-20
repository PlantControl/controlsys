package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestD2DIntermediateHold(t *testing.T) {
	const dt = 0.375
	for _, delay := range []bool{false, true} {
		disc, err := New(mat.NewDense(2, 2, []float64{.75, .125, -.0625, .5}), mat.NewDense(2, 1, []float64{32, -13}), mat.NewDense(1, 2, []float64{2, 1}), mat.NewDense(1, 1, nil), .125)
		if err != nil {
			t.Fatal(err)
		}
		if delay {
			disc.InputDelay = []float64{1}
		}
		cont, err := disc.D2C(D2COptions{})
		if err != nil {
			t.Fatal(err)
		}
		a, b := zohAugmentedMode(cont.A, cont.B, dt, false)
		if delay {
			_, b = zohAugmentedMode(cont.A, cont.B, dt-disc.Dt, false)
		}
		got, err := disc.D2D(dt, D2DOptions{})
		if err != nil {
			t.Fatal(err)
		}
		if !mat.Equal(got.A, a) || !mat.Equal(got.B, b) {
			t.Errorf("delay %t: D2D changed the intermediate hold", delay)
		}
		if !delay {
			basis, err := cont.c2dBasis(dt, C2DOptions{})
			if err != nil {
				t.Fatal(err)
			}
			if !mat.Equal(basis.A, a) || !mat.Equal(basis.B, b) {
				t.Error("process basis changed the intermediate hold")
			}
		}
	}
}

func TestD2DIntermediateTustin(t *testing.T) {
	const dt = .1
	for _, pole := range []float64{.75, .95, .99, .999, .9999, .99999} {
		disc, err := New(mat.NewDense(1, 1, []float64{pole}), mat.NewDense(1, 1, []float64{2}), mat.NewDense(1, 1, []float64{3}), mat.NewDense(1, 1, nil), .25)
		if err != nil {
			t.Fatal(err)
		}
		cont, err := disc.D2C(D2COptions{Method: C2DMethodTustin})
		if err != nil {
			t.Fatal(err)
		}
		const beta = 2 / dt
		want, err := bilinear(cont, -beta, -1, 1, beta)
		if err != nil {
			t.Fatal(err)
		}
		got, err := disc.D2D(dt, D2DOptions{Method: C2DMethodTustin})
		if err != nil {
			t.Fatal(err)
		}
		if !mat.Equal(got.A, want.A) {
			t.Errorf("pole %g: got %.17g, want %.17g", pole, got.A.At(0, 0), want.A.At(0, 0))
		}
	}
}
