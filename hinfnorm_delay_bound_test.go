package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestDelayTailBelowNormA(t *testing.T) {
	sys := internalDelayModel(t, 1, []float64{-3}, []float64{1, 0}, []float64{0, 1}, []float64{0, 0, 0, 0}, []float64{0.5, 0.7})
	e, err := newDelayLFT(sys)
	if err != nil {
		t.Fatal(err)
	}
	if got := e.tail(1); !math.IsInf(got, 1) {
		t.Fatalf("tail(1) = %v for ‖A‖ = 3, want +Inf", got)
	}
}

func TestSpectralNormIsInducedTwoNorm(t *testing.T) {
	for _, tc := range []struct {
		name string
		m    *mat.Dense
		want float64
	}{
		{"scaled rotation", mat.NewDense(2, 2, []float64{-1, 1, -1, -1}), math.Sqrt2},
		{"identity", mat.NewDense(3, 3, []float64{1, 0, 0, 0, 1, 0, 0, 0, 1}), 1},
		{"rectangular", mat.NewDense(2, 3, []float64{3, 0, 0, 0, 4, 0}), 4},
		{"row", mat.NewDense(1, 2, []float64{3, 4}), 5},
	} {
		got := spectralNorm(tc.m)
		if got < tc.want || got > tc.want*(1+1e-14) {
			t.Errorf("%s: spectralNorm = %.17g, want upper bound within 1e-14 of %.17g", tc.name, got, tc.want)
		}
	}
}
