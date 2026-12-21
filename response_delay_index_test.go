package controlsys

import (
	"math"
	"testing"
)

func TestImpulseDelayedSampleRange(t *testing.T) {
	sys := poleRangeSystem(t, 1, []float64{-1})
	sys.B.Set(0, 0, 1)
	sys.C.Set(0, 0, 1)
	for _, tau := range []float64{1e20, math.MaxFloat64, 0.125, 0.25} {
		sys.OutputDelay = []float64{tau}
		r, err := Impulse(sys, 1)
		if err != nil {
			t.Fatalf("delay %g: %v", tau, err)
		}
		for k, tk := range r.T {
			got := r.Y.At(0, k)
			if tk < tau {
				if got != 0 {
					t.Errorf("delay %g: response before arrival at %g is %g", tau, tk, got)
					break
				}
				continue
			}
			if want := math.Exp(tau - tk); !(math.Abs(got-want) <= 1e-12) {
				t.Errorf("delay %g at %g: got %g, want %g", tau, tk, got, want)
				break
			}
		}
	}
}

func TestInitialStiffDelayedSampleRange(t *testing.T) {
	sys, x0 := largeX0StiffDescriptor(t)
	sys.OutputDelay = []float64{1e20}
	r, err := Initial(sys, x0, 1e-6)
	if err != nil {
		t.Fatal(err)
	}
	if !allZeroDense(r.Y) {
		t.Errorf("nonzero initial response before arrival, y(0)=%g", r.Y.At(0, 0))
	}
}
