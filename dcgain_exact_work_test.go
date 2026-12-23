package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestDCGainExactLimitWork(t *testing.T) {
	for _, x := range []struct {
		n, width int
		ok       bool
	}{
		{16, 2151, true}, {17, 704, true}, {17, 705, false}, {20, 256, true}, {20, 257, false}, {24, 64, true}, {24, 65, false}, {25, 54, false},
	} {
		a := mat.NewDense(x.n, x.n, nil)
		b := mat.NewDense(x.n, 1, nil)
		c := mat.NewDense(1, x.n, nil)
		for _, p := range []*mat.Dense{a, b, c} {
			nr, nc := p.Dims()
			p.Set(0, 0, math.Ldexp(.5, 1024-(x.width-54)))
			p.Set(nr-1, nc-1, math.MaxFloat64)
			if got := exactLimitInBudget(a, b, c, 0); got != x.ok {
				t.Fatalf("n=%d width=%d shape %dx%d: got %t, want %t", x.n, x.width, nr, nc, got, x.ok)
			}
			p.Zero()
		}
	}
}

func TestDCGainCancelledUnitPole(t *testing.T) {
	// Both realizations give 4 - 3/z - 1/z² after cancellation at z=1.
	for _, transpose := range []bool{false, true} {
		a := []float64{1, 0, 0, 1, 0, 0, 1, 1, 0}
		b, c := []float64{1, 0, 0}, []float64{-3, 1, 1}
		if transpose {
			a = []float64{1, 1, 1, 0, 0, 1, 0, 0, 0}
			b, c = c, b
		}
		for _, d := range []float64{4, 4 + 0x1p-49, 4 - 0x1p-49} {
			s := dcGainCertTestSystem(t, 3, 1, 1, a, b, c, []float64{d}, .1)
			g, err := s.DCGain()
			if err != nil || g == nil || g.At(0, 0) != d-4 {
				t.Errorf("transpose=%t D=%g: gain %v, %v, want %g", transpose, d, g, err, d-4)
			}
		}
	}
}
