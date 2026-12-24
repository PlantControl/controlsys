package controlsys

import (
	"testing"
)

func withinTermsModel(t *testing.T, n int, a, b, c, d []float64, dt float64) *System {
	t.Helper()
	sys, err := NewFromSlices(n, 1, 1, a, b, c, d, dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// FreqResponse at DC is DCGain's gain, bit for bit, where the
// double solve there returned a value 4e-11 relative off.
func TestFreqResponseAtDCIsDCGain(t *testing.T) {
	sys := withinTermsModel(t, 3,
		[]float64{-0.041582607469972409, 0, 0, 1, 0, 0, 0, -0.64790650386012283, -0.64790650386012283},
		[]float64{0.24406981298565866, 0, 0},
		[]float64{0, 1, 1}, []float64{0}, 0)
	g, err := sys.DCGain()
	if err != nil {
		t.Fatal(err)
	}
	resp, err := sys.FreqResponse([]float64{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	if got, want := resp.At(0, 0, 0), complex(g.At(0, 0), 0); got != want {
		t.Errorf("FreqResponse(0) = %v, DCGain %v", got, want)
	}
	h, err := sys.EvalFr(0)
	if err != nil {
		t.Fatal(err)
	}
	if h[0][0] != complex(g.At(0, 0), 0) {
		t.Errorf("EvalFr(0) = %v, DCGain %v", h[0][0], g.At(0, 0))
	}
}

// the discrete DC point z = 1 is DCGain's too, at an integrator
// and off one.
func TestFreqResponseAtDCIsDCGainDiscrete(t *testing.T) {
	for _, a22 := range []float64{1, -0.3} {
		sys := withinTermsModel(t, 2, []float64{0.5, 0.25, 0, a22}, []float64{1, 1}, []float64{1, 0.5}, []float64{0.125}, 0.1)
		g, err := sys.DCGain()
		if err != nil {
			t.Fatal(err)
		}
		want := complex(g.At(0, 0), 0)
		resp, err := sys.FreqResponse([]float64{0, 1})
		if err != nil {
			t.Fatal(err)
		}
		h, err := sys.EvalFr(1)
		if err != nil {
			t.Fatal(err)
		}
		if got := resp.At(0, 0, 0); got != want || h[0][0] != want {
			t.Errorf("a22=%v: FreqResponse(0) = %v, EvalFr(1) = %v, DCGain %v", a22, got, h[0][0], want)
		}
	}
}
