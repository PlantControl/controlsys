package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"
)

// AQU6M7: the stored model has an exact DC pole, but the transfer function
// has roots near DC that miss the leading coefficient by 1e6: the roots
// mapped as given, with ErrAccuracyUnverified.
func TestC2DMatchedDCRootUnresolved(t *testing.T) {
	for _, name := range []string{"missed dc pole 2"} {
		sys := matchedFixture(t, name)
		for _, dt := range []float64{1e-4, 1e-2, 1} {
			d, err := sys.C2D(dt, C2DOptions{Method: C2DMethodMatched})
			requireMatchedUnverifiedModel(t, d, err)
			theta := 1e-3
			g := mustEvalFr(t, sys, complex(0, theta/dt))
			h := mustEvalFr(t, d, cmplx.Exp(complex(0, theta)))
			if e := math.Abs(cmplx.Abs(h)/cmplx.Abs(g) - 1); e > 1e-3 {
				t.Errorf("%s @%g: unverified model's gain at θ = %g off by %.3g", name, dt, theta, e)
			}
		}
	}
}

// AQU6M7: away from DC (not certified) a nil result keeps the gain at low
// frequency (the phase differs by the half sample of the zero at −1): g3/rotH.188 has an exact zero at DC that DCGain returns as
// 2.5e-32, which the gain must not be matched to; near1/100 has a pole at
// 9.7e-10 whose stored e^{p·dt} at dt = 1e-4 cannot hold 1 − e^{p·dt},
// which the gain must not be matched through.
func TestC2DMatchedLowFrequencyResponse(t *testing.T) {
	for _, tc := range []struct {
		name string
		dt   float64
	}{{"dc zero gain noise", 1e-2}, {"near dc cluster", 1e-4}} {
		sys := matchedFixture(t, tc.name)
		d, err := sys.C2D(tc.dt, C2DOptions{Method: C2DMethodMatched})
		if err != nil {
			t.Errorf("%s: %v", tc.name, err)
			continue
		}
		theta := 1e-3
		g := mustEvalFr(t, sys, complex(0, theta/tc.dt))
		h := mustEvalFr(t, d, cmplx.Exp(complex(0, theta)))
		if e := math.Abs(cmplx.Abs(h)/cmplx.Abs(g) - 1); e > 1e-5 {
			t.Errorf("%s: gain at θ = %g off by %.3g", tc.name, theta, e)
		}
	}
}

var _ = errors.Is
