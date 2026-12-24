package controlsys

import (
	"context"
	"math/cmplx"
	"testing"
)

// pidDenseSensitivity sweeps |1/(1+C·G)| over [lo, hi] on a 1e-5 log grid.
func pidDenseSensitivity(c PID2, g func(float64) complex128, lo, hi float64) (peak, at float64) {
	for w := lo; w <= hi; w *= 1 + 1e-5 {
		s := complex(0, w)
		k := complex(c.Kp, 0) + complex(c.Ki, 0)/s + complex(c.Kd, 0)*s/(1+complex(c.Tf, 0)*s)
		if v := 1 / cmplx.Abs(1+k*g(w)); v > peak {
			peak, at = v, w
		}
	}
	return peak, at
}

// The default PD and PDF designs on e^{-s}/(s²+0.05s+1) must keep the dense
// |S| <= 4; the resonance peak used to slip between grid samples.
func TestTunePIDResonantDelayBoundsSensitivity(t *testing.T) {
	plant := makePlant(t, []float64{1}, []float64{1, .05, 1})
	if err := plant.SetInputDelay([]float64{1}); err != nil {
		t.Fatal(err)
	}
	g := func(w float64) complex128 {
		s := complex(0, w)
		return cmplx.Exp(-s) / (s*s + .05*s + 1)
	}
	for _, family := range []PidtuneType{PidtunePD, PidtunePDF} {
		r, err := TunePID(context.Background(), plant, family, PIDTuningOptions{})
		if err != nil {
			t.Errorf("%s: %v", family, err)
			continue
		}
		c := r.Controller
		if c.Kp <= 0 || c.Kd <= 0 {
			t.Errorf("%s: %+v gains must share the DC sign", family, c)
		}
		if peak, at := pidDenseSensitivity(*c, g, 1e-3, 1e3); peak > pidTuningMaxSensitivity+1e-3 {
			t.Errorf("%s: %+v dense |S|=%g at ω=%g", family, c, peak, at)
		}
		if stable, _ := pidDelayLoopCheckPlant(t, c, 1, func(s complex128) complex128 { return 1 / (s*s + .05*s + 1) }, 2); !stable {
			t.Errorf("%s: %+v independently unstable", family, c)
		}
	}
}
