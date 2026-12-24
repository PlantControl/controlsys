package controlsys

import (
	"context"
	"errors"
	"math"
	"testing"
)

// (-A)⁻¹B = [2/H,1]. Discarding the second state as a decoupled
// integrator leaves the wrong sign even though the DC gain is finite.
func TestPIDFiniteTransferLimitSign(t *testing.T) {
	const h = 0x1p60
	noSample := func(float64) (complex128, bool) { return 0, false }
	for _, mirror := range []float64{1, -1} {
		for _, q := range []float64{-1, -2, -2.25, -3} {
			s, err := NewFromSlices(2, 1, 1, []float64{-h, 1, 0, -1}, []float64{1, 1}, []float64{mirror * h, mirror * q}, []float64{0}, 0)
			if err != nil {
				t.Fatal(err)
			}
			want := mirror * (2 + q)
			g, err := s.integratingDCGain()
			if err != nil || g.At(0, 0) != want {
				t.Fatalf("q=%g mirror=%g gain=%v err=%v want %g", q, mirror, g, err, want)
			}
			sign := 0.0
			if want != 0 {
				sign = math.Copysign(1, want)
			}
			if got := pidTuningDCSign(s, noSample, h); got != sign {
				t.Fatalf("q=%g mirror=%g sign=%g want %g", q, mirror, got, sign)
			}
			if q != -2.25 {
				continue
			}
			// At wc=H the only DC-compatible P has mirror*Kp≈−√2.
			// The s coefficient H+1+mirror*Kp*(H+q) is then negative.
			if pid, err := Pidtune(s, PidtuneP, h, nil); pid != nil || !errors.Is(err, ErrPIDTuningTargetUnattainable) {
				t.Errorf("mirror=%g Pidtune=%+v err=%v, want unattainable", mirror, pid, err)
			}
			v, err := TunePID(context.Background(), s, PidtuneP, PIDTuningOptions{CrossoverFrequency: h})
			if v != nil && !(v.Controller.Kp*sign > 0) {
				t.Errorf("mirror=%g TunePID returned wrong sign Kp=%g, err=%v", mirror, v.Controller.Kp, err)
			}
		}
	}
}
