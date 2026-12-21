package controlsys

import (
	"math"
	"testing"
)

func TestPIDRegularDCCancellation(t *testing.T) {
	const delta, wc = 0x1p-56, 0x1p-25
	for _, mirror := range []float64{1, -1} {
		for _, d := range []float64{delta, 0, -delta, 4 * delta, -4 * delta} {
			// G(s) = mirror*(d−s/((s+3)(s+1))). The compensated
			// 3*fl(1/3)−1 contributes −4δ, enough to flip d=δ.
			s, err := NewFromSlices(2, 1, 1, []float64{-3, 1, 0, -1}, []float64{0, 1}, []float64{3 * mirror, -mirror}, []float64{d * mirror}, 0)
			if err != nil {
				t.Fatal(err)
			}
			g, err := s.integratingDCGain()
			if err != nil || g.At(0, 0) != mirror*d {
				t.Fatalf("mirror=%g d=%g gain=%v err=%v", mirror, d, g, err)
			}
			sample := func(w float64) (complex128, bool) {
				x := complex(0, w)
				return complex(mirror, 0) * (complex(d, 0) - x/((x+3)*(x+1))), true
			}
			want := 0.0
			if d != 0 {
				want = math.Copysign(1, mirror*d)
			}
			if sign := pidTuningDCSign(s, sample, wc); sign != want {
				t.Errorf("mirror=%g d=%g sign=%g want %g", mirror, d, sign, want)
			}
			if d != 0 {
				pid, err := Pidtune(s, PidtuneP, wc, nil)
				if pid != nil && !(pid.Kp*want > 0) {
					t.Errorf("mirror=%g d=%g wrong sign Kp=%g, err=%v", mirror, d, pid.Kp, err)
				}
			}
		}
	}
}
