package controlsys

import (
	"context"
	"testing"
)

func TestTunePIDIntegralZeroOffBoundary(t *testing.T) {
	plant := makePlant(t, []float64{0.8296, 8.296e-9}, []float64{1, 0.999, 0.1257})
	for _, fam := range []PidtuneType{PidtuneI, PidtunePI, PidtunePID, PidtunePIDF} {
		r, err := TunePID(context.Background(), plant, fam, PIDTuningOptions{})
		if err != nil {
			t.Errorf("%s: %v", fam, err)
			continue
		}
		c := r.Controller
		cs, err := (&PID{Kp: c.Kp, Ki: c.Ki, Kd: c.Kd, Tf: c.Tf}).System()
		if err != nil {
			if c.Kd != 0 && c.Tf == 0 {
				continue
			}
			t.Fatal(err)
		}
		loop, err := Feedback(plant, cs, -1)
		if err != nil {
			t.Fatal(err)
		}
		if stable, err := loop.IsStable(); err != nil || !stable {
			t.Errorf("%s: %+v closed loop IsStable %v %v", fam, *c, stable, err)
		}
	}
}
