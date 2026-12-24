package controlsys

import (
	"context"
	"math"
	"math/cmplx"
	"testing"
)

func TestTunePIDPlantScale(t *testing.T) {
	for _, wc := range []float64{1, 0} {
		opt := PIDTuningOptions{CrossoverFrequency: wc, PhaseMargin: 60}
		var ref *PID2
		for _, e := range []int{0, 60, -60} {
			k := math.Ldexp(1, e)
			plant, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{k}, []float64{1}, []float64{0}, 0)
			if err != nil {
				t.Fatal(err)
			}
			r, err := TunePID(context.Background(), plant, PidtunePI, opt)
			if err != nil || r == nil || r.Controller == nil {
				t.Errorf("wc=%g k=2^%d: %v", wc, e, err)
				continue
			}
			c := r.Controller
			if e == 0 {
				ref = c
			}
			if wc != 0 && ref != nil {
				for _, pair := range [][2]float64{{c.Kp * k, ref.Kp}, {c.Ki * k, ref.Ki}} {
					if !(math.Abs(pair[0]-pair[1]) <= 1e-9*math.Abs(pair[1])) {
						t.Errorf("wc=%g k=2^%d: scaled gain %g want %g", wc, e, pair[0], pair[1])
					}
				}
			}
			w := r.Evidence.AchievedCrossover
			if wc != 0 && w != wc {
				t.Errorf("explicit crossover moved from %g to %g", wc, w)
			}
			loop := complex(k*c.Kp, -k*c.Ki/w) / complex(1, w)
			pm := 180 + cmplx.Phase(loop)*180/math.Pi
			if !(w > 0 && math.Abs(cmplx.Abs(loop)-1) < 1e-12 && math.Abs(pm-60) <= 3+1e-12 && c.Kp > 0 && c.Ki > 0) {
				t.Errorf("k=2^%d: L(i%g)=%v, phase margin %g", e, w, loop, pm)
			}
		}
	}
}
