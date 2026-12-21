package controlsys

import (
	"context"
	"math"
	"math/cmplx"
	"slices"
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

func TestPIDUnitLoopRange(t *testing.T) {
	for _, tc := range []struct {
		name string
		c    PID2
		h    complex128
		want bool
	}{
		{"tiny controller", PID2{Kp: 0x1p-60}, 0x1p60, true},
		{"large controller", PID2{Kp: 0x1p60}, 0x1p-60, true},
		{"overflowing product", PID2{Kp: 0x1p500}, 0x1p600, true},
		{"vanishing product", PID2{Kp: 0x1p-500}, 0x1p-600, true},
		{"subnormal product", PID2{Kp: 0x1p-475}, 0x1.23456789abcp-585, true},
		{"unresolved cancellation", PID2{Ki: 1, Kd: 1 + 0x1p-52}, 0x1p52, false},
		{"exact cancellation", PID2{Ki: 1, Kd: 1}, 1, false},
		{"overflow", PID2{Kp: 1}, complex(math.SmallestNonzeroFloat64, 0), false},
		{"nonfinite", PID2{Kp: 1}, complex(math.Inf(1), 0), false},
		{"zero loop", PID2{Kp: 1}, 0, false},
		{"lost integrator", PID2{Kp: 1, Ki: math.SmallestNonzeroFloat64}, 2, false},
	} {
		c, ok := pidTuningUnitLoop(tc.c, tc.h, 1)
		if ok != tc.want || ok && !(math.Abs(cmplx.Abs(tc.h*pidTuningFeedback(c, 1))-1) <= 4e-15) {
			t.Errorf("%s: normalized %+v ok=%t", tc.name, c, ok)
		}
	}
}

func TestTunePIDAutoPhaseBeforeFloor(t *testing.T) {
	for _, k := range []float64{69. / 64, -69. / 64} {
		s := makePlant(t, Poly{k}, Poly{1, 1})
		r, err := TunePID(context.Background(), s, PidtunePI, PIDTuningOptions{})
		if err != nil {
			t.Fatal(err)
		}
		e, c := r.Evidence, r.Controller
		w := e.AchievedCrossover
		loop := complex(k*c.Kp, -k*c.Ki/w) / complex(1, w)
		pm := 180 + cmplx.Phase(loop)*180/math.Pi
		if !(math.Abs(cmplx.Abs(loop)-1) < 1e-10 && math.Abs(pm-60) <= 3.000001 && math.Abs(pm-e.AchievedPhaseMargin) < 1e-6) || pidHasWarning(r, "is a floor") {
			t.Errorf("k=%g: loop %v, margin %g, evidence %+v", k, loop, pm, e)
		}
	}
}

func TestTunePIDAlternatePhaseCrossover(t *testing.T) {
	p := pidGradedPlant{
		name: "fz/14252", n: 4,
		a: []float64{
			-0x1.9217813d08534p+13, -0x1.78dc3c006a76cp+15, -0x1.538d59a9dca9bp+16, -0x1.8a341c3116322p+16,
			-0x1.3bef5c902066fp+13, -0x1.281c20ea5bdbbp+15, -0x1.0acbb9d55e145p+16, -0x1.35be7db435d3fp+16,
			-0x1.7d67b30af3449p+11, -0x1.6578be839025ep+13, -0x1.42153b1485ebdp+14, -0x1.75fc413bb5eb8p+14,
			0x1.27063a8c22d8fp+12, 0x1.1482e88683567p+14, 0x1.f24664c322076p+14, 0x1.213f96d2b8793p+15,
		},
		b: []float64{-0x1.fc66d51f5288fp-1, -0x1.84c44e73064dbp-2, 0x1.946832763397ap-1, 0x1.9abd7f02e0d6fp-1},
		c: []float64{0x1.11e047f6a6a2ap-16, 0x1.f5b2495a01397p-17, -0x1.b411bef7e2958p-16, 0x1.f1ae851dce702p-20},
		d: []float64{0x1.06bea90a7e272p+1},
	}
	// The plant phase rises through 105° then falls through it near
	// 7.98e-5 rad/s. Only the latter crossing gives a stable PI design.
	l := fzMgNewLoop(p.n, p.a, p.b, p.c, p.d[0], 0, 0, 0)
	num, den := fzRatFloats(l.num), fzRatFloats(l.den)
	slices.Reverse(num)
	slices.Reverse(den)
	for _, e := range []int{-55, -1, 0, 5, 60} {
		s := p.system(t).Copy()
		for i := range p.n {
			s.B.Set(i, 0, math.Ldexp(s.B.At(i, 0), e))
		}
		s.D.Set(0, 0, math.Ldexp(s.D.At(0, 0), e))
		r, err := TunePID(context.Background(), s, PidtunePI, PIDTuningOptions{})
		if err != nil {
			t.Errorf("2^%d: %v", e, err)
			continue
		}
		c := r.Controller
		pid := &PID{Kp: math.Ldexp(c.Kp, e), Ki: math.Ldexp(c.Ki, e)}
		w := r.Evidence.AchievedCrossover
		loop := pidtuneOracleLoop(pid, num, den, 0, 0)(w)
		margin := 180 + cmplx.Phase(loop)*180/math.Pi
		if !(math.Abs(cmplx.Abs(loop)-1) < 1e-8 && math.Abs(margin-60) <= 3.000001 && pid.Kp < 0 && pid.Ki < 0) {
			t.Errorf("2^%d: controller %+v at %.12g gives L=%v PM=%g", e, c, w, loop, margin)
		}
	}
}
