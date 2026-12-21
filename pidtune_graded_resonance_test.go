package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"slices"
	"testing"
)

func TestPidtuneGradedResonance(t *testing.T) {
	plant := pidGradedPlant{
		name: "axis-kept/304-unobs", n: 6,
		a: []float64{
			-0x1.0ccc75b8a5620p-1, 0x1.376aa1d412461p+2, 0x1.146423e68a9b4p+3, -0x1.e2f6ffaed014cp+1, 0x1.1a75418aca8fbp+1, -0x1.00978efeda848p+3,
			-0x1.bdf39b3713568p+1, -0x1.1238121c8b644p+1, 0x1.8c761cc583423p+1, -0x1.edfef64303bb3p+0, -0x1.170249c7517a9p-5, -0x1.a3e986f9c9707p+2,
			-0x1.f896a8337341bp+2, -0x1.c13d16bc5a64dp+0, -0x1.4f46b5f176783p+0, -0x1.12a22a8dd8bd5p+1, -0x1.549e29bda72bcp+0, -0x1.0797fc8fe98fdp+3,
			0x1.3d4c233921fe0p+2, 0x1.08f1309988c2ap+1, 0x1.34d19c5f25174p+0, -0x1.0a2861f7d42dbp+0, 0x1.e89d6ff248f5cp+0, 0x1.06dccf836c39ap+1,
			-0x1.d4d5b09e40392p+1, 0x1.a92bebe05f052p+0, 0x1.84b1e68a14f34p+1, -0x1.c18f118143a2cp+0, -0x1.8e275c6f13099p+0, -0x1.23dc0754b0ba2p+2,
			0x1.217a9fca038f2p+3, 0x1.a6bec5fb8d64dp+2, 0x1.e5c50916afe60p+2, -0x1.430b71c2c868ep+0, 0x1.d69431072f91cp+1, -0x1.652e24b8abae3p-1,
		},
		b: []float64{-0x1.5a32e79bd65ecp+0, 0x1.13c95c06b4c98p+0, 0x1.d1441ab27d5e2p-3, 0x1.7e6f62bb9ad66p+1, 0x1.fa8386cde94f4p-2, -0x1.468c423c7c237p+0},
		c: []float64{-0x1.17b6ab419779ap-2, 0x1.e29bc39b23886p-1, 0x1.ed19b68913345p+0, -0x1.c00bfb5a624d2p+0, -0x1.87658c33b5a94p-2, 0x1.39d4fb27fccf8p-5},
		d: []float64{0},
	}
	l := fzMgNewLoop(plant.n, plant.a, plant.b, plant.c, 0, 0, 0, 0)
	num, den := fzRatFloats(l.num), fzRatFloats(l.den)
	slices.Reverse(num)
	slices.Reverse(den)
	// The gain crosses twice between 18.16 and 18.23 rad/s. At the first
	// crossing the old design has a 3.11° margin despite 60° at 0.742.
	old := &PID{Kp: -0x1.cad594a8bbbaap-06, Ki: -0x1.db4bb0d5b412bp-03}
	peak := func(pid *PID) float64 {
		loop := pidtuneOracleLoop(pid, num, den, 0, 0)
		var high float64
		for i := range 101 {
			high = math.Max(high, 1/cmplx.Abs(1+loop(18.14+float64(i)*.001)))
		}
		return high
	}
	if v := peak(old); !(v > 15) {
		t.Fatalf("old peak %g", v)
	}
	for _, scale := range [][6]int{{}, {-314, 207, -220, -269, -131, 643}} {
		s := plant.system(t).Copy()
		for i, e := range scale {
			s.B.Set(i, 0, math.Ldexp(s.B.At(i, 0), e))
			s.C.Set(0, i, math.Ldexp(s.C.At(0, i), -e))
			for j, f := range scale {
				s.A.Set(i, j, math.Ldexp(s.A.At(i, j), e-f))
			}
		}
		ev, err := newSISOEval(s)
		if err != nil {
			t.Fatal(err)
		}
		wc, err := findCrossoverFreq(s, 0, 60)
		if err != nil {
			t.Fatal(err)
		}
		gate := newPidtuneGate(s, s, ev, wc, pidtuneBackoffFloor(s, wc))
		if err := gate.check(old, PidtunePI, .741781704777282, 60, true); !errors.Is(err, ErrPIDTuningTargetUnattainable) {
			t.Errorf("scale %v, modes %v, accepted narrow peak: %v", scale, gate.p.modes, err)
		}
		pid, err := Pidtune(s, PidtunePI, 0, nil)
		if err != nil {
			if pid != nil || !errors.Is(err, ErrPIDTuningTargetUnattainable) && !errors.Is(err, ErrAccuracyUnverified) {
				t.Fatalf("scale %v: %+v %v", scale, pid, err)
			}
			continue
		}
		if v := peak(pid); !(v <= 4.001) {
			t.Errorf("scale %v: %+v, |S| %g", scale, pid, v)
		}
	}
}
