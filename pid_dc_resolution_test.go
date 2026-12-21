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

// G=(s+d)/(s+H). Both zeros are in the numerical origin cluster.
// Only d=0 forces a pole at 0 in s²+(H+Ki)s+Ki*d.
func TestPIDIntegralNearOrigin(t *testing.T) {
	const h = 0x1p46
	for _, d := range []float64{0, 1} {
		s, err := NewFromSlices(1, 1, 1, []float64{-h}, []float64{1}, []float64{d - h}, []float64{1}, 0)
		if err != nil {
			t.Fatal(err)
		}
		pid, err := Pidtune(s, PidtuneI, h, nil)
		if d == 0 {
			if pid != nil || !errors.As(err, new(pidtuneIntegratorZeroError)) {
				t.Errorf("exact zero: got %+v, %v", pid, err)
			}
			continue
		}
		if err != nil || pid == nil || !(math.Abs(pid.Ki/h-math.Sqrt2) < 1e-12) {
			t.Errorf("zero at −1: got %+v, %v, want Ki/H=√2", pid, err)
		}
	}
}

// For G=D+C/(z−a) the constant of the bilinear numerator is
// D*(1−a)+C, without rounding the subtraction or the ratio.
func TestPIDIntegralStoredDC(t *testing.T) {
	for _, tc := range []struct {
		a, c, d float64
		want    bool
	}{
		{.5, -.5, 1, false},
		{.5, math.Nextafter(-.5, 0), 1, true},
		{0x1p-60, -1, 1, true},
		{1, 1, 0, false},
		{1, 0, 1, false},
		{.5, 0, 0, false},
		{.5, math.MaxFloat64, 0, true},
	} {
		s, err := NewFromSlices(1, 1, 1, []float64{tc.a}, []float64{1}, []float64{tc.c}, []float64{tc.d}, 1)
		if err != nil {
			t.Fatal(err)
		}
		if got := pidtuneNonzeroDC(s); got != tc.want {
			t.Errorf("%+v: resolved nonzero DC=%t", tc, got)
		}
	}
}

func TestPIDIntegralRequiresStableLoop(t *testing.T) {
	s, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{1}, []float64{1}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, kd := range []float64{0, 1} {
		for _, ki := range []float64{-1, 0, 0x1p-60, 1} {
			// (1+Kd)s²+s+Ki must stay to the left of −1e−10.
			stable, ok := pidtuneExactIntegralStable(s, &PID{Ki: ki, Kd: kd})
			if stable != (ki == 1) || ok != (ki != 0) {
				t.Errorf("Ki=%g Kd=%g stable=%t known=%t", ki, kd, stable, ok)
			}
		}
	}
}
