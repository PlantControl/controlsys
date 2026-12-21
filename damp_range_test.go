package controlsys

import (
	"errors"
	"math"
	"testing"
)

func TestDampDiscreteReciprocalLimit(t *testing.T) {
	// One sample-time ulp below 2¹⁰²⁴ times the rounded log radius.
	// Constant division uses the extra digits of Ln2 before rounding.
	const dt = 0x1.62e42fefa39eep1023
	const tau = dt / math.Ln2
	for _, tc := range []struct {
		pole, dt, logRadius, phase, tau float64
	}{
		{0.5, dt, -math.Ln2, 0, tau},
		{-0.5, dt, -math.Ln2, math.Pi, tau},
		{2, dt, math.Ln2, 0, -tau},
		{-2, dt, math.Ln2, math.Pi, -tau},
		// -log(1-2⁻⁵³) = 2⁻⁵³ + 2⁻¹⁰⁷ + O(2⁻¹⁵⁹).
		{-math.Nextafter(1, 0), math.Nextafter(0x1p971, 0), -0x1p-53, math.Pi, math.MaxFloat64},
	} {
		sys, err := NewFromSlices(1, 1, 1, []float64{tc.pole}, []float64{1}, []float64{1}, nil, tc.dt)
		if err != nil {
			t.Fatal(err)
		}
		got, err := Damp(sys)
		if err != nil || len(got) != 1 || got[0].Pole != complex(tc.pole, 0) {
			t.Fatalf("Damp(%g, Dt=%x) = %v, %v", tc.pole, sys.Dt, got, err)
		}
		checkDampSubnormalRate(t, got[0], tc.dt, tc.logRadius, tc.phase, tc.tau)
		for range 2 {
			sys.Dt = math.Nextafter(sys.Dt, math.Inf(1))
			if got, err := Damp(sys); got != nil || !errors.Is(err, ErrOverflow) {
				t.Errorf("Damp(%g, Dt=%x) = %v, %v, want nil, ErrOverflow", tc.pole, sys.Dt, got, err)
			}
		}
	}
}

func TestDampDiscreteSubnormalComplexPair(t *testing.T) {
	const dt = 0x1p1023
	// log(9/16) with guard digits for the constant quotient.
	const logRadius = -0.575364144903561854878438011987654863
	sys := poleRangeSystem(t, 2, []float64{0, -9.0 / 16, 9.0 / 16, 0})
	sys.Dt = dt
	got, err := Damp(sys)
	if err != nil || len(got) != 2 {
		t.Fatalf("Damp = %v, %v", got, err)
	}
	for _, d := range got {
		if real(d.Pole) != 0 || math.Abs(imag(d.Pole)) != 9.0/16 {
			t.Fatalf("unexpected pole %v", d.Pole)
		}
		checkDampSubnormalRate(t, d, dt, logRadius, math.Pi/2, -dt/logRadius)
	}
}

func checkDampSubnormalRate(t *testing.T, d DampInfo, dt, logRadius, phase, tau float64) {
	t.Helper()
	scale := math.Hypot(logRadius, phase)
	wn, zeta := scale/dt, -logRadius/scale
	// At this scale one Tau ulp is 2⁹⁷¹.
	if !(math.Abs(d.Wn/wn-1) <= 0x1p-50 && math.Abs(d.Zeta/zeta-1) <= 0x1p-50 && math.Abs(d.Tau-tau) <= 0x1p971) {
		t.Errorf("Damp(Dt=%x) = %+v, want Wn=%g, Zeta=%g, Tau=%g", dt, d, wn, zeta, tau)
	}
}
