package controlsys

import (
	"errors"
	"math"
	"math/big"
	"math/cmplx"
	"testing"
)

func TestDampDiscreteNearUnitPair(t *testing.T) {
	for _, tc := range []struct{ x, y, dt float64 }{
		{1, 0x1p-30, 1},
		{0x1p-30, 1, 0.125},
		{.6, .8, 1},
		{math.Nextafter(.6, 0), .8, .25},
		{math.Nextafter(.6, 1), .8, 2},
		{math.Nextafter(1, 0), 0x1p-26, 1},
	} {
		sys := poleRangeSystem(t, 2, []float64{tc.x, -tc.y, tc.y, tc.x})
		sys.Dt = tc.dt
		if stable, err := sys.IsStable(); err != nil || stable {
			t.Fatalf("IsStable(%+v) = %t, %v, want false within the boundary band", tc, stable, err)
		}
		got, err := Damp(sys)
		if err != nil || len(got) != 2 {
			t.Fatalf("Damp(%+v) = %v, %v", tc, got, err)
		}
		for _, d := range got {
			// Evaluate the returned pole's squared radius exactly.
			// For |u| < 1e-15, u/2 approximates log(1+u)/2 to 6e-16 relative.
			x := new(big.Rat).SetFloat64(real(d.Pole))
			y := new(big.Rat).SetFloat64(imag(d.Pole))
			x.Mul(x, x)
			y.Mul(y, y)
			u, _ := x.Add(x, y).Sub(x, big.NewRat(1, 1)).Float64()
			if u == 0 || math.Abs(u) >= 1e-15 {
				t.Fatalf("unexpected squared radius offset %g for %v", u, d.Pole)
			}
			phase := math.Abs(cmplx.Phase(d.Pole))
			wn, zeta, tau := phase/tc.dt, -u/(2*phase), -2*tc.dt/u
			if !(math.Abs(d.Wn/wn-1) <= 3e-15 && math.Abs(d.Zeta/zeta-1) <= 3e-15 && math.Abs(d.Tau/tau-1) <= 3e-15) {
				t.Errorf("Damp(%+v) = %+v, want Wn=%g, Zeta=%g, Tau=%g", tc, d, wn, zeta, tau)
			}
		}
	}
}

func TestDampDiscreteUnitCircle(t *testing.T) {
	sys := poleRangeSystem(t, 4, []float64{
		1, 0, 0, 0,
		0, -1, 0, 0,
		0, 0, 0, -1,
		0, 0, 1, 0,
	})
	sys.Dt = 1
	got, err := Damp(sys)
	if err != nil || len(got) != 4 {
		t.Fatalf("Damp = %v, %v", got, err)
	}
	want := map[complex128]float64{1: 0, -1: math.Pi, 1i: math.Pi / 2, -1i: math.Pi / 2}
	for _, d := range got {
		wn, ok := want[d.Pole]
		zeta := 0.
		if d.Pole == 1 {
			zeta = -1
		}
		if !ok || d.Wn != wn || d.Zeta != zeta || !math.IsInf(d.Tau, 1) {
			t.Errorf("Damp = %+v at unit radius", d)
		}
		delete(want, d.Pole)
	}
}

func TestDampDiscreteTinyRadiusDefect(t *testing.T) {
	// log|2⁻⁶⁰⁰ ± i| ≈ 2⁻¹²⁰¹. Its quotient by Dt still fits.
	const x = 0x1p-600
	sys := poleRangeSystem(t, 2, []float64{x, -1, 1, x})
	sys.Dt = 0x1p-178
	got, err := Damp(sys)
	if err != nil || len(got) != 2 {
		t.Fatalf("Damp = %v, %v", got, err)
	}
	for _, d := range got {
		if d.Tau != -0x1p1023 || !isFinite(d.Wn) {
			t.Errorf("Damp = %+v, want Tau = -2^1023", d)
		}
	}
	sys.Dt *= 2
	if got, err := Damp(sys); got != nil || !errors.Is(err, ErrOverflow) {
		t.Errorf("Damp = %v, %v, want nil, ErrOverflow", got, err)
	}
}
