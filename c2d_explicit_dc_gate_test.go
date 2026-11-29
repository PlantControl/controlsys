package controlsys

import (
	"errors"
	"math"
	"testing"
)

func explicitDCGateSystem(t *testing.T, name string) *System {
	t.Helper()
	for _, r := range explicitDCGateRows {
		if r.name == name {
			sys, err := New(r.A, r.B, r.C, r.D, 0)
			if err != nil {
				t.Fatal(err)
			}
			return sys
		}
	}
	t.Fatalf("no row %s", name)
	return nil
}

// assertExplicitDCGate checks C2D of the explicit sys by meth at dt: its
// model is that of the ungated conversion, bitwise, and its error is nil
// or, with unverified set, wraps ErrAccuracyUnverified.
func assertExplicitDCGate(t *testing.T, sys *System, dt float64, meth C2DMethod, unverified bool) *System {
	t.Helper()
	want, werr := sys.c2dUngated(dt, C2DOptions{Method: meth})
	if werr != nil {
		t.Fatalf("%s dt %g: ungated conversion: %v", meth, dt, werr)
	}
	got, err := sys.C2D(dt, C2DOptions{Method: meth})
	if got == nil || !bitsEqualSystem(got, want) {
		t.Fatalf("%s dt %g: model differs from the ungated conversion (%v)", meth, dt, err)
	}
	switch {
	case unverified && !errors.Is(err, ErrAccuracyUnverified):
		t.Errorf("%s dt %g: error %v, want ErrAccuracyUnverified", meth, dt, err)
	case !unverified && err != nil:
		t.Errorf("%s dt %g: error %v, want nil", meth, dt, err)
	}
	return got
}

// SJ4EWW repro: condx/644 at dt = 1. The ZOH and FOH of the dense
// non-normal A hold DC 0.83 relative (1.3e7 bars) and 1e36 bars off in the
// caller's coordinates; both come back unverified, in those coordinates.
// Tustin is within 2e-8 bars.
func TestC2DExplicitDCGateDenseNonNormal(t *testing.T) {
	sys := explicitDCGateSystem(t, "condx/644")
	assertExplicitDCGate(t, sys, 1, C2DMethodZOH, true)
	assertExplicitDCGate(t, sys, 1, C2DMethodFOH, true)
	assertExplicitDCGate(t, sys, 1, C2DMethodTustin, false)
	assertExplicitDCGate(t, sys, 1, "", true)
}

// near1/78 at dt = 1e-4: Tustin's I − Φ at λ·dt near ε holds DC 347 bars
// off (19.5 relative), beyond U-1's capped allowance.
func TestC2DExplicitDCGateTustinNearOne(t *testing.T) {
	assertExplicitDCGate(t, explicitDCGateSystem(t, "near1/78"), 1e-4, C2DMethodTustin, true)
}

// stfrx/201 at dt = 1: the FOH Dd carries e^{ρ·dt} of the unstable pole, so
// the DC of the stored entries is far off (5e38 bars): unverified.
func TestC2DExplicitDCGateFOHUnstable(t *testing.T) {
	d := assertExplicitDCGate(t, explicitDCGateSystem(t, "stfrx/201"), 1, C2DMethodFOH, true)
	if math.Abs(d.D.At(0, 0)) < 1e40 {
		t.Errorf("Dd = %g, want the e^{ρ·dt} scale", d.D.At(0, 0))
	}
}

// tri/7/o2: stiff triangular A inside U-1's bar: nil and bitwise at every
// dt and method.
func TestC2DExplicitDCGateStiffTriangular(t *testing.T) {
	sys := explicitDCGateSystem(t, "tri/7/o2")
	for _, dt := range []float64{1e-4, 1e-2, 1} {
		for _, meth := range []C2DMethod{C2DMethodZOH, C2DMethodFOH, C2DMethodTustin} {
			assertExplicitDCGate(t, sys, dt, meth, false)
		}
	}
}

// One channel through an exact integrator: DCGain has a ±Inf and a finite
// entry; no bar exists beside the DC pole (7IXZEV), so the model is
// returned as converted, nil.
func TestC2DExplicitDCGateIntegratorBesidePole(t *testing.T) {
	for _, name := range []string{"integx/1/k1", "integx/2/k2"} {
		sys := explicitDCGateSystem(t, name)
		g, err := sys.DCGain()
		if err != nil {
			t.Fatalf("%s: DCGain: %v", name, err)
		}
		inf, fin := 0, 0
		for _, v := range g.RawMatrix().Data {
			if math.IsInf(v, 0) {
				inf++
			} else {
				fin++
			}
		}
		if inf == 0 || fin == 0 {
			t.Fatalf("%s: DCGain %v, want a pole beside a finite entry", name, g.RawMatrix().Data)
		}
		for _, dt := range []float64{1e-4, 1e-2, 1} {
			for _, meth := range []C2DMethod{C2DMethodZOH, C2DMethodFOH, C2DMethodTustin} {
				assertExplicitDCGate(t, sys, dt, meth, false)
			}
		}
	}
}

// C2DMap of an explicit model returns C2D's model and class with its G.
func TestC2DMapExplicitDCGate(t *testing.T) {
	sys := explicitDCGateSystem(t, "condx/644")
	for _, tc := range []struct {
		meth       C2DMethod
		unverified bool
	}{{C2DMethodZOH, true}, {C2DMethodFOH, true}, {C2DMethodTustin, false}} {
		want, werr := sys.C2D(1, C2DOptions{Method: tc.meth})
		got, G, err := sys.C2DMap(1, C2DOptions{Method: tc.meth})
		if got == nil || G == nil || !bitsEqualSystem(got, want) {
			t.Fatalf("%s: C2DMap model or G missing or not C2D's (%v)", tc.meth, err)
		}
		if errors.Is(err, ErrAccuracyUnverified) != tc.unverified || errors.Is(werr, ErrAccuracyUnverified) != tc.unverified || (!tc.unverified && err != nil) {
			t.Errorf("%s: C2DMap error %v, C2D error %v, unverified %t", tc.meth, err, werr, tc.unverified)
		}
	}
}

// processResponseBasis discretizes without the DC verdict: condx/644 at
// dt = 1, unverified by C2D, gives its basis.
func TestProcessResponseBasisExplicitUngated(t *testing.T) {
	sys := explicitDCGateSystem(t, "condx/644")
	if _, err := sys.C2D(1, C2DOptions{}); !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("C2D: %v, want ErrAccuracyUnverified", err)
	}
	u := make([]float64, 20)
	for i := range u {
		u[i] = math.Sin(0.3 * float64(i))
	}
	if _, _, err := processResponseBasis(sys, u, 1, 0, false); err != nil {
		t.Fatal(err)
	}
}

// D2D discretizes its D2C intermediate without the DC verdict: near1/78's
// Tustin at dt = 1e-4 resampled to 2e-4 is nil, though the intermediate's
// own C2D fails the gate.
func TestD2DExplicitIntermediateUngated(t *testing.T) {
	sys := explicitDCGateSystem(t, "near1/78")
	d, err := sys.C2D(1e-4, C2DOptions{Method: C2DMethodTustin})
	if d == nil {
		t.Fatal(err)
	}
	cont, err := d.d2c(D2COptions{Method: C2DMethodTustin})
	if err != nil {
		t.Fatal(err)
	}
	want, err := cont.c2dUngated(2e-4, C2DOptions{Method: C2DMethodTustin})
	if err != nil {
		t.Fatal(err)
	}
	if explicitHoldCheck(cont, want) == nil {
		t.Fatal("the intermediate's C2D passes the gate; the row no longer tests D2D")
	}
	got, err := d.D2D(2e-4, D2DOptions{Method: C2DMethodTustin})
	if err != nil {
		t.Fatal(err)
	}
	if !bitsEqualDense(got.A, want.A) || !bitsEqualDense(got.B, want.B) || !bitsEqualDense(got.C, want.C) || !bitsEqualDense(got.D, want.D) {
		t.Error("D2D model differs from the ungated conversion of its intermediate")
	}
}

// Makeweight with Ts > 0 returns its Tustin weight with the verdict: this
// stiff weight's DC is off the bar, so it comes with ErrAccuracyUnverified
// and is the ungated conversion of the continuous weight.
func TestMakeweightDiscreteDCGate(t *testing.T) {
	const dc, freq, mag, hf, Ts = 4.66275987624322e+25, 1476.169774219472, 3.9020764397078794e+18, 3.8318124488590766e+13, 3.7797809778640374e-09
	got, err := Makeweight(dc, []float64{freq, mag}, hf, Ts, 1)
	if got == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Makeweight: %v, want the weight with ErrAccuracyUnverified", err)
	}
	cont, err := Makeweight(dc, []float64{freq, mag}, hf, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	want, err := cont.c2dUngated(Ts, C2DOptions{Method: C2DMethodTustin, PrewarpFrequency: freq})
	if err != nil {
		t.Fatal(err)
	}
	if !bitsEqualSystem(got, want) {
		t.Error("weight differs from the ungated Tustin conversion")
	}
	if w, err := Makeweight(0.1, []float64{1, 1}, 10, 0.01, 2); err != nil || w == nil {
		t.Errorf("Makeweight(0.1, [1 1], 10, 0.01, 2): %v", err)
	}
}
