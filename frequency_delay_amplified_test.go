package controlsys

import (
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Rounding the raw response first loses precision that the delay exposes.
// u-d/0 of the 5RB6J2 census, nil at 1.64× and 2.2·10⁶× δ before.
func TestEvalFrDelayAmplifiedBelowRange(t *testing.T) {
	ud, err := New(mat.NewDense(1, 1, []float64{-0x1.da6d0a86faf09p-01}), mat.NewDense(1, 1, []float64{-0x1.a90c67294a2edp-03}),
		mat.NewDense(1, 1, []float64{-0x1.f9215d2c19c1p-1016}), mat.NewDense(1, 1, []float64{0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := ud.SetDelay(mat.NewDense(1, 1, []float64{0x1.39727ffe55f3dp-04})); err != nil {
		t.Fatal(err)
	}
	if err := ud.SetInputDelay([]float64{0x1.c4997fc34b2f2p-03}); err != nil {
		t.Fatal(err)
	}
	if err := ud.SetOutputDelay([]float64{0x1.561f33d9581a5p-04}); err != nil {
		t.Fatal(err)
	}
	for _, s := range []complex128{
		complex(-0x1.cb42cf45a871bp+10, 0x1p-01),
		complex(-0x1.066f51dea9659p+08, 0x1.38d8c21babf5cp+31),
	} {
		wantAmplifiedResponse(t, ud, s, delayFactorSum(s, ioDelaySum(ud, 0, 0)))
	}

	for _, c := range []float64{0x1p-1030, 0x1p-1040} {
		dz, err := New(mat.NewDense(1, 1, []float64{-0.9}), mat.NewDense(1, 1, []float64{0.2}), mat.NewDense(1, 1, []float64{c}), mat.NewDense(1, 1, []float64{0}), 0.1)
		if err != nil {
			t.Fatal(err)
		}
		if err := dz.SetInputDelay([]float64{60}); err != nil {
			t.Fatal(err)
		}
		z := cmplx.Rect(0.5, 0.3)
		wantAmplifiedResponse(t, dz, z, pointAt(z).sampleDelayFactor(60))
	}
}

func wantAmplifiedResponse(t *testing.T, sys *System, s, f complex128) {
	t.Helper()
	h, _, ok := exactResponseOf(sys, pointAt(s))
	if !ok || h[0] == 0 || !subnormalModulus(h[0]) {
		t.Fatalf("s = %v: exact ĥ %v ok %v, want a nonzero subnormal", s, h, ok)
	}
	before := readTermsTiers()
	g, err := sys.EvalFr(s)
	after := readTermsTiers()
	if after[tierExact]-before[tierExact] != 1 {
		t.Errorf("s = %v: tiers %v → %v, want the exact tier", s, before, after)
	}
	// These scalar models have D=0. Put C in the normal range before
	// evaluating the pole term, then undo the scaling on the delay.
	b, c := sys.B.At(0, 0), sys.C.At(0, 0)
	want := complex((c*0x1p900)*b, 0) / (s - complex(sys.A.At(0, 0), 0)) * (f * 0x1p-900)
	if subnormalModulus(want) || g == nil || err != nil {
		t.Fatalf("s=%v: got %v, %v, want %v", s, g, err, want)
	}
	if d := cmplx.Abs(g[0][0] - want); !(d <= 5*eps()*cmplx.Abs(want)) {
		t.Errorf("s=%v: got %v, want %v within 5ε", s, g[0][0], want)
	}
}
