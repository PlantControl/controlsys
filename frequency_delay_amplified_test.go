package controlsys

import (
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// An exact-tier ĥ below float64's normal range, lifted into it by an
// amplifying I/O delay factor, keeps its value with ErrAccuracyUnverified
// (MJZHZT): ĥ is rounded where a rounding errs by up to 2⁻¹⁰⁷⁵ absolutely,
// far beyond its subnormal bar, and the factor lifts that error with it.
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
		wantAmplifiedUnverified(t, ud, s, delayFactorSum(s, ioDelaySum(ud, 0, 0)))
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
		wantAmplifiedUnverified(t, dz, z, pointAt(z).sampleDelayFactor(60))
	}
}

// wantAmplifiedUnverified checks EvalFr at s of the one-channel sys: the
// exact tier's subnormal ĥ times f, bitwise, normal, and unverified.
func wantAmplifiedUnverified(t *testing.T, sys *System, s, f complex128) {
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
	want := delayedEntry(h[0], f)
	if subnormalModulus(want) {
		t.Fatalf("s = %v: delayed %v, want a normal value", s, want)
	}
	wantBits(t, "amplified exact tier", g[0], []complex128{want})
	wantBelowRange(t, "amplified exact tier", err)
}
