package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/big"
	"math/cmplx"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// An FR entry below float64's normal range is nil only where it equals the
// exact response or lies under a normal bar (5RB6J2, PPXVDS rule 16):
// there a rounding errs by up to 2⁻¹⁰⁷⁴ absolutely, beyond the relative
// terms of a bar that underflows too.

func companionPowerSystem(t *testing.T, k int, r float64) *System {
	t.Helper()
	cf := make([]float64, k+1)
	cf[0] = 1
	for i := 1; i <= k; i++ {
		for j := i; j >= 1; j-- {
			cf[j] += r * cf[j-1]
		}
	}
	a := make([]float64, k*k)
	for j := range k {
		a[j] = -cf[j+1]
	}
	for i := 1; i < k; i++ {
		a[i*k+i-1] = 1
	}
	b := make([]float64, k)
	b[0] = 1
	c := make([]float64, k)
	c[k-1] = 1
	sys, err := New(mat.NewDense(k, k, a), mat.NewDense(k, 1, b), mat.NewDense(1, k, c), mat.NewDense(1, 1, []float64{0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

type termsTierCounts [7]int64

func readTermsTiers() termsTierCounts {
	return termsTierCounts{termsPassCount.Load(), termsRefinedCount.Load(), termsInverseCount.Load(), termsDDCount.Load(),
		termsExactCount.Load(), termsPoleCount.Load(), termsUnverifiedCount.Load()}
}

const (
	tierPass = iota
	tierRefined
	tierInverse
	tierDD
	tierExact
	tierPole
	tierUnverified
)

// frSingle is FreqResponse at w with the tiers evalWithinTerms counted.
func frSingle(t *testing.T, sys *System, w float64) ([]complex128, error, termsTierCounts) {
	t.Helper()
	before := readTermsTiers()
	resp, err := sys.FreqResponse([]float64{w})
	after := readTermsTiers()
	if resp == nil {
		t.Fatalf("ω = %g: no value, err %v", w, err)
	}
	var d termsTierCounts
	for k := range d {
		d[k] = after[k] - before[k]
	}
	return resp.Data, err, d
}

func wantBelowRange(t *testing.T, name string, err error) {
	t.Helper()
	if !errors.Is(err, ErrAccuracyUnverified) || !errors.Is(err, errBelowNormalRange) {
		t.Errorf("%s: err %v, want errBelowNormalRange (ErrAccuracyUnverified)", name, err)
	}
}

func wantBits(t *testing.T, name string, got, want []complex128) {
	t.Helper()
	for k := range want {
		if math.Float64bits(real(got[k])) != math.Float64bits(real(want[k])) || math.Float64bits(imag(got[k])) != math.Float64bits(imag(want[k])) {
			t.Errorf("%s: entry %d = %v, want %v bitwise", name, k, got[k], want[k])
		}
	}
}

// The task's repros (5RB6J2): companion form of (s+10)¹⁶, B = e₁,
// C = e₁₆, at ω = 2⁷⁰ (value 0, |h| ≈ 2⁻¹¹²⁰) and 2⁶⁶ (subnormal). The
// value is kept bitwise; only the verdict changes.
func TestFreqResponseBelowRangeCompanionRepros(t *testing.T) {
	sys := companionPowerSystem(t, 16, 10)
	cases := []struct {
		e    float64
		tier int
		want complex128
	}{
		{70, tierPass, 0},
		{66, tierExact, 1.295163e-318},
		{64, tierExact, 5.562684646268003e-309},
		{80, tierExact, 0},
	}
	for _, c := range cases {
		got, err, d := frSingle(t, sys, math.Exp2(c.e))
		name := "ω = 2^" + ftoaG(c.e)
		wantBelowRange(t, name, err)
		wantBits(t, name, got, []complex128{c.want})
		if d[c.tier] != 1 || d[tierUnverified] != 1 {
			t.Errorf("%s: tiers %v, want tier %d and the unverified count", name, d, c.tier)
		}
		g, gerr := sys.EvalFr(complex(0, math.Exp2(c.e)))
		wantBelowRange(t, name+" EvalFr", gerr)
		wantBits(t, name+" EvalFr", g[0], []complex128{c.want})
	}
}

// In range the verdict and bits are unchanged: 2⁶³ has a subnormal
// imaginary part but a normal modulus.
func TestFreqResponseBelowRangeInRangeNil(t *testing.T) {
	sys := companionPowerSystem(t, 16, 10)
	for _, c := range []struct {
		e    float64
		want complex128
	}{
		{50, 1.499696813895631e-241 + 2.131197353912215e-254i},
		{63, 3.645561009778199e-304 + 6.324e-321i},
	} {
		got, err, d := frSingle(t, sys, math.Exp2(c.e))
		if err != nil || d[tierPass] != 1 {
			t.Errorf("ω = 2^%g: err %v tiers %v, want nil on the pass tier", c.e, err, d)
		}
		wantBits(t, "in range", got, []complex128{c.want})
	}
	resp, err := sys.FreqResponse([]float64{math.Exp2(50), math.Exp2(63)})
	if err != nil {
		t.Errorf("in-range sweep: %v", err)
	} else {
		wantBits(t, "in-range sweep", resp.Data, []complex128{1.499696813895631e-241 + 2.131197353912215e-254i, 3.645561009778199e-304 + 6.324e-321i})
	}
}

// The exact tier: an exact response that rounds to 0 is unverified, an
// exact 0 is nil, decided on the exact solve's numerators.
func TestFreqResponseBelowRangeExactTier(t *testing.T) {
	tiny, _ := New(mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{1e-300}), mat.NewDense(1, 1, []float64{1e-300}), mat.NewDense(1, 1, []float64{0}), 0)
	got, err, d := frSingle(t, tiny, 1)
	wantBelowRange(t, "rounded to 0", err)
	if got[0] != 0 || d[tierExact] != 1 {
		t.Errorf("rounded to 0: %v tiers %v, want 0 on the exact tier", got, d)
	}
	dec, _ := New(mat.NewDense(2, 2, []float64{-1, 0, 0, -2}), mat.NewDense(2, 2, []float64{1, 0, 0, 1}), mat.NewDense(2, 2, []float64{1, 0, 0, 1}), mat.NewDense(2, 2, nil), 0)
	got, err, d = frSingle(t, dec, 3)
	if err != nil || d[tierExact] != 1 {
		t.Errorf("exact zeros: err %v tiers %v, want nil on the exact tier", err, d)
	}
	wantBits(t, "exact zeros", got, []complex128{0.1 - 0.3i, 0, 0, 0.15384615384615385 - 0.23076923076923078i})
	g, err := tiny.EvalFr(1)
	wantBelowRange(t, "real part only", err)
	if g[0][0] != 0 {
		t.Errorf("real part only: %v, want 0", g[0][0])
	}
	osc, _ := New(mat.NewDense(2, 2, []float64{0, 1, -1, 0}), mat.NewDense(2, 1, []float64{0, 1e-300}), mat.NewDense(1, 2, []float64{0, 1e-300}), mat.NewDense(1, 1, []float64{0}), 0)
	got, err, d = frSingle(t, osc, 2)
	wantBelowRange(t, "imaginary part only", err)
	if got[0] != 0 || d[tierExact] != 1 {
		t.Errorf("imaginary part only: %v tiers %v, want 0 on the exact tier", got, d)
	}
}

// A 0 the double solve certifies by cancellation, not structure, is nil
// where the exact solve shows the response 0: h = x₁ − x₂ ≡ 0.
func TestFreqResponseBelowRangeCancelledZero(t *testing.T) {
	sys, _ := New(mat.NewDense(2, 2, []float64{-1, 0, 0, -1}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(1, 2, []float64{1, -1}), mat.NewDense(1, 1, nil), 0)
	got, err, d := frSingle(t, sys, 3)
	if err != nil || got[0] != 0 || d[tierPass] != 1 {
		t.Errorf("cancelled zero: %v err %v tiers %v, want 0 nil on the pass tier", got, err, d)
	}
}

// An entry that is D_ij wherever the pencil is regular, output i reading
// no state input j reaches, is the exact response where it is returned as
// D_ij: nil at any magnitude, n = 0 included, explicit and descriptor. On
// an I/O-delayed channel off DC the product is not exact: unverified. A
// value equal to D_ij whose output reads a reached state is no such proof.
func TestFreqResponseBelowRangeDOnly(t *testing.T) {
	st, _ := New(nil, nil, nil, mat.NewDense(1, 2, []float64{0x1p-1060, 0}), 0)
	got, err, _ := frSingle(t, st, 1)
	if err != nil {
		t.Errorf("static subnormal D: %v, want nil", err)
	}
	wantBits(t, "static subnormal D", got, []complex128{0x1p-1060, 0})
	if g, err := st.EvalFr(complex(0.5, 3)); err != nil {
		t.Errorf("static EvalFr: %v, want nil", err)
	} else {
		wantBits(t, "static EvalFr", g[0], []complex128{0x1p-1060, 0})
	}
	if sv, err := st.Sigma([]float64{1}, 0); err != nil || sv.At(0, 0) != 0x1p-1060 {
		t.Errorf("static Sigma: %v, want 2⁻¹⁰⁶⁰ nil", err)
	}

	d := mat.NewDense(2, 2, []float64{0, 0, 0, 0x1p-1060})
	ex, _ := New(mat.NewDense(2, 2, []float64{-2, 0, 0, -4}), mat.NewDense(2, 2, []float64{1, 0, 0, 0}), mat.NewDense(2, 2, []float64{1, 0, 0, 1}), d, 0)
	de, _ := NewDescriptor(mat.NewDense(2, 2, []float64{-2, 0, 0, -4}), ex.B, ex.C, d, mat.NewDense(2, 2, []float64{2, 0, 0, 2}), 0)
	for _, c := range []struct {
		name string
		sys  *System
	}{{"explicit", ex}, {"descriptor", de}} {
		resp, err := c.sys.FreqResponse([]float64{3})
		if err != nil || resp.Data[3] != 0x1p-1060 {
			t.Errorf("%s D-only: %v err %v, want 2⁻¹⁰⁶⁰ nil", c.name, resp, err)
		}
		g, err := c.sys.EvalFr(complex(0, 3))
		if err != nil {
			t.Errorf("%s D-only EvalFr: %v, want nil", c.name, err)
		}
		wantBits(t, c.name+" D-only EvalFr", g[1], []complex128{0, 0x1p-1060})
		dl := c.sys.Copy()
		if err := dl.SetInputDelay([]float64{0, 1}); err != nil {
			t.Fatal(err)
		}
		if _, err = dl.FreqResponse([]float64{3}); !errors.Is(err, ErrAccuracyUnverified) {
			t.Errorf("%s D-only delayed: %v, want ErrAccuracyUnverified", c.name, err)
		}
	}

	reached, _ := New(mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{0x1p-560}), mat.NewDense(1, 1, []float64{0x1p-560}), mat.NewDense(1, 1, []float64{0x1p-1060}), 0)
	got, err, _ = frSingle(t, reached, 1)
	wantBelowRange(t, "equal to D, state reached", err)
	if got[0] != 0x1p-1060 {
		t.Errorf("equal to D, state reached: %v, want 2⁻¹⁰⁶⁰", got[0])
	}
}

// One literal under one normal bar (5RB6J2 stop, ruling 3): two identical
// modes read by C = [1, −1], whose response is D exactly, with D at 0, at
// a nonzero subnormal and at a small normal. The bar u·(|c||M||b| + |D|)
// is normal throughout; all three are nil. The 0 leg is settled by the
// exact solve; a cancelled 0 that is no exact 0 is nil under its normal
// bar (PID at z = −1, exact response 1.42e-17).
func TestFreqResponseBelowRangeNormalBar(t *testing.T) {
	for _, dv := range []float64{0, 0x1p-1060, 0x1p-1000} {
		sys, _ := New(mat.NewDense(2, 2, []float64{-1, 0, 0, -1}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(1, 2, []float64{1, -1}), mat.NewDense(1, 1, []float64{dv}), 0)
		got, err, d := frSingle(t, sys, 3)
		if err != nil || d[tierPass] != 1 {
			t.Errorf("D = %g: err %v tiers %v, want nil on the pass tier", dv, err, d)
		}
		wantBits(t, fmt.Sprintf("D = %g", dv), got, []complex128{complex(dv, 0)})
		g, err := sys.EvalFr(complex(-0.5, 3))
		if err != nil {
			t.Errorf("D = %g EvalFr: %v, want nil", dv, err)
		}
		wantBits(t, fmt.Sprintf("D = %g EvalFr", dv), g[0], []complex128{complex(dv, 0)})
	}
	pid, _ := New(mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{0.1}), mat.NewDense(1, 1, []float64{-6.880494132100548}), mat.NewDense(1, 1, []float64{-0.34402470660502743}), 0.1)
	g, err := pid.EvalFr(-1)
	if err != nil || g[0][0] != 0 {
		t.Errorf("cancelled 0: %v err %v, want 0 nil", g[0][0], err)
	}
	if r := exactPointOf(pid, pointAt(-1)); !r.ok || r.zero[0] {
		t.Errorf("cancelled 0: exact solve ok %v zero %v, want a nonzero exact response", r.ok, r.zero)
	}
	if resp, err := pid.FreqResponse([]float64{math.Pi / 0.1, 1}); err != nil {
		t.Errorf("cancelled 0 sweep: %v %v, want nil", resp, err)
	}
	if err := pid.SetInputDelay([]float64{1}); err != nil {
		t.Fatal(err)
	}
	g, err = pid.EvalFr(-1)
	wantBelowRange(t, "delayed cancelled 0", err)
	if g[0][0] != 0 {
		t.Errorf("delayed cancelled 0: %v, want 0", g[0][0])
	}

	const k = 0x1p-1000
	sub, _ := New(mat.NewDense(2, 2, []float64{-1, 0, 0, -1}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(1, 2, []float64{k, -k * (1 + 0x1p-52)}), mat.NewDense(1, 1, nil), 0)
	got, err, d := frSingle(t, sub, 3)
	wantBelowRange(t, "subnormal bar", err)
	if got[0] == 0 || !subnormalModulus(got[0]) || d[tierPass] != 1 {
		t.Errorf("subnormal bar: %v tiers %v, want a nonzero subnormal on the pass tier", got[0], d)
	}
	if _, err := sub.EvalFr(complex(-0.5, 3)); !errors.Is(err, errBelowNormalRange) {
		t.Errorf("subnormal bar EvalFr: %v, want errBelowNormalRange", err)
	}
	if _, err := sub.FreqResponse([]float64{1, 3}); !errors.Is(err, errBelowNormalRange) {
		t.Errorf("subnormal bar sweep: %v, want errBelowNormalRange", err)
	}

	// Under a subnormal bar only the exact product retry certifies the lift.
	for _, c := range []struct {
		kn     float64
		normal bool
	}{{0x1p-968, true}, {0x1p-970, false}} {
		kn := c.kn
		nb, _ := New(mat.NewDense(2, 2, []float64{-1, 0, 0, -1}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(1, 2, []float64{kn, -kn * (1 + 0x1p-52)}), mat.NewDense(1, 1, nil), 0)
		if err := nb.SetInputDelay([]float64{1}); err != nil {
			t.Fatal(err)
		}
		pt := pointAt(complex(-50, 3))
		h := make([]complex128, 1)
		bar, err := settleWithinTerms(newBalancedDense(nb, 2, 1, 1), nb, pt, h)
		if err != nil || bar == nil || !subnormalModulus(h[0]) || h[0] == 0 || (bar[0] >= 0x1p-1022) != c.normal {
			t.Fatalf("kn = %g: ĥ %v bar %v err %v, want a nonzero subnormal ĥ, bar normal %v", kn, h, bar, err, c.normal)
		}
		g, err = nb.EvalFr(complex(-50, 3))
		if v := g[0][0]; subnormalModulus(v) {
			t.Errorf("kn = %g: %v, want a normal value", kn, v)
		}
		if err != nil {
			t.Errorf("lifted response under normal bar=%v: %v", c.normal, err)
		}
		if !c.normal {
			// The differenced numerator is exactly -kn·2⁻⁵².
			f := delayFactorSum(pt.p, ioDelaySum(nb, 0, 0))
			want := (-complex(kn, 0) * f) / complex(-49, 3) * 0x1p-52
			if d := cmplx.Abs(g[0][0] - want); !(d <= 5*eps()*cmplx.Abs(want)) {
				t.Errorf("tiny numerator: %v, want %v", g[0][0], want)
			}
		}
	}
}

// The pole limit's finite entries: an underflowed one is unverified, a
// structural 0 (output reads no state its input reaches) nil.
func TestFreqResponseBelowRangePoleLimit(t *testing.T) {
	a4 := mat.NewDense(4, 4, []float64{0, 1, 0, 0, -1, 0, 0, 0, 0, 0, -1, 0, 0, 0, 1, -1})
	tiny, _ := New(a4, mat.NewDense(4, 2, []float64{0, 0, 1, 0, 0, 1e-300, 0, 0}), mat.NewDense(2, 4, []float64{1, 0, 0, 0, 0, 0, 0, 1e-300}), mat.NewDense(2, 2, nil), 0)
	got, err, d := frSingle(t, tiny, 1)
	wantBelowRange(t, "underflowed", err)
	if !math.IsInf(real(got[0]), 1) || got[3] != 0 || d[tierPole] != 1 {
		t.Errorf("underflowed: %v tiers %v, want Inf and 0 on the pole tier", got, d)
	}
	a := mat.NewDense(3, 3, []float64{0, 1, 0, -1, 0, 0, 0, 0, -1})
	sz, _ := New(a, mat.NewDense(3, 2, []float64{0, 0, 1, 0, 0, 1}), mat.NewDense(2, 3, []float64{1, 0, 0, 0, 0, 1}), mat.NewDense(2, 2, nil), 0)
	got, err, d = frSingle(t, sz, 1)
	if err != nil || got[1] != 0 || got[2] != 0 || d[tierPole] != 1 {
		t.Errorf("structural zero: %v err %v tiers %v, want nil zeros on the pole tier", got, err, d)
	}
}

// A nonzero entry on an I/O-delayed channel is judged on the returned
// value, after its factor: D = 2⁻¹⁰²² times e^{−jω} falls below the range
// wherever the rounded |f̂| < 1 (which ω depends on the arch's FMA), and
// D = 2⁻¹⁰⁶⁰ is normal times e^{50}; 0.9·e^{−708.3} falls below the
// range. An exact-tier 0 that is no exact 0 stays 0 under any factor.
func TestFreqResponseBelowRangeDelayedProduct(t *testing.T) {
	sd, _ := New(nil, nil, nil, mat.NewDense(1, 2, []float64{0x1p-1022, 0}), 0)
	if err := sd.SetInputDelay([]float64{1, 1}); err != nil {
		t.Fatal(err)
	}
	var below []float64
	for k := range 40 {
		w := 0.3 + 0.37*float64(k)
		got, err, _ := frSingle(t, sd, w)
		want := delayedEntry(0x1p-1022, delayFactorSum(complex(0, w), ioDelaySum(sd, 0, 0)))
		wantBits(t, "on axis", got[:1], []complex128{want})
		if got[1] != 0 {
			t.Errorf("ω = %g: zero entry %v", w, got[1])
		}
		g, gerr := sd.EvalFr(complex(0, w))
		wantBits(t, "EvalFr on axis", g[0][:1], []complex128{want})
		if subnormalModulus(want) {
			below = append(below, w)
			wantBelowRange(t, "on axis", err)
			wantBelowRange(t, "EvalFr on axis", gerr)
		} else if err != nil || gerr != nil {
			t.Errorf("ω = %g: %v, %v, want nil", w, err, gerr)
		}
	}
	if len(below) == 0 {
		t.Fatal("no ω takes 2⁻¹⁰²² below the range")
	}
	resp, err := sd.FreqResponsePointwise([]float64{0.3, below[0]})
	if resp == nil || !errors.Is(err, errBelowNormalRange) {
		t.Errorf("pointwise: %v", err)
	}
	sq, _ := New(nil, nil, nil, mat.NewDense(1, 1, []float64{0x1.2p-1022}), 0)
	if err := sq.SetInputDelay([]float64{1}); err != nil {
		t.Fatal(err)
	}
	g, err := sq.EvalFr(complex(0, math.Pi/4))
	if v := g[0][0]; err != nil || math.Abs(real(v)) >= 0x1p-1022 || math.Abs(imag(v)) >= 0x1p-1022 {
		t.Errorf("subnormal parts, normal modulus: %v err %v, want nil", v, err)
	}
	sa, _ := New(nil, nil, nil, mat.NewDense(1, 2, []float64{0x1p-1060, 0}), 0)
	if err := sa.SetInputDelay([]float64{1, 1}); err != nil {
		t.Fatal(err)
	}
	g, err = sa.EvalFr(-50)
	if err != nil {
		t.Errorf("amplified: %v, want nil", err)
	}
	wantBits(t, "amplified", g[0][:1], []complex128{delayedEntry(0x1p-1060, delayFactorSum(-50, ioDelaySum(sa, 0, 0)))})

	s9, _ := New(nil, nil, nil, mat.NewDense(1, 1, []float64{0.9}), 0)
	if err := s9.SetInputDelay([]float64{1}); err != nil {
		t.Fatal(err)
	}
	g, err = s9.EvalFr(708.3)
	wantBelowRange(t, "off axis", err)
	wantBits(t, "off axis", g[0], []complex128{delayedEntry(0.9, delayFactorSum(708.3, ioDelaySum(s9, 0, 0)))})
	if _, err := s9.EvalFr(708); err != nil {
		t.Errorf("σ = 708: %v, want nil", err)
	}

	tiny, _ := New(mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{1e-300}), mat.NewDense(1, 1, []float64{1e-300}), mat.NewDense(1, 1, []float64{0}), 0)
	if err := tiny.SetInputDelay([]float64{1}); err != nil {
		t.Fatal(err)
	}
	g, err = tiny.EvalFr(-50 + 1i)
	wantBelowRange(t, "amplified 0", err)
	if g[0][0] != 0 {
		t.Errorf("amplified 0: %v, want 0", g[0][0])
	}
}

// Delay-free descriptor: an underflowed entry under a subnormal bar is
// unverified, a structural 0 and a 0 under a normal bar nil; its delayed
// products as for an explicit model.
func TestFreqResponseBelowRangeDescriptor(t *testing.T) {
	e := mat.NewDense(2, 2, []float64{2, 0, 0, 2})
	a := mat.NewDense(2, 2, []float64{-2, 0, 0, -4})
	tiny, _ := NewDescriptor(mat.NewDense(1, 1, []float64{-2}), mat.NewDense(1, 1, []float64{1e-300}), mat.NewDense(1, 1, []float64{1e-300}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, []float64{2}), 0)
	resp, err := tiny.FreqResponse([]float64{3})
	wantBelowRange(t, "underflowed", err)
	if resp == nil || resp.Data[0] != 0 {
		t.Fatalf("underflowed: %v", resp)
	}
	g, err := tiny.EvalFr(complex(0, 3))
	wantBelowRange(t, "underflowed EvalFr", err)
	if _, err := tiny.FreqResponse([]float64{1, 3}); !errors.Is(err, errBelowNormalRange) {
		t.Errorf("underflowed sweep: %v, want errBelowNormalRange", err)
	}
	wantBits(t, "underflowed EvalFr", g[0], []complex128{0})
	dz, _ := NewDescriptor(a, mat.NewDense(2, 2, []float64{1, 0, 0, 1}), mat.NewDense(2, 2, []float64{1, 0, 0, 1}), mat.NewDense(2, 2, nil), e, 0)
	if _, err := dz.FreqResponse([]float64{3}); err != nil {
		t.Errorf("structural zeros: %v, want nil", err)
	}
	cz, _ := NewDescriptor(mat.NewDense(2, 2, []float64{-2, 0, 0, -2}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(1, 2, []float64{1, -1}), mat.NewDense(1, 1, nil), e, 0)
	resp, err = cz.FreqResponse([]float64{3})
	if err != nil || resp.Data[0] != 0 {
		t.Errorf("cancelled zero under a normal bar: %v err %v, want 0 nil", resp, err)
	}
	if g, err := cz.EvalFr(complex(-0.5, 3)); err != nil || g[0][0] != 0 {
		t.Errorf("cancelled zero EvalFr: %v err %v, want 0 nil", g, err)
	}
	czd := cz.Copy()
	if err := czd.SetInputDelay([]float64{1}); err != nil {
		t.Fatal(err)
	}
	g, err = czd.EvalFr(complex(0, 3))
	if err != nil || g == nil || g[0][0] != 0 {
		t.Errorf("delayed cancelled zero: %v, %v, want exact zero", g, err)
	}
	const k = 0x1p-1000
	sb, _ := NewDescriptor(mat.NewDense(2, 2, []float64{-2, 0, 0, -2}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(1, 2, []float64{k, -k * (1 + 0x1p-52)}), mat.NewDense(1, 1, nil), e, 0)
	_, err = sb.FreqResponse([]float64{3})
	wantBelowRange(t, "subnormal bar", err)

	dd, _ := NewDescriptor(mat.NewDense(1, 1, []float64{-2}), mat.NewDense(1, 1, []float64{0}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{0x1p-1060}), mat.NewDense(1, 1, []float64{2}), 0)
	if err := dd.SetInputDelay([]float64{1}); err != nil {
		t.Fatal(err)
	}
	resp, err = dd.FreqResponse([]float64{0.3, 2.5, 7})
	wantBelowRange(t, "delayed sweep", err)
	if resp == nil {
		t.Fatal("delayed sweep: no value")
	}
	onAxis := delayedEntry(0x1p-1060, delayFactorSum(2.5i, ioDelaySum(dd, 0, 0)))
	wantBits(t, "delayed sweep", resp.Data[1:2], []complex128{onAxis})
	g, err = dd.EvalFr(2.5i)
	wantBelowRange(t, "delayed EvalFr", err)
	wantBits(t, "delayed EvalFr", g[0], []complex128{onAxis})
	if _, err := dd.EvalFr(-50); err != nil {
		t.Errorf("amplified: %v, want nil", err)
	}

	comp := companionPowerSystem(t, 16, 10)
	e16, a16 := mat.NewDense(16, 16, nil), mat.NewDense(16, 16, nil)
	for i := range 16 {
		e16.Set(i, i, 2)
		for j := range 16 {
			a16.Set(i, j, 2*comp.A.At(i, j))
		}
	}
	c2 := mat.NewDense(2, 16, nil)
	c2.Set(0, 15, 1)
	two, _ := NewDescriptor(a16, comp.B, c2, mat.NewDense(2, 1, []float64{0, 0x1p-1060}), e16, 0)
	if err := two.SetOutputDelay([]float64{0, 1}); err != nil {
		t.Fatal(err)
	}
	w66 := math.Exp2(66)
	_, err = two.FreqResponse([]float64{w66, 2.5})
	if !errors.Is(err, errDescriptorUnverified) || errors.Is(err, errBelowNormalRange) {
		t.Errorf("first unverified ω: %v, want the descriptor's own error at ω = 2^66", err)
	}
	_, err = two.FreqResponse([]float64{2.5, w66})
	wantBelowRange(t, "below first", err)
}

// dyadicQuo tells an exact 0 from a value rounding to 0.
func TestDyadicQuoExactZero(t *testing.T) {
	cases := []struct {
		num, den int64
		shift    int
		d        float64
		f        float64
		zero     bool
	}{
		{0, 3, 0, 0, 0, true},
		{-3, 2, 1, 3, 0, true},
		{1, 3, -1100, 0, 0, false},
		{1, 1, -1074, 0, 0x1p-1074, false},
		{1, 2, 0, 0.25, 0.75, false},
	}
	for _, c := range cases {
		f, zero := dyadicQuo(big.NewInt(c.num), big.NewInt(c.den), c.shift, c.d)
		if f != c.f || zero != c.zero {
			t.Errorf("dyadicQuo(%d/%d·2^%d + %g) = %g, %v; want %g, %v", c.num, c.den, c.shift, c.d, f, zero, c.f, c.zero)
		}
	}
}

func ftoaG(v float64) string { return big.NewFloat(v).Text('g', 6) }

// The underflow solve (viaUnderflow) passes on its rounding alone; its
// below-range value, a 0 above order 16 included, is unverified.
func TestFreqResponseBelowRangeUnderflowSolve(t *testing.T) {
	for _, c := range []struct {
		n     int
		scale float64
	}{{3, 0x1p-40}, {3, 0x1p-200}, {20, 0x1p-200}} {
		sys := hugeDiagonalModel(t, c.n, 1e300, 1, false)
		for k := range c.n {
			sys.C.Set(0, k, sys.C.At(0, k)*c.scale)
		}
		bd := newBalancedDense(sys, c.n, 1, 1)
		dst := make([]complex128, 1)
		if err := bd.evalInto(pointAt(1i), dst); err != nil || bd.via != viaUnderflow {
			t.Fatalf("n=%d scale %g: err %v via %v, want the underflow solve", c.n, c.scale, err, bd.via)
		}
		got, err, d := frSingle(t, sys, 1)
		wantBelowRange(t, fmt.Sprintf("n=%d scale %g", c.n, c.scale), err)
		if d[tierPass] != 1 || got[0] != dst[0] {
			t.Errorf("n=%d scale %g: %v tiers %v, want %v on the pass tier", c.n, c.scale, got, d, dst[0])
		}
	}
}

// The Hessenberg sweep's certificate carries its bar too: two copies of a
// 9-state block read by C = [k·c, −k(1 + 2⁻⁵²)·c], k = 2⁻⁹⁷⁵, give a
// subnormal response under a normal bar at every point, nil.
func TestFreqResponseBelowRangeHessenbergSweep(t *testing.T) {
	const h, k = 9, 0x1p-975
	r := rand.New(rand.NewPCG(3, 4))
	n := 2 * h
	a, b, c := make([]float64, n*n), make([]float64, n), make([]float64, n)
	blk := make([]float64, h*h)
	for i := range blk {
		blk[i] = r.NormFloat64()
	}
	for i := range h {
		blk[i*h+i] -= 4
	}
	for i := range h {
		for j := range h {
			a[i*n+j], a[(i+h)*n+j+h] = blk[i*h+j], blk[i*h+j]
		}
		b[i], c[i] = r.NormFloat64(), r.NormFloat64()
	}
	for i := range h {
		b[i+h], c[i+h], c[i] = b[i], -c[i]*k*(1+0x1p-52), c[i]*k
	}
	sys, _ := New(mat.NewDense(n, n, a), mat.NewDense(n, 1, b), mat.NewDense(1, n, c), mat.NewDense(1, 1, nil), 0)
	w := make([]float64, 60)
	for i := range w {
		w[i] = 0.05 * float64(i+1)
	}
	if newFrequencyEvaluator(sys).useDenseSweep(len(w)) {
		t.Fatal("dense sweep, want the Hessenberg sweep")
	}
	before := readTermsTiers()
	resp, err := sys.FreqResponse(w)
	after := readTermsTiers()
	if err != nil || after[tierPass]-before[tierPass] != int64(len(w)) {
		t.Fatalf("err %v, pass tier %d of %d", err, after[tierPass]-before[tierPass], len(w))
	}
	for i, v := range resp.Data {
		if !subnormalModulus(v) {
			t.Errorf("ω = %g: %v, want a subnormal value", w[i], v)
		}
	}
}

// Where the Hessenberg sweep's refinement stalls and its dense retry
// certifies the point, the bar is the dense certificate's: two copies of
// a graded companion block read by a cancelling pair. The first seeded
// model and ω where that retry certifies a subnormal under a normal bar
// (which depends on the arch's FMA) is nil.
func TestFreqResponseBelowRangeHessenbergDenseRetry(t *testing.T) {
	dst := make([]complex128, 1)
	for seed := range 400 {
		r := rand.New(rand.NewPCG(uint64(seed), 9))
		h := 8 + r.IntN(4)
		n := 2 * h
		a, b, c := make([]float64, n*n), make([]float64, n), make([]float64, n)
		blk := companionPowerSystem(t, h, 1+9*r.Float64()).A.RawMatrix().Data
		for i := range h {
			for j := range h {
				a[i*n+j], a[(i+h)*n+j+h] = blk[i*h+j], blk[i*h+j]
			}
			b[i], c[i] = r.NormFloat64(), r.NormFloat64()
		}
		k := math.Ldexp(1, -940-r.IntN(80))
		for i := range h {
			b[i+h], c[i+h], c[i] = b[i], -c[i]*k*(1+0x1p-52), c[i]*k
		}
		sys, _ := New(mat.NewDense(n, n, a), mat.NewDense(n, 1, b), mat.NewDense(1, n, c), mat.NewDense(1, 1, nil), 0)
		hs := newHessenbergSweep(sys, n, 1, 1)
		for kk := range 80 {
			pt := pointAt(complex(0, math.Pow(10, -2+7*float64(kk)/79)))
			if hs.evalInto(pt, dst) != nil {
				continue
			}
			hs.denseSolved = false
			if !hs.certifyTerms(pt, dst, nil) || !hs.denseSolved || !subnormalModulus(dst[0]) {
				continue
			}
			if bar := hs.termsBar(); bar == nil || bar[0] < 0x1p-1022 {
				continue
			}
			if belowRange(sys, pt, dst, hs.termsBar()) {
				t.Errorf("seed %d %v: %v unverified under a normal bar", seed, pt.value(), dst[0])
			}
			return
		}
	}
	t.Fatal("no dense retry certified a subnormal under a normal bar")
}

// uncertifiedSolver is a balancedDense whose own certificate always fails,
// so evalWithinTerms falls to the double-double tier.
type uncertifiedSolver struct{ *balancedDense }

func (uncertifiedSolver) certifyTerms(frequencyPoint, []complex128, *ioCharges) bool { return false }

// The double-double tier's certificate carries its bar: a cancelling pair
// of identical modes at k = 2⁻⁹⁷⁰ gives a subnormal under a normal bar,
// nil; at k = 2⁻¹⁰⁰⁰ the bar is subnormal too, unverified.
func TestFreqResponseBelowRangeDDTier(t *testing.T) {
	for _, c := range []struct {
		k    float64
		want bool
	}{{0x1p-970, false}, {0x1p-1000, true}} {
		sys, _ := New(mat.NewDense(2, 2, []float64{-1, 0, 0, -1}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(1, 2, []float64{c.k, -c.k * (1 + 0x1p-52)}), mat.NewDense(1, 1, nil), 0)
		pt := pointAt(3i)
		dst := make([]complex128, 1)
		bar, ok := ddResponseCertified(sys, pt, dst, nil)
		if !ok || !subnormalModulus(dst[0]) || dst[0] == 0 || bar == nil || (bar[0] >= 0x1p-1022) == c.want {
			t.Errorf("k = %g: %v ok %v bar %v", c.k, dst[0], ok, bar)
		}
		before := readTermsTiers()
		err := evalWithinTerms(uncertifiedSolver{newBalancedDense(sys, 2, 1, 1)}, sys, pt, dst)
		after := readTermsTiers()
		if after[tierDD]-before[tierDD] != 1 || errors.Is(err, errBelowNormalRange) != c.want {
			t.Errorf("k = %g: err %v dd tier %d, want below %v", c.k, err, after[tierDD]-before[tierDD], c.want)
		}
	}
}

// A 0 under a subnormal bar is nil only where the exact solve shows the
// response 0: C = [k, −k] on identical modes, k = 2⁻¹⁰⁰⁰.
func TestFreqResponseBelowRangeExactZeroSubnormalBar(t *testing.T) {
	const k = 0x1p-1000
	sys, _ := New(mat.NewDense(2, 2, []float64{-1, 0, 0, -1}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(1, 2, []float64{k, -k}), mat.NewDense(1, 1, nil), 0)
	got, err, _ := frSingle(t, sys, 3)
	if err != nil || got[0] != 0 {
		t.Errorf("exact 0: %v err %v, want 0 nil", got[0], err)
	}
}

// Descriptor bars: the double-double retry's (closedFloatCertOff routes
// every point there) and the float certificate's are each the bar of the
// point certified; a pole-limit point after a certified one has none; a
// subnormal under a normal bar lifted into the range by its I/O factor is
// judged after the factor.
func TestFreqResponseBelowRangeDescriptorBar(t *testing.T) {
	e2 := mat.NewDense(2, 2, []float64{2, 0, 0, 2})
	const kn = 0x1p-970
	nb, _ := NewDescriptor(mat.NewDense(2, 2, []float64{-2, 0, 0, -2}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(1, 2, []float64{kn, -kn * (1 + 0x1p-52)}), mat.NewDense(1, 1, nil), e2, 0)
	g, err := nb.EvalFr(3i)
	if v := g[0][0]; err != nil || !subnormalModulus(v) || v == 0 {
		t.Errorf("normal bar: %v err %v, want a nonzero subnormal nil", v, err)
	}
	nbd := nb.Copy()
	if err := nbd.SetInputDelay([]float64{1}); err != nil {
		t.Fatal(err)
	}
	g, err = nbd.EvalFr(complex(-50, 3))
	if v := g[0][0]; err != nil || subnormalModulus(v) {
		t.Errorf("normal bar, lifted by the factor: %v err %v, want a normal value nil", v, err)
	}

	half, _ := NewDescriptor(mat.NewDense(1, 1, []float64{-2}), mat.NewDense(1, 1, []float64{2}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{-0.5}), mat.NewDense(1, 1, []float64{2}), 0)
	cl := newClosedLFT(half)
	dst := make([]complex128, 1)
	cl.bar[0] = 0
	if !cl.ddCertified(pointAt(1), dst) || dst[0] != 0 || cl.bar[0] < 0x1p-1022 {
		t.Errorf("double-double retry: %v bar %v, want 0 under its normal bar", dst[0], cl.bar)
	}
	closedFloatCertOff = true
	before := closedDDCount.Load()
	g, err = half.EvalFr(1)
	dd := closedDDCount.Load() - before
	closedFloatCertOff = false
	if err != nil || dd != 1 || g[0][0] != 0 {
		t.Errorf("double-double 0: %v err %v dd points %d, want 0 nil", g, err, dd)
	}

	e4 := mat.NewDense(4, 4, []float64{2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2})
	a4 := mat.NewDense(4, 4, []float64{0, 2, 0, 0, -2, 0, 0, 0, 0, 0, -2, 0, 0, 0, 0, -2})
	pole, _ := NewDescriptor(a4, mat.NewDense(4, 1, []float64{0, 2, 1, 1}), mat.NewDense(2, 4, []float64{1, 0, 0, 0, 0, 0, 1, -1}), mat.NewDense(2, 1, nil), e4, 0)
	resp, err := pole.FreqResponse([]float64{3})
	if err != nil || resp.Data[1] != 0 {
		t.Errorf("certified 0: %v err %v, want nil", resp, err)
	}
	resp, err = pole.FreqResponse([]float64{3, 1})
	if err != nil || resp == nil || !cmplx.IsInf(resp.Data[2]) || resp.Data[3] != 0 {
		t.Errorf("exact cancellation at pole: %v err %v", resp, err)
	}

	// The previous point has a normal error bound. At the pole the
	// two opposite terms still cancel but the fifth state contributes
	// 2⁻¹⁰⁸¹/(s+1). Its rounded zero must not inherit that bound.
	a5 := mat.NewDense(5, 5, nil)
	a5.Copy(a4)
	a5.Set(4, 4, -2)
	e5 := eyeDense(5)
	e5.Scale(2, e5)
	b5 := mat.NewDense(5, 1, []float64{0, 2, 1, 1, 0x1p-540})
	c5 := mat.NewDense(2, 5, []float64{1, 0, 0, 0, 0, 0, 0, 1, -1, 0x1p-540})
	tiny, err := NewDescriptor(a5, b5, c5, mat.NewDense(2, 1, nil), e5, 0)
	if err != nil {
		t.Fatal(err)
	}
	resp, err = tiny.FreqResponse([]float64{3})
	if err != nil || resp == nil || resp.Data[1] != 0 {
		t.Fatalf("normal bar before pole: %v err %v", resp, err)
	}
	resp, err = tiny.FreqResponse([]float64{3, 1})
	if !errors.Is(err, errBelowNormalRange) || resp == nil || !cmplx.IsInf(resp.Data[2]) || resp.Data[3] != 0 {
		t.Errorf("underflow after a certified point: %v err %v, want 0 unverified", resp, err)
	}
}
