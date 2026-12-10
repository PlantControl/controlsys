package controlsys

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// marginDescriptorTwin rewrites the explicit SISO sys as (T·A, T·B, C, D,
// E = T), T a permutation times a power-of-two diagonal: every product is
// exact, so the transfer function is the stored explicit model's exactly.
func marginDescriptorTwin(t testing.TB, sys *System, perm []int, exps []int) *System {
	t.Helper()
	n := sys.n()
	T := mat.NewDense(n, n, nil)
	for i := range n {
		T.Set(perm[i], i, math.Ldexp(1, exps[i]))
	}
	var A, B mat.Dense
	A.Mul(T, sys.A)
	B.Mul(T, sys.B)
	d, err := NewDescriptor(&A, &B, mat.DenseCopyOf(sys.C), mat.DenseCopyOf(sys.D), T, sys.Dt)
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func marginNonsymmetricLoop(t *testing.T, dt float64) *System {
	t.Helper()
	A := mat.NewDense(4, 4, []float64{
		-1, 1, 0, 0,
		0, -1, 1, 0,
		0.125, 0, -1, 1,
		0, -0.5, 0, -4,
	})
	B := mat.NewDense(4, 1, []float64{0, 0, 0.25, 4})
	C := mat.NewDense(1, 4, []float64{4, 0.5, 0, 0})
	D := mat.NewDense(1, 1, []float64{0.0009765625})
	if dt > 0 {
		A.Scale(dt, A)
		for i := range 4 {
			A.Set(i, i, A.At(i, i)+1)
		}
		B.Scale(dt, B)
	}
	sys, err := New(A, B, C, D, dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// marginSameExact compares two exact AllMargin results of one transfer
// function: phase crossings as the same floats, gain crossings within the
// 1e-9 of their roots that AllMargin documents, margins within a few ulps
// (each is formed in float64 from its exact polynomials, which differ by
// a scale).
func marginSameExact(t *testing.T, label string, got, want *AllMarginResult) {
	t.Helper()
	near := func(a, b []float64, rel float64) bool {
		if len(a) != len(b) {
			return false
		}
		for i := range a {
			if !(math.Abs(a[i]-b[i]) <= rel*math.Abs(b[i])) {
				return false
			}
		}
		return true
	}
	if !slices.Equal(got.PhaseCrossFreqs, want.PhaseCrossFreqs) || !near(got.GainCrossFreqs, want.GainCrossFreqs, 1e-9) ||
		!near(got.GainMargins, want.GainMargins, 1e-14) || !near(got.PhaseMargins, want.PhaseMargins, 1e-14) {
		t.Errorf("%s: %+v, want %+v", label, *got, *want)
	}
}

// A descriptor loop is in AllMargin's exact scope (QUK262): its phase and
// gain crossings, and the margins at them, are those of the stored model,
// as for the explicit model with the same transfer function exactly
// (marginSameExact), with nil error.
func TestAllMarginDescriptorCrossingsExact(t *testing.T) {
	for _, dt := range []float64{0, 0.05} {
		ex := marginNonsymmetricLoop(t, dt)
		want, err := AllMargin(ex)
		if err != nil {
			t.Fatalf("dt=%g explicit: %v", dt, err)
		}
		if len(want.GainCrossFreqs) == 0 || len(want.PhaseCrossFreqs) == 0 {
			t.Fatalf("dt=%g: test loop needs both crossing kinds, got %+v", dt, want)
		}
		desc := marginDescriptorTwin(t, ex, []int{2, 0, 3, 1}, []int{-2, 3, 0, 1})
		got, err := AllMargin(desc)
		if err != nil {
			t.Fatalf("dt=%g descriptor: %v", dt, err)
		}
		marginSameExact(t, "dt="+fmt.Sprint(dt)+" descriptor", got, want)
		m, err := Margin(desc)
		if err != nil {
			t.Fatalf("dt=%g Margin: %v", dt, err)
		}
		mw, _ := Margin(ex)
		if math.Abs(m.GainMargin-mw.GainMargin) > 1e-14*math.Abs(mw.GainMargin) || math.Abs(m.PhaseMargin-mw.PhaseMargin) > 1e-14*math.Abs(mw.PhaseMargin) || m.phaseCrossover != mw.phaseCrossover ||
			math.Abs(m.gainCrossover-mw.gainCrossover) > 1e-9*mw.gainCrossover {
			t.Errorf("dt=%g Margin: descriptor %+v, explicit %+v", dt, *m, *mw)
		}
	}
}

// A singular E is in the exact scope too: an algebraic state folds into
// the feedthrough (here exactly, every value dyadic), and a nilpotent block
// makes the loop improper, L = 0.5 + s/4 with |L(jω)| = 1 at ω = √12.
func TestAllMarginDescriptorSingularEExact(t *testing.T) {
	for _, dt := range []float64{0, 0.05} {
		ex := marginNonsymmetricLoop(t, dt)
		A := mat.NewDense(5, 5, nil)
		E := mat.NewDense(5, 5, nil)
		B, C := mat.NewDense(5, 1, nil), mat.NewDense(1, 5, nil)
		for i := range 4 {
			E.Set(i, i, 1)
			for j := range 4 {
				A.Set(i, j, ex.A.At(i, j))
			}
			B.Set(i, 0, ex.B.At(i, 0))
			C.Set(0, i, ex.C.At(0, i))
		}
		A.Set(4, 4, -2)
		B.Set(4, 0, 0.5)
		C.Set(0, 4, 1.5)
		desc, err := NewDescriptor(A, B, C, mat.DenseCopyOf(ex.D), E, dt)
		if err != nil {
			t.Fatal(err)
		}
		folded := ex.Copy()
		folded.D.Set(0, 0, ex.D.At(0, 0)+1.5*0.5/2)
		want, err := AllMargin(folded)
		if err != nil {
			t.Fatalf("dt=%g folded: %v", dt, err)
		}
		got, err := AllMargin(desc)
		if err != nil {
			t.Fatalf("dt=%g singular E: %v", dt, err)
		}
		marginSameExact(t, "dt="+fmt.Sprint(dt)+" singular E", got, want)
	}
	improper, err := NewDescriptor(mat.NewDense(2, 2, []float64{1, 0, 0, 1}), mat.NewDense(2, 1, []float64{0, 1}),
		mat.NewDense(1, 2, []float64{-0.25, 0}), mat.NewDense(1, 1, []float64{0.5}), mat.NewDense(2, 2, []float64{0, 1, 0, 0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := AllMargin(improper)
	if err != nil {
		t.Fatalf("improper: %v", err)
	}
	if w := math.Sqrt(12); len(got.GainCrossFreqs) != 1 || math.Abs(got.GainCrossFreqs[0]-w) > 1e-9*w || len(got.PhaseCrossFreqs) != 0 {
		t.Errorf("improper 0.5 + s/4: %+v, want one gain crossing at √12", *got)
	}
	if pm := 180 + math.Atan2(math.Sqrt(12)/4, 0.5)*180/math.Pi - 360; len(got.PhaseMargins) != 1 || math.Abs(got.PhaseMargins[0]-pm) > 1e-9 {
		t.Errorf("improper: phase margin %v, want %v", got.PhaseMargins, pm)
	}
}

// marginHighOrderLoop is a stable order-n chain of non-symmetric 2×2
// blocks with dyadic coupling, D ≠ 0.
func marginHighOrderLoop(t *testing.T, n int, dt float64) *System {
	t.Helper()
	A := mat.NewDense(n, n, nil)
	B, C := mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil)
	for i := range n {
		A.Set(i, i, -0.5-float64(i%5)/8)
		if i+1 < n {
			A.Set(i, i+1, 1+float64(i%3)/4)
			A.Set(i+1, i, -0.75)
		}
		B.Set(i, 0, 1/float64(1+i%4))
		C.Set(0, i, math.Ldexp(1, -(i%3))*float64(1-2*(i%2)))
	}
	if dt > 0 {
		A.Scale(dt, A)
		for i := range n {
			A.Set(i, i, A.At(i, i)+1)
		}
		B.Scale(dt, B)
	}
	sys, err := New(A, B, C, mat.NewDense(1, 1, []float64{0.75}), dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// Beyond the exact scope, an explicit loop of order 30, AllMargin and
// Margin return the pencil search's result with ErrAccuracyUnverified
// (QUK262 gain half): no search proves it found every crossing. The
// result is still the search's, checked against a dense grid.
func TestAllMarginBeyondExactScopeUnverified(t *testing.T) {
	for _, dt := range []float64{0, 0.05} {
		sys := marginHighOrderLoop(t, 30, dt)
		all, err := AllMargin(sys)
		if !errors.Is(err, ErrAccuracyUnverified) || !errors.Is(err, errOutsideExact) || all == nil {
			t.Fatalf("dt=%g: AllMargin = %v, %v; want the search's result with errOutsideExact", dt, all, err)
		}
		eval, err := newSISOEval(sys)
		if err != nil {
			t.Fatal(err)
		}
		whi := 1e4
		if dt > 0 {
			whi = math.Pi / dt
		}
		gc, pc := newMarginDenseGrid(eval, 1e-4, whi).crossings(1)
		if len(gc) == 0 {
			t.Fatalf("dt=%g: test loop needs a gain crossing", dt)
		}
		marginExactMatch(t, "gain", marginCountIn(all.GainCrossFreqs, 1e-4, whi), gc)
		marginExactMatch(t, "phase", marginCountIn(all.PhaseCrossFreqs, 1e-4, whi), pc)
		m, err := Margin(sys)
		if !errors.Is(err, errOutsideExact) || m == nil {
			t.Fatalf("dt=%g: Margin = %v, %v; want the pick with errOutsideExact", dt, m, err)
		}
		if *m != *pickMargins(all) {
			t.Errorf("dt=%g: Margin %+v, pick of AllMargin %+v", dt, *m, *pickMargins(all))
		}
	}
}

// A continuous input delay leaves |L| rational: the gain crossings of the
// order-30 loop are outside the exact scope as without it, ErrAccuracyUnverified
// with the search's crossings, those of the delay-free twin (QUK262 gain
// half; the phase crossings are the delay-aware grid's).
func TestAllMarginDelayedGainBeyondExactScopeUnverified(t *testing.T) {
	twin := marginHighOrderLoop(t, 30, 0)
	want, _ := AllMargin(twin)
	sys := twin.Copy()
	sys.InputDelay = []float64{0.125}
	all, err := AllMargin(sys)
	if !errors.Is(err, errOutsideExact) || all == nil {
		t.Fatalf("AllMargin = %v, %v; want the search's result with errOutsideExact", all, err)
	}
	marginExactMatch(t, "gain", all.GainCrossFreqs, want.GainCrossFreqs)
}

// A discrete loop of order 4 whose input delay of 30 samples, absorbed,
// takes it past the exact scope: |L| keeps the order-4 core's exact gain
// crossings, but the phase crossings come from the search, so the result
// is ErrAccuracyUnverified (QUK262 phase half).
func TestAllMarginDelayedPhaseBeyondExactScopeUnverified(t *testing.T) {
	sys := marginNonsymmetricLoop(t, 0.05)
	exact, err := AllMargin(sys)
	if err != nil {
		t.Fatal(err)
	}
	sys.InputDelay = []float64{30}
	all, err := AllMargin(sys)
	if !errors.Is(err, errOutsideExact) || all == nil {
		t.Fatalf("AllMargin = %v, %v; want the search's result with errOutsideExact", all, err)
	}
	if len(all.GainCrossFreqs) != len(exact.GainCrossFreqs) {
		t.Fatalf("gain crossings %v, undelayed exact %v", all.GainCrossFreqs, exact.GainCrossFreqs)
	}
	for i, w := range exact.GainCrossFreqs {
		if math.Abs(all.GainCrossFreqs[i]-w) > 1e-9*w {
			t.Errorf("gain crossings %v, undelayed exact %v", all.GainCrossFreqs, exact.GainCrossFreqs)
		}
	}
	eval, err := newSISOEval(sys)
	if err != nil {
		t.Fatal(err)
	}
	for _, w := range all.PhaseCrossFreqs {
		if off := math.Abs(phaseOffsetDeg(eval.at(w))); off > 1e-6 {
			t.Errorf("phase crossing ω=%g off −180° by %g°", w, off)
		}
	}
	m, err := Margin(sys)
	if !errors.Is(err, errOutsideExact) || m == nil {
		t.Fatalf("Margin = %v, %v; want the pick with errOutsideExact", m, err)
	}
}

// Pidtune designs at the search's gain crossing of a plant beyond
// AllMargin's exact scope: the design passes its own exact checks, so it
// stands with nil error (QUK262); only a rejection of every design is
// unverified (pidStabilityScreen.uncertified).
func TestPidtuneBeyondExactScopeDesigns(t *testing.T) {
	plant := marginHighOrderLoop(t, 30, 0)
	if _, err := Pidtune(plant, PidtunePI, 0, nil); err != nil {
		t.Fatalf("Pidtune: %v", err)
	}
	if wc, _, _, searched, err := plantCrossoverChoice(plant); err != nil || !searched || !(wc > 0) {
		t.Fatalf("plantCrossoverChoice: wc=%g searched=%v err=%v; want the search's crossover", wc, searched, err)
	}
}

// TestPidtuneDescriptorPlantKeepsSearchedCrossover: a rounding-singular E
// gives the stored loop an exact gain crossing near 1/ε; AllMargin reports
// it, Pidtune's crossover choice keeps the search's crossings, flagged
// searched (QUK262).
func TestPidtuneDescriptorPlantKeepsSearchedCrossover(t *testing.T) {
	hex := func(xs ...string) []float64 {
		out := make([]float64, len(xs))
		for i, x := range xs {
			v, err := strconv.ParseFloat(x, 64)
			if err != nil {
				t.Fatal(err)
			}
			out[i] = v
		}
		return out
	}
	A := mat.NewDense(3, 3, hex("0x1.6b2e6e45b4a68p-02", "0x1.02101b0fd42d4p+01", "-0x1.316cd29fd0437p-01", "0x1.720549749135ap-04", "-0x1.01702efee14ccp-02", "0x1.ba274657d190ap-04", "-0x1.e4f9b6799efc2p-01", "-0x1.afbb98690913ap+00", "-0x1.c4d679d8f981cp-01"))
	B := mat.NewDense(3, 1, hex("0x1.5f698dcd7776cp-02", "0x1.ad7916b22e21fp-02", "-0x1.985588a29bf8bp+00"))
	C := mat.NewDense(1, 3, hex("0x1.1d62a615341c8p+00", "-0x1.140e11d7acbeap+01", "0x1.74d890fd2135ap-01"))
	D := mat.NewDense(1, 1, hex("-0x1.1481f5a83890cp-04"))
	E := mat.NewDense(3, 3, hex("0x1.8252c40e3f977p-01", "-0x1.7b3d6f8b7017cp-03", "0x1.87aa56f6f3813p-01", "-0x1.272bba8dad73cp-01", "0x1.5f37280243c9ap-03", "-0x1.493e363fa49c3p-02", "-0x1.d117f81bcc2d1p-01", "0x1.ccac55cc4a659p-02", "0x1.115392cf061a2p+00"))
	plant, err := NewDescriptor(A, B, C, D, E, 0)
	if err != nil {
		t.Fatal(err)
	}
	all, err := AllMargin(plant)
	if err != nil {
		t.Fatal(err)
	}
	if len(all.GainCrossFreqs) != 1 || math.Abs(all.GainCrossFreqs[0]/3538071267593402.5-1) > 1e-9 {
		t.Fatalf("AllMargin gain crossings %v, want the exact one near 3.538e15", all.GainCrossFreqs)
	}
	wc, _, _, searched, err := plantCrossoverChoice(plant)
	if err != nil || !searched || !(wc > 0 && wc < 1e10) {
		t.Fatalf("plantCrossoverChoice: wc=%g searched=%v err=%v; want the search's crossover, searched", wc, searched, err)
	}
}

// BenchmarkAllMarginDescriptor times AllMargin on descriptor loops, whose
// crossings come from the exact polynomials of (E, A, B, C, D) (QUK262).
func BenchmarkAllMarginDescriptor(b *testing.B) {
	for _, n := range []int{8, 16, 24} {
		ex := marginRandomLoop(b, n, sweepDense, 0, false, false)
		perm := make([]int, n)
		exps := make([]int, n)
		for i := range n {
			perm[i] = (i + 1) % n
			exps[i] = i%5 - 2
		}
		sys := marginDescriptorTwin(b, ex, perm, exps)
		for _, c := range []struct {
			name string
			sys  *System
		}{{"descriptor", sys}, {"explicit", ex}} {
			if loopPolysOf(c.sys) == nil {
				b.Fatalf("%s n=%d: outside the exact scope", c.name, n)
			}
			b.Run(fmt.Sprintf("%s/n=%d", c.name, n), func(b *testing.B) {
				for b.Loop() {
					if _, err := AllMargin(c.sys); errors.Is(err, errOutsideExact) || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// TestAllMarginDescriptorBitBudget: an order-24 descriptor whose binary
// exponents spread past descriptorBitBudget leaves the exact scope instead
// of seconds of Bareiss determinants; a narrower spread stays in (QUK262).
func TestAllMarginDescriptorBitBudget(t *testing.T) {
	n := 24
	ex := marginRandomLoop(t, n, sweepDense, 0, false, false)
	perm := make([]int, n)
	for i := range n {
		perm[i] = (i + 1) % n
	}
	for _, c := range []struct {
		spread int
		in     bool
	}{{60, true}, {120, false}} {
		exps := make([]int, n)
		for i := range n {
			exps[i] = -c.spread + 2*c.spread*i/(n-1)
		}
		sys := marginDescriptorTwin(t, ex, perm, exps)
		if got := loopPolysOf(sys) != nil; got != c.in {
			t.Errorf("spread ±%d: in exact scope %v, want %v", c.spread, got, c.in)
		}
	}
}
