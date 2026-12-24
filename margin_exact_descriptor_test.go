package controlsys

import (
	"fmt"
	"math"
	"slices"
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
					if _, err := AllMargin(c.sys); err != nil {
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
