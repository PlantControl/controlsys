package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestInitialGradedRowEquivalence(t *testing.T) {
	for _, e := range []int{460, 644, 900} {
		s := math.Ldexp(1, e)
		sys, err := New(mat.NewDense(2, 2, []float64{-s, s / 4, 0, -s * 0x1p52}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(1, 2, []float64{1, 1}), mat.NewDense(1, 1, nil), 0)
		if err != nil {
			t.Fatal(err)
		}
		x0 := mat.NewVecDense(2, []float64{1, 1})
		resp, err := Initial(sys, x0, 2/s)
		if err != nil || resp == nil {
			t.Errorf("2^%d: Initial: %v", e, err)
			continue
		}
		if len(resp.T) < 2 || resp.T[len(resp.T)-1] != 2/s {
			t.Fatalf("2^%d: bad grid", e)
		}
		for k, sec := range resp.T {
			slow, fast := math.Exp(-s*sec), math.Exp(-s*sec*0x1p52)
			want := slow + fast + (slow-fast)/(4*(0x1p52-1))
			if got := resp.Y.At(0, k); !(math.Abs(got-want) <= 2e-10) {
				t.Errorf("2^%d: at %g got %g, want %g", e, sec, got, want)
				break
			}
		}
	}
}

func TestGradedFreeHoldRecheck(t *testing.T) {
	s := 0x1p644
	sys, err := New(mat.NewDense(2, 2, []float64{-s, s / 4, 0, -s * 0x1p52}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(1, 2, []float64{1, 1}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	dt := 0.125 / s
	sim, err := sys.c2dUnguarded(dt, C2DOptions{})
	if err != nil {
		t.Fatal(err)
	}
	g := newHoldGate(sys)
	if err := g.check(sim); err != nil || g.withinLine() == nil {
		t.Fatalf("want accepted hold with unresolved bar, got %v", err)
	}
	if err := holdCertified(sys, dt, false); err == nil {
		t.Fatal("accepted unresolved forced hold")
	}
	if !freeHoldRowsAgree(sys, sim) {
		t.Fatal("did not resolve the scaled free equations")
	}
	bad := sim.Copy()
	bad.B.Scale(1.01, bad.B)
	if err := g.check(bad); err != nil {
		t.Fatalf("perturbation outside original bar: %v", err)
	}
	if freeHoldRowsAgree(sys, bad) {
		t.Fatal("accepted a 1% error in the integral")
	}
	tiny := sys.Copy()
	tiny.B.Set(1, 0, 0x1p-600)
	if freeHoldRowsAgree(tiny, sim) {
		t.Fatal("row scaling lost a nonzero initial state")
	}

	ill := sys.Copy()
	ill.A = mat.NewDense(2, 2, []float64{-s, 0, s, -s * 0x1p-38})
	exact := sim.Copy()
	exact.A.Zero()
	exact.B = mat.NewDense(2, 1, []float64{1 / s, 0x1p39 / s})
	if freeHoldRowsAgree(ill, exact) {
		t.Fatal("accepted wide bar after row scaling")
	}
}
