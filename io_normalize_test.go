package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestIONormalizedCanonicalForm(t *testing.T) {
	a := mat.NewDense(3, 3, []float64{-1, 2, 0.5, -3, -0.25, 1, 0.75, -2, -4})
	b := mat.NewDense(3, 2, []float64{3, 0.5, -0.1, 0, 7e10, -2})
	c := mat.NewDense(2, 3, []float64{1e-9, -5e-8, 0, 0, 0, 0})
	d := mat.NewDense(2, 2, []float64{0.375, -6, 1.5, 2})
	sys, err := New(a, b, c, d, 0)
	if err != nil {
		t.Fatal(err)
	}
	out, eb, ec, ok := ioNormalized(sys)
	if !ok {
		t.Fatal("exact scaling refused")
	}
	if out.A != sys.A {
		t.Error("A not shared")
	}
	inUnit := func(x float64) bool { return x == 0 || (x >= 1 && x < 2) }
	mxB := 0.0
	for i := range 3 {
		for j := range 2 {
			mxB = math.Max(mxB, math.Abs(out.B.At(i, j)))
			if got, want := math.Ldexp(out.B.At(i, j), eb), sys.B.At(i, j); got != want {
				t.Errorf("B[%d,%d]: %v·2^%d ≠ %v", i, j, out.B.At(i, j), eb, want)
			}
		}
	}
	if !inUnit(mxB) {
		t.Errorf("B: max %v not in [1, 2)", mxB)
	}
	if out.B.At(0, 1) != 0x1p-37 {
		t.Errorf("B[0,1] = %v; one exponent for all of B puts it at 2^-37", out.B.At(0, 1))
	}
	if ec[1] != 0 {
		t.Errorf("zero row exponent %d; want 0", ec[1])
	}
	for i := range 2 {
		mx := 0.0
		for j := range 3 {
			mx = math.Max(mx, math.Abs(out.C.At(i, j)))
		}
		if !inUnit(mx) {
			t.Errorf("row %d of C: max %v not in [1, 2)", i, mx)
		}
		for j := range 2 {
			if got, want := math.Ldexp(out.D.At(i, j), ec[i]+eb), sys.D.At(i, j); got != want {
				t.Errorf("D[%d,%d]: %v·2^%d ≠ %v", i, j, out.D.At(i, j), ec[i]+eb, want)
			}
		}
	}

	scaled := func(kb, kc int) *System {
		b2, c2, d2 := mat.DenseCopyOf(b), mat.DenseCopyOf(c), mat.DenseCopyOf(d)
		for i := range 3 {
			for j := range 2 {
				b2.Set(i, j, math.Ldexp(b.At(i, j), kb))
			}
			c2.Set(0, i, math.Ldexp(c.At(0, i), kc))
		}
		for j := range 2 {
			d2.Set(0, j, math.Ldexp(d.At(0, j), kb+kc))
			d2.Set(1, j, math.Ldexp(d.At(1, j), kb))
		}
		s, err := New(a, b2, c2, d2, 0)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	for _, k := range [][2]int{{486, 478}, {-300, -200}, {12, -900}} {
		got, _, _, ok := ioNormalized(scaled(k[0], k[1]))
		if !ok {
			t.Fatalf("scaling %v: exact scaling refused", k)
		}
		for _, p := range [][2]*mat.Dense{{got.B, out.B}, {got.C, out.C}, {got.D, out.D}} {
			if !mat.Equal(p[0], p[1]) {
				t.Errorf("scaling %v: normalised model differs from the unscaled one's", k)
			}
		}
	}
}

func TestIONormalizedInexactRefused(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{-1, 2, -0.5, -3})
	b := mat.NewDense(2, 1, []float64{0x1p1000, 0x1.0000000000001p-60})
	c := mat.NewDense(1, 2, []float64{1, 1})
	d := mat.NewDense(1, 1, []float64{0})
	sys, err := New(a, b, c, d, 0)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, ok := ioNormalized(sys); ok {
		t.Fatal("B entry whose scaling rounds below the normal range accepted")
	}
	sys.B = mat.NewDense(2, 1, []float64{1, 0.5})
	sys.C = mat.NewDense(1, 2, []float64{0x1p-1000, 0})
	sys.D = mat.NewDense(1, 1, []float64{0x1p100})
	if _, _, _, ok := ioNormalized(sys); ok {
		t.Fatal("D whose scaling overflows accepted")
	}
	sys.D.Set(0, 0, 3)
	out, _, _, ok := ioNormalized(sys)
	if !ok || out.D.At(0, 0) != 0x1.8p1001 {
		t.Fatalf("D·2^1000: ok %v, %v", ok, out.D.At(0, 0))
	}
}
