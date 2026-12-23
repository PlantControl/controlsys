package controlsys

import (
	"math"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestExactPointConjugatePencil(t *testing.T) {
	// p/q=i. The real product is proportional to I+A², with a zero first pivot.
	ps := &poleSchurData{
		n: 3, m: 2, p: 3,
		a: []float64{0, -1, 0, 1, -2, 1, 0, 0, -3},
		b: []float64{1, 1, -2, 0, 0, 2},
		c: []float64{1, 0, -2, 0, 1, 1, 0, 0, 1},
		d: []float64{.5, 0, 1, 1, 0, 0},
	}
	want := []complex128{1 + 2i, -.6 + .3i, .5i, 1.9 + .8i, 0, .6 + .2i}
	zeros := []bool{false, false, false, false, true, false}
	for _, e := range []int{-850, 0, 850} {
		v := math.Ldexp(1, e)
		pt := frequencyPoint{p: complex(v, v), q: complex(v, -v)}
		got := solveExactPoint(ps, pt)
		if !got.ok || got.overflow || !slices.Equal(got.g, want) || !slices.Equal(got.zero, zeros) {
			t.Fatalf("scale 2^%d: got %+v, want %v with zeros %v", e, got, want, zeros)
		}
	}
	ps.a[4] = 0
	if solveExactPoint(ps, frequencyPoint{p: 1 + 1i, q: 1 - 1i}).ok {
		t.Fatal("missed singular pencil at i")
	}
}

func TestPoleSchurCacheSnapshot(t *testing.T) {
	for _, n := range []int{2, exactDetMaxOrder + 3} {
		a := mat.NewDense(n, n+2, nil).Slice(0, n, 1, n+1).(*mat.Dense)
		for i := range n {
			a.Set(i, i, -float64(i+1))
		}
		sys := &System{A: a, B: mat.NewDense(n, 1, nil), C: mat.NewDense(1, n, nil), D: mat.NewDense(1, 1, nil)}
		first, ok := cachedPoleSchur(sys)
		if !ok {
			t.Fatal(n)
		}
		a.Set(0, 0, -3.5)
		next, ok := cachedPoleSchur(sys)
		if !ok || next == first || next.a[0] != -3.5 || first.a[0] != -1 {
			t.Fatalf("order %d: changed model reused or overwrote the saved factorization", n)
		}
		sys.A = denseCopy(sys.A)
		sys.A.Set(0, 0, -1)
		if hit, ok := cachedPoleSchur(sys); !ok || hit != first {
			t.Fatalf("order %d: copy missed the original model", n)
		}
	}
}
