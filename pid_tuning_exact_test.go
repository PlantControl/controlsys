package controlsys

import (
	"math/big"
	"testing"
)

// 4FAOGG: G = (0.1z+0.05)/((z−1)(z−0.999)²), Dt = 0.1. A PI at a low explicit
// crossover leaves a closed-loop pair ~2e-7 inside z = 1, while float
// eigenvalues of the clustered loop err by ~3e-6 and put one outside.
// Oracle: Schur–Cohn in exact rationals on den·denC + num·numC.
func TestPidtuneClusteredPIExplicitStable(t *testing.T) {
	const dt = .1
	num, den := Poly{0.1, 0.05}, Poly{1, -1}.Mul(Poly{1, -0.999}).Mul(Poly{1, -0.999})
	pos, neg := negatedPlant(t, num, den, dt)
	negNum := Poly{-num[0], -num[1]}
	for _, wc := range []float64{5.32e-5, 2.99e-5, 1.68e-5, 5.32e-6} {
		for _, c := range []struct {
			plant *System
			num   Poly
		}{{pos, num}, {neg, negNum}} {
			pid, err := Pidtune(c.plant, PidtunePI, wc, nil)
			if err != nil {
				t.Fatalf("wc=%g: %v", wc, err)
			}
			if !pidtuneExactSchurStable(t, pid, c.num, den, dt) {
				t.Errorf("wc=%g: %+v unstable", wc, pid)
			}
		}
	}
}

func bigInts(v ...int64) []*big.Int {
	out := make([]*big.Int, len(v))
	for i, x := range v {
		out[i] = big.NewInt(x)
	}
	return out
}

func bigEqual(a, b []*big.Int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].Cmp(b[i]) != 0 {
			return false
		}
	}
	return true
}

func TestIntCharPoly(t *testing.T) {
	for _, c := range []struct {
		m    [][]int64
		want []int64
	}{
		{[][]int64{{5}}, []int64{1, -5}},
		// tr 2, principal 2×2 minors −7, 2, −22, det −34.
		{[][]int64{{1, 2, 0}, {3, -1, 4}, {0, 5, 2}}, []int64{1, -2, -27, 34}},
		// Companion of λ⁴+2λ³−3λ²+5λ−7.
		{[][]int64{{-2, 3, -5, 7}, {1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}, []int64{1, 2, -3, 5, -7}},
	} {
		m := make([][]*big.Int, len(c.m))
		for i, row := range c.m {
			m[i] = bigInts(row...)
		}
		if got := intCharPoly(m); !bigEqual(got, bigInts(c.want...)) {
			t.Errorf("%v: got %v, want %v", c.m, got, c.want)
		}
	}
}

func TestIntShift(t *testing.T) {
	// (x−3)(x+1) at x+2 is (x−1)(x+3).
	if got := intShift(bigInts(1, -2, -3), big.NewInt(2)); !bigEqual(got, bigInts(1, 2, -3)) {
		t.Errorf("got %v", got)
	}
}

func TestIntSchurHurwitz(t *testing.T) {
	for _, c := range []struct {
		p    []int64
		want bool
	}{
		{[]int64{4, 0, -1}, true},   // ±1/2
		{[]int64{2, -1, -1}, false}, // 1, −1/2
		{[]int64{1, 1, 1}, false},   // |z| = 1
		{[]int64{2, -5, 2}, false},  // 2, 1/2
		{[]int64{-8, 4, 2, -1}, true},
	} {
		if got := intSchur(bigInts(c.p...)); got != c.want {
			t.Errorf("Schur %v: got %v", c.p, got)
		}
	}
	for _, c := range []struct {
		p    []int64
		want bool
	}{
		{[]int64{1, 3, 3, 9}, false}, // −3, ±j√3
		{[]int64{10, 30, 30, 89}, true},
		{[]int64{10, 30, 30, 91}, false},
		{[]int64{1, 0, 1}, false},
		{[]int64{-1, -3, -2}, true},
		{[]int64{1, 2, -3}, false},
	} {
		if got := intHurwitz(bigInts(c.p...)); got != c.want {
			t.Errorf("Hurwitz %v: got %v", c.p, got)
		}
	}
}

// Fast-sampled plants put every open-loop pole near z = 1; the 5-fold pole
// is a true cluster the exact test must decide, the 2-pole plant is not.
func BenchmarkPidtuneFastSampled(b *testing.B) {
	for _, c := range []struct {
		name string
		den  []float64
	}{{"O2", []float64{1, 3, 2}}, {"O5", []float64{1, 5, 10, 10, 5, 1}}} {
		r, err := (&TransferFunc{Num: [][][]float64{{{1}}}, Den: [][]float64{c.den}}).StateSpace()
		if err != nil {
			b.Fatal(err)
		}
		d, err := r.Sys.C2D(1e-3, C2DOptions{})
		if err != nil {
			b.Fatal(err)
		}
		b.Run(c.name, func(b *testing.B) {
			for b.Loop() {
				if _, err := Pidtune(d, PidtunePI, 0, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
