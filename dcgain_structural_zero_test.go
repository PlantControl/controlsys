package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// dcGainBidiagonal is BenchmarkDiscretizeZOH's plant family: diag
// −0.5·(i+1), sub (lower) or super (upper) diagonal off, B the first m
// columns of I, C reading the states in outs.
func dcGainBidiagonal(t *testing.T, n, m int, off float64, upper bool, outs []int, d []float64, dt float64) *System {
	t.Helper()
	A := mat.NewDense(n, n, nil)
	for i := range n {
		A.Set(i, i, -float64(i+1)*0.5)
		if i > 0 {
			if upper {
				A.Set(i-1, i, off)
			} else {
				A.Set(i, i-1, off)
			}
		}
	}
	B := mat.NewDense(n, m, nil)
	for j := range m {
		B.Set(j, j, 1)
	}
	C := mat.NewDense(len(outs), n, nil)
	for i, o := range outs {
		C.Set(i, o, 1)
	}
	sys, err := New(A, B, C, mat.NewDense(len(outs), m, d), dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// checkDCGainStructural asserts a nil DCGain within each entry's own
// rounding of the exact gain, and that the entries in zero (row-major) are
// D exactly.
func checkDCGainStructural(t *testing.T, sys *System, zero []bool) *mat.Dense {
	t.Helper()
	g, err := sys.DCGain()
	if err != nil {
		t.Fatalf("DCGain: %v", err)
	}
	if ex, ok := dcGainOwnRoundingExcess(sys, g); !ok || ex > 0 {
		t.Fatalf("DCGain = %v exceeds its own rounding by %g (ok %v)", g.RawMatrix().Data, ex, ok)
	}
	_, m, _ := sys.Dims()
	for k, z := range zero {
		if z && g.At(k/m, k%m) != sys.D.At(k/m, k%m) {
			t.Fatalf("DCGain[%d,%d] = %v, want D exactly %v", k/m, k%m, g.At(k/m, k%m), sys.D.At(k/m, k%m))
		}
	}
	return g
}

// XERDQF: above order 16 the column bound η_j of the regular DC solve is
// nonzero beside the column's nonzero entries, so the zero rule (UP7H7O)
// never certified an entry that is 0 because no state its input reaches
// feeds its output; DCGain returned ErrAccuracyUnverified on
// BenchmarkDiscretizeZOH's plant and the D2C benchmarks' plants.
func TestDCGainStructuralZeroBidiagonal(t *testing.T) {
	cases := []struct {
		name string
		off  float64
		m    int
		outs []int
		d    []float64
		dt   float64
		zero []bool
		g00  float64
	}{
		{"zoh-bench", 1, 5, []int{0, 5, 19}, nil, 0,
			[]bool{false, true, true, true, true, false, false, false, false, false, false, false, false, false, false}, 2},
		{"d2c-bench", 0.3, 3, []int{0}, nil, 0, []bool{false, true, true}, 2},
		{"d2c-bench-m5-D", 0.3, 5, []int{0}, []float64{0.25, -1.5, 0, 3, 0x1p-60}, 0,
			[]bool{false, true, true, true, true}, 2.25},
		{"discrete", 0.3, 3, []int{0}, []float64{0, 7, 0}, 0.1, []bool{false, true, true}, -0x1p+00},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			sys := dcGainBidiagonal(t, 20, c.m, c.off, false, c.outs, c.d, c.dt)
			if c.dt > 0 {
				for i := range 20 {
					sys.A.Set(i, i, 1-float64(i+1)*0x1p-4)
				}
			}
			g := checkDCGainStructural(t, sys, c.zero)
			if c.dt == 0 && g.At(0, 0) != c.g00 {
				t.Fatalf("DCGain[0,0] = %v, want %v", g.At(0, 0), c.g00)
			}
		})
	}
}

// The upper-bidiagonal twin feeds state 0 from every input: no entry is
// structurally zero, and none may come back as D.
func TestDCGainStructuralZeroUpperBidiagonalConnected(t *testing.T) {
	sys := dcGainBidiagonal(t, 20, 3, 1, true, []int{0}, nil, 0)
	g, err := sys.DCGain()
	if err != nil {
		t.Fatalf("DCGain: %v", err)
	}
	want := []float64{2, 2, 0x1.5555555555555p+00}
	for j, w := range want {
		if v := g.At(0, j); v != w {
			t.Fatalf("DCGain[0,%d] = %v, want %v", j, v, w)
		}
	}
}

// The column bound cannot resolve the entries near 1e-22 that reach
// state 19. The exact solve can still certify each one.
func TestDCGainStructuralZeroGraded(t *testing.T) {
	sys := dcGainBidiagonal(t, 20, 3, 0.3, false, []int{0, 19}, nil, 0)
	g := checkDCGainStructural(t, sys, []bool{false, true, true, false, false, false})
	want := []float64{2, 0, 0, 0x1.e478dbde89747p-75, 0x1.93ba0c8ec7e11p-74, 0x1.50705fcc513b9p-72}
	for k, w := range want {
		if v := g.At(k/3, k%3); w == 0 && v != 0 || w != 0 && math.Abs(v-w) > 1e-12*w {
			t.Fatalf("DCGain[%d,%d] = %v, want %v", k/3, k%3, v, w)
		}
	}
	sys = dcGainBidiagonal(t, 24, 3, 0.3, false, []int{0, 19}, nil, 0)
	sys.A.Set(23, 22, math.SmallestNonzeroFloat64)
	g, err := sys.DCGain()
	if g == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("beyond budget: gain %v, %v", g, err)
	}
	for k, w := range want {
		if v := g.At(k/3, k%3); !(math.Abs(v-w) <= 1e-12*w) {
			t.Fatalf("beyond budget: gain %d = %g, want %g", k, v, w)
		}
	}

}

// A discrete model whose P = I − A has exact zeros on its diagonal: 2×2
// blocks [0 1; 0.7 0.3] chained block-lower-triangularly, inputs into blocks
// 0 and 4, outputs from blocks 0 and 8. Input 1 reaches no state of
// block 0; block 8 is reached from both.
func TestDCGainStructuralZeroZeroDiagonal(t *testing.T) {
	const n = 18
	P := make([]float64, n*n)
	for k := range n / 2 {
		i := 2 * k
		P[i*n+i+1], P[(i+1)*n+i], P[(i+1)*n+i+1] = 1, 0.7, 0.3
		if k > 0 {
			P[i*n+i-2] = 0.1
		}
	}
	A := mat.NewDense(n, n, nil)
	for i := range n {
		for j := range n {
			v := -P[i*n+j]
			if i == j {
				v++
			}
			A.Set(i, j, v)
		}
	}
	B := mat.NewDense(n, 2, nil)
	B.Set(0, 0, 1)
	B.Set(8, 1, 1)
	C := mat.NewDense(2, n, nil)
	C.Set(0, 1, 1)
	C.Set(1, 17, 1)
	sys, err := New(A, B, C, mat.NewDense(2, 2, []float64{-3, 0, 0, 0}), 0.5)
	if err != nil {
		t.Fatal(err)
	}
	g := checkDCGainStructural(t, sys, []bool{false, true, false, false})
	if g.At(1, 1) == 0 || g.At(1, 0) == 0 {
		t.Fatalf("DCGain = %v, connected entries 0", g.RawMatrix().Data)
	}
}

// Block-lower-triangular A with dense blocks under a symmetric
// permutation: partial pivoting fills the computed X off its exact
// support, so the zero entries' sums are rounding noise, not 0.
func TestDCGainStructuralZeroPermutedBlocks(t *testing.T) {
	const n, nb = 24, 4
	bs := n / nb
	perm := make([]int, n)
	for i := range n {
		perm[i] = (7*i + 3) % n
	}
	A := mat.NewDense(n, n, nil)
	for i := range n {
		for j := range n {
			bi, bj := i/bs, j/bs
			var v float64
			switch {
			case bi == bj:
				v = float64((5*i+3*j)%11-5) * 0.125
				if i == j {
					v -= 4
				}
			case bi == bj+1 && (i+j)%3 == 0:
				v = 0.5
			}
			A.Set(perm[i], perm[j], v)
		}
	}
	B := mat.NewDense(n, nb, nil)
	C := mat.NewDense(nb, n, nil)
	for k := range nb {
		B.Set(perm[k*bs+1], k, 1)
		B.Set(perm[k*bs+2], k, -0.75)
		C.Set(k, perm[k*bs+4], 1)
		C.Set(k, perm[k*bs], 0.5)
	}
	sys, err := New(A, B, C, mat.NewDense(nb, nb, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	zero := make([]bool, nb*nb)
	for i := range nb {
		for j := range nb {
			zero[i*nb+j] = i < j
		}
	}
	g := checkDCGainStructural(t, sys, zero)
	for i := range nb {
		if g.At(i, i) == 0 {
			t.Fatalf("DCGain[%d,%d] = 0, connected", i, i)
		}
	}
}

// Without refine the caller has the exact solve (n ≤ 16): the structural
// rule is left to it, so values there stay the exact solve's.
func TestDCGainStructuralZeroLeftToExactSolve(t *testing.T) {
	sys := dcGainBidiagonal(t, 16, 3, 0.3, false, []int{0}, nil, 0)
	if r := solveDCRegular(nil, sys.A, sys.B, sys.C, sys.D, 0, false); r.certified {
		t.Fatalf("solveDCRegular certified a structural zero without refine: %v", r.g.RawMatrix().Data)
	}
	if r := solveDCRegular(nil, sys.A, sys.B, sys.C, sys.D, 0, true); !r.certified {
		t.Fatal("solveDCRegular left a structural zero uncertified with refine")
	}
	checkDCGainStructural(t, sys, []bool{false, true, true})
}
