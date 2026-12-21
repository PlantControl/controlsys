package controlsys

import (
	"math"
	"math/big"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestExactDescriptorSolve(t *testing.T) {
	view := func(a ...float64) *mat.Dense {
		const n = 3
		v := mat.NewDense(n, n+1, nil)
		for i := range n {
			copy(v.RawRowView(i), a[i*n:i*n+n])
			v.RawRowView(i)[n] = math.NaN()
		}
		return v.Slice(0, n, 0, n).(*mat.Dense)
	}
	const n = 3
	sys := &System{
		A: view(0, 2, 1, -3, 0, 0.25, 0.1, 1, -2),
		E: view(0, 0, 0.3, 1, -1, 0, 0.6, 0, 0.5),
		B: view(0.1, 0.2, 3, 0.75, -1, 2, 4, 0, 1).Slice(0, n, 0, 2).(*mat.Dense),
	}
	cols := *sys
	cols.B = eyeDense(n)
	rat := func(x float64) *big.Rat { return new(big.Rat).SetFloat64(x) }
	for _, s := range []complex128{0, 0.7, -1.25i, 0.1 - 2.3i, complex(math.SmallestNonzeroFloat64, 0), complex(3, 0x1p-81)} {
		inv := make([]complex128, n*n)
		u, v := solveExactPencil(sys, s, inv)
		x, y := exactPencilAt(&cols, s)
		if u == nil || x == nil {
			t.Fatalf("s=%v: unexpected singular solve", s)
		}
		for i := range n {
			for j := range n {
				re, _ := x[i][j].Float64()
				im, _ := y[i][j].Float64()
				if inv[i*n+j] != complex(re, im) {
					t.Fatalf("s=%v inverse[%d,%d]=%v, want %v", s, i, j, inv[i*n+j], complex(re, im))
				}
			}
			for j := range 2 {
				var r, h, tmp big.Rat
				for k := range n {
					e := rat(sys.E.At(i, k))
					a := new(big.Rat).Mul(rat(real(s)), e)
					a.Sub(a, rat(sys.A.At(i, k)))
					b := new(big.Rat).Mul(rat(imag(s)), e)
					r.Add(&r, tmp.Mul(a, u[k][j]))
					r.Sub(&r, tmp.Mul(b, v[k][j]))
					h.Add(&h, tmp.Mul(a, v[k][j]))
					h.Add(&h, tmp.Mul(b, u[k][j]))
				}
				if r.Cmp(rat(sys.B.At(i, j))) != 0 || h.Sign() != 0 {
					t.Fatalf("s=%v row %d column %d: nonzero exact residual", s, i, j)
				}
			}
		}
	}
	for _, s := range []complex128{complex(math.Inf(1), 0), complex(0, math.NaN())} {
		if r, i := exactPencilAt(sys, s); r != nil || i != nil {
			t.Errorf("s=%v: nonfinite point accepted", s)
		}
	}
	sys.A = view(0, 1, 0, -1, 0, 0, 0, 0, 2)
	sys.E = eyeDense(n)
	for _, s := range []complex128{1i, 2} {
		if r, i := solveExactPencil(sys, s, make([]complex128, n*n)); r != nil || i != nil {
			t.Errorf("s=%v: singular pencil accepted", s)
		}
	}
}
