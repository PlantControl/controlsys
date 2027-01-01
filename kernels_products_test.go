package controlsys

import (
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
)

func TestRealMulColsMatchesDefinition(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for _, n := range []int{1, 2, 15, 16, 17, 40} {
		const m = 3
		a, src := make([]float64, n*n), make([]complex128, n*m)
		for i := range a {
			a[i] = r.NormFloat64()
		}
		for i := range src {
			src[i] = complex(r.NormFloat64(), r.NormFloat64())
		}
		for _, trans := range []blas.Transpose{blas.NoTrans, blas.Trans} {
			dst := make([]complex128, n*m)
			for i := range dst {
				dst[i] = cmplx.NaN()
			}
			realMulCols(dst, src, trans, a, n, m, make([]float64, 4*n))
			for j := range m {
				for i := range n {
					var want complex128
					for k := range n {
						v := a[i*n+k]
						if trans == blas.Trans {
							v = a[k*n+i]
						}
						want += complex(v, 0) * src[j*n+k]
					}
					if d := cmplx.Abs(dst[j*n+i] - want); !(d <= 1e-13*float64(n)) {
						t.Fatalf("n=%d trans=%c (%d,%d): got %v, want %v", n, trans, i, j, dst[j*n+i], want)
					}
				}
			}
		}
	}
}

func TestAddRowsMulTransMatchesDefinition(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	random := func(rows, cols int) blas64.General {
		g := blas64.General{Rows: rows, Cols: cols, Stride: cols + 2, Data: make([]float64, rows*(cols+2))}
		for i := range g.Data {
			g.Data[i] = r.NormFloat64()
		}
		return g
	}
	for _, d := range [][3]int{{1, 7, 5}, {4, 30, 21}, {12, 30, 21}, {13, 30, 21}, {5, 520, 513}} {
		x, a, y := random(d[0], d[2]), random(d[1], d[2]), random(d[0], d[1])
		before := append([]float64(nil), y.Data...)
		addRowsMulTrans(x, a, y)
		for i := range y.Rows {
			for j := range y.Cols {
				want := before[i*y.Stride+j]
				for k := range a.Cols {
					want += x.Data[i*x.Stride+k] * a.Data[j*a.Stride+k]
				}
				if got := y.Data[i*y.Stride+j]; !(math.Abs(got-want) <= 1e-13*float64(a.Cols)) {
					t.Fatalf("%v (%d,%d): got %v, want %v", d, i, j, got, want)
				}
			}
		}
	}
}
