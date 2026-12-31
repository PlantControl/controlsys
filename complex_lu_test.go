package controlsys

import (
	"fmt"
	"math/cmplx"
	"math/rand/v2"
	"slices"
	"testing"
)

// TestComplexLUResidual checks cLUFactor, cLUSolve and cLUSolveT on both
// sides of the sizes and fill where gonum's kernels take over.
func TestComplexLUResidual(t *testing.T) {
	patterns := map[string]func(rng *rand.Rand, i, j, n int) bool{
		"dense":       func(*rand.Rand, int, int, int) bool { return true },
		"hessenberg":  func(_ *rand.Rand, i, j, _ int) bool { return j >= i-1 },
		"tridiagonal": func(_ *rand.Rand, i, j, _ int) bool { return j >= i-1 && j <= i+1 },
		"sparse":      func(rng *rand.Rand, i, j, n int) bool { return i == j || rng.IntN(n) < 3 },
		"late dense":  func(_ *rand.Rand, i, j, n int) bool { return i == j || i > n/4 && j > n/4 },
	}
	for name, stored := range patterns {
		for _, n := range []int{1, 7, luKernelMin, luKernelMin + 1, 60, 130} {
			rng := rand.New(rand.NewPCG(uint64(n), 1))
			a := make([]complex128, n*n)
			for i := range n {
				for j := range n {
					if stored(rng, i, j, n) {
						a[i*n+j] = complex(rng.NormFloat64(), rng.NormFloat64())
					}
				}
			}
			lu, piv := slices.Clone(a), make([]int, n)
			if !cLUFactor(lu, piv, n) {
				t.Fatalf("%s n=%d: singular", name, n)
			}
			for _, r := range []int{1, 5, n} {
				b := make([]complex128, n*r)
				for i := range b {
					b[i] = complex(rng.NormFloat64(), rng.NormFloat64())
				}
				for _, trans := range []bool{false, true} {
					x, solve := slices.Clone(b), cLUSolve
					if trans {
						solve = cLUSolveT
					}
					solve(lu, piv, x, n, r)
					for i := range n {
						for c := range r {
							res, size := -b[i*r+c], cmplx.Abs(b[i*r+c])
							for k := range n {
								v := a[i*n+k]
								if trans {
									v = a[k*n+i]
								}
								res += v * x[k*r+c]
								size += cmplx.Abs(v) * cmplx.Abs(x[k*r+c])
							}
							if !(cmplx.Abs(res) <= 1e-12*size) {
								t.Fatalf("%s: residual %.3g of %.3g", fmt.Sprintf("%s n=%d r=%d trans=%v", name, n, r, trans), cmplx.Abs(res), size)
							}
						}
					}
				}
			}
			for i := range n {
				a[i*n+n/2] = 0
			}
			if cLUFactor(a, piv, n) {
				t.Errorf("%s n=%d: a zero column passed", name, n)
			}
		}
	}
}
