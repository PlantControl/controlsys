package controlsys

import (
	"cmp"
	"math/big"
	"math/cmplx"
	"slices"
	"testing"
)

func TestAberthSingularStep(t *testing.T) {
	for _, coeff := range [][]int64{
		{-1, -2, 1},
		{2, 0, -2, -2, 1},
		{1, 0, -1, -2, -2, 1},
	} {
		p := make([]*big.Rat, len(coeff))
		for i, v := range coeff {
			p[i] = big.NewRat(v, 1)
		}
		// Two-bit arithmetic forces a zero correction denominator, a stationary nonroot, or a collision.
		if _, ok := aberth(p, 2); ok {
			t.Errorf("accepted singular iteration on %v", coeff)
		}
		if roots, ok := aberthRoots(p); !ok || len(roots) != len(p)-1 {
			t.Errorf("failed to solve %v at working precision", coeff)
		}
	}
}
func TestAberthTightClusters(t *testing.T) {
	for _, tc := range []struct{ n, den, mult int }{{5, 0, 5}, {6, 23, 1}, {9, 48, 1}, {6, 12, 2}, {9, 52, 1}} {
		p := []*big.Rat{big.NewRat(1, 1)}
		want := make([]float64, tc.n)
		for j := range tc.n {
			x := new(big.Rat).Add(big.NewRat(7, 5), big.NewRat(int64(j/tc.mult), 1<<tc.den))
			want[j], _ = x.Float64()
			p = append(p, new(big.Rat))
			for i := len(p) - 1; i > 0; i-- {
				p[i].Sub(p[i-1], p[i].Mul(p[i], x))
			}
			p[0].Neg(p[0].Mul(p[0], x))
		}
		z, ok := zerosPolyRoots(p)
		if !ok || len(z) != len(want) {
			t.Errorf("%+v: got %v, ok=%v", tc, z, ok)
			continue
		}
		slices.SortFunc(z, func(a, b complex128) int { return cmp.Compare(real(a), real(b)) })
		for j, w := range want {
			if !(cmplx.Abs(z[j]-complex(w, 0)) <= eps()*w) {
				t.Errorf("%+v: root %d = %v, want %g", tc, j, z[j], w)
			}
		}
	}
}
