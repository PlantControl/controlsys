package controlsys

import (
	"math"
	"math/rand/v2"
)

// newUnitRowCompanionCase draws a slow or fast observable companion with
// graded B and p outputs, each eₙᵀ, a unit row at a random state, or dense.
// A unit row eₖᵀ, k < n−1, sees the slow states only through the products
// of the last column, so the observability cut drops them by magnitude.
func newUnitRowCompanionCase(r *rand.Rand) mimoCompanionCase {
	n := 2 + r.IntN(9)
	m := 1 + r.IntN(3)
	p := 2 + r.IntN(2)
	scale := math.Ldexp(1, -20+r.IntN(28))
	den := ratPolyFromRoots(hessenbergSweepRoots(r, n, scale))
	b := make([]float64, n*m)
	for k := range b {
		if r.IntN(3) > 0 {
			b[k] = math.Ldexp(float64(r.IntN(129)-64), r.IntN(41)-25)
		}
	}
	c := make([]float64, p*n)
	for i := range p {
		switch r.IntN(3) {
		case 0:
			c[i*n+n-1] = 1
		case 1:
			c[i*n+r.IntN(n)] = 1
		default:
			for k := range n {
				c[i*n+k] = float64(r.IntN(17)-8) / 4
			}
		}
	}
	return newObservableMIMO(den, b, c, m, p)
}
