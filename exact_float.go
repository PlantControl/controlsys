package controlsys

import (
	"math/big"

	"plantcontrol.org/v1/gonum/mat"
)

// Rat.Float64 can mark a dyadic value below half the smallest
// subnormal exact even though it has rounded it to zero.
func exactRatFloat64(x *big.Rat) (float64, bool) {
	f, exact := x.Float64()
	return f, exact && (f != 0 || x.Sign() == 0)
}

func exactRatDense(x [][]*big.Rat, r, c int) (*mat.Dense, bool) {
	out := newDense(r, c)
	for i := range r {
		for j := range c {
			v, exact := exactRatFloat64(x[i][j])
			if !exact || !isFinite(v) {
				return nil, false
			}
			out.RawRowView(i)[j] = v
		}
	}
	return out, true
}
