package controlsys

import (
	"math/big"
)

// Rat.Float64 can mark a dyadic value below half the smallest
// subnormal exact even though it has rounded it to zero.
func exactRatFloat64(x *big.Rat) (float64, bool) {
	f, exact := x.Float64()
	return f, exact && (f != 0 || x.Sign() == 0)
}
