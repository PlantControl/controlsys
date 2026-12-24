package controlsys

import (
	"math"
	"math/big"
)

// dyadic is the exact value m·2^e.
type dyadic struct {
	m *big.Int
	e int
}

func newDyadic(x float64) dyadic {
	f, e := math.Frexp(x)
	return dyadic{big.NewInt(int64(math.Ldexp(f, 53))), e - 53}
}
