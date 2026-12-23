package controlsys

import (
	"math/big"
	"testing"
)

func TestIntSchurUnitPair(t *testing.T) {
	// Multiply (2^97 z² + 2^97 + delta) by strictly stable linear factors.
	// Float64 rounds all three choices of the constant to the same number.
	for _, delta := range []int64{-1, 0, 1} {
		d := new(big.Int).Lsh(big.NewInt(1), 97)
		p := []*big.Int{d, new(big.Int), new(big.Int).Add(d, big.NewInt(delta))}
		for k := int64(2); k <= 12; k++ {
			if got := intSchur(p); got != (delta < 0) {
				t.Fatalf("degree %d delta %d: stable=%t", len(p)-1, delta, got)
			}
			p = append(p, new(big.Int))
			for i := len(p) - 1; i > 0; i-- {
				p[i].Mul(p[i], big.NewInt(-k))
				p[i].Add(p[i], p[i-1])
			}
			p[0].Mul(p[0], big.NewInt(-k))
		}
	}
}
