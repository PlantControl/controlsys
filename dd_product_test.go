package controlsys

import (
	"math"
	"math/big"
	"math/rand/v2"
	"testing"
)

// The double-double product is exact for float64 operands. Fused into the
// following sum (an FMA on arm64), xh·yh would leave its error term
// meaningless.
func TestDDProductExact(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for range 1000 {
		x, y := rng.NormFloat64()*1e9, rng.NormFloat64()
		h, l := ddTimes(x, 0, y, 0)
		want := new(big.Float).SetPrec(200).Mul(new(big.Float).SetFloat64(x), new(big.Float).SetFloat64(y))
		got := new(big.Float).SetPrec(200).SetFloat64(h)
		got.Add(got, new(big.Float).SetFloat64(l))
		if got.Cmp(want) != 0 {
			d, _ := got.Sub(got, want).Float64()
			t.Fatalf("ddTimes(%v, %v) off by %v", x, y, math.Abs(d))
		}
	}
}
