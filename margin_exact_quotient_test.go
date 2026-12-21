package controlsys

import (
	"math/big"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestExactPhasePolynomialQuotient(t *testing.T) {
	rng := rand.New(rand.NewPCG(702, 73))
	eq := func(a, b ipoly) bool {
		return slices.EqualFunc(a, b, func(x, y *big.Int) bool { return x.Cmp(y) == 0 })
	}
	poly := func(n int) ipoly {
		p := newIpoly(n)
		for i, c := range p {
			if i != n-1 && rng.IntN(3) == 0 {
				continue
			}
			c.SetInt64(1 + rng.Int64N(0x1000000))
			if rng.IntN(2) == 0 {
				c.Neg(c)
			}
			c.Lsh(c, uint(rng.IntN(250)))
		}
		return p
	}
	for k := range 120 {
		x, y := poly(1+k%9), poly(1+(k/9)%7)
		x[len(x)-1].SetInt64(-1)
		if k%2 == 0 {
			y[len(y)-1].Neg(y[len(y)-1])
		}
		a := ipolyMul(x, y)
		b := y.clone()
		for _, c := range b {
			c.Mul(c, big.NewInt(105))
		}
		beforeA, beforeB := a.clone(), b.clone()
		got := ipolyExactQuo(a, b)
		if !eq(got, x) || !eq(beforeA, a) || !eq(beforeB, b) {
			t.Fatalf("case %d: (%v)/(%v) got %v want %v, inputs now %v, %v", k, beforeA, beforeB, got, x, a, b)
		}
		if len(ipolyPseudoRem(a, b)) != 0 {
			t.Fatalf("case %d: nonzero remainder", k)
		}
	}
}
