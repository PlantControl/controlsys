package controlsys

import (
	"math/big"
	"testing"
)

func TestPidtuneRootSigns(t *testing.T) {
	p := func(c ...int64) ipoly {
		v := make(ipoly, len(c))
		for i, a := range c {
			v[i] = big.NewInt(a)
		}
		return v
	}
	// Roots -1, 0, 1 (double), 2 and 3. Only the three distinct positive ones count.
	r := ipolyMul(ipolyMul(p(0, 1, 1), p(1, -2, 1)), p(6, -5, 1))
	for _, tc := range []struct {
		q        ipoly
		sum      int
		negative bool
	}{
		{p(1), 3, false},
		{p(-1), -3, true},
		{p(-1, 1), 2, false},
		{p(-2, 1), 0, true},
		{p(2, -3, 1), 1, false},
		{p(3, -4, 1), -1, true},
		{r, 0, false},
		{p(15, -16, 4), 1, true},
	} {
		if got := pidRootSigns(r, tc.q); got != tc.sum {
			t.Errorf("query %v got %d want %d", tc.q, got, tc.sum)
		}
		if pidNegativeAtRoot(r, tc.q) != tc.negative {
			t.Errorf("wrong sign decision for %v", tc.q)
		}
	}
}

func TestPidtunePILoop(t *testing.T) {
	for _, tc := range []struct {
		dt   float64
		form PIDFormula
		want int64
	}{
		{0, ForwardEuler, 19},
		{.5, ForwardEuler, 3},
		{.5, BackwardEuler, 5},
		{.5, Trapezoidal, 4},
	} {
		p := loopPolys{k: 2, dt: tc.dt, num: ipoly{big.NewInt(1)}, den: ipoly{big.NewInt(1)}}
		n, d := p.piLoop(&PID{Kp: 3, Ki: 4, Dt: tc.dt, IFormula: tc.form})
		v := new(big.Int).Add(n[0], n[1])
		if d[0].Sign() != 0 || v.Cmp(new(big.Int).Mul(d[1], big.NewInt(tc.want))) != 0 {
			t.Fatalf("dt=%g formula %v: %v/%v", tc.dt, tc.form, n, d)
		}
	}
}
