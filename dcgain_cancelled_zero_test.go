package controlsys

import (
	"math/big"
	"testing"
)

// dcGainExactFloat is the exact DC gain of the float SISO model rounded once.
func dcGainExactFloat(t *testing.T, sys *System) float64 {
	t.Helper()
	_, g, ok := dcGainExactRat(sys)
	if !ok {
		t.Fatal("x0·I − A exactly singular")
	}
	f, _ := g[0].Float64()
	return f
}

// A float model whose exact DC gain is 0 keeps a certified 0: dyadic
// realizations whose solve is exact, s/(s + 1) and z − 1 over z − 0.5 from
// TransferFunc, and an order-20 upper-bidiagonal chain past the exact check.
func TestDCGainExactZeroStaysCertifiedZero(t *testing.T) {
	type model struct {
		name string
		sys  *System
	}
	var ms []model
	add := func(name string, n, m, p int, a, b, c, d []float64, dt float64) {
		sys, err := NewFromSlices(n, m, p, a, b, c, d, dt)
		if err != nil {
			t.Fatal(err)
		}
		ms = append(ms, model{name, sys})
	}
	add("dyadic triangular", 2, 1, 1, []float64{-1, 0.5, 0, -2}, []float64{1, 1}, []float64{1, 1}, []float64{-1.75}, 0)
	add("dyadic discrete", 2, 1, 1, []float64{0.5, 0.25, 0, 0.75}, []float64{1, 1}, []float64{1, 1}, []float64{-8}, 0.1)
	add("MIMO one zero channel", 2, 2, 1, []float64{-1, 0.5, 0, -2}, []float64{1, 0, 1, 1}, []float64{1, 1}, []float64{-1.75, 1}, 0)
	for _, tf := range []*TransferFunc{
		{Num: [][][]float64{{{1, 0}}}, Den: [][]float64{{1, 1}}},
		{Num: [][][]float64{{{1, -1}}}, Den: [][]float64{{1, -0.5}}, Dt: 0.1},
		{Num: [][][]float64{{{2, 0, 0}}}, Den: [][]float64{{1, 3, 2}}},
	} {
		res, err := tf.StateSpace()
		if err != nil {
			t.Fatal(err)
		}
		ms = append(ms, model{"TransferFunc", res.Sys})
	}
	const n = 20
	a, b, c := make([]float64, n*n), make([]float64, n), make([]float64, n)
	for i := range n {
		a[i*n+i], b[i], c[i] = -1, 1, 1
		if i+1 < n {
			a[i*n+i+1] = 0.5
		}
	}
	chain, err := NewFromSlices(n, 1, 1, a, b, c, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	_, g, _ := dcGainExactRat(chain)
	d, exact := new(big.Rat).Neg(g[0]).Float64()
	if !exact {
		t.Fatal("chain gain not a float")
	}
	add("order-20 chain", n, 1, 1, a, b, c, []float64{d}, 0)
	for _, tc := range ms {
		_, want, ok := dcGainExactRat(tc.sys)
		if !ok {
			t.Fatalf("%s: singular", tc.name)
		}
		g, err := tc.sys.DCGain()
		if err != nil {
			t.Errorf("%s: DCGain error %v", tc.name, err)
			continue
		}
		r := g.RawMatrix()
		for k, w := range want {
			if w.Sign() == 0 && r.Data[k] != 0 {
				t.Errorf("%s: entry %d = %g; want exact 0", tc.name, k, r.Data[k])
			}
		}
		if !hasZero(want) {
			t.Errorf("%s: no exact-zero entry; the control needs one", tc.name)
		}
	}
}

func hasZero(v []*big.Rat) bool {
	for _, x := range v {
		if x.Sign() == 0 {
			return true
		}
	}
	return false
}
