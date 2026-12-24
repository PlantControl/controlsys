package controlsys

import (
	"math"
	"math/big"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// A DC gain certified exactly at the level is no crossing by itself: dpar
// a=0.5,b=0.1,k=0.5 has G(1) = 1, and the stored model's |L| stays below
// 1 beside DC (exact count; 640-bit evaluation down to ω = 2e-39, where a
// 320-bit evaluation flips sign on rounding of the double pole at z = 1).
func TestAllMarginAtLevelDCNoCrossing(t *testing.T) {
	sys, err := NewFromSlices(3, 1, 1, []float64{1, 0, 0, 0, 0, -0.5, 0, 1, 1.5}, []float64{0.5, -0.25, 0}, []float64{1, 0, 1}, []float64{0}, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	res, err := AllMargin(sys)
	if err != nil {
		t.Fatalf("AllMargin: %v", err)
	}
	if len(res.GainCrossFreqs) != 0 {
		t.Fatalf("GainCrossFreqs = %.17g, want none", res.GainCrossFreqs)
	}
}

// States coupled into the loop's core but unreachable from the input
// (b = 0, no edge from the core into them) leave the transfer function
// exactly the core's: structuralCore drops them bit for bit, and AllMargin's
// crossings agree with the core's.
func TestStructuralCoreDropsUnreachableCoupledStates(t *testing.T) {
	core := []float64{0, -0.66151500186250389, 0, 0, 1, -6.1134257107392438, 0, 0, 0, 1, 0, -0, 0, 0, 1, -0}
	cb, cc := []float64{-0.50422817905416373, -4.6598512584445775, 0.76223241745765846, 0}, []float64{0, 0, 0, 1}
	const n = 7
	a, b, c := make([]float64, n*n), make([]float64, n), make([]float64, n)
	for i := range 4 {
		copy(a[i*n:i*n+4], core[i*4:i*4+4])
		b[i], c[i] = cb[i], cc[i]
	}
	for k := 4; k < n; k++ {
		a[k*n+k] = -0.3 - 0.2*float64(k)
		a[1*n+k] = 0.7
		if k > 4 {
			a[k*n+k-1] = 0.4
		}
		c[k] = 1.5
	}
	sys, err := NewFromSlices(n, 1, 1, a, b, c, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	got := structuralCore(sys)
	want, err := NewFromSlices(4, 1, 1, core, cb, cc, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !mat.Equal(got.A, want.A) || !mat.Equal(got.B, want.B) || !mat.Equal(got.C, want.C) || !mat.Equal(got.D, want.D) {
		t.Fatalf("structuralCore = %v %v %v; want the order-4 core", got.A, got.B, got.C)
	}
	rp, err := AllMargin(sys)
	if err != nil {
		t.Fatal(err)
	}
	rc, err := AllMargin(want)
	if err != nil {
		t.Fatal(err)
	}
	if len(rp.GainCrossFreqs) != len(rc.GainCrossFreqs) {
		t.Fatalf("padded %v, core %v", rp.GainCrossFreqs, rc.GainCrossFreqs)
	}
	for i, w := range rc.GainCrossFreqs {
		if math.Abs(rp.GainCrossFreqs[i]-w) > 1e-9*w {
			t.Errorf("crossing %d: padded %.17g, core %.17g", i, rp.GainCrossFreqs[i], w)
		}
	}
}

func TestSquarefreeModPrime(t *testing.T) {
	ip := func(cs ...int64) ipoly {
		p := make(ipoly, len(cs))
		for i, c := range cs {
			p[i] = big.NewInt(c)
		}
		return p
	}
	if !squarefreeModPrime(ip(-2, 1, 1)) {
		t.Error("(x−1)(x+2) not proved squarefree")
	}
	if squarefreeModPrime(ip(2, -3, 0, 1)) {
		t.Error("(x−1)²(x+2) proved squarefree")
	}
}
