package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestInitialGradedRowEquivalence(t *testing.T) {
	for _, e := range []int{460, 644, 900} {
		s := math.Ldexp(1, e)
		sys, err := New(mat.NewDense(2, 2, []float64{-s, s / 4, 0, -s * 0x1p52}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(1, 2, []float64{1, 1}), mat.NewDense(1, 1, nil), 0)
		if err != nil {
			t.Fatal(err)
		}
		x0 := mat.NewVecDense(2, []float64{1, 1})
		resp, err := Initial(sys, x0, 2/s)
		if err != nil || resp == nil {
			t.Errorf("2^%d: Initial: %v", e, err)
			continue
		}
		if len(resp.T) < 2 || resp.T[len(resp.T)-1] != 2/s {
			t.Fatalf("2^%d: bad grid", e)
		}
		for k, sec := range resp.T {
			slow, fast := math.Exp(-s*sec), math.Exp(-s*sec*0x1p52)
			want := slow + fast + (slow-fast)/(4*(0x1p52-1))
			if got := resp.Y.At(0, k); !(math.Abs(got-want) <= 2e-10) {
				t.Errorf("2^%d: at %g got %g, want %g", e, sec, got, want)
				break
			}
		}
	}
}
