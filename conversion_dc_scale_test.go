package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestC2DSlowTustinWeight(t *testing.T) {
	tf := &TransferFunc{Num: [][][]float64{{{0.1}}}, Den: [][]float64{{1, 0.001}}}
	x, err := tf.StateSpace()
	if err != nil {
		t.Fatal(err)
	}
	opts := C2DOptions{Method: C2DMethodTustin}
	d, err := x.Sys.C2D(0.1, opts)
	if err != nil {
		t.Fatal(err)
	}
	dm, g, err := x.Sys.C2DMap(0.1, opts)
	if err != nil || g == nil {
		t.Fatalf("C2DMap: map %v, error %v", g, err)
	}
	for _, y := range []*System{d, dm} {
		if pole := y.A.At(0, 0); pole != 19999.0/20001 {
			t.Errorf("Tustin pole %.17g, want 19999/20001", pole)
		}
		gain, err := y.DCGain()
		if err != nil || !(math.Abs(gain.At(0, 0)-100) <= 1e-10) {
			t.Errorf("DC gain %v, error %v", gain, err)
		}
	}
}

func TestZOHTransitionEmptyIO(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{0, 0x1p-1000, 0, 0})
	for _, s := range []*System{
		{A: a, C: mat.NewDense(1, 2, []float64{1, 0})},
		{A: a, B: mat.NewDense(2, 1, []float64{0, 1})},
	} {
		_, m, p := s.Dims()
		d, err := s.C2D(1, C2DOptions{})
		if d == nil || err != nil {
			t.Fatalf("%dx%d: %v", p, m, err)
		}
		if got := d.A.At(0, 1); got != 0x1p-1000 {
			t.Errorf("%dx%d: coupling %g", p, m, got)
		}
	}
}

func TestZOHLongChain(t *testing.T) {
	for _, e := range []int{-300, -8, 0, 10, 70, 900} {
		a, b, c := mat.NewDense(7, 7, nil), mat.NewDense(7, 1, nil), mat.NewDense(1, 7, nil)
		for i := range 6 {
			a.Set(i, i+1, 0x1p-8)
		}
		b.Set(6, 0, math.Ldexp(1, e))
		c.Set(0, 0, math.Ldexp(1, 48-e))
		s := mustNew(t, a, b, c, mat.NewDense(1, 1, nil), 0)
		out, err := s.C2D(1, C2DOptions{})
		if err != nil || out == nil {
			t.Fatalf("2^%d: %v", e, err)
		}
		if y := out.B.At(0, 0) * c.At(0, 0); !(math.Abs(y*5040-1) < 1e-13) {
			t.Errorf("2^%d: C·Γ=%g, want 1/5040", e, y)
		}
	}
}
