package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// TestZPKModelZeroRowsStayNil: a zero by exact cancellation and a zero
// channel beside a live one keep their nil: their terms, or the point's
// scale, are normal.
func TestZPKModelZeroRowsStayNil(t *testing.T) {
	cases := []struct {
		name       string
		n, m       int
		a, b, c, d []float64
		dt         float64
	}{
		{"cancel", 4, 1, []float64{-1, 2, 0, 0, -3, -4, 0, 0, 0, 0, -1, 2, 0, 0, -3, -4}, []float64{1, 2, 1, 2}, []float64{1, 3, -1, -3}, []float64{0}, 0},
		{"cancel-discrete", 4, 1, []float64{0.5, 0.2, 0, 0, -0.3, 0.4, 0, 0, 0, 0, 0.5, 0.2, 0, 0, -0.3, 0.4}, []float64{1, 2, 1, 2}, []float64{1, 3, -1, -3}, []float64{0}, 0.1},
		{"zero-channel", 2, 2, []float64{-1, 2, -3, -4}, []float64{1, 0, 2, 0}, []float64{1, 3}, []float64{0, 0}, 0},
	}
	for _, c := range cases {
		sys, err := New(mat.NewDense(c.n, c.n, c.a), mat.NewDense(c.n, c.m, c.b), mat.NewDense(1, c.n, c.c), mat.NewDense(1, c.m, c.d), c.dt)
		if err != nil {
			t.Fatal(err)
		}
		if res, err := sys.ZPKModel(nil); res == nil || err != nil {
			t.Errorf("%s: result %v, err %v; want nil", c.name, res != nil, err)
		}
	}
}
