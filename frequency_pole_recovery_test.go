package controlsys

import (
	"errors"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestPoleLimitFoldedDescriptorEstimate(t *testing.T) {
	n := exactPencilMaxStates + 1
	a, b, c, d, e := mat.NewDense(n, n, nil), mat.NewDense(n, 2, nil), mat.NewDense(1, n, nil), mat.NewDense(1, 2, nil), mat.NewDense(n, n, nil)
	a.Set(0, 1, 1)
	a.Set(1, 0, -1)
	b.Set(1, 0, 0x1p-60)
	c.Set(0, 0, 1)
	d.Set(0, 0, 0x1p385)
	for i := range n {
		e.Set(i, i, 2)
		if i > 0 {
			e.Set(i-1, i, .5)
		}
		if i >= 2 {
			a.Set(i, i, -1)
			b.Set(i, 1, 1)
			c.Set(0, i, 1)
		}
	}
	var x, y mat.Dense
	x.Mul(e, a)
	y.Mul(e, b)
	s, err := NewDescriptor(&x, &y, c, d, e, 0)
	if err != nil {
		t.Fatal(err)
	}
	r, err := s.EvalFr(1i)
	want := complex(float64(n-2), 0) / (1 + 1i)
	if err != nil && !errors.Is(err, ErrAccuracyUnverified) || len(r) != 1 || len(r[0]) != 2 || !cmplx.IsInf(r[0][0]) || r[0][1] != want {
		t.Errorf("folded estimate: %v, %v", r, err)
	}
}
