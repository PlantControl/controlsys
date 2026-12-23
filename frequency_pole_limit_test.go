package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestPoleLimitOrdersAndFeedthrough(t *testing.T) {
	// The two dynamic entries have different pole orders. The second
	// has a tiny residue even compared with its own feedthrough.
	s := poleSys(t, 4, 3, 1, []float64{0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 1, 1, 0, -1, 0}, []float64{0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0x1p-300, 0}, []float64{0, 0, 1, 0}, []float64{0, 0x1p385, .25}, .125)
	pt := frequencyPoint{p: complex(math.Sqrt(.5), math.Sqrt(.5))}
	pt.q = -cmplx.Conj(pt.p)
	for _, at := range []frequencyPoint{pointAt(1i), pt} {
		h, e := newFrequencyEvaluator(s).evalPoint(at, true)
		if e != nil || len(h) != 1 || !cmplx.IsInf(h[0][0]) || !cmplx.IsInf(h[0][1]) || h[0][2] != .25 {
			t.Errorf("at %v: %v, %v", at, h, e)
		}
	}
}

func TestPoleLimitMixedScaleBlocks(t *testing.T) {
	for _, n := range []int{3, 25} {
		a, b, c := mat.NewDense(n, n, nil), mat.NewDense(n, 3, nil), mat.NewDense(1, n, nil)
		a.Set(0, 1, 1)
		a.Set(1, 0, -1)
		b.Set(1, 0, 1)
		b.Set(1, 1, 0x1p-900)
		c.Set(0, 0, 1)
		for i := 2; i < n; i++ {
			a.Set(i, i, -1)
			b.Set(i, 1, 1)
			b.Set(i, 2, 1)
			c.Set(0, i, 1)
		}
		s, e := New(a, b, c, mat.NewDense(1, 3, nil), 0)
		if e != nil {
			t.Fatal(e)
		}
		h, e := s.EvalFr(1i)
		want := complex(float64(n-2), 0) / (1 + 1i)
		if e != nil || len(h) != 1 || !cmplx.IsInf(h[0][0]) || !cmplx.IsInf(h[0][1]) || h[0][2] != want {
			t.Errorf("n=%d: %v, %v", n, h, e)
		}
	}
}

func TestPoleLimitUnresolvedKeepsEstimate(t *testing.T) {
	n := exactPencilMaxStates + 1
	a, b, c := mat.NewDense(n, n, nil), mat.NewDense(n, 2, nil), mat.NewDense(1, n, nil)
	a.Set(0, 1, 1)
	a.Set(1, 0, -1)
	b.Set(1, 0, 1)
	b.Set(1, 1, 0x1p-60)
	for i := 2; i < n; i++ {
		a.Set(i, i, -1)
		a.Set(i, i-1, 1)
	}
	c.Set(0, n-1, 1)
	s, e := New(a, b, c, mat.NewDense(1, 2, nil), 0)
	if e != nil {
		t.Fatal(e)
	}
	h, e := s.EvalFr(1i)
	if len(h) != 1 || len(h[0]) != 2 || !cmplx.IsInf(h[0][0]) ||
		(e == nil && !cmplx.IsInf(h[0][1]) || e != nil && !errors.Is(e, ErrAccuracyUnverified)) {
		t.Errorf("mixed orders: %v, %v", h, e)
	}
}
