package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestDCGainInternalDelayActiveStates(t *testing.T) {
	n := exactDetMaxOrder + 1
	for _, dt := range []float64{0, .25} {
		for _, sign := range []float64{-1, 1} {
			h := math.Ldexp(1, -538)
			s := tinyDrive(t, dt, h, sign, 2)
			pole := s.A.At(0, 0)
			s.A = mat.NewDense(n, n, nil)
			s.B = mat.NewDense(n, 1, nil)
			s.C = mat.NewDense(1, n, nil)
			for i := 0; i < n-1; i++ {
				s.A.Set(i, i, -1)
			}
			s.A.Set(n-1, n-1, pole)
			s.C.Set(0, n-1, 1)
			s.LFT.B2 = mat.NewDense(n, 2, nil)
			s.LFT.B2.Set(n-1, 1, sign*h)
			s.LFT.C2 = mat.NewDense(2, n, nil)
			// Only the last state and the two delays contribute. Their
			// closed transfer is 1 + sign·2⁻¹⁰⁷⁶/(s-pole).
			g, err := s.DCGain()
			if err != nil || g == nil || !math.IsInf(g.At(0, 0), int(sign)) {
				t.Errorf("dt=%g sign=%g: pole %v, %v", dt, sign, g, err)
			}
			// Feed state zero back through the same delay. At DC the
			// zero of the drive cancels the pole. Its slope contributes
			// sign/(1+pole) to the regular part.
			s.LFT.B2.Set(n-1, 1, sign/h)
			s.B.Set(0, 0, -h*(1+pole))
			s.LFT.C2.Set(1, 0, 1)
			g, err = s.DCGain()
			if err != nil || g == nil || g.At(0, 0) != 1+sign/(1+pole) {
				t.Errorf("dt=%g sign=%g: cancellation %v, %v", dt, sign, g, err)
			}
		}
	}
}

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
