package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func mixedHoldExample(t *testing.T) *System {
	t.Helper()
	a := mat.NewDense(2, 2, []float64{0, .25, 0, -1})
	b := mat.NewDense(2, 2, []float64{1, -.5, 0, 1})
	c := mat.NewDense(2, 2, []float64{1, 0, 0, 1})
	d := mat.NewDense(2, 2, []float64{0, 0, 0, .25})
	e := mat.NewDense(2, 2, []float64{2, .125, 0, 2})
	s, err := NewDescriptor(a, b, c, d, e, 0)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestC2DMixedFiniteChannels(t *testing.T) {
	for _, descriptor := range []bool{true, false} {
		src := mixedHoldExample(t)
		if !descriptor {
			src.E = nil
		}
		g, err := src.DCGain()
		if err != nil || !math.IsInf(g.At(0, 0), 1) || !math.IsInf(g.At(0, 1), -1) || g.At(1, 0) != 0 || g.At(1, 1) != 1.25 {
			t.Fatalf("source DC gain %v, %v", g, err)
		}
		for _, m := range []C2DMethod{C2DMethodZOH, C2DMethodFOH, C2DMethodTustin} {
			opts := C2DOptions{Method: m}
			for _, dt := range []float64{1, 0x1p-56} {
				out, err := src.C2D(dt, opts)
				mapped, G, mapErr := src.C2DMap(dt, opts)
				for _, r := range []struct {
					q   *System
					err error
				}{{out, err}, {mapped, mapErr}} {
					if r.q == nil || G == nil || dt == 1 && r.err != nil || dt != 1 && !errors.Is(r.err, ErrAccuracyUnverified) {
						t.Errorf("descriptor=%v %s dt=%g model=%t map=%t err=%v", descriptor, m, dt, r.q != nil, G != nil, r.err)
						continue
					}
					h := r.q
					if dt == 1 {
						a, b, c, d := h.A.At(1, 1), h.B.At(1, 1), h.C.At(1, 1), h.D.At(1, 1)
						if v := d + c*b/(1-a); !(math.Abs(v-1.25) <= 4*7*0x1p-52*2.25) {
							t.Errorf("%s: gain %g, want 1.25", m, v)
						}
					} else if h.A.At(1, 1) != 1 || h.B.At(1, 1) == 0 || h.C.At(1, 1) == 0 {
						t.Errorf("%s: expected an extra DC pole", m)
					}
				}
				if out != nil && mapped != nil && (!mat.Equal(out.A, mapped.A) || !mat.Equal(out.B, mapped.B) || !mat.Equal(out.C, mapped.C) || !mat.Equal(out.D, mapped.D)) {
					t.Errorf("C2DMap and C2D differ for descriptor=%v %s dt=%g", descriptor, m, dt)
				}
			}
		}
	}
}

func TestMixedDCFloor(t *testing.T) {
	sys := mixedHoldExample(t)
	g := newC2DGate(sys)
	q := &System{
		Dt: 1,
		A:  mat.NewDense(2, 2, []float64{1, .25, 0, .5}),
		B:  mat.NewDense(2, 2, []float64{1, -.5, 0, .5}),
		C:  mat.NewDense(2, 2, []float64{1, 0, 0, 1}),
		D:  mat.NewDense(2, 2, []float64{0, 0, 0, .25}),
	}
	for _, gap := range []float64{0, 63 * 0x1p-52, 64 * 0x1p-52} {
		q.D.Set(1, 1, .25+gap)
		if err := g.check(q); (err == nil) != (gap <= 63*0x1p-52) {
			t.Errorf("gap = %g, want cutoff at 63 epsilon, got %v", gap, err)
		}
	}
	q.D.Set(1, 1, .25)
	q.D.Set(1, 0, math.SmallestNonzeroFloat64)
	if g.check(q) == nil {
		t.Fatal("zero floor allowed a nonzero entry")
	}
	q.D.Set(1, 0, 0)
	q.C.Set(1, 0, math.SmallestNonzeroFloat64)
	if g.check(q) == nil {
		t.Fatal("accepted a pole in a finite entry")
	}
	q.C.Set(1, 0, 0)
	if err := g.check(q); err != nil {
		t.Fatal(err)
	}
	g.refused = ErrSchurFailed
	if g.check(q) == nil {
		t.Fatal("lost failed split warning")
	}
	if newHoldGate(sys).check(q) == nil {
		t.Fatal("mixed conversion policy applied to a time-response check")
	}
}
