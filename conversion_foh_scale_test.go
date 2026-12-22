package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestFOHInputScale(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{-1, 1, 0, -2})
	p, q := math.Exp(-1), math.Exp(-2)
	f, g := (1-p)-(1-q)/2, p-(1+q)/4
	for _, h := range []float64{1, -0x1p40, 0x1p80, 0x1p800} {
		src := mat.NewDense(2, 3, []float64{9, 0, 7, 9, h, 7})
		b := src.Slice(0, 2, 1, 2).(*mat.Dense)
		ad, g0, g1 := fohInputIntegrals(a, b, 1)
		for _, tc := range []struct {
			name      string
			got, want float64
		}{
			{"transition", ad.At(0, 1), p - q},
			{"first integral", g0.At(0, 0) / h, f},
			{"second integral", g1.At(0, 0) / h, g},
		} {
			if !(math.Abs(tc.got-tc.want) < 2e-14) {
				t.Errorf("h=%g %s: got %.16g, want %.16g", h, tc.name, tc.got, tc.want)
			}
		}
		sys := mustNew(t, a, b, mat.NewDense(1, 2, []float64{1 / h, 0}), mat.NewDense(1, 1, nil), 0)
		out, initial, err := sys.C2DMap(1, C2DOptions{Method: C2DMethodFOH})
		if err != nil || out == nil || initial == nil {
			t.Fatalf("h=%g: initial map: %v", h, err)
		}
		// Starting at rest with u(t)=1+t, the output after one period
		// includes both integrals and the shift in the initial state.
		var x, y mat.VecDense
		x.MulVec(initial, mat.NewVecDense(3, []float64{0, 0, 1}))
		y.MulVec(out.C, &x)
		if got := y.AtVec(0) + out.D.At(0, 0); !(math.Abs(got) < 2e-14) {
			t.Errorf("h=%g: initial output %g", h, got)
		}
		x.MulVec(out.A, &x)
		x.AddVec(&x, out.B.ColView(0))
		y.MulVec(out.C, &x)
		if got := y.AtVec(0) + 2*out.D.At(0, 0); !(math.Abs(got-(f+g)) < 4e-14) {
			t.Errorf("h=%g: ramp output %g, want %g", h, got, f+g)
		}
	}
}

func TestFOHInputExponentSpan(t *testing.T) {
	for _, dt := range []float64{1, 16} {
		const hi = 0x1p800
		const lo = -0x1p-800
		a := mat.NewDense(2, 2, []float64{-1, 0, 0, -2})
		b := mat.NewDense(2, 1, []float64{hi, lo})
		_, g0, g1 := fohInputIntegrals(a, b, dt)
		for i, h := range []float64{hi, lo} {
			rate := float64(i + 1)
			f := -math.Expm1(-rate*dt) / rate
			g := (1 - f/dt) / rate
			if x, y := g0.At(i, 0)/h, g1.At(i, 0)/h; !(math.Abs(x-f) < 2e-14 && math.Abs(y-g) < 2e-14) {
				t.Errorf("dt=%g row %d: integrals %g %g, want %g %g", dt, i, x, y, f, g)
			}
		}
	}
}

func TestFOHInputProductOverflow(t *testing.T) {
	const h = 0x1p1023
	a := mat.NewDense(1, 1, []float64{-2})
	b := mat.NewDense(1, 1, []float64{h})
	ad, g0, g1 := fohInputIntegrals(a, b, 4)
	e := math.Exp(-8)
	if !(math.Abs(ad.At(0, 0)-e) < 1e-16 && math.Abs(g0.At(0, 0)/h-(1-e)/2) < 1e-14 && math.Abs(g1.At(0, 0)/h-(7+e)/16) < 1e-14) {
		t.Fatalf("transition %g, integrals %g %g", ad.At(0, 0), g0.At(0, 0), g1.At(0, 0))
	}
}
