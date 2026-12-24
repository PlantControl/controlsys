package controlsys

import (
	"math"
	"math/cmplx"
	"testing"
)

func TestMarginDDLostState(t *testing.T) {
	for _, tc := range []struct {
		name    string
		a, b, c []float64
		want    float64
	}{
		{"direct", []float64{-0x1p600, 1, 0, -3}, []float64{0x1p-600, 0}, []float64{0x1p500, 1}, 0x1p-700},
		{"indirect", []float64{-1, 0x1p600, 0, -0x1p600}, []float64{0, 0x1p-600}, []float64{0x1p500, 0}, 0x1p-100},
		{"subnormal", []float64{-1, 1, 0, -3}, []float64{math.SmallestNonzeroFloat64, 0}, []float64{0x1p500, 0}, 0x1p-574},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sys, err := NewFromSlices(2, 1, 1, tc.a, tc.b, tc.c, []float64{0}, 0)
			if err != nil {
				t.Fatal(err)
			}
			pt := pointAt(0)
			check := func(label string, h complex128, ok bool) {
				t.Helper()
				if !ok || !(cmplx.Abs(h-complex(tc.want, 0)) <= 8*machineEps*tc.want) {
					t.Errorf("%s got %v ok %t want %g", label, h, ok, tc.want)
				}
			}
			for _, noise := range []bool{false, true} {
				h, _, _, ok := ddSISOSolve(sys, pt, noise)
				check("ddSISOSolve", h, ok)
			}
			e, err := newSISOEval(sys)
			if err != nil {
				t.Fatal(err)
			}
			e.exact, e.exactFallback = true, true
			h, ok := e.exactAt(pt)
			check("exactAt", h, ok)
			h = e.at(0)
			check("at", h, e.err == nil)
		})
	}
}

func TestMarginDDZeroState(t *testing.T) {
	for _, b := range [][]float64{{1, 1}, {0, 1}} {
		sys, err := NewFromSlices(2, 1, 1, []float64{-1, -b[0], 0, -1}, b, []float64{0x1p500, 1}, []float64{0}, 0)
		if err != nil {
			t.Fatal(err)
		}
		h, _, _, ok := ddSISOSolve(sys, pointAt(0), true)
		if !ok || h != 1 {
			t.Errorf("B %v got %v, %v want 1", b, h, ok)
		}
	}
}

func TestMarginDDNyquistCancellation(t *testing.T) {
	sys, err := NewFromSlices(2, 1, 1, []float64{-4, -1, 0, -2}, []float64{1, 1}, []float64{0x1p500, 1}, []float64{0}, 1)
	if err != nil {
		t.Fatal(err)
	}
	h, _, _, ok := ddSISOSolve(sys, frequencyPoint{p: 1i, q: 1i}, true)
	if !ok || h != 1 {
		t.Errorf("got %v, %v want 1", h, ok)
	}
}

func TestMarginDDLostStateUnbalanced(t *testing.T) {
	sys, err := NewFromSlices(2, 1, 1, []float64{-0x1p600, 0, 0, -1}, []float64{0x1p-600, 1}, []float64{0x1p500, 0}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	h, _, _, ok := ddSISOSolve(sys, pointAt(0), true)
	if ok && h != 0x1p-700 {
		t.Errorf("accepted %v want 2^-700", h)
	}
	e, err := newSISOEval(sys)
	if err != nil {
		t.Fatal(err)
	}
	e.exact, e.exactFallback = true, true
	if h = e.at(0); e.err == nil && h != 0x1p-700 {
		t.Errorf("at returned %v want 2^-700", h)
	}
}
