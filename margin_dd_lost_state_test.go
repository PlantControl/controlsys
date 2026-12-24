package controlsys

import (
	"testing"
)

func TestMarginDDZeroState(t *testing.T) {
	for _, b := range [][]float64{{1, 1}, {0, 1}} {
		sys, err := NewFromSlices(2, 1, 1, []float64{-1, -b[0], 0, -1}, b, []float64{0x1p500, 1}, []float64{0}, 0)
		if err != nil {
			t.Fatal(err)
		}
		h, ok := ddSISOResponse(sys, pointAt(0))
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
	h, ok := ddSISOResponse(sys, frequencyPoint{p: 1i, q: 1i})
	if !ok || h != 1 {
		t.Errorf("got %v, %v want 1", h, ok)
	}
}
