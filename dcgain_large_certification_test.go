package controlsys

import (
	"errors"
	"math"
	"testing"
)

func TestDCGainLargeOrderOverflowCancellation(t *testing.T) {
	const n = exactDetMaxOrder + 1
	a, b, c := make([]float64, n*n), make([]float64, n), make([]float64, n)
	for i := range n {
		a[i*n+i] = .5
	}
	b[0], b[1] = math.MaxFloat64, math.MaxFloat64
	c[0], c[1] = 1, -1
	s := dcGainCertTestSystem(t, n, 1, 1, a, b, c, []float64{3}, 1)
	g, err := s.DCGain()
	if err != nil || g == nil || g.At(0, 0) != 3 {
		t.Fatalf("cancelled overflow: gain %v err %v", g, err)
	}
	s.C.Set(0, 1, 1)
	if g, err = s.DCGain(); g != nil || !errors.Is(err, ErrOverflow) {
		t.Errorf("true overflow: got %v, %v", g, err)
	}
	s.C.Set(0, 1, -1)
	s.B.Set(2, 0, math.SmallestNonzeroFloat64)
	if g, err = s.DCGain(); g != nil || !errors.Is(err, ErrOverflow) {
		t.Errorf("beyond budget: got %v, %v", g, err)
	}
}

func TestDCGainLargeTransferOverflow(t *testing.T) {
	const n = exactDetMaxOrder + 1
	const h = 0x1p100
	a, b, c := make([]float64, n*n), make([]float64, n), make([]float64, n)
	for i := range n {
		a[i*n+i] = -h
		if i > 0 {
			a[i*n+i-1] = h
		}
	}
	b[0], c[n-1] = 1, 1
	sys := dcGainCertTestSystem(t, n, 1, 1, a, b, c, []float64{0}, 0)
	if _, err := sys.rationalTransferFunction(nil); !errors.Is(err, ErrOverflow) {
		t.Fatalf("expected coefficient overflow, got %v", err)
	}
	g, err := sys.dcGainPastBlockLaurent(sys, nil, nil)
	if err != nil || g == nil || g.At(0, 0) != 1/h {
		t.Fatalf("regular gain %v, %v", g, err)
	}
}
