package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestBelowRangeDiscretePoint(t *testing.T) {
	// G(z) = ((z-1)² + 2⁻⁵²)/z² vanishes at the rounded z, off the unit circle.
	const u = 0x1p-27
	pt := frequencyPoint{p: complex(1, u), q: complex(-1, u)}
	z := pt.value()
	if z != complex(1, 2*u) {
		t.Fatalf("rounded z=%v", z)
	}
	sys, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{0, 2, 0, 1}),
		mat.NewDense(2, 1, []float64{0, 2}),
		mat.NewDense(1, 2, []float64{1 + 4*u*u, -2}),
		mat.NewDense(1, 1, []float64{1}),
		mat.NewDense(2, 2, []float64{2, 0, 1, 2}), 1)
	if err != nil {
		t.Fatal(err)
	}
	var exact, rounded, singular tinyResponseProof
	if !rounded.matches(sys, pointAt(z), 0, 0, 0) || exact.matches(sys, pt, 0, 0, 0) || singular.matches(sys, pointAt(0), 0, 0, 0) {
		t.Fatal("zero is only exact for the rounded point")
	}
}

func TestBelowRangeStridedPencil(t *testing.T) {
	block := func(a, b, c, d float64) *mat.Dense {
		return mat.NewDense(2, 3, []float64{a, b, 5, c, d, 7}).Slice(0, 2, 0, 2).(*mat.Dense)
	}
	const k = 0x1p-1060
	e := block(2, 0, 1, 2)
	sys := &System{A: block(0, 2, 0, 1), B: e, C: block(k, -k, 0, k), D: block(0, k, k, 0), E: e, Dt: 1}
	// E⁻¹A has one superdiagonal 1, E⁻¹B=I. At z=i the resolvent is [-i,-1;0,-i].
	const r = math.Sqrt2 / 2
	pt := frequencyPoint{p: complex(r, r), q: complex(-r, r)}
	var proof tinyResponseProof
	for n, w := range []complex128{-k * 1i, k * 1i, k, -k * 1i} {
		i, j := n/2, n%2
		if !proof.matches(sys, pt, i, j, w) || proof.matches(sys, pt, i, j, w+0x1p-1074) {
			t.Errorf("entry %d,%d: want exactly %v", i, j, w)
		}
	}
}
