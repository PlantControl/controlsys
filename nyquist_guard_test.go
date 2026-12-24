package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestNyquistDiscreteNearUnitClusterInconclusiveRecount(t *testing.T) {
	// At z=1 det(zI−A)=2^-54. Of the six roots of (z-r)^6+g,
	// the pairs at angles ±π/6 and ±π/2 about r are outside. The
	// bilinear polynomial has zero degree-five coefficient exactly.
	const r = 1 - 0x1p-9
	const a = 1 + r
	const g = (1 - r) * a * a * a * a * a
	s := nyquistJordanLoop(t, r)
	s.C.Set(0, 5, g)
	v, err := s.Nyquist([]float64{.25}, 0)
	if v == nil || !errors.Is(err, ErrAccuracyUnverified) || v.RHPPoles != 0 || v.RHPZerosCL != 4 || v.Encirclements != 4 {
		t.Fatalf("inconclusive recount: got %+v, %v, want P=0 Z=4 with warning", v, err)
	}
}

func TestNyquistLargePoleDelayOverflow(t *testing.T) {
	s := nyquistLargePolePair(t, .25, .25)
	if err := s.SetInputDelay([]float64{0x1p1000}); err != nil {
		t.Fatal(err)
	}
	for _, sys := range nyquistDelayForms(t, s) {
		v, err := sys.Nyquist([]float64{0}, 0)
		if v != nil || !errors.Is(err, ErrDelayUnsupported) {
			t.Errorf("internal=%t: got %+v, %v, want unsupported delay", sys.HasInternalDelay(), v, err)
		}
	}
}

func TestNyquistDelayedDescriptorProperTransportGain(t *testing.T) {
	// The unscaled loop (.5+4/(s+1)) exp(-s) has two unstable
	// closed-loop roots. A gain of 1/8 bounds |L| by 9/16 in the RHP.
	for _, input := range []bool{true, false} {
		s := descriptorFromSlices(t, 2, 1, 1, []float64{-1, 4, 0, 1}, []float64{5, 1}, []float64{4, -.5}, []float64{0}, []float64{1, 0, 0, 0}, 0)
		if input {
			s.InputDelay = []float64{1}
		} else {
			s.OutputDelay = []float64{1}
		}
		lft := nyquistDelayForms(t, s)[1]
		if input {
			lft.LFT.D21.Set(0, 0, .125)
		} else {
			lft.LFT.D12.Set(0, 0, .125)
		}
		v, err := lft.Nyquist([]float64{.25}, 0)
		want := (.5 + 4/(1+.25i)) * cmplx.Exp(-.25i) / 8
		if err != nil || v == nil || v.RHPPoles != 0 || v.RHPZerosCL != 0 || v.Encirclements != 0 || len(v.Contour) != 1 || !(cmplx.Abs(v.Contour[0]-want) < 1e-12) {
			t.Errorf("input=%t: got %+v, %v, want P=Z=0 and H=%v", input, v, err, want)
		}
	}
}

func TestDelayTailBoundProductRangeRelay(t *testing.T) {
	// The relay product 2^-1075 rounds to zero, but the last
	// channel amplifies it to 2^-52. One subnormal ulp suffices.
	r := rationalTailBound{nd: 2, d: []float64{
		0, 0x1p1023, 0,
		0, 0, 0x1p-538,
		0x1p-537, 0, 0,
	}}
	if got := r.at(math.Inf(1)); !(0x1p-52 <= got && got <= 0x1p-50) {
		t.Fatalf("relay bound %g, want a finite upper bound near 2^-52", got)
	}
}

func TestNyquistDiscreteDelayScalarArc(t *testing.T) {
	for _, sign := range []float64{1, -1} {
		a := sign * (1 - 0x1p-16)
		s := nyquistLoop(t, []float64{a}, []float64{1}, []float64{sign}, 0, 1)
		if err := s.SetInternalDelay([]float64{1}, mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil),
			mat.NewDense(1, 1, []float64{.125}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil)); err != nil {
			t.Fatal(err)
		}
		// |1+sign/(z-a)| > .49 on the circle. The delayed path
		// contributes just 1/8, so it cannot change the winding.
		v, err := s.Nyquist([]float64{.25}, 0)
		if err != nil || v == nil || v.RHPPoles != 0 || v.RHPZerosCL != 0 || v.Encirclements != 0 {
			t.Fatalf("pole %g: got %+v, %v, want P=Z=0", a, v, err)
		}
	}
}

func TestNyquistDistantPoleKeepsUnitPair(t *testing.T) {
	s, c := math.Sincos(.5)
	// Feedback moves the conjugate pair to radius sqrt(1-c/4).
	sys := nyquistLoop(t, []float64{1e10, 0, 0, 0, c, -s, 0, s, c}, []float64{0, 1, 0}, []float64{0, .25, 0}, 0, 1)
	v, err := sys.Nyquist([]float64{.25}, 0)
	if v == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) || v.RHPPoles != 1 || v.RHPZerosCL != 1 || v.Encirclements != 0 {
		t.Fatalf("want P=Z=1 N=0, got %+v, %v", v, err)
	}
}
