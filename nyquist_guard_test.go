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

func TestNyquistExactIndentOpenBand(t *testing.T) {
	// The indentation at the nearly marginal stable pole stops at
	// one quarter of the positive pole. Clearing that displacement
	// alone cannot justify removing the warning near the open band.
	for _, a := range []float64{0x1p-17, .25} {
		s := nyquistLoop(t, []float64{a, 0, 0, -0x1p-40}, []float64{1, 0}, []float64{1, 0}, 0, 0)
		poles := []complex128{complex(a, 0), -0x1p-40}
		bd := classifyNyquistBoundary(poles, func() []float64 { return nil }, true, 0)
		p, z, clear, ok := nyquistExplicitProof(s, poles, bd, 1, 0, true)
		if !ok || p != 1 || z != 0 || clear != (a == .25) {
			t.Errorf("pole %g: P=%d Z=%d clear=%t ok=%t", a, p, z, clear, ok)
		}
	}
}

func TestNyquistExactIndentOrderBudget(t *testing.T) {
	for _, n := range []int{10, 11} {
		a, b := make([]float64, n*n), make([]float64, n)
		for i := range n {
			a[i*n+i] = -1
		}
		b[0] = 1
		s := nyquistLoop(t, a, b, b, 0, 0)
		p, z, clear, ok := nyquistExplicitProof(s, nil, nyquistBoundary{continuous: true}, 0, 0, true)
		if ok != (n == 10) || clear != ok || p != 0 || z != 0 {
			t.Errorf("order %d: P=%d Z=%d clear=%t ok=%t", n, p, z, clear, ok)
		}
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
	const h = 1. / 64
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
		p, err := newNyquistPath(s)
		if err != nil || p.dynamicChord == nil {
			t.Fatalf("pole %g: missing chord bound, %v", a, err)
		}
		loop := func(w float64) complex128 {
			z := cmplx.Rect(1, w)
			return complex(sign, 0)/(z-complex(a, 0)) + .125/z
		}
		near, far := 0., math.Pi-h
		if a < 0 {
			near, far = far, near
		}
		miss := cmplx.Abs(2*loop(near+h/2) - loop(near) - loop(near+h))
		if got := p.dynamicChord.twiceError(near, near+h, p.tau); !(got >= miss) {
			t.Errorf("pole %g: twice midpoint error %g exceeds bound %g", a, miss, got)
		}
		if got := p.dynamicChord.twiceError(far, far+h, p.tau); !(got <= h*h) {
			t.Errorf("pole %g: bound %g on opposite arc, want at most %g", a, got, h*h)
		}
	}
}

func TestNyquistLocalBoundaryClusters(t *testing.T) {
	for _, continuous := range []bool{false, true} {
		value := func(w float64) complex128 {
			if continuous {
				return complex(0, w)
			}
			return cmplx.Rect(1, w)
		}
		for _, large := range []float64{1e5, 1e10, math.MaxFloat64} {
			poles := []complex128{value(-.5), value(.5), complex(large, 0), value(1.25), value(-1.25)}
			for _, errs := range [][]float64{nil, make([]float64, len(poles))} {
				bd := classifyNyquistBoundary(poles, func() []float64 { return errs }, continuous, 1)
				if len(bd.clusters) != 2 || bd.cluster[2] != -1 {
					t.Errorf("continuous=%t large=%g: got %v, want two boundary clusters", continuous, large, bd.cluster)
					continue
				}
				for _, i := range []int{0, 1, 3, 4} {
					target := .5
					if i > 2 {
						target = 1.25
					}
					if j := bd.cluster[i]; j < 0 || math.Abs(bd.clusters[j].w0-target) > 1e-14 {
						t.Errorf("continuous=%t large=%g: pole %d in %v, want center %g", continuous, large, i, bd.clusters, target)
					}
				}
			}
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

func TestNyquistLocalClusterUnits(t *testing.T) {
	for _, dt := range []float64{.01, 1, 100} {
		u := cmplx.Rect(1, math.Pi-.1)
		poles := []complex128{1e10, u, cmplx.Conj(u), -1}
		bd := classifyNyquistBoundary(poles, func() []float64 { return nil }, false, dt)
		if len(bd.clusters) != 2 || math.Abs(bd.clusters[0].w0*dt-(math.Pi-.1)) > 1e-14 || math.Abs(bd.clusters[1].w0*dt-math.Pi) > 1e-14 {
			t.Errorf("dt=%g: got %v, want separate indentations near and at pi", dt, bd.clusters)
		}
	}
	for _, pair := range [][]complex128{{1e8i, 1.00001e8i}, {1.00001e8i, 1e8i}} {
		bd := classifyNyquistBoundary(pair, func() []float64 { return nil }, true, 0)
		if len(bd.clusters) != 1 {
			t.Errorf("pair %v: got %v, want one indentation", pair, bd.clusters)
		}
	}
}
