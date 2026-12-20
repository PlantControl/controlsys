package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestNyquistLargePoleBand(t *testing.T) {
	const h = 1.5e308
	poles := []complex128{complex(h, h), complex(h, -h)}
	for _, continuous := range []bool{true, false} {
		bd := classifyNyquistBoundary(poles, func() []float64 { return nil }, continuous, 1)
		want := math.Hypot(math.Cbrt(eps())*h, math.Cbrt(eps())*h)
		if !slices.Equal(bd.cluster, []int{-1, -1}) || !(math.Abs(bd.errCap/want-1) < 4*eps()) {
			t.Fatalf("continuous=%v clusters=%v errCap=%g, want [-1 -1] and %g", continuous, bd.cluster, bd.errCap, want)
		}
	}
	mixed := append(poles, 1e-5, 1e-9)
	bd := classifyNyquistBoundary(mixed, func() []float64 { return make([]float64, len(mixed)) }, true, 0)
	if !slices.Equal(bd.cluster, []int{-1, -1, -1, 0}) {
		t.Fatalf("absolute floor changed for small poles: %v", bd.cluster)
	}
}

func nyquistLargePolePair(t *testing.T, c1, c2 float64) *System {
	t.Helper()
	const h = 1.5e308
	sys, err := New(mat.NewDense(2, 2, []float64{h, -h, h, h}), mat.NewDense(2, 1, []float64{h, 0}), mat.NewDense(1, 2, []float64{c1, c2}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func TestNyquistLargePolePair(t *testing.T) {
	// x=s/h gives L=(3x−1)/(x²−2x+2). The closed-loop polynomial x²+x+1 is stable.
	const h = 1.5e308
	sys := nyquistLargePolePair(t, 3, 2)
	for _, omega := range [][]float64{nil, {0, h / 2, h}} {
		input := slices.Clone(omega)
		r, err := sys.Nyquist(omega, 0)
		if err != nil {
			t.Fatal(err)
		}
		if r.RHPPoles != 2 || r.Encirclements != -2 || r.RHPZerosCL != 0 {
			t.Fatalf("P=%d N=%d Z=%d, want 2 -2 0", r.RHPPoles, r.Encirclements, r.RHPZerosCL)
		}
		if len(r.Omega) == 0 || input != nil && (!slices.Equal(input, r.Omega) || !slices.Equal(input, omega)) {
			t.Fatalf("frequency grid changed: %v, want %v", r.Omega, input)
		}
		for i, w := range r.Omega {
			x := complex(0, w/h)
			want := (3*x - 1) / (x*x - 2*x + 2)
			if !isFinite(w) || i > 0 && w <= r.Omega[i-1] || !(cmplx.Abs(r.Contour[i]-want) < 1e-12) {
				t.Fatalf("ω=%g: got %v, want %v", w, r.Contour[i], want)
			}
		}
	}
	if sys.A.At(0, 0) != h || sys.B.At(0, 0) != h {
		t.Fatal("modified plant")
	}
}

func TestNyquistLargePoleDelay(t *testing.T) {
	// |.25x/(x²−2x+2)| <= 1/8 on the axis. The delay cannot change the winding.
	const h, tau = 1.5e308, 0x1p-1023
	sys := nyquistLargePolePair(t, .25, .25)
	if err := sys.SetInputDelay([]float64{tau}); err != nil {
		t.Fatal(err)
	}
	for _, s := range nyquistDelayForms(t, sys) {
		r, err := s.Nyquist([]float64{h}, 0)
		if err != nil {
			t.Fatal(err)
		}
		want := .25i / (1 - 2i) * cmplx.Exp(complex(0, -h*tau))
		if r.RHPPoles != 2 || r.Encirclements != 0 || r.RHPZerosCL != 2 || r.Omega[0] != h || !(cmplx.Abs(r.Contour[0]-want) < 1e-12) || sisoLoopDelay(s) != tau {
			t.Fatalf("internal=%v: got %+v, want P=Z=2, H=%v", s.HasInternalDelay(), r, want)
		}
	}
}

func TestNyquistLargePoleScalingLoss(t *testing.T) {
	for _, data := range []bool{true, false} {
		sys := nyquistLargePolePair(t, 3, 2)
		w := math.SmallestNonzeroFloat64
		if data {
			sys.B.Set(1, 0, w)
			w = 0
		}
		r, err := sys.Nyquist([]float64{w}, 0)
		if r == nil || !errors.Is(err, ErrAccuracyUnverified) || r.Omega[0] != w || r.RHPPoles != 2 || r.RHPZerosCL != 0 {
			t.Fatalf("tiny data=%v: got %+v, %v", data, r, err)
		}
	}
}

func TestNyquistLargePoleContourLimit(t *testing.T) {
	// The real pole fits, but a 1000-fold extension of the axis does not.
	const h = 1e306
	sys, err := NewFromSlices(1, 1, 1, []float64{h}, []float64{h}, []float64{2}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	r, err := sys.Nyquist([]float64{h}, 0)
	if err != nil || r.RHPPoles != 1 || r.Encirclements != -1 || r.RHPZerosCL != 0 {
		t.Fatalf("2h/(s−h): got %+v, %v", r, err)
	}
	// The gain still exceeds one when the scaled contour ends.
	r, err = nyquistLargePolePair(t, 1e6, 1e6).Nyquist([]float64{h}, 0)
	if r == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("unresolved tail: got %+v, %v", r, err)
	}
}

func TestNyquistDelayedDescriptorTransportGain(t *testing.T) {
	for _, input := range []bool{true, false} {
		base := nyquistDelayedPower(t, 1, .5, 0, 0, 0, 1)
		if !input {
			base.InputDelay = nil
			base.OutputDelay = []float64{1}
		}
		lft := nyquistDelayForms(t, base)[1]
		for _, gain := range []float64{2, -.125, 0x1p-600} {
			if input {
				lft.LFT.D21.Set(0, 0, gain)
			} else {
				lft.LFT.D12.Set(0, 0, gain)
			}
			if r, err := lft.Nyquist([]float64{.25}, 0); r != nil || !errors.Is(err, ErrDelayUnsupported) {
				t.Fatalf("input=%t, gain=%g: got %v, %v", input, gain, r, err)
			}
		}
	}
}

func TestNyquistTinyTransportDelay(t *testing.T) {
	for _, tau := range []float64{1e-307, math.SmallestNonzeroFloat64} {
		for _, test := range []struct {
			s *System
			p int
		}{
			{nyquistLargePolePair(t, .25, .25), 2},
			{nyquistLoop(t, []float64{-1}, []float64{1}, []float64{.25}, 0, 0), 0},
		} {
			if err := test.s.SetInputDelay([]float64{tau}); err != nil {
				t.Fatal(err)
			}
			for _, s := range nyquistDelayForms(t, test.s) {
				r, err := s.Nyquist([]float64{0}, 0)
				if err != nil || r.RHPPoles != test.p || r.RHPZerosCL != test.p || r.Encirclements != 0 {
					t.Fatalf("delay=%g, internal=%t, P=%d: got %v, %v", tau, s.HasInternalDelay(), test.p, r, err)
				}
			}
		}
	}
}
