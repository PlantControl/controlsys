package controlsys

import (
	"errors"
	"math/cmplx"
	"testing"
)

// A = I and E the nilpotent shift give (xE−A)⁻¹B = −[x^k, …, x, 1]ᵀ.
func nyquistDelayedPower(t *testing.T, k int, g, h, d, dt, delay float64) *System {
	t.Helper()
	n := k + 1
	a, e := make([]float64, n*n), make([]float64, n*n)
	b, c := make([]float64, n), make([]float64, n)
	for i := range n {
		a[i*n+i] = 1
		if i > 0 {
			e[(i-1)*n+i] = 1
		}
	}
	b[k], c[0] = 1, -g
	c[k] += d - h
	sys := descriptorFromSlices(t, n, 1, 1, a, b, c, []float64{d}, e, dt)
	if err := sys.SetInputDelay([]float64{delay}); err != nil {
		t.Fatal(err)
	}
	return sys
}

func nyquistDelayForms(t *testing.T, sys *System) []*System {
	t.Helper()
	lft, err := sys.PullDelaysToLFT()
	if err != nil {
		t.Fatal(err)
	}
	return []*System{sys, lft}
}

func TestNyquistDelayedDescriptorDiscrete(t *testing.T) {
	// 1 + g z^(k−d) has |k−d| zeros of modulus g^(−1/(k−d)) for k != d.
	for _, tc := range []struct {
		k, d int
		g    float64
		want int
	}{
		{2, 1, .5, 1},
		{3, 1, .5, 2},
		{2, 1, 2, 0},
		{2, 2, .5, 0},
		{2, 4, 2, 2},
		{0, 2, 2, 2},
	} {
		sys := nyquistDelayedPower(t, tc.k, tc.g, 0, 0, 1, float64(tc.d))
		for _, s := range nyquistDelayForms(t, sys) {
			omega := []float64{.25, .5}
			r, err := s.Nyquist(omega, 0)
			if err != nil || r.RHPZerosCL != tc.want || r.Encirclements != tc.want || r.RHPPoles != 0 {
				t.Fatalf("%+v internal=%v: got %+v, %v", tc, s.HasInternalDelay(), r, err)
			}
			for i, w := range omega {
				want := cmplx.Rect(tc.g, float64(tc.k-tc.d)*w)
				if !(cmplx.Abs(r.Contour[i]-want) < 1e-12) {
					t.Fatalf("%+v internal=%v: H(%g)=%v, want %v", tc, s.HasInternalDelay(), w, r.Contour[i], want)
				}
			}
		}
	}
}

func TestNyquistDelayedDescriptorUnverified(t *testing.T) {
	for _, sys := range []*System{
		nyquistDelayedPower(t, 1, -1, .25, 0, 1, 1), // 1+L = .25/z vanishes at infinity.
		nyquistDelayedPower(t, 0, .5, 0, 0, 1, 1e6),
	} {
		for _, s := range nyquistDelayForms(t, sys) {
			r, err := s.Nyquist([]float64{.25}, 0)
			if r == nil || !errors.Is(err, ErrAccuracyUnverified) {
				t.Fatalf("delay %g internal=%v: got %+v, %v", sisoLoopDelay(s), s.HasInternalDelay(), r, err)
			}
		}
	}
}

func TestNyquistDelayedDescriptorContinuous(t *testing.T) {
	// |.5+4/(s+1)| < 1 on Re s >= 0, |s| >= 10. Removing the delay would give Z=0.
	want := halfDiskRoots(t, func(s complex128) complex128 {
		return s + 1 + (.5*s+4.5)*cmplx.Exp(-s)
	}, 1, 10)
	if want != 2 {
		t.Fatalf("oracle Z=%d, want 2", want)
	}
	dynamic := descriptorFromSlices(t, 2, 1, 1, []float64{-1, 4, 0, 1}, []float64{5, 1}, []float64{4, -.5}, []float64{0}, []float64{1, 0, 0, 0}, 0)
	if err := dynamic.SetInputDelay([]float64{1}); err != nil {
		t.Fatal(err)
	}
	for _, s := range nyquistDelayForms(t, dynamic) {
		assertNyquistClosedLoop(t, s, want)
	}
	for _, s := range nyquistDelayForms(t, nyquistDelayedPower(t, 0, .5, 0, -2, 0, 1)) {
		assertNyquistClosedLoop(t, s, 0)
	}
}

func TestNyquistDelayedDescriptorInfiniteRoots(t *testing.T) {
	// For g s exp(−s), every root has Re s = log(g |s|), positive eventually however small g.
	for _, sys := range []*System{
		nyquistDelayedPower(t, 1, .5, 0, 0, 0, 1),
		nyquistDelayedPower(t, 1, 0x1p-60, 0, 0, 0, 1),
		nyquistDelayedPower(t, 0, 2, 0, 0, 0, 1),
	} {
		for _, s := range nyquistDelayForms(t, sys) {
			r, err := s.Nyquist([]float64{.25}, 0)
			if !errors.Is(err, ErrDelayUnsupported) {
				t.Fatalf("C=%v internal=%v: got %+v, %v", sys.C, s.HasInternalDelay(), r, err)
			}
		}
	}
}

func TestNyquistDelayedDescriptorFullRank(t *testing.T) {
	// 2 exp(−10s)/(1+.01s) reaches unity at ω=100√3. Its lag then
	// exceeds 551π but not 553π, so 276 conjugate pairs cross into the RHP.
	sys := descriptorFromSlices(t, 1, 1, 1, []float64{-1}, []float64{1}, []float64{2}, []float64{0}, []float64{.01}, 0)
	if err := sys.SetInputDelay([]float64{10}); err != nil {
		t.Fatal(err)
	}
	for _, s := range nyquistDelayForms(t, sys) {
		assertNyquistClosedLoop(t, s, 552)
	}
}
