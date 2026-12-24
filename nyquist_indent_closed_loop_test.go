package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func nyquistLoop(t *testing.T, a, b, c []float64, d float64, dt float64) *System {
	t.Helper()
	n := len(b)
	sys, err := New(mat.NewDense(n, n, a), mat.NewDense(n, 1, b), mat.NewDense(1, n, c), mat.NewDense(1, 1, []float64{d}), dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func wantClosedLoopCount(t *testing.T, name string, sys *System, want int, wantUnverified bool) {
	t.Helper()
	res, err := sys.Nyquist(nil, 0)
	if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("%s: Nyquist: %v", name, err)
	}
	if res.RHPZerosCL != want || errors.Is(err, ErrAccuracyUnverified) != wantUnverified {
		t.Fatalf("%s: RHPZerosCL=%d err=%v, want %d (unverified %v)", name, res.RHPZerosCL, err, want, wantUnverified)
	}
	if res.RHPZerosCL != res.Encirclements+res.RHPPoles {
		t.Fatalf("%s: RHPZerosCL %d != N %d + P %d", name, res.RHPZerosCL, res.Encirclements, res.RHPPoles)
	}
}

// L = −1e-5/s closes the loop at +1e-5, inside the absolute 1e-4
// indentation around the integrator (K5S6VG): main counted 0 with nil.
func TestNyquistIndentClosedLoopPoleNearIntegrator(t *testing.T) {
	wantClosedLoopCount(t, "-1e-5/s", nyquistLoop(t, []float64{0}, []float64{1}, []float64{-1e-5}, 0, 0), 1, false)
	wantClosedLoopCount(t, "+1e-5/s", nyquistLoop(t, []float64{0}, []float64{1}, []float64{1e-5}, 0, 0), 0, false)
}

// The counts of a loop and of its time scalings by 2^k agree (K5S6VG):
// L = −2^k·1e-5/s, and L = −0.1a²/(s(s+a)) with a = 2^k (closed-loop pole
// +0.0916a; main counted 0 below a ≈ 1e-3). Below a ≈ 2^-17 the pole −a
// joins the boundary band of the integrator (relative to max(1, |p|)); the
// cut indentation passes it outside its rounding.
func TestNyquistIndentTimeScalingInvariance(t *testing.T) {
	for k := -60; k <= 60; k += 2 {
		g := math.Ldexp(1, k)
		wantClosedLoopCount(t, "integrator", nyquistLoop(t, []float64{0}, []float64{g}, []float64{-1e-5}, 0, 0), 1, false)
	}
	for k := -40; k <= 40; k++ {
		a := math.Ldexp(1, k)
		sys := nyquistLoop(t, []float64{0, a, 0, -a}, []float64{0, a}, []float64{-0.1, 0}, 0, 0)
		wantClosedLoopCount(t, "lag", sys, 1, false)
	}
	for _, a := range []float64{1, 1e-2, 1e-3, 1e-4} {
		sys := nyquistLoop(t, []float64{0, 1, 0, -a}, []float64{0, 1}, []float64{-0.1 * a * a, 0}, 0, 0)
		wantClosedLoopCount(t, "lag decimal", sys, 1, false)
	}
}

// The discrete analogue: L = −1e-5/(z−1) closes the loop at 1 + 1e-5,
// inside the indentation around z = 1.
func TestNyquistIndentClosedLoopPoleDiscrete(t *testing.T) {
	wantClosedLoopCount(t, "-1e-5/(z-1)", nyquistLoop(t, []float64{1}, []float64{1}, []float64{-1e-5}, 0, 0.1), 1, false)
	wantClosedLoopCount(t, "+1e-5/(z-1)", nyquistLoop(t, []float64{1}, []float64{1}, []float64{1e-5}, 0, 0.1), 0, false)
	sys := nyquistLoop(t, []float64{1}, []float64{1}, []float64{-1e-5}, 0, 0.1)
	sys.InputDelay = []float64{2}
	wantClosedLoopCount(t, "-1e-5z^-2/(z-1)", sys, 1, false)
}

// A descriptor loop and a continuous delay loop have no closed-loop
// eigenvalues to test; their indentation is cleared by the argument
// principle on its half disk (clearBaseByModulus). −1e-5·e^{−s}/s closes
// the loop near +1e-5, and e^{−s}/s, 2e^{−s}/s keep the indentation.
func TestNyquistIndentClosedLoopPoleDescriptorAndDelay(t *testing.T) {
	desc, err := NewDescriptor(mat.NewDense(1, 1, []float64{0}), mat.NewDense(1, 1, []float64{3}), mat.NewDense(1, 1, []float64{-1e-5}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, []float64{3}), 0)
	if err != nil {
		t.Fatal(err)
	}
	wantClosedLoopCount(t, "descriptor -1e-5/s", desc, 1, false)
	for _, c := range []struct {
		k    float64
		want int
	}{{-1e-5, 1}, {1e-5, 0}, {1, 0}, {2, 2}} {
		sys := nyquistLoop(t, []float64{0}, []float64{1}, []float64{c.k}, 0, 0)
		sys.InputDelay = []float64{1}
		wantClosedLoopCount(t, "delay", sys, c.want, false)
	}
}

// A graded loop (census axis-kept/249-unobs grad, K5S6VG) whose exact
// closed-loop pole 2.1e-7 lies inside the base indentation around the
// boundary pole. Formed from the stored A, scaling A − BC into range pushed
// A's entry 2^-1006 into the subnormal range, and the computed closed-loop
// pole came out at 0.0089 with a bound of 6e-8, so the indentation looked
// clear and the count was 0 with nil. Formed in A's balancing coordinates,
// the closed-loop pole is resolved and the cut indentation counts it.
func TestNyquistIndentClosedLoopSubnormalFormation(t *testing.T) {
	sys, err := New(
		mat.NewDense(3, 3, []float64{-0x1.1d2bdebf918c2p+0, 0x1.8d11eab00d839p-314, 0x1.65ea2911fadb1p+689, 0x1.65fad76eaf3a7p+310, -0x1.8b226d057edafp+1, 0x1.4639acb71c732p+1000, 0x1.9fe122ab0d260p-690, -0x1.a1f95272f8918p-1006, -0x1.1a81a8e7e47dap+0}),
		mat.NewDense(3, 1, []float64{0x1.35324154f1836p+20, 0x1.300fa0f7a58d2p+333, 0x1.56da13a0c8514p-672}),
		mat.NewDense(1, 3, []float64{-0x1.fab8e8cc4a0dap-44, -0x1.137e5ffce2bf0p-355, -0x1.2104fdda57185p+646}),
		mat.NewDense(1, 1, []float64{0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if err != nil {
		t.Fatalf("Nyquist: %v", err)
	}
	if res.RHPZerosCL != 1 {
		t.Fatalf("RHPZerosCL = %d, want 1", res.RHPZerosCL)
	}
}

// A descriptor double integrator (E = 2I) closes the loop at ±4e-5j, on
// the axis.
func TestNyquistDescriptorIntegratorsClosedOnAxis(t *testing.T) {
	sys, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{0, 2, 0, 0}),
		mat.NewDense(2, 1, []float64{0, 1}),
		mat.NewDense(1, 2, []float64{4 * 0x1.b7cdfd9d7bdbbp-30, 0}),
		mat.NewDense(1, 1, []float64{0}),
		mat.NewDense(2, 2, []float64{2, 0, 0, 2}), 0)
	if err != nil {
		t.Fatal(err)
	}
	_, err = sys.Nyquist(nil, 0)
	if !errors.Is(err, ErrSingularTransform) {
		t.Fatalf("Nyquist error %v, want ErrSingularTransform", err)
	}
}
