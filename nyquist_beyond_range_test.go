package controlsys

import (
	"errors"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// A graded A (diagonal similarity 2^r of fz/28) has the RHP count of its
// unscaled twin, exactly 2; mat.Eigen on the stored A flushed entries and
// counted 3 (PAOVL7).
func TestNyquistGradedRHPPoles(t *testing.T) {
	twin, err := New(
		mat.NewDense(3, 3, []float64{0x1.cfd1babcb7c4bp+07, -0x1.a97be88f5e5b5p+07, 0x1.476cd77fb89bbp+10, -0x1.ca1dfeb34b70fp+07, 0x1.5ea1d6b6f4c2fp+08, -0x1.b65e362bd4c1fp+10, 0x1.5f34527a04ff3p+10, -0x1.b98114b42b123p+10, 0x1.2823308a9771dp+13}),
		mat.NewDense(3, 1, []float64{0x1.ce9320c1682dap-01, -0x1.5ef303e7c559ap-03, -0x1.fd8394208b984p-01}),
		mat.NewDense(1, 3, []float64{-0x1.a9a87bdca5ca6p-08, -0x1.93ebc084621e5p-13, 0x1.b1d1d18776258p-08}),
		mat.NewDense(1, 1, []float64{-0x1.aa69ccb76d4f2p+00}), 0)
	if err != nil {
		t.Fatal(err)
	}
	graded, err := New(
		mat.NewDense(3, 3, []float64{0x1.cfd1babcb7c4bp+07, -0x1.a97be88f5e5b5p-13, 0x1.476cd77fb89bbp-816, -0x1.ca1dfeb34b70fp+27, 0x1.5ea1d6b6f4c2fp+08, -0x1.b65e362bd4c1fp-796, 0x1.5f34527a04ff3p+836, -0x1.b98114b42b123p+816, 0x1.2823308a9771dp+13}),
		mat.NewDense(3, 1, []float64{0x1.ce9320c1682dap-461, -0x1.5ef303e7c559ap-443, -0x1.fd8394208b984p+365}),
		mat.NewDense(1, 3, []float64{-0x1.a9a87bdca5ca6p+576, -0x1.93ebc084621e5p+551, 0x1.b1d1d18776258p-250}),
		mat.NewDense(1, 1, []float64{-0x1.aa69ccb76d4f2p+124}), 0)
	if err != nil {
		t.Fatal(err)
	}
	for name, sys := range map[string]*System{"twin": twin, "graded": graded} {
		res, err := sys.Nyquist(nil, 0)
		if err != nil {
			t.Fatalf("%s: Nyquist: %v", name, err)
		}
		if res.RHPPoles != 2 || res.Encirclements != 0 {
			t.Errorf("%s: Nyquist RHPPoles=%d Encirclements=%d, want 2 and 0", name, res.RHPPoles, res.Encirclements)
		}
	}
}

// The indentation around a double integrator keeps the band radius, even
// widened: the first-order error of a defective pole is capped, so the
// detour does not swallow the closed-loop pair near ±0.1j of
// 0.01/(s²(s+1)), whose s³ + s² + 0.01 has two RHP roots.
func TestNyquistDoubleIntegratorIndent(t *testing.T) {
	sys, err := New(
		mat.NewDense(3, 3, []float64{0, 1, 0, 0, 0, 1, 0, 0, -1}),
		mat.NewDense(3, 1, []float64{0, 0, 1}),
		mat.NewDense(1, 3, []float64{0.01, 0, 0}),
		mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if err != nil {
		t.Fatalf("Nyquist: %v", err)
	}
	if res.RHPPoles != 0 || res.RHPZerosCL != 2 {
		t.Fatalf("Nyquist RHPPoles=%d RHPZerosCL=%d, want 0 and 2", res.RHPPoles, res.RHPZerosCL)
	}
}

// TestNyquistUncoveredBandPolesClosedLoop (PAOVL7, fz/1335): a lightly
// unstable pair at 2.6e-6±0.0314j joins the boundary band of a stiff
// model, and the indentation around it cannot widen past the pole at
// -2.2e-5. The contour encloses the pair, so the closed loop, with two
// poles near 4.5e-5±0.0314j, must still count them.
func TestNyquistUncoveredBandPolesClosedLoop(t *testing.T) {
	a := mat.NewDense(5, 5, []float64{-0x1.d6327ac6b6d8ap+05, -0x1.1bd580d5e5672p+05, 0x1.21410e168a9a1p+05, 0x1.a9a84156083f6p+09, 0x1.4b94217755b8bp+10, -0x1.04d6a34299ec5p+06, -0x1.3adcb6de7e4f8p+05, 0x1.41508bd7f1da9p+05, 0x1.245c0ec8d7792p+10, 0x1.c6c2450f3935ap+10, 0x1.ef986d9d2da97p+03, 0x1.2a024daf23518p+03, -0x1.30afc5ce68332p+03, -0x1.0f34d1a9cc46dp+06, -0x1.ae981b9b46fep+06, 0x1.ec4c57395fe0ap+08, 0x1.290ea1d505faap+08, -0x1.2ef7e16aab6fap+08, -0x1.5f1f62c2dd766p+13, -0x1.10b072a5f29acp+14, 0x1.69f320e8c21dp+09, 0x1.b4ceb3302359cp+08, -0x1.bd7fdac9118e3p+08, -0x1.014b95d2369adp+14, -0x1.8fa6200709de8p+14})
	b := mat.NewDense(5, 1, []float64{0x1.9f53469d01552p-01, -0x1.62cedcf6b771dp-02, -0x1.fe3c6ce22a5dfp-01, -0x1.7e48c2871ad4p-03, 0x1.cb1b122dc7a8cp-01})
	c := mat.NewDense(1, 5, []float64{0x1.0ac1c79f0c403p-13, -0x1.4c1495033ec88p-16, -0x1.dfd5b8185e5dbp-14, 0x1.894573980f2adp-14, 0x1.c31b8f3772cadp-15})
	d := mat.NewDense(1, 1, []float64{-0x1.1366d80dddd6ap+01})
	sys, err := New(a, b, c, d, 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	if res.RHPPoles != 0 || res.RHPZerosCL != 2 {
		t.Fatalf("RHPPoles=%d RHPZerosCL=%d, want 0 and 2", res.RHPPoles, res.RHPZerosCL)
	}
}

// A closed-loop pole within rounding of the axis (nse-rot/1460 ovf, PAOVL7;
// exact closed loop −4.6 against a stored-data rounding near 2^49) makes the
// winding come out as −1 with no RHP pole: a negative closed-loop count is
// never a count of anything, so Nyquist must not return it.
func TestNyquistNegativeClosedLoopCountRefused(t *testing.T) {
	sys, err := New(
		mat.NewDense(2, 2, []float64{-0x1.e1c574543f309p+46, -0x1.cde649301d76dp+48, -0x1.cde649301d767p+48, -0x1.bad8f2fe5297p+50}),
		mat.NewDense(2, 1, []float64{-0x1.bdf1727d5e49bp+600, -0x1.ab8c9956b0138p+602}),
		mat.NewDense(1, 2, []float64{-0x1.e06d3a0b9a666p+391, 0x1.85b19382abe6ep+391}),
		mat.NewDense(1, 1, []float64{-0x1.205b039087018p+942}), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if err != nil {
		if !errors.Is(err, ErrSingularTransform) && !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("Nyquist: %v, want ErrSingularTransform", err)
		}
		return
	}
	if res.RHPZerosCL < 0 {
		t.Fatalf("Nyquist RHPZerosCL = %d (Encirclements %d, RHPPoles %d) with nil error", res.RHPZerosCL, res.Encirclements, res.RHPPoles)
	}
}
