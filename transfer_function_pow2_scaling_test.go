package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// pow2ScaledSystem returns sys under the exact power-of-two scaling
// A_ij·2^(a+r_i−r_j), B_ij·2^(eb+r_i), C_ij·2^(ec−r_j), D·2^(eb+ec−a):
// G′(s) = 2^(eb+ec−a)·G(s/2^a), a diagonal similarity when a = 0.
func pow2ScaledSystem(t *testing.T, sys *System, a, eb, ec int, r []int) *System {
	t.Helper()
	n, m, p := sys.Dims()
	if r == nil {
		r = make([]int, n)
	}
	ld := func(v float64, e int) float64 {
		y := math.Ldexp(v, e)
		if math.Ldexp(y, -e) != v {
			t.Fatalf("scaling of %g by 2^%d is not exact", v, e)
		}
		return y
	}
	A, B, C, D := mat.NewDense(n, n, nil), mat.NewDense(n, m, nil), mat.NewDense(p, n, nil), mat.NewDense(p, m, nil)
	for i := range n {
		for j := range n {
			A.Set(i, j, ld(sys.A.At(i, j), a+r[i]-r[j]))
		}
		for j := range m {
			B.Set(i, j, ld(sys.B.At(i, j), eb+r[i]))
		}
	}
	for i := range p {
		for j := range n {
			C.Set(i, j, ld(sys.C.At(i, j), ec-r[j]))
		}
		for j := range m {
			D.Set(i, j, ld(sys.D.At(i, j), eb+ec-a))
		}
	}
	out, err := New(A, B, C, D, sys.Dt)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// stiffRotatedPlant is a stiff 3-state rotation (census row nse-rot/8,
// UMRY4E) whose transfer function TransferFunction returns unverified: its
// order-1 result misses the slow modes.
func stiffRotatedPlant(t *testing.T) *System {
	t.Helper()
	sys, err := New(
		mat.NewDense(3, 3, []float64{-7.298472414953501e+14, -1.3437364731735622e+14, -1.8028728871793942e+15, -1.343736473173568e+14, -2.473980316261294e+13, -3.3193056262501756e+14, -1.8028728871793942e+15, -3.31930562625018e+14, -4.4534670579381505e+15}),
		mat.NewDense(3, 1, []float64{1.0975261072968142e+15, 2.020677446986419e+14, 2.711115353074301e+15}),
		mat.NewDense(1, 3, []float64{0.6687155301536507, -2.432464130157045, -0.19270724844404075}),
		mat.NewDense(1, 1, []float64{-0.6196672416646837}), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// stiffSlowModePlant is a non-normal 2-state model (census row
// nse-twin/264, UMRY4E) with a slow mode near 1 under a fast one near
// 3e15: time-scaled to its largest entry its transfer function verifies,
// and only scaled to the slow mode is it refuted at DC.
func stiffSlowModePlant(t *testing.T) *System {
	t.Helper()
	sys, err := New(
		mat.NewDense(2, 2, []float64{0x1.0f596b8f03881p+00, -0x1.48e547c19268p-01, 0, 0x1.75e0ba1b6e18cp+51}),
		mat.NewDense(2, 1, []float64{0x1.3a4edb2b2e539p+01, -0x1.5bdbc2d733e0dp+51}),
		mat.NewDense(1, 2, []float64{0x1.70b01d62de2a4p-02, 0x1.177780b2289c7p-01}),
		mat.NewDense(1, 1, []float64{-0x1.1879fd6fdcb33p+00}), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// wellConditionedPlant is a small stable non-symmetric model.
func wellConditionedPlant(t *testing.T) *System {
	t.Helper()
	sys, err := New(
		mat.NewDense(3, 3, []float64{-1, 2, 0, -0.5, -3, 1, 0.25, 0, -2}),
		mat.NewDense(3, 1, []float64{1, 0.5, -1}),
		mat.NewDense(1, 3, []float64{0.75, -1, 2}),
		mat.NewDense(1, 1, []float64{0.125}), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// TestTransferFunctionPow2ScaledVerdict checks that an exact power-of-two
// grading, time or I/O scaling of a model does not turn the certificate's
// unverified verdict on its transfer function into nil (UMRY4E): the
// scaled model's response is the stored one's exactly, so the same wrong
// transfer function is wrong for both. Where the scaled coefficients
// underflow (underflowDen: the constant of the denominator, near 2⁻¹⁸⁰⁰,
// rounds to 0) the result is wrong for the scaled model alone.
func TestTransferFunctionPow2ScaledVerdict(t *testing.T) {
	base := stiffRotatedPlant(t)
	if _, err := base.TransferFunction(nil); !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("stored model: err = %v, want ErrAccuracyUnverified", err)
	}
	kalman, err := New(
		mat.NewDense(2, 2, []float64{0.35888106222598337, 0, -0.0001346665075332624, 1.3502963586136179}),
		mat.NewDense(2, 1, []float64{-1.0226312412821983e-08, 1.599280536481035e-12}),
		mat.NewDense(2, 2, []float64{-1.1657363037933697, 0, -0.7135810330367784, 0}),
		mat.NewDense(2, 1, nil), 0.1)
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name      string
		sys       *System
		a, eb, ec int
		r         []int
	}{
		{"graded", base, 0, 0, 0, []int{-217, 530, 234}},
		{"time", base, -671, -478, -200, nil},
		{"timeABC", base, -671, -671, -671, nil},
		{"underflowIO", kalman, 0, -467, -606, nil},
		{"underflowDen", wellConditionedPlant(t), -600, -450, -180, nil},
		{"stiffSlowMode", stiffSlowModePlant(t), -555, -544, -11, nil},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res, err := pow2ScaledSystem(t, tc.sys, tc.a, tc.eb, tc.ec, tc.r).TransferFunction(nil)
			if !errors.Is(err, ErrAccuracyUnverified) {
				t.Fatalf("err = %v, want ErrAccuracyUnverified", err)
			}
			if res == nil || res.TF == nil {
				t.Fatal("unverified result carries no value")
			}
		})
	}
}

// TestTransferFunctionPow2ScaledVerified checks that the scaled judgement
// keeps a well-conditioned non-symmetric model's transfer function
// verified under the same scalings.
func TestTransferFunctionPow2ScaledVerified(t *testing.T) {
	base := wellConditionedPlant(t)
	for _, tc := range []struct {
		name      string
		a, eb, ec int
		r         []int
	}{
		{"graded", 0, 3, -5, []int{-300, 410, 120}},
		{"time", -300, -250, -100, nil},
		{"io", 0, -500, -520, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := pow2ScaledSystem(t, base, tc.a, tc.eb, tc.ec, tc.r).TransferFunction(nil); err != nil {
				t.Fatalf("err = %v, want nil", err)
			}
		})
	}
}
