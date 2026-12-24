package controlsys

import (
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// The k poles nearest s = 0 count as not stable whatever side roundoff puts
// them on; every other pole is classified by the IsStable tolerance.
func TestContinuousNonStablePoleCountRepeatedIntegrator(t *testing.T) {
	const spread = 1e-8
	for _, tc := range []struct {
		name        string
		a           []float64
		integrators int
		want        int
	}{
		{"split chain unstable pole", []float64{0, 1, 0, spread * spread, 0, 0, 0, 0, 0.2}, 2, 3},
		{"split chain stable pole", []float64{0, 1, 0, spread * spread, 0, 0, 0, 0, -0.2}, 2, 2},
		{"split chain unranked", []float64{0, 1, 0, spread * spread, 0, 0, 0, 0, -0.2}, 0, 1},
		{"single, stable near pole", []float64{0, 0, 0, 0, -1e-3, 0, 0, 0, -0.2}, 1, 1},
		{"rank above order", []float64{0, 0, 0, 0, -1e-3, 0, 0, 0, -0.2}, 4, 3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sys, err := New(mat.NewDense(3, 3, tc.a), mat.NewDense(3, 1, []float64{1, 1, 1}), mat.NewDense(1, 3, []float64{1, 1, 1}), mat.NewDense(1, 1, nil), 0)
			if err != nil {
				t.Fatal(err)
			}
			got, err := continuousNonStablePoleCount(sys, tc.integrators)
			if err != nil {
				t.Fatal(err)
			}
			if got != tc.want {
				t.Errorf("count %d, want %d", got, tc.want)
			}
		})
	}
}

// stiffRotatedDescriptor returns the SISO descriptor U(F, diag W, b, c)V with
// random orthogonal U and V.
func stiffRotatedDescriptor(t *testing.T, rng *rand.Rand, f, w, b, c []float64) *System {
	t.Helper()
	n := len(w)
	U, V := randomOrthogonal(rng, n), randomOrthogonal(rng, n)
	var T, A, E, B, C mat.Dense
	T.Mul(U, mat.NewDense(n, n, f))
	A.Mul(&T, V)
	T.Mul(U, mat.NewDiagDense(n, w))
	E.Mul(&T, V)
	B.Mul(U, mat.NewDense(n, 1, b))
	C.Mul(mat.NewDense(1, n, c), V)
	sys, err := NewDescriptor(&A, &B, &C, mat.NewDense(1, 1, []float64{0.3}), &E, 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}
