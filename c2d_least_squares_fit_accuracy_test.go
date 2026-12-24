package controlsys

import (
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// nonStablePoleCount counts the poles IsStable rejects, boundary included,
// and continuousNonStablePoleCount reads those of a quasi-triangular
// explicit part off its diagonal blocks as an eigensolve finds them.
func TestNonStablePoleCountMatchesIsStable(t *testing.T) {
	disc, err := New(mat.NewDense(4, 4, []float64{
		0.5, 1, 2, 3,
		0, 1, 4, 5,
		0, 0, 0.3, 2,
		0, 0, -0.5, 0.3,
	}), mat.NewDense(4, 1, []float64{1, 1, 1, 1}), mat.NewDense(1, 4, []float64{1, 1, 1, 1}), mat.NewDense(1, 1, nil), 0.1)
	if err != nil {
		t.Fatal(err)
	}
	if got, err := disc.nonStablePoleCount(); err != nil || got != 3 {
		t.Errorf("discrete count %d, %v, want 3 (z = 1 and 0.3 ± i)", got, err)
	}
	if stable, _ := disc.IsStable(); stable {
		t.Error("IsStable true with a pole at z = 1")
	}
	for _, tc := range []struct {
		a    []float64
		want int
	}{
		{[]float64{-1, 2, 3, 0, 0.5, 1, 0, -4, 0.5}, 2},
		{[]float64{-1, 2, 3, 0, -0.5, 1, 0, -4, -0.5}, 0},
		{[]float64{0, 2, 3, 0, -0.5, 1, 0, -4, -0.5}, 1},
		{[]float64{-1, 2, 3, 1, 0.5, 1, 0, -4, 0.5}, 2},
	} {
		sys, err := New(mat.NewDense(3, 3, tc.a), mat.NewDense(3, 1, []float64{1, 1, 1}), mat.NewDense(1, 3, []float64{1, 1, 1}), mat.NewDense(1, 1, nil), 0)
		if err != nil {
			t.Fatal(err)
		}
		got, err := continuousNonStablePoleCount(sys, 0)
		if err != nil {
			t.Fatal(err)
		}
		poles, err := sys.Poles()
		if err != nil {
			t.Fatal(err)
		}
		oracle := 0
		for _, p := range poles {
			if real(p) >= -1e-10*math.Max(1, cmplx.Abs(p)) {
				oracle++
			}
		}
		if got != tc.want || oracle != tc.want {
			t.Errorf("A %v: count %d, eigensolve %d, want %d", tc.a, got, oracle, tc.want)
		}
	}
}
