package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// TestAllMarginNyquistNoiseBoundOverflowUnverified: L = 2^600/(z − 0.5) +
// 2^600/(z − 0.25), realized with C·x split across states (b = [1, 2^600],
// c = [2^600, 1]), crosses −180° at Nyquist only. Its double-double noise
// bound 2^−90·‖C‖·‖x‖ ≈ 2^1110 leaves float64 range while L(−1) ≈ −2^600
// does not: the crossing cannot be told from noise, so the result is
// unverified rather than nil without it (AERIZF).
func TestAllMarginNyquistNoiseBoundOverflowUnverified(t *testing.T) {
	big := math.Ldexp(1, 600)
	sys, err := New(mat.NewDense(2, 2, []float64{0.5, 0, 0, 0.25}), mat.NewDense(2, 1, []float64{1, big}), mat.NewDense(1, 2, []float64{big, 1}), mat.NewDense(1, 1, []float64{0}), 0.1)
	if err != nil {
		t.Fatal(err)
	}
	res, err := AllMargin(sys)
	if err == nil {
		if len(res.PhaseCrossFreqs) != 1 || math.Abs(res.PhaseCrossFreqs[0]-math.Pi/0.1) > 1e-12 {
			t.Fatalf("AllMargin = %+v, nil; want the Nyquist crossing or ErrAccuracyUnverified", res)
		}
		return
	}
	if !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("AllMargin error %v, want ErrAccuracyUnverified", err)
	}
}
