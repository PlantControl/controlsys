package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestC2DScaledZOHFractionalDelay(t *testing.T) {
	f := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	s := mustNew(t, f(-1), f(0x1p60), f(0x1p-60), f(0), 0)
	s.InputDelay = []float64{.5}
	d, err := s.C2D(1, C2DOptions{})
	if err != nil {
		t.Error(err)
	}
	if d == nil {
		t.Fatal("missing discrete model")
	}
	var cb mat.Dense
	cb.Mul(d.C, d.B)
	if got, want := cb.At(0, 0), -math.Expm1(-.5); !(math.Abs(got-want) < 1e-13) {
		t.Errorf("first-step gain %.17g, want %.17g", got, want)
	}
}

// An unnecessary change of Padé degree moves a pole close to one
// enough to multiply the stored DC gain by more than six.
func TestZOHModerateInputNearDC(t *testing.T) {
	b := mat.NewDense(3, 1, []float64{-0.8816550119520411, -0.6790707504805926, -0.513480780869057})
	c := mat.NewDense(1, 3, []float64{1.2611202718067218, -0.8451110613263402, 1.4585879039603462})
	for _, data := range [][]float64{
		{
			-0.034719730115362356, 0.006627063048610708, 0.012866959515326919,
			0.16001988324207944, -0.030543493660208615, -0.059302573889297786,
			-0.17609366061085371, 0.03361154561469159, 0.0652594359323482,
		},
		{
			-0.03471973011536236, 0.00662706304861071, 0.012866959515326917,
			0.16001988324207944, -0.030543493660208622, -0.05930257388929778,
			-0.17609366061085374, 0.033611545614691596, 0.06525943593234819,
		},
	} {
		sys := mustNew(t, mat.NewDense(3, 3, data), b, c, mat.NewDense(1, 1, nil), 0)
		out, err := sys.C2D(1, C2DOptions{})
		if err != nil {
			t.Fatal(err)
		}
		g, _, ok0 := exactDCGainAtNonsingular(nil, sys.A, sys.B, sys.C, sys.D, 0)
		h, _, ok1 := exactDCGainAtNonsingular(nil, out.A, out.B, out.C, out.D, 1)
		if !ok0 || !ok1 {
			t.Fatal("unresolved DC gain")
		}
		if e := math.Abs(h.At(0, 0)/g.At(0, 0) - 1); !(e < .125) {
			t.Errorf("relative DC error %g: gain %g became %g", e, g.At(0, 0), h.At(0, 0))
		}
	}
}
