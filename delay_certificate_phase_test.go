package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestDelayCertificateSum(t *testing.T) {
	d := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	sys, err := NewGain(d(1), 0)
	if err != nil {
		t.Fatal(err)
	}
	sys.Delay = d(.1)
	sys.InputDelay = []float64{.2}
	sys.OutputDelay = []float64{.3}
	want := effectiveIODelayData(sys, 1, 1, true)[0]
	if marginLoopDelay(sys) != want || systemDelays(sys)[0] != want {
		t.Errorf("loop delay %g grid %v want %g", marginLoopDelay(sys), systemDelays(sys), want)
	}
	p := newExpPoly(mat.NewDense(2, 2, []float64{0, .5, .5, 0}), []float64{.1, .2})
	f, df, _ := p.at(1e4i)
	z := complex(-0.975682199885787, -0.21918997428265558)
	entryErrWithin(t, "determinant", f, 1-z/4, 16*machineEps)
	entryErrWithin(t, "derivative", df, .3*z/4, 16*machineEps)
}
