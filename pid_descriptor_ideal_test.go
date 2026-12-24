package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestPIDDescriptorIdealRouth(t *testing.T) {
	const w = 0x1p-6
	e := mat.NewDense(2, 2, []float64{2, 1, 0, 2})
	var a, b mat.Dense
	a.Mul(e, mat.NewDense(2, 2, []float64{0, 1, -w * w, -w}))
	b.Mul(e, mat.NewDense(2, 1, []float64{0, 1}))
	plant, err := NewDescriptor(&a, &b, mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, nil), e, 0)
	if err != nil {
		t.Fatal(err)
	}
	screen, err := newPIDStabilityScreen(plant, nil, 1)
	if err != nil {
		t.Fatal(err)
	}
	// s³+2ws²+2w²s+Ki has a conjugate pair on the axis at Ki=4w³.
	for _, x := range []float64{-6e-13, 0, 6e-13} {
		c := &PID2{Kp: w * w, Ki: 4*w*w*w + x, Kd: w}
		ok, err := screen.closedLoopPoles(c)
		if err != nil || ok != (x < 0) {
			t.Errorf("delta Ki %g, stable %v, %v", x, ok, err)
		}
	}
}
