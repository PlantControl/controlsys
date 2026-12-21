package controlsys

import (
	"math/cmplx"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestStabsepGradedDescriptorFeedback(t *testing.T) {
	plant := stiffPlantedCase(rand.New(rand.NewPCG(19, 0x5713ff)))
	e := mat.NewDense(3, 3, []float64{0.5, 0, 0, 0, 0, 1, 0, 0.25, 0})
	var a, b mat.Dense
	a.Mul(e, plant.A)
	b.Mul(e, plant.B)
	sys, err := NewDescriptor(&a, &b, plant.C, plant.D, e, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, pi := range []PID{
		{Kp: -0x1.4eedbe50e9bfbp+00, Ki: -0x1.6cb7833579a46p+33},
		{Kp: -0x1.4eedbe50e9bf6p+00, Ki: -0x1.6cb7833579a44p+33},
	} {
		ctrl, err := pi.explicitSystem()
		if err != nil {
			t.Fatal(err)
		}
		loop, err := Feedback(sys, ctrl, -1)
		if err != nil {
			t.Fatal(err)
		}
		poles, err := loop.Poles()
		if err != nil || len(poles) != 4 {
			t.Fatalf("poles %v, err %v", poles, err)
		}
		for _, p := range poles {
			if !(real(p) < -1) {
				t.Fatalf("expected stable feedback, poles %v", poles)
			}
		}
		sep, err := Stabsep(loop)
		if err != nil {
			t.Fatal(err)
		}
		if sep.Stable.n() != 4 || sep.Unstable.n() != 0 || !allZeroDense(sep.Unstable.D) {
			t.Errorf("Kp=%x: split %d+%d, want 4+0", pi.Kp, sep.Stable.n(), sep.Unstable.n())
		}
		for _, s := range []complex128{0.25, 1, 2.5, 8.5, 59, 521, 1e10i} {
			want := sepEval320(t, loop, s)[0]
			got := sepEval320(t, sep.Stable, s)[0] + sepEval320(t, sep.Unstable, s)[0]
			if !(cmplx.Abs(got-want) <= 1e-12*cmplx.Abs(want)) {
				t.Errorf("Kp=%x at %v: got %v, want %v", pi.Kp, s, got, want)
			}
		}
	}
}

func TestStabsepGradedDescriptorMixed(t *testing.T) {
	sys, err := NewDescriptor(
		mat.NewDense(3, 3, []float64{-1, 0.5, 0, 0, 0, -0x1p35, 0, 0.75, -0.125}),
		mat.NewDense(3, 1, []float64{0.5, 3, -0.5}),
		mat.NewDense(1, 3, []float64{-1, 2, 1}),
		mat.NewDense(1, 1, []float64{0.125}),
		mat.NewDense(3, 3, []float64{0.5, 0, 0, 0, 0, 1, 0, 0.25, 0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	sep, err := Stabsep(sys)
	if err != nil {
		t.Fatal(err)
	}
	assertPolesMatch(t, "stable", sep.Stable, []complex128{-2, -0x1p35}, 1e-12)
	assertPolesMatch(t, "unstable", sep.Unstable, []complex128{3}, 1e-12)
	if !mat.Equal(sep.Stable.D, sys.D) || !allZeroDense(sep.Unstable.D) {
		t.Fatal("incorrect feedthrough")
	}
	assertSplitSum(t, "graded descriptor", sys, sep.Stable, sep.Unstable)
}
