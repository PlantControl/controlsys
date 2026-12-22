package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestCanonModalScaledSolve(t *testing.T) {
	a := mat.NewDense(3, 4, []float64{
		0x1.969e3281f0203p+555, -0x1.2ac898f73ad33p+563, -0x1.01dc816c63432p+537, 0,
		-0x1.9c84d24e3076fp+551, 0x1.f29d63f20212dp+555, 0x1.293ec46254f79p+530, 0,
		-0x1.8fd2c6ddc2d9fp+577, 0x1.645a01399811ap+583, 0x1.faef75105f86ep+558, 0,
	}).Slice(0, 3, 0, 3).(*mat.Dense)
	b := mat.NewDense(3, 1, []float64{0x1.04f763a85c4bfp+558, 0x1.299fabb185d3bp+552, -0x1.5f70f3a29c3eap+570})
	c := mat.NewDense(2, 3, []float64{
		-0x1.aea24dda9d456p+38, -0x1.56211e09ec96ap+44, -0x1.2c4b093f56135p+19,
		0x1.7f54237d75633p+37, -0x1.f702457e28970p+45, -0x1.f9aced67232eap+19,
	})
	sys, err := New(a, b, c, mat.NewDense(2, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := Canon(sys, CanonModal)
	if err != nil {
		t.Fatal(err)
	}
	// Roots of the stored characteristic polynomial after scaling A by 2^-558.
	for i, w := range []float64{-0.46433995878205954, 0.5027465478602688, 2.3838179248442393} {
		got := math.Ldexp(res.Sys.A.At(i, i), -558)
		if !(math.Abs(got-w) <= 1.8e-14) {
			t.Errorf("pole %d at scale 2^558 = %.17g, want %.17g", i, got, w)
		}
	}
}
