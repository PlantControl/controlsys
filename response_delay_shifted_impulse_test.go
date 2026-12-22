package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestImpulseShiftedFastFeedbackPair(t *testing.T) {
	for _, scale := range []float64{1, 2} {
		a := []float64{
			-0.9415171214880124, 1.8007390384415398, 0.48416855012145704, 0.14032722913493467,
			-1.2142918657311192, -0.9415171214880124, -0.14292549873882676, -0.8371770011816122,
			0, 0, -14066921683282620, 14104808506363104,
			0, 0, -8283440881064433, -14066921683282620,
		}
		b := []float64{0.0017379447562643911, -0.4030830486917487, 21855086166747236, 15469587774788234}
		b2 := []float64{-0.023633941740739104, -0.01040150189972383, 1671896448737840.8, 1434929590715100.5}
		for _, row := range [][]float64{a, b, b2} {
			for i := range row {
				row[i] *= scale
			}
		}
		s, err := NewFromSlices(4, 1, 1, a, b, []float64{0.06921696263959154, 0.4806846229462942, -0.29632486807070685, 0.43469011818221276}, []float64{0}, 0)
		if err != nil {
			t.Fatal(err)
		}
		if scale != 1 {
			s.E = mat.NewDense(4, 4, nil)
			for i := range 4 {
				s.E.Set(i, i, scale)
			}
		}
		c2 := mat.NewDense(1, 4, []float64{-0.471142644592508, 1.2334323855713132, 0.9005742302806112, -0.29395489057388796})
		err = s.SetInternalDelay([]float64{.3}, mat.NewDense(4, 1, b2), c2, mat.NewDense(1, 1, []float64{.5}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil))
		if err != nil {
			t.Fatal(err)
		}
		if err = s.SetInputDelay([]float64{.0625}); err != nil {
			t.Fatal(err)
		}
		if err = s.SetOutputDelay([]float64{.028125}); err != nil {
			t.Fatal(err)
		}
		r, err := Impulse(s, 1)
		if err != nil {
			t.Fatal(err)
		}
		if len(r.T) != 100001 {
			t.Fatalf("samples %d", len(r.T))
		}
		// At 145 digits, propagate b for tau, then propagate [exp(tau A)b; b]
		// with block rows [A, b2*c2] and [0, A]. Read out [c, 0.5*c2].
		for _, point := range []struct {
			j    int
			want float64
		}{
			{0, 0},
			{9000, 0},
			{9063, -0.29804729875836294},
			{12903, -0.30827230339647854},
			{39062, -0.3287093311096827},
			{39063, -0.9656063274466539},
			{40225, -0.9613644486486044},
			{51293, -0.906647457099155},
			{65000, -0.8106497488667165},
		} {
			j := point.j
			if math.Abs(r.T[j]-float64(j)*1e-5) > 1e-15 {
				t.Fatalf("t[%d]=%g", j, r.T[j])
			}
			got := r.Y.At(0, j)
			if !(math.Abs(got-point.want) <= 2e-9) {
				t.Errorf("E=%g I, t=%g: got %g, want %g", scale, r.T[j], got, point.want)
			}
		}
	}
}
