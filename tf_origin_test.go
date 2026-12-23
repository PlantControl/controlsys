package controlsys

import (
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestTransferFunctionGradedIntegrator(t *testing.T) {
	for _, tc := range []struct {
		name    string
		a, b, c []float64
		exps    []int
		eb, ec  int
	}{
		{"6-unc", []float64{
			-0.2658992632966344, -0.17077902465340733, -0.1698894242949735, -0.10244203883666139, -0.1129423109153736,
			0.40840690362792614, -0.866626133560541, 0.04858286504426848, 0.4503331274788803, -0.5398881233822455,
			-1.242108758661841, 0.7752200308327633, -0.7214892057498997, 0.7579038632860555, 0.7250818947721274,
			-0.14266917684214156, 0.3779354113279706, 0.988044901520832, -2.3176399086526693, 0.1958602988681135,
			-0.3877414547308779, 0.23800377704065365, -0.7135683718497913, 0.4282424889628645, 0.058145045938930995,
		}, []float64{-0.4701762698699714, -1.8570229910473135, 0.28714287941189376, 0.9752391829194665, 0.786551948389677}, []float64{0.826203992226045, 0.07576662173714802, 0.6319608218879165, -0.4776843557238801, 0.1099394513288358}, []int{515, -121, 41, 561, 371}, -75, 78},
		{"0-unobs", []float64{
			0.25271245328723685, 0.28271327678494734, -0.16566282322158918,
			-0.5560181765957521, -2.0105654733150162, -0.3222742825086508,
			0.4066677281960752, -2.638534437921183, -1.7966086089164617,
		}, []float64{-0.10935918922735309, 0.7426696733758592, -0.3979714055985347}, []float64{2.032914405621373, 1.3930538033084174, -0.5904590064938219}, []int{324, -678, -130}, -37, -10},
	} {
		t.Run(tc.name, func(t *testing.T) {
			n := len(tc.b)
			base, err := New(mat.NewDense(n, n, tc.a), mat.NewDense(n, 1, tc.b), mat.NewDense(1, n, tc.c), mat.NewDense(1, 1, nil), 0)
			if err != nil {
				t.Fatal(err)
			}
			if tc.name == "6-unc" {
				// A small shift in the pole at the origin concealed by changing time units.
				bad := frozenSISOTF([]float64{-0.7270822307859673, -1.1774179617504972, -0.5087354607917517, 0.0033369827445488276}, []float64{1, 3.8311868293935643, 3.425917903524101, 0.8556541317685107, 1.313706088357236e-14})
				for _, s := range []*System{base, pow2ScaledSystem(t, base, 0, 0, 0, tc.exps)} {
					if explicitTFVerified(s, bad) {
						t.Error("verified a shifted integrator")
					}
				}
			}
			for _, v := range []struct {
				name   string
				grade  []int
				eb, ec int
			}{
				{"stored", nil, 0, 0},
				{"graded", tc.exps, 0, 0},
				{"scaled", tc.exps, tc.eb, tc.ec},
			} {
				t.Run(v.name, func(t *testing.T) {
					sys := pow2ScaledSystem(t, base, 0, v.eb, v.ec, v.grade)
					res, err := sys.TransferFunction(nil)
					if v.grade != nil {
						err = valueErr(err)
					}
					if err != nil {
						t.Fatal(err)
					}
					if res.MinimalOrder != n-1 || res.RowDegrees[0] != n-1 {
						t.Fatalf("order %d rows %v", res.MinimalOrder, res.RowDegrees)
					}
					for _, w := range []float64{1e-17, 1e-14, 1e-11, 5.6708023501902797e-11, 1e-7, 0.01, 1, 10} {
						s := complex(0, w)
						want := storedResponse320(identityPencil(base), s)[0][0] * complex(math.Ldexp(1, v.eb+v.ec), 0)
						got, err := res.TF.Eval(s)
						if err != nil {
							t.Fatal(err)
						}
						if gap := cmplx.Abs(got[0][0]-want) / cmplx.Abs(want); !(gap < 1e-9) {
							t.Fatalf("w %g got %v want %v relative error %g", w, got[0][0], want, gap)
						}
					}
				})
			}
		})
	}
}

func TestTransferFunctionIntegratorSeparation(t *testing.T) {
	const delta = 0x1p-48
	for _, tc := range []struct {
		name            string
		pole, other, dt float64
		num, den        []float64
		want            float64
	}{
		{"integrator", 0, -2, 0, []float64{1}, []float64{1, delta}, 0},
		{"slow", -delta / 2, -2, 0, []float64{1}, []float64{1, delta}, delta / 2},
		{"unstable", delta / 2, -2, 0, []float64{1}, []float64{1, delta}, -delta / 2},
		{"near cancellation", 0, -2, 0, []float64{1, delta}, []float64{1, delta}, delta},
		{"exact zero", 0, -2, 0, []float64{1, 0}, []float64{1, delta}, delta},
		{"subnormal", 0, -2, 0, []float64{0x1p-1074, 0}, []float64{1, delta}, delta},
		{"two slow modes", 0, -delta, 0, []float64{1}, []float64{1, delta}, delta},
		{"double pole", 0, 0, 0, []float64{1}, []float64{1, delta}, delta},
		{"clustered candidate", 0, -2, 0, []float64{1}, []float64{1, 2 * delta, delta * delta}, delta * delta},
		{"discrete", 0, -2, 1, []float64{1}, []float64{1, delta}, delta},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sys, err := New(mat.NewDense(2, 2, []float64{tc.pole, 1, 0, tc.other}), mat.NewDense(2, 1, []float64{1, 0}), mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, nil), tc.dt)
			if err != nil {
				t.Fatal(err)
			}
			tf := frozenSISOTF(tc.num, tc.den)
			tf.Dt = tc.dt
			sys.refineOriginPole(tf)
			if got := tf.Den[0][len(tc.den)-1]; got != tc.want {
				t.Fatalf("constant %g want %g", got, tc.want)
			}
		})
	}
}
