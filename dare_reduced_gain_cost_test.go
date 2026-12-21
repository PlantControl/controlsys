package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestDareReducedGainKeepsExplicitSolution(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{0, 0, 0, 0x1p19})
	b := mat.NewDense(2, 2, []float64{0, 0, 0x1p20, 0})
	q, r := eyeDense(2), eyeDense(2)
	e := mat.NewDense(2, 2, []float64{1, 0, 0, 0x1p20})
	s := mat.NewDense(2, 2, []float64{0, 0, -0.5 + 0x1p-40, 0})
	opts := &RiccatiOpts{E: e, S: s}
	red, _ := reduceInputs(a, b, q, r, opts)
	if red == nil || red.rotated {
		t.Fatal("expected input reduction")
	}
	x := mat.NewDense(2, 2, []float64{1, 0, 0, 0x1p-40})
	k := mat.NewDense(2, 2, []float64{0, 0x1p-41, 0, 0})
	res := &RiccatiResult{X: mat.DenseCopyOf(x), K: k, Eig: make([]complex128, 2)}
	d := gainMissIn(a, b, r, opts, red, res)
	out, _, ok := gainOfX(a, b, q, r, opts, red, res)
	if !ok || !mat.Equal(out.X, x) {
		t.Fatal("expected certified kept X")
	}
	yd, err := explicitRiccatiSolution(out, opts, nil)
	if err != nil {
		t.Fatal(err)
	}
	ref := riccatiExactReference(false, a, b, q, r, s, e, riccatiExactPrec)
	if !ref.OK {
		t.Fatal("missing reference")
	}
	if diff := relErr(yd.X, ref.Y); !(diff <= newtonTol) {
		t.Errorf("EᵀXE error %g", diff)
	}

	res.step = 4
	if !newtonUnproven(a, b, opts, red, res.X, res.K, res.step) {
		t.Fatal("expected unproven step")
	}
	h, _, ok := unprovenReduced(a, b, q, r, opts, red, res, d)
	if !ok || h.xe == nil || !(relErr(h.xe, ref.Y) <= newtonTol) {
		t.Fatal("missing explicit solution after Hewer")
	}
}

func TestDareReducedRankOneGain(t *testing.T) {
	tc := dareHewerGainCase{
		name: "rv49 3925", n: 3, m: 4,
		A: []float64{
			-1.0069255431556992, -0.0697055243357603, 0.3451608424491246,
			-0.160586979737852, -0.14638067455654605, 0.03841709978814489,
			0.3537209721208609, 0.2867002631923157, 0.10466096647220138,
		},
		B: []float64{
			-1.3999185476284648, -2.7998370952569296, -0.3499796369071162, -0.3499796369071162,
			0.0038940569493407517, 0.0077881138986815035, 0.0009735142373351879, 0.0009735142373351879,
			0.8708213199265629, 1.7416426398531257, 0.21770532998164072, 0.21770532998164072,
		},
		Q: []float64{
			183854465773.84286, -127827965413.2696, -272568430765.05505,
			-127827965413.2696, 88874581712.8841, 189507868595.6053,
			-272568430765.05505, 189507868595.6053, 404088903345.4982,
		},
		R: []float64{
			5.464198345355218e-12, -1.0553183126356486e-13, 1.9500779466662793e-13, 3.7031065866846506e-14,
			-1.0553183126356486e-13, 5.21807767421593e-12, -7.221771452178219e-14, 1.6416983945666193e-14,
			1.9500779466662793e-13, -7.221771452178219e-14, 5.261414826406809e-12, 2.2061461256600857e-14,
			3.7031065866846506e-14, 1.6416983945666193e-14, 2.2061461256600857e-14, 5.164923073592093e-12,
		},
		S: []float64{
			-0.0008181214831734818, 0.000121211513945829, 0.0003424936766296563, 0.0008347163095431514,
			0.0005688129696212752, -0.00008427438053866327, -0.00023812459309165124, -0.0005803508068029442,
			0.001212883722487751, -0.00017969882867850144, -0.0005077546721151281, -0.0012374859303447162,
		},
		E: []float64{
			1.1488292749762967, -0.13048413769252898, 0.08639837674836633,
			0, 1.1575093711122384, 0.1624177463810874,
			0, 0, 0.000006679628340981614,
		},
	}
	a, b, q, r, s, e := tc.dense()
	ref := riccatiExactReference(false, a, b, q, r, s, e, riccatiExactPrec)
	if !ref.OK {
		t.Fatal("missing reference")
	}
	null := mat.NewDense(4, 3, []float64{-2, -.25, -.25, 1, 0, 0, 0, 1, 0, 0, 0, 1})
	var zero mat.Dense
	zero.Mul(b, null)
	if mat.Norm(&zero, 1) != 0 {
		t.Fatal("invalid null space")
	}
	for _, ns := range []bool{false, true} {
		opts := &RiccatiOpts{NoScaling: ns, E: e, S: s}
		got, err := Dare(a, b, q, r, opts)
		if err != nil {
			t.Fatalf("NoScaling=%t: %v", ns, err)
		}
		if x, k := relErr(got.X, ref.X), relErr(got.K, ref.K); !(x <= newtonTol && k <= gainTol) {
			t.Errorf("NoScaling=%t X error %g, K error %g", ns, x, k)
		}
		var w, g mat.Dense
		w.Mul(r, got.K)
		w.Sub(&w, s.T())
		g.Mul(null.T(), &w)
		if v := mat.Norm(&g, 1) / mat.Norm(s, math.Inf(1)); !(v <= 1e-12) {
			t.Errorf("NoScaling=%t null-space gain residual %g", ns, v)
		}
		out, err := Dlqr(a, b, q, r, opts)
		if err != nil {
			t.Fatalf("NoScaling=%t: %v", ns, err)
		}
		if y, k := relErr(out.X, ref.Y), relErr(out.K, ref.K); !(y <= newtonTol && k <= gainTol) {
			t.Errorf("NoScaling=%t explicit Y error %g, K error %g", ns, y, k)
		}
	}
}
