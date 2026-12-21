package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestCareCheapControlGain(t *testing.T) {
	a, b0, q0, r, s := careVerifyCaseNamed(t, "ch360").dense()
	for _, scale := range []struct{ b, q int }{{0, -24}, {0, -12}, {0, -8}, {-8, 0}} {
		b, q := new(mat.Dense), new(mat.Dense)
		b.Scale(math.Ldexp(1, scale.b), b0)
		q.Scale(math.Ldexp(1, scale.q), q0)
		ref := riccatiExactReference(true, a, b, q, r, s, nil, riccatiExactPrec)
		band, ok := riccatiExactSensitivity(true, a, b, q, r, s, nil, ref, "ABQRS")
		if !ref.OK || !ok {
			t.Fatal("uncertified oracle")
		}
		for _, ns := range []bool{false, true} {
			for _, solve := range []struct {
				name string
				fn   func(*mat.Dense, *mat.Dense, *mat.Dense, *mat.Dense, *RiccatiOpts) (*RiccatiResult, error)
			}{{"Care", Care}, {"Lqr", Lqr}} {
				res, err := solve.fn(a, b, q, r, &RiccatiOpts{S: s, NoScaling: ns})
				if err != nil {
					t.Errorf("%s B*2^%d Q*2^%d NoScaling=%t: %v", solve.name, scale.b, scale.q, ns, err)
					continue
				}
				ex, ek := relErr(res.X, ref.X), relErr(res.K, ref.K)
				t.Logf("%s B*2^%d Q*2^%d NoScaling=%t X %.4g K %.4g band %.4g", solve.name, scale.b, scale.q, ns, ex, ek, band.KBand())
				if !(ex <= max(newtonTol, 4*band.X) && ek <= max(gainFloor, 4*band.KBand())) {
					t.Errorf("%s B*2^%d Q*2^%d NoScaling=%t X error %g K error %g", solve.name, scale.b, scale.q, ns, ex, ek)
				}
			}
		}
	}
}

func TestCareKleinmanKeepsWarning(t *testing.T) {
	a, b, q0, r, s := careVerifyCaseNamed(t, "ch360").dense()
	n, m := b.Dims()
	ws := NewRiccatiWorkspace(n, m)
	var q mat.Dense
	q.Scale(16, q0)
	ref := riccatiExactReference(true, a, b, &q, r, s, nil, riccatiExactPrec)
	if !ref.OK {
		t.Fatal("missing reference")
	}
	for _, ns := range []bool{false, true} {
		res, err := Care(a, b, &q, r, &RiccatiOpts{NoScaling: ns, S: s, Workspace: ws})
		if !errors.Is(err, ErrAccuracyUnverified) || res == nil {
			t.Fatalf("NoScaling=%t: %v", ns, err)
		}
		if e := relErr(res.K, ref.K); !(e <= gainTol) {
			t.Errorf("NoScaling=%t K error %g", ns, e)
		}
	}
}

func TestCareKleinmanFixedPoint(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{0, 2, 0, -2})
	b := mat.NewDense(2, 1, []float64{1, 0})
	q := mat.NewDense(2, 2, []float64{1, -1, -1, 5})
	r := mat.NewDense(1, 1, []float64{1})
	s := mat.NewDense(2, 1, []float64{0, 1})
	init := mat.NewDense(1, 2, []float64{2, 0})
	x := eyeDense(2)
	want := mat.NewDense(1, 2, []float64{1, 1})
	d := newExtendedCare(a, b, q, r, s)
	y, k, ok := d.solve(xFrom(init, d.a.prec))
	if !ok || !mat.EqualApprox(y.dense(), x, 1e-14) || !mat.EqualApprox(k.dense(), want, 1e-14) {
		t.Fatal("incorrect Kleinman limit")
	}
	bad := mat.NewDense(1, 2, []float64{-1, 0})
	if _, _, ok := d.solve(xFrom(bad, d.a.prec)); ok {
		t.Fatal("accepted unstable gain")
	}
	res := &RiccatiResult{X: mat.NewDense(2, 2, []float64{2, 0, 0, 2}), K: mat.DenseCopyOf(init), Eig: []complex128{-2, -2}}
	if refineCareGain(a, b, q, r, s, res) || !mat.Equal(res.K, init) || res.Eig[0] != -2 {
		t.Fatal("certified a gain for a different X")
	}
	for _, accuracy := range []int{0, 1} {
		cost := mat.DenseCopyOf(x)
		cost.RawMatrix().Data[0] += 1e-9
		res.X, res.K, res.accuracy = cost, mat.DenseCopyOf(init), accuracy
		if !refineCareGain(a, b, q, r, s, res) || !mat.EqualApprox(res.K, want, 1e-14) || res.Eig[0]+res.Eig[1] != -3 {
			t.Fatal("gain or spectrum not updated")
		}
		if res.X != cost || !mat.EqualApprox(res.X, x, 1e-14) || res.accuracy != accuracy {
			t.Fatalf("accuracy %d: got X=%v, accuracy %d", accuracy, mat.Formatted(res.X), res.accuracy)
		}
	}
}

func TestCareKleinmanBeforeAddition(t *testing.T) {
	a := mat.NewDense(1, 1, []float64{-3})
	b, r := eyeDense(1), eyeDense(1)
	q := mat.NewDense(1, 1, []float64{6 + 0x1p-50})
	s := mat.NewDense(1, 1, []float64{-1})
	x := mat.NewDense(1, 1, []float64{1 + 0x1p-52})
	p, err := newRiccatiProblem(a, b, q, r, &RiccatiOpts{S: s, NoScaling: true})
	if err != nil {
		t.Fatal(err)
	}
	p.ws.rChol[0] = 1
	k := p.careGain(x.RawMatrix().Data)
	eig := make([]complex128, 1)
	k, err = p.verifyRiccati(true, x, k, eig, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !p.gainUncertified {
		t.Fatal("lost the gain move when adding a sub-ulp Newton step to X")
	}
	res := p.result(x, k, eig, 1, 0)
	if !refineCareGain(a, b, q, r, s, res) {
		t.Fatal("Kleinman failed")
	}
	want := 0x1p-50 / (3 + math.Sqrt(9+0x1p-50))
	if e := math.Abs(res.K.At(0, 0)/want - 1); !(e <= 1e-14) {
		t.Fatalf("gain error %g", e)
	}
}

func TestCareKleinmanZeroGain(t *testing.T) {
	a := mat.NewDense(1, 1, []float64{-1})
	b, r := eyeDense(1), eyeDense(1)
	s := mat.DenseCopyOf(a)
	q := mat.NewDense(1, 1, []float64{2})
	res := &RiccatiResult{X: eyeDense(1), K: mat.NewDense(1, 1, nil), Eig: make([]complex128, 1)}
	if !refineCareGain(a, b, q, r, s, res) || res.K.At(0, 0) != 0 || res.Eig[0] != -1 {
		t.Fatal("rejected exact zero gain")
	}
}

func TestCareKleinmanGainSolve(t *testing.T) {
	a := mat.NewDense(1, 1, []float64{-1})
	b := mat.NewDense(1, 2, nil)
	r := mat.NewDense(2, 2, []float64{2, 2, 2, 2 + 0x1p-35})
	q := mat.NewDense(1, 1, []float64{4})
	s := mat.NewDense(1, 2, []float64{2, 2})
	for _, e := range []*mat.Dense{nil, eyeDense(1)} {
		res, err := Care(a, b, q, r, &RiccatiOpts{E: e, S: s})
		if err != nil {
			t.Fatal(err)
		}
		if !mat.EqualApprox(res.K, mat.NewDense(2, 1, []float64{1, 0}), 1e-13) {
			t.Errorf("gain %v", mat.Formatted(res.K))
		}
	}
}

func TestCareKleinmanIdentity(t *testing.T) {
	a, b, q0, r, s := careVerifyCaseNamed(t, "ch360").dense()
	n, _ := a.Dims()
	for _, scale := range []float64{0x1p-12, 1, 16} {
		var q mat.Dense
		q.Scale(scale, q0)
		res, err := Lqr(a, b, &q, r, &RiccatiOpts{S: s, NoScaling: true})
		got, e := Lqr(a, b, &q, r, &RiccatiOpts{S: s, NoScaling: true, E: eyeDense(n)})
		if got == nil || res == nil || !errors.Is(e, ErrAccuracyUnverified) && e != nil || (e == nil) != (err == nil) || !mat.Equal(res.X, got.X) || !mat.Equal(res.K, got.K) {
			t.Errorf("Q scale %g: identity changed solution, errors %v and %v", scale, err, e)
		}
	}
}
