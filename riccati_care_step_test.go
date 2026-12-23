package controlsys

import (
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestCareStiffFirstStep(t *testing.T) {
	a := mat.NewDense(3, 3, []float64{-1, 1, 0, 0, -100, 1000, 0, 0, -1e4})
	b := mat.NewDense(3, 1, []float64{0, 0, 1e4})
	q := mat.NewDense(3, 3, []float64{1, 0, 0, 0, 2, 0, 0, 0, 3})
	r := mat.NewDense(1, 1, []float64{0.5})
	ref := riccatiExactReference(true, a, b, q, r, nil, nil, riccatiExactPrec)
	if !ref.OK {
		t.Fatal("missing matrix sign reference")
	}
	ws := NewRiccatiWorkspace(4, 2)
	for _, solve := range []struct {
		name string
		fn   func(*mat.Dense, *mat.Dense, *mat.Dense, *mat.Dense, *RiccatiOpts) (*RiccatiResult, error)
	}{{"Care", Care}, {"Lqr", Lqr}} {
		for _, opts := range []*RiccatiOpts{nil, {Workspace: ws}} {
			res, err := solve.fn(a, b, q, r, opts)
			if err != nil {
				t.Fatalf("%s: %v", solve.name, err)
			}
			if ex, ek := relErr(res.X, ref.X), relErr(res.K, ref.K); !(ex <= 1e-12 && ek <= 1e-12) {
				t.Errorf("%s workspace=%t: relative errors X=%g K=%g", solve.name, opts != nil, ex, ek)
			}
			product := complex(1, 0)
			for _, v := range res.Eig {
				if !(real(v) < 0) {
					t.Errorf("%s: unstable pole %v", solve.name, v)
				}
				product *= v
			}
			var loop mat.Dense
			loop.Mul(b, res.K)
			loop.Sub(a, &loop)
			if det := complex(mat.Det(&loop), 0); !(cmplx.Abs(product/det-1) <= 1e-10) {
				t.Errorf("%s: pole product %v, det(A-BK) %v", solve.name, product, det)
			}
		}
	}
}

func TestCareRetainsCertifiedPairWhenNextStepIsLarge(t *testing.T) {
	// After eliminating S, the second mode solves x² = 2⁻⁵². Starting
	// at 1.5 times the root, both Newton steps exceed newtonRefineTol.
	const root = 0x1p-26
	a := mat.NewDense(2, 2, []float64{-1, 1, 0, 0})
	b, r := eyeDense(2), eyeDense(2)
	s := mat.NewDense(2, 2, []float64{0, 0, 1, 0})
	q := mat.NewDense(2, 2, []float64{3, 0, 0, 1 + root*root})
	p, err := newRiccatiProblem(a, b, q, r, &RiccatiOpts{S: s, NoScaling: true})
	if err != nil {
		t.Fatal(err)
	}
	copy(p.ws.rChol, r.RawMatrix().Data)
	x := mat.NewDense(2, 2, []float64{1, 0, 0, 1.5 * root})
	wantX := mat.DenseCopyOf(x)
	wantK := mat.NewDense(2, 2, []float64{1, 1, 0, 1.5 * root})
	eig := make([]complex128, 2)
	k, err := p.acceptRiccati(true, x, eig, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !(p.certStep > newtonRefineTol && p.certStep <= newtonTol) || p.gainUncertified || !mat.Equal(x, wantX) || !mat.Equal(k, wantK) || matchEigenvalues(eig, []complex128{-2, -1.5 * root}, 0) != 0 {
		t.Fatalf("lost certified solution: step=%g X=%v K=%v Eig=%v", p.certStep, mat.Formatted(x), mat.Formatted(k), eig)
	}
}

func TestCareStepKeepsGainUnderCancellation(t *testing.T) {
	// X = sqrt(1 + 2⁻²⁵) rounds to 1 + 2⁻²⁶. Forming K = X - 1
	// after rounding loses about half the significant bits of the gain.
	a := mat.NewDense(1, 1, []float64{-1})
	b, r := eyeDense(1), eyeDense(1)
	q := mat.NewDense(1, 1, []float64{2 + 0x1p-25})
	s := mat.NewDense(1, 1, []float64{-1})
	p, err := newRiccatiProblem(a, b, q, r, &RiccatiOpts{S: s})
	if err != nil {
		t.Fatal(err)
	}
	p.ws.rChol[0] = 1
	ref := riccatiExactReference(true, a, b, q, r, s, nil, riccatiExactPrec)
	if !ref.OK {
		t.Fatal("missing matrix sign reference")
	}
	x := ref.X.RawMatrix().Data
	k := mat.DenseCopyOf(ref.K)
	eig := []complex128{complex(-1-k.At(0, 0), 0)}
	p.refineCareStep(x, x, k, eig)
	if !mat.Equal(k, ref.K) || p.gainUncertified {
		t.Fatalf("overwrote accurate gain with %.17g", k.At(0, 0))
	}
}
