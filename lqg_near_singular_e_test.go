package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// descriptorNoiseGainBig is Lqg's current-estimator noise gain
// (R + BᵀXB)⁻¹BᵀX of the descriptor Dare solution X with cross term S
// (nil for none), all in hbPrec bits: Y by SDA doubling on E⁻¹A, E⁻¹B
// (never rounded), X = E⁻ᵀYE⁻¹.
func descriptorNoiseGainBig(A, B, Q, R, S, E *mat.Dense) (*mat.Dense, bool) {
	e, b := hbFrom(E), hbFrom(B)
	y, conv := dareDoublingHB(hbSolve(e, hbFrom(A)), hbSolve(e, b), hbFrom(Q), hbFrom(R), hbFrom(S), 120)
	if !conv {
		return nil, false
	}
	x := hbSolve(e.t(), hbSolve(e.t(), y).t()).t()
	btx := hbMul(b.t(), x)
	return hbDense(hbSolve(hbAdd(hbFrom(R), hbMul(btx, b), 1), btx)), true
}

// checkLqgCurrentNoiseGain runs Lqg Current on (A, B, C, 0, E) with
// weights [Q S; Sᵀ R] (S nil for none), blkdiag(I, Rn) and requires Xc and K
// within newtonTol of the 320-bit doubling oracles, and Kw too unless the
// result is unverified.
func checkLqgCurrentNoiseGain(t *testing.T, A, B, C, E, Q, R, S, Rn *mat.Dense) {
	t.Helper()
	n, m := B.Dims()
	p, _ := C.Dims()
	sys, err := NewDescriptor(A, B, C, mat.NewDense(p, m, nil), E, 1)
	if err != nil {
		t.Fatal(err)
	}
	qxu := mat.NewDense(n+m, n+m, nil)
	setBlock(qxu, 0, 0, Q)
	setBlock(qxu, n, n, R)
	if S != nil {
		setBlock(qxu, 0, n, S)
		setBlock(qxu, n, 0, mat.DenseCopyOf(S.T()))
	}
	qwv := eyeDense(n + p)
	setBlock(qwv, n, n, Rn)
	want, ok := descriptorNoiseGainBig(A, B, Q, R, S, E)
	if !ok {
		t.Fatal("doubling oracle does not converge")
	}
	_, wantY, wantK, rho, ok := descriptorDareDoublingBig(A, B, Q, R, S, E)
	if !ok {
		t.Fatalf("doubling oracle: no stabilizing solution (ρ %.3g)", rho)
	}
	res, err := acceptUnverifiedLqg(Lqg(sys, qxu, qwv, &LqgOpts{Current: true}))
	if err != nil {
		t.Fatal(err)
	}
	kw, _ := res.Kw()
	for _, d := range []struct {
		name      string
		got, want *mat.Dense
	}{{"Xc", res.Xc, wantY}, {"K", res.K, wantK}, {"Kw", kw, want}} {
		if d.name == "Kw" && res.accuracy != 0 {
			continue
		}
		if rel := relErr(d.got, d.want); !(rel <= newtonTol) {
			t.Errorf("%s off by %.3g", d.name, rel)
		}
	}
}
