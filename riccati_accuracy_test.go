package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func careVerifyCaseNamed(t *testing.T, name string) careVerifyCase {
	t.Helper()
	for _, tc := range careVerifyCases {
		if tc.name == name {
			return tc
		}
	}
	t.Fatalf("no case %q", name)
	return careVerifyCase{}
}

// Lqg and H2Syn of weakBStall, whose cheap-control gain (‖K‖ = 8e8) leaves
// Newton's method stalled, return the controller with ErrAccuracyUnverified,
// as MATLAB lqg and h2syn use icare's X with a warning. The controller is
// checked by separation: A + B·Cc and A − Bc·C stable, Ac = A + B·Cc − Bc·C.
// The assembled closed loop may be unstable in float64, and H2Syn then
// returns ErrNotConverged.
func TestLqgH2SynUnverifiedRiccati(t *testing.T) { lqgH2SynAccuracy(t, "weakBStall") }

func lqgH2SynAccuracy(t *testing.T, name string) {
	A, B, Q, R, _ := careVerifyCaseNamed(t, name).dense()
	n, _ := A.Dims()
	stable := func(name string, a mat.Matrix) {
		t.Helper()
		var eig mat.Eigen
		if !eig.Factorize(a, mat.EigenNone) {
			t.Fatalf("%s: Eigen failed", name)
		}
		for _, v := range eig.Values(nil) {
			if !(real(v) < 0) {
				t.Fatalf("%s: closed-loop eigenvalue %v", name, v)
			}
		}
	}
	separated := func(name string, ctrl *System, B, C *mat.Dense) {
		t.Helper()
		if !allZeroDense(ctrl.D) {
			t.Fatalf("%s: controller D = %v", name, ctrl.D.RawMatrix().Data)
		}
		var bf, acl, lc, est, want mat.Dense
		bf.Mul(B, ctrl.C)
		acl.Add(A, &bf)
		stable(name+" A + B·Cc", &acl)
		lc.Mul(ctrl.B, C)
		est.Sub(A, &lc)
		stable(name+" A − Bc·C", &est)
		want.Add(&est, &bf)
		if e := relErr(ctrl.A, &want); !(e <= 1e-12) {
			t.Fatalf("%s: Ac ≠ A + B·Cc − Bc·C (rel %g)", name, e)
		}
	}
	sys, err := New(A, B, eyeDense(n), mat.NewDense(n, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	lqg, err := Lqg(sys, blkdiagTest(Q, R), eyeDense(2*n), nil)
	if !errors.Is(err, ErrAccuracyUnverified) || lqg == nil || lqg.accuracy != 1 {
		t.Fatalf("Lqg: result %v, err %v; want the uncertified result with ErrAccuracyUnverified", lqg != nil, err)
	}
	separated("Lqg", lqg.Controller, B, sys.C)

	var chol mat.Cholesky
	if !chol.Factorize(mat.NewSymDense(n, mat.DenseCopyOf(Q).RawMatrix().Data)) {
		t.Fatal("Q not positive definite")
	}
	var U mat.TriDense
	chol.UTo(&U)
	Bp := mat.NewDense(n, 2*n+1, nil)
	Cp := mat.NewDense(2*n+1, n, nil)
	Dp := mat.NewDense(2*n+1, 2*n+1, nil)
	for i := range n {
		Bp.Set(i, i, 1)
		Bp.Set(i, 2*n, B.At(i, 0))
		for j := range n {
			Cp.Set(i, j, U.At(i, j))
		}
		Cp.Set(n+1+i, i, 1)
		Dp.Set(n+1+i, n+i, 1)
	}
	Dp.Set(n, 2*n, math.Sqrt(R.At(0, 0)))
	P, err := New(A, Bp, Cp, Dp, 0)
	if err != nil {
		t.Fatal(err)
	}
	h2, err := h2Syn(P, n, 1)
	if err != nil {
		t.Fatalf("h2Syn: %v", err)
	}
	if h2.accuracy != 1 {
		t.Fatalf("h2Syn: accuracy %d, want 1", h2.accuracy)
	}
	separated("h2Syn", h2.K, B, mat.DenseCopyOf(Cp.Slice(n+1, 2*n+1, 0, n)))
	res, err := H2Syn(P, n, 1)
	if msg := synthesisContractBreach(res != nil, accuracyOfH2Syn(res), err); msg != "" {
		t.Fatalf("H2Syn: %s", msg)
	}
	switch {
	case errors.Is(err, ErrAccuracyUnverified):
		for _, p := range res.CLPoles {
			if !(real(p) < 0) {
				t.Fatalf("H2Syn: closed-loop pole %v", p)
			}
		}
	case !errors.Is(err, ErrUnstable) || !errors.Is(err, ErrNotConverged) || errors.Is(err, ErrNoStabilizing):
		t.Fatalf("H2Syn: err %v, want ErrAccuracyUnverified, or ErrNotConverged with ErrUnstable", err)
	}
}
