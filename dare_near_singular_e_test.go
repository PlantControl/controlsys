package controlsys

import (
	"math/cmplx"

	"plantcontrol.org/v1/gonum/mat"
)

// descriptorDareDoublingBig returns the stabilizing solution of the Dare
// with E and cross term S (nil for none) by SDA doubling (dareDoublingHB)
// on the explicit model E⁻¹A, E⁻¹B formed in hbPrec bits, never rounded:
// the descriptor X = E⁻ᵀYE⁻¹, Y = EᵀXE, K and the spectral radius of
// E⁻¹(A − BK). ok reports convergence to a positive definite Y with a
// stable closed loop.
func descriptorDareDoublingBig(A, B, Q, R, S, E *mat.Dense) (X, Y, K *mat.Dense, rho float64, ok bool) {
	e := hbFrom(E)
	a, b, r, s := hbSolve(e, hbFrom(A)), hbSolve(e, hbFrom(B)), hbFrom(R), hbFrom(S)
	y, conv := dareDoublingHB(a, b, hbFrom(Q), r, s, 120)
	if !conv {
		return nil, nil, nil, 0, false
	}
	btx := hbMul(b.t(), y)
	rh := hbMul(btx, a)
	if s.r > 0 {
		rh = hbAdd(rh, s.t(), 1)
	}
	k := hbSolve(hbAdd(r, hbMul(btx, b), 1), rh)
	var ed mat.Eigen
	if !ed.Factorize(hbDense(hbAdd(a, hbMul(b, k), -1)), mat.EigenNone) {
		return nil, nil, nil, 0, false
	}
	for _, v := range ed.Values(nil) {
		rho = max(rho, cmplx.Abs(v))
	}
	z := hbSolve(e.t(), y)
	X = hbDense(hbSolve(e.t(), z.t()).t())
	symmetrize(X.RawMatrix().Data, X.RawMatrix().Rows, X.RawMatrix().Cols)
	return X, hbDense(y), hbDense(k), rho, rho < 1 && hbPositiveDefinite(y)
}
