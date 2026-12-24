package controlsys

import (
	"errors"
	"fmt"
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

// H2SynResult is an H2-optimal controller, as MATLAB [K,CL,gamma,info] =
// h2syn(P,nmeas,ncont) returns it (see
// https://www.mathworks.com/help/robust/ref/dynamicsystem.h2syn.html):
// X and Y are the state-feedback and filter Riccati solutions and CLPoles
// the closed-loop poles.
type H2SynResult struct {
	K *System
	// CL is the closed loop of P with K from w to z, LFT(P, K), as MATLAB CL.
	CL *System
	// Gamma is ‖CL‖₂, the achieved H2 norm (MATLAB gamma).
	Gamma   float64
	X       *mat.Dense
	Y       *mat.Dense
	CLPoles []complex128

	accuracy int
}

// H2Syn computes the H2-optimal output-feedback controller for the
// generalized plant P whose last nmeas outputs are measurements and last
// ncont inputs are controls, as MATLAB h2syn(P,nmeas,ncont); see
// https://www.mathworks.com/help/robust/ref/dynamicsystem.h2syn.html.
// D12 must have full column rank and D21 full row rank; otherwise H2Syn
// returns ErrInvalidPartition (MATLAB regularizes the plant instead). A
// nonzero D22 is handled by a loop shift: K is designed for D22 = 0 and
// returned as K0 (I + D22 K0)^-1, giving the same closed loop and H2 norm.
//
// A continuous P needs D11 = 0, since otherwise no strictly proper K gives a
// finite H2 norm; K is then strictly proper. A discrete P (Ts > 0) may have
// any D11 and gets the discrete-Riccati (current-estimator) controller,
// which has feedthrough, with X and Y the stabilizing solutions of the
// control and filter DAREs.
//
// CL and Gamma cost one LFT and the Lyapunov solve of H2Norm on the
// closed loop, of twice P's order.
//
// When X or Y is one that Care or Dare return with ErrAccuracyUnverified
// (MATLAB h2syn uses such a solution with a warning), H2Syn returns the full result with ErrAccuracyUnverified: K
// may be inaccurate and CL near the stability boundary only rounded to
// stable. Its gains can also be so large (cheap control) that the
// assembled CL is unstable in float64 though A + B2F and A − LC2 are
// stable; H2Syn then returns a nil result with ErrNotConverged together
// with H2Norm's ErrUnstable. The Riccati errors are otherwise those of
// Care or Dare, with ErrNotStabilizable for an uncontrollable mode of
// the state-feedback equation and ErrNotDetectable for one of the filter
// equation; every error but ErrAccuracyUnverified comes with a nil result.
// Gamma is H2Norm's: when that is uncertified, or its gramian equation is
// within the singular band (then Gamma is from the uncertified gramian),
// H2Syn returns the full result with ErrAccuracyUnverified.
func H2Syn(P *System, nmeas, ncont int) (*H2SynResult, error) {
	res, err := h2Syn(P, nmeas, ncont)
	if err != nil {
		return nil, err
	}
	if res.CL, err = LFT(P, res.K, LFTFeedback{Nu: ncont, Ny: nmeas}); err != nil {
		return nil, fmt.Errorf("H2Syn: closing the loop: %w", err)
	}
	res.Gamma, err = H2Norm(res.CL)
	switch {
	case err == nil:
	case errors.Is(err, ErrAccuracyUnverified):
		res.accuracy = 1
		return res, fmt.Errorf("H2Syn: closed-loop H2 norm: %w", err)
	case errors.Is(err, ErrSingularEquation):
		if g, uerr := h2Norm(res.CL, true); uerr == nil && isFinite(g) {
			res.Gamma, res.accuracy = g, 1
			return res, fmt.Errorf("H2Syn: closed-loop H2 norm from an uncertified gramian (%v): %w", err, ErrAccuracyUnverified)
		}
		fallthrough
	default:
		if res.accuracy != 0 {
			return nil, fmt.Errorf("H2Syn: closed loop of an uncertified Riccati solution: %w: %w", err, ErrNotConverged)
		}
		return nil, fmt.Errorf("H2Syn: %w", err)
	}
	if res.accuracy != 0 {
		return res, fmt.Errorf("H2Syn: Riccati solution not converged: %w", ErrAccuracyUnverified)
	}
	return res, nil
}

func h2Syn(P *System, nmeas, ncont int) (*H2SynResult, error) {
	gp, err := partitionGeneralizedPlant("H2Syn", P, nmeas, ncont)
	if err != nil {
		return nil, err
	}
	if gp.dt == 0 {
		d11Raw := gp.D11.RawMatrix()
		for i := range gp.p1 {
			for j := range gp.m1 {
				if v := d11Raw.Data[i*d11Raw.Stride+j]; math.Abs(v) > 1e-10 {
					return nil, fmt.Errorf("%s: D11[%d,%d] = %g: %w", gp.op, i, j, v, ErrNoFiniteH2Norm)
				}
			}
		}
	}
	if err := gp.requireRegularFeedthrough("D12", "D21"); err != nil {
		return nil, err
	}
	if err := gp.validateControllerChannels(); err != nil {
		return nil, err
	}
	if gp.dt > 0 {
		return h2SynDiscrete(gp)
	}
	n := gp.n
	A := gp.A
	B1, B2 := gp.B1, gp.B2
	C1, C2 := gp.C1, gp.C2
	D12, D21 := gp.D12, gp.D21

	// State-feedback CARE: A'X + XA - (XB2+S1)*R1^{-1}*(B2'X+S1') + Q1 = 0
	Q1 := mulDense(mat.DenseCopyOf(C1.T()), C1)
	R1 := mulDense(mat.DenseCopyOf(D12.T()), D12)
	S1 := mulDense(mat.DenseCopyOf(C1.T()), D12)

	resX, resXErr := solveRiccati(gp.op+": state feedback", true, ErrNotStabilizable, A, B2, Q1, R1, &RiccatiOpts{S: S1})
	if resX == nil {
		return nil, resXErr
	}
	X := resX.X

	// F = -K_care (state feedback gain u = F*x)
	F := mat.NewDense(gp.m2, n, nil)
	F.Scale(-1, resX.K)

	// Filter CARE (dual): Care(A', C2', B1*B1', D21*D21', S=B1*D21')
	Q2 := mulDense(B1, mat.DenseCopyOf(B1.T()))
	R2 := mulDense(D21, mat.DenseCopyOf(D21.T()))
	S2 := mulDense(B1, mat.DenseCopyOf(D21.T()))

	resY, resYErr := solveRiccati(gp.op+": filter", true, ErrNotDetectable, mat.DenseCopyOf(A.T()), mat.DenseCopyOf(C2.T()), Q2, R2, &RiccatiOpts{S: S2})
	if resY == nil {
		return nil, resYErr
	}
	Y := resY.X

	// L = K_dual' (observer gain, n×p2) — matches Lqe convention
	L := mat.DenseCopyOf(resY.K.T())

	var Ak, Bk, Ck *mat.Dense

	// Ak = A + B2*F - L*C2
	BF := mulDense(B2, F)
	LC := mulDense(L, C2)
	Ak = mat.NewDense(n, n, nil)
	Ak.Add(A, BF)
	Ak.Sub(Ak, LC)

	Bk = denseCopy(L)
	Ck = denseCopy(F)

	K, err := gp.newController(Ak, Bk, Ck, nil)
	if err != nil {
		return nil, err
	}

	clPoles, err := gp.closedLoopPoles(Ak, Bk, Ck, nil)
	if err != nil {
		return nil, err
	}

	return &H2SynResult{K: K, X: X, Y: Y, CLPoles: clPoles, accuracy: riccatiAccuracy(resXErr, resYErr)}, nil
}

// h2SynDiscrete returns the discrete H2-optimal controller u = F·x̂(k|k) +
// F0·ŵ(k|k) built on the one-step predictor x̂ (Chen & Francis, Optimal
// Sampled-Data Control Systems, §6.4): with X, F from the control DARE,
// F0 = −(R1 + B2ᵀXB2)⁻¹(B2ᵀXB1 + D12ᵀD11), Y, M from the filter DARE,
// R̃ = C2YC2ᵀ + D21D21ᵀ and L0 = (FYC2ᵀ + F0D21ᵀ)R̃⁻¹, K0 is
// (A + B2F − MC2 − B2L0C2, M + B2L0, F − L0C2, L0).
func h2SynDiscrete(gp *generalizedPlantPartition) (*H2SynResult, error) {
	A := gp.A
	B1, B2 := gp.B1, gp.B2
	C1, C2 := gp.C1, gp.C2
	D11, D12, D21 := gp.D11, gp.D12, gp.D21
	D12t, C2t := mat.DenseCopyOf(D12.T()), mat.DenseCopyOf(C2.T())

	R1 := mulDense(D12t, D12)
	resX, resXErr := solveRiccati(gp.op+": state feedback", false, ErrNotStabilizable, A, B2, mulDense(mat.DenseCopyOf(C1.T()), C1), R1, &RiccatiOpts{S: mulDense(mat.DenseCopyOf(C1.T()), D12)})
	if resX == nil {
		return nil, resXErr
	}
	X := resX.X
	F := mat.DenseCopyOf(resX.K)
	F.Scale(-1, F)

	B2tX := mulDense(mat.DenseCopyOf(B2.T()), X)
	Rx := mulDense(B2tX, B2)
	Rx.Add(Rx, R1)
	F0rhs := mulDense(B2tX, B1)
	F0rhs.Add(F0rhs, mulDense(D12t, D11))
	Rxinv, err := invertSmall(Rx, gp.m2)
	if err != nil {
		return nil, fmt.Errorf("%s: R1 + B2ᵀXB2: %w", gp.op, err)
	}
	F0 := mulDense(Rxinv, F0rhs)
	F0.Scale(-1, F0)

	B1D21t := mulDense(B1, mat.DenseCopyOf(D21.T()))
	resY, resYErr := solveRiccati(gp.op+": filter", false, ErrNotDetectable, mat.DenseCopyOf(A.T()), C2t, mulDense(B1, mat.DenseCopyOf(B1.T())), mulDense(D21, mat.DenseCopyOf(D21.T())), &RiccatiOpts{S: B1D21t})
	if resY == nil {
		return nil, resYErr
	}
	Y := resY.X
	M := mat.DenseCopyOf(resY.K.T())

	Rt := mulDense(mulDense(C2, Y), C2t)
	Rt.Add(Rt, mulDense(D21, mat.DenseCopyOf(D21.T())))
	Rtinv, err := invertSmall(Rt, gp.p2)
	if err != nil {
		return nil, fmt.Errorf("%s: C2YC2ᵀ + D21D21ᵀ: %w", gp.op, err)
	}
	L0 := mulDense(mulDense(F, Y), C2t)
	L0.Add(L0, mulDense(F0, mat.DenseCopyOf(D21.T())))
	L0 = mulDense(L0, Rtinv)

	B2L0 := mulDense(B2, L0)
	Ak := mulDense(B2, F)
	Ak.Add(A, Ak)
	Ak.Sub(Ak, mulDense(M, C2))
	Ak.Sub(Ak, mulDense(B2L0, C2))
	Bk := mat.DenseCopyOf(M)
	Bk.Add(Bk, B2L0)
	Ck := mulDense(L0, C2)
	Ck.Sub(F, Ck)

	K, err := gp.newController(Ak, Bk, Ck, L0)
	if err != nil {
		return nil, err
	}
	clPoles, err := gp.closedLoopPoles(Ak, Bk, Ck, L0)
	if err != nil {
		return nil, err
	}
	return &H2SynResult{K: K, X: X, Y: Y, CLPoles: clPoles, accuracy: riccatiAccuracy(resXErr, resYErr)}, nil
}

// riccatiAccuracy is 1 when a Riccati solution came with
// ErrAccuracyUnverified.
func riccatiAccuracy(errs ...error) int {
	for _, err := range errs {
		if err != nil {
			return 1
		}
	}
	return 0
}
