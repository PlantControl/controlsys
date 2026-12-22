package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/mat"
)

// C2D converts a continuous-time model to discrete time with sample time
// dt, as MATLAB sysd = c2d(sysc,Ts,opts); see
// https://www.mathworks.com/help/control/ref/dynamicsystem.c2d.html. The zero
// C2DOptions selects zero-order hold, the MATLAB default; MATLAB
// c2d(sysc,Ts,method) is C2D(dt, C2DOptions{Method: method}). Input, output
// and I/O delays become sample delays (fractional ones per opts), internal
// delays stay internal, and a singular-E descriptor model is first reduced as
// MATLAB dss2ss does. A model without internal delays whose full-rank E
// is too ill-conditioned for E⁻¹A (as in TransferFunction; for impulse and
// for a model with I/O delays by impulse, also LU condition estimate 1e6
// or more) is
// discretized from its generalized Schur parts, which keep the poles of the
// pencil (A, E), by every method but least squares (matched from the
// transfer function of the pencil), its I/O delays as for an explicit
// model; the result then has new state coordinates and no state names. The
// split is certified against the descriptor bar: where the stiff and slow
// modes cannot be separated reliably (a split that fails or is not
// certified, for ZOH and FOH within half the decoupling budget), C2D
// returns an error wrapping ErrSchurFailed and a nil model, every method
// alike, except that ZOH, FOH and Tustin of a delay-free model whose LU
// condition estimate is below 1e6 return the model of E⁻¹A with an error
// wrapping ErrAccuracyUnverified, as do ZOH, FOH and Tustin of a model
// with I/O delays there. With internal delays, all
// methods that accept them (ZOH, FOH, Tustin) treat the descriptor part G of H = lft(G, delay) the
// same way from an LU condition estimate of 1e4 and keep the delay feedback;
// below 1e6 a refused split of G returns the model of E⁻¹A with an error
// wrapping ErrAccuracyUnverified. ZOH, FOH and impulse of a stiff A (ρ(A)·dt ≥ 1000) in real Schur
// shape, such as those parts, exponentiate its modes of different scale
// separately; with all modes stiff, any A takes Γ = A⁻¹(e^{A·dt} − I)·B. An already discrete model returns ErrWrongDomain;
// invalid options return ErrInvalidConversionOptions; a result with an Inf or
// NaN entry in any matrix or delay returns ErrOverflow.
//
// ZOH, FOH and Tustin of a continuous model, explicit or descriptor, are
// certified at DC: a nil error means that the DC gain of the
// result, exact for its stored entries, lies entry by entry within the
// descriptor bar u·(‖C_i‖‖M‖‖A‖‖M‖‖B_j‖ + ‖C_i‖‖M‖‖B_j‖ + |D_ij|),
// M = A⁻¹, u = 4(n+5)ε (Frobenius norms of the delay-free sys, row i of C,
// column j of B) of g0 = DCGain of the delay-free sys, plus ε·S_ij, the
// rounding of the result's own entries (Ad, Bd, Cd, Dd):
// S = |Dd| + Σ|Cd||X| + |Cd(I − Ad)⁻¹|·(|Ad||X| + |Bd|), X = (I − Ad)⁻¹Bd,
// counted only where ε·S_ij ≤ √ε·max(|g0_ij|, Σ|C_i||A⁻¹B_j| + |D_ij|).
// With I/O delays the check is on the model returned, its internal delays
// (unity at DC) closed. With internal delays, g0 is the DC gain of sys
// with its delays closed (unity at DC), the pencil [A B2; C2 D22 − I] with
// input [B; D21] and output [C D12], certified by its own solve or else
// its DCGain as a delay-free descriptor, and the bar keeps each delay
// channel k as its own block: u·(ĉ·m̂·â·m̂·b̂ + ĉ·m̂·b̂ + |D_ij|),
// u = 4(n+N+5)ε, with ĉ = [‖C_i‖, |D12_ik|], b̂ = [‖B_j‖; |D21_kj|],
// â = [‖A‖, ‖B2_·k‖; ‖C2_k·‖, |D22_kl|] and m̂ the same block norms of the
// pencil's inverse, so that rescaling a delay channel or the state
// equation, which leaves the model the same, leaves the bar the same; T0
// is the pencil's Σ|C_i||X_j| + |D_ij|. Where C2, D21 and D22 are zero
// the delayed signals vanish, and g0 and the bar are those of the
// delay-free core. An entry where g0 is infinite (a pole at DC) is not
// checked. Without internal delays, a finite entry beside such a pole
// must agree within u·(2|g0 − D| + |D|) with both the exact stored limit
// and DCGain, using each as g0. This check covers orders up to 16 and
// returns the model with ErrAccuracyUnverified if inconclusive. With
// internal delays, mixed gains remain unverified for descriptors and
// unchecked for explicit models. Where the ordinary nonsingular check of
// a ZOH or FOH model with dense A (E⁻¹A of a descriptor)
// without internal delays fails, C2D discretizes its
// real Schur form instead and returns that result where it passes: it has
// new state coordinates and no state names, explicit model or descriptor.
// The model is returned with an error wrapping ErrAccuracyUnverified where
// its DC gain is not within the bar, DCGain fails or is unverified, or the
// split was refused as above. Neither the response away from DC nor the
// state coordinates are certified.
//
// A least-squares fit of a
// descriptor sampled through its pencil is not certified (see C2DFit) and is
// returned with an error wrapping ErrAccuracyUnverified.
//
// Matched (SISO) maps poles and zeros by z = e^{s·dt}, adds zeros at z = −1
// up to relative degree one, and matches the DC gain to DCGain of sys, as
// MATLAB matches the DC gains, through the factors 1 − e^{s·dt} formed
// from the continuous roots (else, where that fails the bar below, those of
// the stored discrete roots, if their DC product rescaled to DCGain is
// within √ε·max(|DCGain|, |product|, Σ|C||X| + |D|) of it). A nil error
// certifies that the DC gain of the result, exact for its stored entries,
// lies within the descriptor bar u·(‖C‖‖M‖‖A‖‖M‖‖B‖ + ‖C‖‖M‖‖B‖ + |D|),
// M = A⁻¹, u = 4(n+5)ε (Frobenius norms of the delay-free sys) of that
// DCGain; where A is exactly singular (decided exactly up to order 16) and
// the exact limit is finite, within u·(2|DCGain − D| + |D|), the floor of
// that bar with the group inverse of A in place of A⁻¹. A pole or zero at DC is the
// stored data's exact limit, as DCGain returns it: where DCGain is 0, ±Inf
// or within ε·(|D| + Σ|C||X|) of 0, the exact expansion of the transfer
// function of sys at s = 0 (order up to 16) gives the order k of its lowest
// term; the roots nearest DC are put at z = 1 exactly, |k| of them net (with
// as many more cancelling pairs as the exact multiplicities allow, where
// that brings the roots' leading coefficient within terms), and the gain
// matches the exact coefficient of that term times dt^−k. A nil error then
// certifies that the result's DC gain is exactly that of sys: at a pole,
// its own exact expansion at z = 1 has order k and a coefficient of that
// sign; at a zero, its DC gain is 0 or within the bar of 0. A root near DC
// but not at it is mapped like any other. Neither the response away from
// DC (the leading coefficient included) nor the root locations are
// certified. The model is returned with an error wrapping
// ErrAccuracyUnverified when DCGain fails or is unverified, or A is
// singular beyond order 16; when the expansion is unavailable or the roots
// cannot hold the order; when the DC product (leading coefficient) of the
// roots mapped is not within √ε·max(|DCGain|, |product|, Σ|C||X| + |D|)
// (√ε·max(|coefficient|, |product|)) of it; or when the DC gain of the
// result is not within the bar (not that of sys). That model is the best
// available but can be poor.
//
// Every other error comes with a nil model.
func (sys *System) C2D(dt float64, opts C2DOptions) (*System, error) {
	if err := requireFiniteSystem("C2D", sys); err != nil {
		return nil, err
	}
	return c2dExit(sys.c2d(dt, opts))
}

// c2dExit maps the result of c2d to that of C2D: errPencilFitUncertified,
// which comes with the fit, becomes ErrAccuracyUnverified.
func c2dExit(out *System, err error) (*System, error) {
	if carriesModel(err) {
		return out, fmt.Errorf("C2D: %v: %w", err, ErrAccuracyUnverified)
	}
	if err != nil {
		return nil, fmt.Errorf("C2D: %w", err)
	}
	return out, nil
}

// c2d is the exit shared by C2D and Makeweight: c2dUngated, with the ZOH,
// FOH or Tustin result of a continuous explicit sys judged against sys
// (explicitHoldCheck). A least-squares fit through a descriptor pencil
// returns errPencilFitUncertified with the model; only C2D (least squares)
// reaches it.
func (sys *System) c2d(dt float64, opts C2DOptions) (*System, error) {
	if !sys.IsDescriptor() && explicitSchurRetried(sys, opts.Method) {
		return sys.c2dExplicitGated(dt, opts, nil)
	}
	out, err := sys.c2dUngated(dt, opts)
	if err != nil || sys.IsDescriptor() || !holdGated(sys, opts.Method) {
		return out, err
	}
	return out, explicitHoldCheck(sys, out)
}

// explicitSchurRetried reports a C2D of the continuous explicit sys by
// method whose result failing holdGate is discretized again in real Schur
// coordinates (c2dExplicitGated): ZOH or FOH without internal delays.
func explicitSchurRetried(sys *System, method C2DMethod) bool {
	switch method {
	case "", C2DMethodZOH, C2DMethodFOH:
	default:
		return false
	}
	return sys.IsContinuous() && !sys.HasInternalDelay()
}

// c2dExplicitGated is c2d of an explicitSchurRetried sys: the model in the
// caller's coordinates and its verdict (explicitHoldCheck), unless that
// model fails holdGate, the gate can pass and A is dense: then the plan
// discretizes the real Schur form of A instead (c2dPlan.discretizeMethod,
// schurOnly), its delays held in those coordinates, and returns that model
// where it passes. Only a model that passes leaves the caller's
// coordinates. A non-nil rec records the coordinates of the result
// (c2dCoords).
func (sys *System) c2dExplicitGated(dt float64, opts C2DOptions, rec *c2dCoords) (*System, error) {
	out, err := sys.c2dRecorded(dt, opts, rec)
	if err != nil {
		return out, err
	}
	if (opts.Method == "" || opts.Method == C2DMethodZOH) && lostZOHTransition(sys, out, dt) {
		return out, holdUnverified("ZOH exceeds the verified range of the state and input matrices")
	}
	gate := newC2DGate(sys)
	gerr := gate.check(out)
	if gerr == nil || gate.err != nil || gate.besidePole != nil || upperQuasiTriangular(sys.A) {
		return out, gerr
	}
	plan, err := newC2DPlan(sys, dt, opts)
	if err != nil {
		return out, gerr
	}
	coords := &c2dCoords{}
	plan.gate, plan.rec, plan.schurOnly = gate, coords, true
	sd, err := plan.run()
	if err != nil || coords.z == nil {
		return out, gerr
	}
	if rec != nil {
		*rec = *coords
	}
	return sd, nil
}

// c2dUngated skips the explicit DC gate for C2DMap, which checks
// against the caller's model. A descriptor sys is gated as in c2d.
func (sys *System) c2dUngated(dt float64, opts C2DOptions) (*System, error) {
	return sys.c2dRecorded(dt, opts, nil)
}

// c2dBasis keeps process fits on the same arithmetic as resampling.
func (sys *System) c2dBasis(dt float64, opts C2DOptions) (*System, error) {
	if err := requireFiniteSystem("C2D", sys); err != nil {
		return nil, err
	}
	return c2dExit(sys.c2dIntermediate(dt, opts))
}

// c2dRecorded is c2d recording, in a non-nil rec, the coordinates the
// result was discretized in (c2dCoords), for C2DMap.
func (sys *System) c2dRecorded(dt float64, opts C2DOptions, rec *c2dCoords) (*System, error) {
	return checkedC2D(sys.c2dUnchecked(dt, opts, c2dModel, rec))
}

func (sys *System) c2dIntermediate(dt float64, opts C2DOptions) (*System, error) {
	return checkedC2D(sys.c2dUnchecked(dt, opts, c2dResample, nil))
}

func checkedC2D(out *System, err error) (*System, error) {
	if err != nil && !carriesModel(err) {
		return nil, err
	}
	if err := finiteConvertedModel(out); err != nil {
		return nil, err
	}
	return out, err
}

func finiteConvertedModel(out *System) error {
	if err := finiteSystemMatrices("result", out, ErrOverflow); err != nil {
		return err
	}
	if !allFinite(out.InputDelay) || !allFinite(out.OutputDelay) ||
		out.Delay != nil && !allFiniteDense(out.Delay) ||
		out.LFT != nil && !allFinite(out.LFT.Tau) {
		return fmt.Errorf("result: delay exceeds float64 range: %w", ErrOverflow)
	}
	return nil
}

// c2dUnguarded is C2D without the check of its result, for Step and Lsim:
// a diverging plant's non-finite samples are reported by their exit check
// (boundedTimeResponse) as ErrOverflow of the response, not of a model.
func (sys *System) c2dUnguarded(dt float64, opts C2DOptions) (*System, error) {
	if err := requireFiniteSystem("C2D", sys); err != nil {
		return nil, err
	}
	return c2dExit(sys.c2dUnchecked(dt, opts, c2dSimulation, nil))
}

// stiffSplitLimit is the ζ″ limit (stiffSplit.within) at which C2D with
// method takes the stiff split's parts: stiffHoldZeta for ZOH and FOH from
// C2D, C2DMap and D2D (public), else 1. Step and Lsim discretize through
// c2dUnguarded and keep 1.
func stiffSplitLimit(method C2DMethod, public bool) float64 {
	if public && (method == "" || method == C2DMethodZOH || method == C2DMethodFOH) {
		return stiffHoldZeta
	}
	return 1
}

// c2dUnchecked leaves the result check to the caller. A non-nil rec
// records the coordinates of the result (c2dCoords).
func (sys *System) c2dUnchecked(dt float64, opts C2DOptions, use c2dUse, rec *c2dCoords) (*System, error) {
	public := use != c2dSimulation
	if public && holdGated(sys, opts.Method) && sys.IsDescriptor() {
		return sys.c2dDescriptorGated(dt, opts, rec)
	}
	if opts.Method != C2DMethodLeastSquares && sys.IsContinuous() {
		limit := stiffSplitLimit(opts.Method, public)
		route := foldInaccuratePartsRiders
		if opts.Method == C2DMethodMatched {
			route = stiffDescriptorPartsRiders
		}
		if sp, ok := route(sys, rec.riders(sys)); ok {
			if err := sp.within(limit); err != nil {
				return nil, err
			}
			normalized, err := normalizeC2DOptions(dt, opts)
			if err != nil {
				return nil, err
			}
			rec.setParts(sp)
			return discretizeStiffDescriptor(sys, sp.parts, dt, normalized)
		}
		px, ok, err := stiffDescriptorExplicit(sys, opts.Method, limit, rec)
		if errors.As(err, new(bandSplitRefused)) {
			err = nil
		}
		if err != nil {
			return nil, err
		}
		if ok {
			sys = px
		}
	}
	if !sys.HasDelay() && !sys.IsDescriptor() && opts.Method != C2DMethodLeastSquares {
		normalized, err := normalizeC2DOptions(dt, opts)
		if err != nil {
			return nil, err
		}
		switch normalized.Method {
		case C2DMethodZOH:
			return sys.discretizeZOHHold(dt, true, use == c2dModel)
		case C2DMethodTustin:
			return use.tustin(sys, dt, normalized.PrewarpFrequency)
		case C2DMethodFOH:
			return sys.discretizeModifiedFOHHold(dt, true)
		case C2DMethodImpulse:
			if sys.IsDiscrete() {
				return nil, fmt.Errorf("system already discrete: %w", ErrWrongDomain)
			}
			return sys.discretizeImpulseParity(dt, nil)
		case C2DMethodMatched:
			return sys.discretizeMatched(dt, sys)
		}
	}
	plan, err := newC2DPlan(sys, dt, opts)
	if err != nil {
		return nil, err
	}
	plan.rec = rec
	plan.use = use
	return plan.run()
}

// c2dDescriptorGated is c2dUnchecked of a public C2D that holdGate judges.
// A delay-free sys takes its stiffDescriptorParts at the stiffPencilSplit
// gate (cond(E) 1e4): the LU fold there is off by cond(E)·ε, beyond the
// descriptor bar, and no hold of the fold recovers it. A split refused at
// an LU condition estimate below foldAccurateECond takes the fold, always
// unverified (its DC can pass while the response off DC is O(1) wrong);
// above it the error stays. Every result is gated (holdGate); a dense
// standard form failing the gate is discretized again in real Schur
// coordinates (c2dPlan.discretizeMethod).
func (sys *System) c2dDescriptorGated(dt float64, opts C2DOptions, rec *c2dCoords) (*System, error) {
	gate := newC2DGate(sys)
	limit := stiffSplitLimit(opts.Method, true)
	original := sys
	if rec == nil && canRefineLFT(sys, dt, opts.Method) {
		rec = &c2dCoords{}
	}
	if !sys.HasDelay() {
		if sp, ok := stiffDescriptorPartsRiders(sys, rec.riders(sys)); ok {
			err := sp.within(limit)
			switch {
			case err == nil:
				normalized, err := normalizeC2DOptions(dt, opts)
				if err != nil {
					return nil, err
				}
				out, err := discretizeStiffDescriptor(sys, sp.parts, dt, normalized)
				if err != nil {
					return nil, err
				}
				rec.setParts(sp)
				return out, gate.check(out)
			case sp.eCond >= foldAccurateECond:
				return nil, err
			}
			gate.refused = err
		}
	} else {
		px, ok, err := stiffDescriptorExplicit(sys, opts.Method, limit, rec)
		if refused, ok := errors.AsType[bandSplitRefused](err); ok {
			gate.refused, err = refused.err, nil
		}
		if err != nil {
			return nil, err
		}
		if ok {
			sys = px
		}
	}
	plan, err := newC2DPlan(sys, dt, opts)
	if err != nil {
		return nil, err
	}
	plan.gate = gate
	plan.rec = rec
	if plan.rec != nil && plan.rec.t != nil && canRefineLFT(original, dt, plan.method) {
		if out, one := plan.refinedLFT(original); out != nil && gate.check(out) == nil {
			rec.setCont(plan.sys, nil, plan.foldScale, plan.reduced)
			rec.gamma1 = one
			return out, nil
		}
	}
	return plan.run()
}

func (sys *System) discretizeTustin(dt, prewarp float64) (*System, error) {
	return c2dModel.tustin(sys, dt, prewarp)
}

func (use c2dUse) tustin(sys *System, dt, prewarp float64) (*System, error) {
	if sys.IsDiscrete() {
		return nil, fmt.Errorf("system already discrete: %w", ErrWrongDomain)
	}
	beta, err := tustinBeta(dt, prewarp)
	if err != nil {
		return nil, err
	}
	if sys.HasInternalDelay() {
		return discretizeWithInternalDelay(sys, dt, C2DOptions{Method: C2DMethodTustin, PrewarpFrequency: prewarp})
	}
	out, err := bilinear(sys, -beta, -1, 1, beta)
	if err != nil {
		return nil, err
	}
	// For a slow scalar pole, round the small change from 1 only once.
	if n, _, _ := sys.Dims(); n == 1 && use != c2dResample {
		a := sys.A.RawMatrix().Data[0]
		if math.Abs(a) <= 0.5*beta {
			den := beta - a
			if isFinite(den) && den > 0 {
				out.A.RawMatrix().Data[0] = 1 + 2*(a/den)
			}
		}
	}
	out.Dt = dt
	policy := newDelayConversionPolicy(dt)
	if out, err = policy.applyDiscreteDelayFields(out, sys); err != nil {
		return nil, err
	}
	propagateNames(out, sys)
	return out, nil
}

func (sys *System) undiscretizeTustin(prewarp float64) (*System, error) {
	if sys.IsContinuous() {
		return nil, fmt.Errorf("system already continuous: %w", ErrWrongDomain)
	}
	beta, err := tustinBeta(sys.Dt, prewarp)
	if err != nil {
		return nil, err
	}
	if sys.HasInternalDelay() {
		return undiscretizeInternalTustin(sys, beta)
	}
	out, err := bilinear(sys, 1, beta, 1, beta)
	if err != nil {
		return nil, err
	}
	out.Dt = 0
	policy := newDelayConversionPolicy(sys.Dt)
	policy.applyContinuousDelayFields(out, sys)
	propagateNames(out, sys)
	return out, nil
}

// bilinear maps (A, B, C, D) to (pbeta·I − 2αβ·W, scaleB·W·B, scaleC·C·W,
// D − C·W·B), W = (A + palpha·I)⁻¹, in the integratorOrder of A.
func bilinear(sys *System, palpha, pbeta, alpha, beta float64) (*System, error) {
	pole := 0.0
	if sys.IsDiscrete() {
		pole = 1
	}
	scaleB, scaleC := beta, 2.0
	if palpha < 0 {
		scaleB, scaleC = -2, -beta
	}
	image := pbeta - 2*alpha*beta/(pole+palpha)
	return integratorBilinear(sys, pole, palpha, image, scaleB, scaleC, func(sys *System) (*System, error) {
		return bilinearInverse(sys, palpha, pbeta, alpha, beta)
	})
}

func bilinearInverse(sys *System, palpha, pbeta, alpha, beta float64) (*System, error) {
	n, m, p := sys.Dims()

	D := denseCopy(sys.D)

	if n == 0 {
		out := &System{
			A: newDense(0, 0),
			B: denseCopy(sys.B),
			C: denseCopy(sys.C),
			D: D,
		}
		propagateNames(out, sys)
		return out, nil
	}

	A := mat.NewDense(n, n, nil)
	A.Copy(sys.A)

	B := denseCopy(sys.B)
	C := denseCopy(sys.C)

	aRaw := A.RawMatrix()
	for i := range n {
		aRaw.Data[i*aRaw.Stride+i] += palpha
	}

	var lu mat.LU
	lu.Factorize(A)
	if luNearSingular(&lu) {
		return nil, fmt.Errorf("bilinear: (palpha·I + A) is singular: %w", ErrSingularTransform)
	}

	if m > 0 {
		err := lu.SolveTo(B, false, B)
		if err != nil {
			return nil, fmt.Errorf("bilinear: LU solve for B failed: %w", ErrSingularTransform)
		}
	}

	if p > 0 && m > 0 {
		D.Mul(C, B)
		D.Scale(-1, D)
		D.Add(D, sys.D)
	}

	twoAB := 2.0 * alpha * beta
	if math.IsInf(twoAB, 0) {
		return nil, fmt.Errorf("bilinear: 2*alpha*beta overflows: %w", ErrOverflow)
	}

	scaleB, scaleC := beta, 2.0
	if palpha < 0 {
		scaleB, scaleC = -2, -beta
	}
	if m > 0 {
		B.Scale(scaleB, B)
	}

	Ainv := mat.NewDense(n, n, nil)
	eye := mat.NewDense(n, n, nil)
	eyeRaw := eye.RawMatrix()
	for i := range n {
		eyeRaw.Data[i*eyeRaw.Stride+i] = 1
	}
	err := lu.SolveTo(Ainv, false, eye)
	if err != nil {
		return nil, fmt.Errorf("bilinear: LU inverse failed: %w", ErrSingularTransform)
	}

	if p > 0 {
		C.Mul(C, Ainv)
		C.Scale(scaleC, C)
	}
	Ainv.Scale(-twoAB, Ainv)
	ainvRaw := Ainv.RawMatrix()
	for i := range n {
		ainvRaw.Data[i*ainvRaw.Stride+i] += pbeta
	}

	if math.IsInf(denseNorm(Ainv), 0) || math.IsNaN(denseNorm(Ainv)) {
		return nil, fmt.Errorf("bilinear: result contains Inf/NaN: %w", ErrOverflow)
	}

	out := &System{A: Ainv, B: B, C: C, D: D}
	propagateNames(out, sys)
	return out, nil
}

// C2DOptions mirrors MATLAB c2dOptions; see
// https://www.mathworks.com/help/control/ref/c2doptions.html. Zero values
// select the MATLAB defaults: Method "" is zero-order hold, ThiranOrder 0
// rounds fractional delays to the nearest sample (tustin and matched only),
// DelayModeling "" models extra delays as internal delays, PrewarpFrequency 0
// (rad/s, tustin only, below Nyquist) disables prewarping, and FitOrder 0
// ("auto") fits least-squares models of the source order n. Above the
// minimal order the fit keeps a redundant near-cancelling pole-zero pair
// whose pole is not imposed stable and can land on or beyond z = −1, as
// MATLAB's can; the MATLAB remedy, reducing FitOrder (or the model, with
// minreal), applies to such unstable poles and z = −1 cancellations.
type C2DOptions struct {
	Method           C2DMethod
	ThiranOrder      int
	DelayModeling    C2DDelayModeling
	PrewarpFrequency float64
	FitOrder         int
}

// C2DMethod names a continuous/discrete conversion method, as the MATLAB
// c2d, d2c and d2d method strings. The empty method selects C2DMethodZOH.
type C2DMethod string

const (
	// C2DMethodZOH assumes piecewise-constant inputs (zero-order hold).
	C2DMethodZOH C2DMethod = "zoh"
	// C2DMethodTustin is the bilinear approximation, optionally prewarped.
	C2DMethodTustin C2DMethod = "tustin"
	// C2DMethodFOH assumes piecewise-linear inputs (triangle approximation).
	C2DMethodFOH C2DMethod = "foh"
	// C2DMethodImpulse is impulse-invariant discretization (c2d only).
	C2DMethodImpulse C2DMethod = "impulse"
	// C2DMethodMatched is zero-pole matching (SISO only).
	C2DMethodMatched C2DMethod = "matched"
	// C2DMethodLeastSquares fits the frequency response up to Nyquist (c2d,
	// SISO only). C2D returns the fit as MATLAB does; C2DFit also reports
	// its quality. A fit through a descriptor pencil returns
	// ErrAccuracyUnverified with the model from both.
	C2DMethodLeastSquares C2DMethod = "least-squares"
)

// C2DDelayModeling selects how C2D models delays that become extra
// discrete delays, as the MATLAB c2dOptions DelayModeling option. The empty
// value selects C2DDelayModelingInternal, the MATLAB default.
type C2DDelayModeling string

const (
	// C2DDelayModelingState models extra delays as additional states.
	C2DDelayModelingState C2DDelayModeling = "state"
	// C2DDelayModelingInternal models extra delays as internal delays.
	C2DDelayModelingInternal C2DDelayModeling = "delay"
)

func mergeDelays(existing, decomposed []float64) []float64 {
	if decomposed == nil {
		return existing
	}
	allZero := true
	for _, v := range decomposed {
		if v != 0 {
			allZero = false
			break
		}
	}
	if allZero {
		return existing
	}
	n := len(decomposed)
	out := make([]float64, n)
	copy(out, decomposed)
	for i := range existing {
		if i < n {
			out[i] += existing[i]
		}
	}
	return out
}

func convertSliceDelayToDiscrete(delay []float64, dt float64, thiranOrder int) ([]float64, error) {
	if delay == nil {
		return nil, nil
	}
	out := make([]float64, len(delay))
	for i, tau := range delay {
		if tau == 0 {
			continue
		}
		samples := tau / dt
		rounded := math.Round(samples)
		if math.Abs(samples-rounded) < 1e-9 {
			out[i] = rounded
		} else if thiranOrder > 0 {
			out[i] = 0
		} else {
			return nil, fmt.Errorf("delay[%d]=%g not integer multiple of dt=%g: %w",
				i, tau, dt, ErrFractionalDelay)
		}
	}
	return out, nil
}

func convertSliceDelayToContinuous(delay []float64, dt float64) []float64 {
	if delay == nil {
		return nil
	}
	out := make([]float64, len(delay))
	for i, d := range delay {
		out[i] = d * dt
	}
	return out
}

func (sys *System) discretizeZOH(dt float64) (*System, error) {
	return sys.discretizeZOHHold(dt, false, true)
}

// discretizeZOHHold is discretizeZOH; own reports that sys is the caller's
// explicit model itself (stiffModalHold's swapFree): C2D's direct path of
// a delay-free explicit model, never a descriptor's fold or parts, whose
// fold with delays takes newC2DPlan. Time responses select their input
// scale separately and keep the ordinary hold as their last estimate.
func (sys *System) discretizeZOHHold(dt float64, own, scale bool) (*System, error) {
	if sys.IsDiscrete() {
		return nil, fmt.Errorf("system already discrete: %w", ErrWrongDomain)
	}
	if err := validateConversionSampleTime(dt); err != nil {
		return nil, err
	}

	if sys.HasInternalDelay() {
		return discretizeWithInternalDelay(sys, dt, C2DOptions{Method: C2DMethodZOH})
	}

	n, m, _ := sys.Dims()

	D := denseCopy(sys.D)
	C := denseCopy(sys.C)

	if n == 0 {
		out := &System{
			A:  newDense(0, 0),
			B:  denseCopy(sys.B),
			C:  C,
			D:  D,
			Dt: dt,
		}
		propagateNames(out, sys)
		return newDelayConversionPolicy(dt).applyDiscreteDelayFields(out, sys)
	}

	if m == 0 {
		Ad, ok := stiffExp(sys.A, dt)
		if !ok {
			Ad = expmScaled(sys.A, dt)
		}
		out := &System{A: Ad, B: denseCopy(sys.B), C: C, D: D, Dt: dt}
		propagateNames(out, sys)
		return newDelayConversionPolicy(dt).applyDiscreteDelayFields(out, sys)
	}

	leaf := zohHoldLeaf
	if scale {
		leaf = zohScaledLeaf
	}
	Ad, gammas, ok := stiffModalHold(sys.A, sys.B, dt, leaf, own)
	var Bd *mat.Dense
	if ok {
		Bd = gammas[0]
	} else {
		Ad, Bd = zohAugmentedMode(sys.A, sys.B, dt, scale)
	}
	out := &System{A: Ad, B: Bd, C: C, D: D, Dt: dt}
	policy := newDelayConversionPolicy(dt)
	out, err := policy.applyDiscreteDelayFields(out, sys)
	if err != nil {
		return nil, err
	}
	propagateNames(out, sys)
	return out, nil
}

// zohAugmented returns e^{a·dt} and ∫₀^dt e^{a·s} ds·b in the integratorOrder
// of a. Scale B in the augmented exponential and recover columns
// separately where their products can leave the normal range.
func zohAugmented(a, b *mat.Dense, dt float64) (ad, bd *mat.Dense) {
	return zohAugmentedMode(a, b, dt, true)
}

func zohAugmentedMode(a, b *mat.Dense, dt float64, scale bool) (ad, bd *mat.Dense) {
	ad, gammas := integratorHold(a, b, dt, func(a, b *mat.Dense) (*mat.Dense, []*mat.Dense) {
		ad, bd := zohAugmentedExp(a, b, dt, scale)
		return ad, []*mat.Dense{bd}
	})
	return ad, gammas[0]
}

func zohAugmentedExp(a, b *mat.Dense, dt float64, scale bool) (ad, bd *mat.Dense) {
	ad, bd, _ = augmentedHoldExp(a, b, dt, scale, 1)
	return ad, bd
}

// For order two a unit link adds the ramp integral. Scaling B scales
// both integrals by the same factor and leaves exp(A·dt) unchanged.
func augmentedHoldExp(a, b *mat.Dense, dt float64, scale bool, order int) (ad, g0, g1 *mat.Dense) {
	n, _ := a.Dims()
	_, m := b.Dims()
	if n == 0 {
		return newDense(0, 0), newDense(0, m), newDense(0, m)
	}
	q := n + order*m
	aug := mat.NewDense(q, q, nil)
	r, ar, br := aug.RawMatrix(), a.RawMatrix(), b.RawMatrix()
	var peak float64
	tiny, finite := false, isFinite(dt)
	for i := range n {
		row := r.Data[i*r.Stride:]
		for j, v := range ar.Data[i*ar.Stride : i*ar.Stride+n] {
			row[j] = v * dt
			if i != j && v != 0 && math.Abs(row[j]) < 0x1p-480 {
				tiny = true
			}
		}
		for j, v := range br.Data[i*br.Stride : i*br.Stride+m] {
			w := v * dt
			row[n+j] = w
			finite = finite && isFinite(v)
			if v != 0 && math.Abs(w) < 0x1p-480 {
				tiny = true
			}
			peak = max(peak, math.Abs(w))
		}
	}
	var columns []zohColumnScale
	var bands bool
	dense := order == 1 && n >= 2 && n <= 16 && m <= 16 && !tiny && peak <= 0x1p480
	check := dense || tiny || n >= 7 && peak != 0 || float64(n)*peak > 0x1p-7
	if order == 2 {
		check = tiny || float64(n)*peak > 10
	}
	if scale && m > 0 && finite && dt > 0 && check {
		// The lower block is zero. It doubles as scratch for the norms.
		work := r.Data[n*r.Stride : n*r.Stride+max(n, m)]
		norm := impl.Dlange(lapack.MaxColumnSum, n, n, r.Data, r.Stride, work)
		if dense && norm >= 0x1p16 && norm <= 0x1p48 && !upperQuasiTriangular(a) {
			if ad, bd := zohDenseHold(a, b, dt, norm); ad != nil {
				return ad, bd, nil
			}
		}
		target := zohScaleTarget(n, norm)
		if order == 2 {
			target = max(5, norm)
		}
		if isFinite(norm) && (tiny || n >= 7 && norm <= 5 || impl.Dlange(lapack.MaxColumnSum, n, m, r.Data[n:], r.Stride, work) > target) {
			bands = norm > zohWideLimit
			var small [8]zohColumnScale
			if m <= len(small) {
				columns = small[:m]
			} else {
				columns = make([]zohColumnScale, m)
			}
			scaleZOHInputs(aug, a, b, dt, target, columns)
		}
		clear(work)
	}
	if order == 2 {
		for j := range m {
			r.Data[(n+j)*r.Stride+n+m+j] = 1
		}
	}
	var eM mat.Dense
	expGuarded(&eM, aug)
	raw := eM.RawMatrix()
	adData := make([]float64, n*n)
	bdData := make([]float64, n*m)
	var ramp []float64
	if order == 2 {
		ramp = make([]float64, n*m)
	}
	for i := range n {
		row := raw.Data[i*raw.Stride:]
		copy(adData[i*n:], row[:n])
		copy(bdData[i*m:], row[n:n+m])
		if order == 2 {
			copy(ramp[i*m:], row[n+m:q])
		}
	}
	restoreHoldColumns(a, b, dt, columns, bands, 1, bdData)
	if order == 2 {
		restoreHoldColumns(a, b, dt, columns, bands, 2, ramp)
		g1 = denseFromData(n, m, ramp)
	}
	return mat.NewDense(n, n, adData), denseFromData(n, m, bdData), g1
}

func restoreHoldColumns(a, b *mat.Dense, dt float64, columns []zohColumnScale, bands bool, order int, bdData []float64) {
	if len(columns) == 0 {
		return
	}
	n, m := b.Dims()
	for j, col := range columns {
		if col.wide {
			v := wideHoldColumn(a, b, j, dt, bands, order)
			if v == nil && bands {
				v = bandedHoldColumn(a, b, j, dt, order)
			}
			if v != nil {
				for i := range n {
					bdData[i*m+j], _ = v[i].Float64()
				}
				continue
			}
		}
		if col.shift != 0 {
			for i := range n {
				bdData[i*m+j] = math.Ldexp(bdData[i*m+j], col.shift)
			}
		}
	}
}

func zohScaleTarget(n int, norm float64) float64 {
	// Keep the Padé degree of moderate inputs. Reducing it can move
	// a pole near one or truncate a long chain.
	if n >= 3 {
		return max(5, norm)
	}
	return max(0x1p-7, norm)
}

func zohPathFloor(a *mat.Dense, e int) int {
	ar := a.RawMatrix()
	path := 0
	for i := range ar.Rows {
		for j, v := range ar.Data[i*ar.Stride : i*ar.Stride+ar.Cols] {
			if i != j && v != 0 {
				path = min(path, math.Ilogb(v)+e-1)
			}
		}
	}
	return (ar.Rows - 1) * path
}

func zohInputScale(b *mat.Dense, j int, dt, target float64, path int) (int, bool) {
	br := b.RawMatrix()
	low, high := 1024, -1075
	for i := range br.Rows {
		x := br.Data[i*br.Stride+j]
		if x != 0 {
			ex := math.Ilogb(x)
			low, high = min(low, ex), max(high, ex)
		}
	}
	if high < -1074 {
		return 0, false
	}
	f, e := math.Frexp(dt)
	tf, te := math.Frexp(target)
	var norm float64
	for i := range br.Rows {
		norm += math.Ldexp(math.Abs(br.Data[i*br.Stride+j]), -high)
	}
	m, adj := math.Frexp(norm * f / tf)
	if m == .5 {
		adj--
	}
	k := high + e + adj - te
	if br.Rows < 7 || target > 5 {
		k = max(0, k)
	}
	base := low + e - 1 - k
	return k, high-low >= 53 || base+path < -970 && (base < -480 || path < -128*(br.Rows-1) || high+e > 480)
}

func zohWideBudget(n, columns int) bool {
	return n <= 64 && columns <= 4_000_000/n/n/(n+132)
}

type zohColumnScale struct {
	shift int
	wide  bool
}

// Scaling the input columns by powers of two leaves Φ unchanged in
// exact arithmetic and keeps large inputs from forcing extra squarings.
func scaleZOHInputs(aug, a, b *mat.Dense, dt, target float64, columns []zohColumnScale) {
	n, m := b.Dims()
	br, raw := b.RawMatrix(), aug.RawMatrix()
	f, e := math.Frexp(dt)
	path := zohPathFloor(a, e)
	used := 0
	for j := range m {
		k, risk := zohInputScale(b, j, dt, target, path)
		if risk && zohWideBudget(n, used+1) {
			used++
			columns[j].wide = true
		}
		// Shifting by one bit saves at most one squaring and can move an exact integrator.
		if k == 0 || k == 1 && !risk {
			continue
		}
		columns[j].shift = k
		for i := range n {
			x, ex := math.Frexp(br.Data[i*br.Stride+j])
			raw.Data[i*raw.Stride+n+j] = math.Ldexp(x*f, e+ex-k)
		}
	}
}

// stiffDescriptorParts returns, for a delay-free descriptor sys with
// full-rank ill-conditioned E, the explicit parts of stiffExplicitParts,
// whose sum has the transfer function and the poles of the pencil (A, E).
// The LU fold E⁻¹A (ToExplicit) of such an E moves the slow poles by
// cond(E)·ε, up to a stability flip, and one matrix exponential of the
// stiff pole beside them loses the slow dynamics to the squarings. ok is
// false when the fold is accurate, E is rank deficient, or the generalized
// Schur form zeroed the stiff part's E (deflated); sp.foldUncertified then
// reports a full-rank E at illConditionedECond or more, in the band below
// foldAccurateECond too (T35VTE): there the fold's error follows
// ε·‖E⁻¹A‖, which cond(E) does not bound. A split that is not
// certified is ok with sp.err set (stiffSplit): the caller returns that
// error, never the parts.
func stiffDescriptorParts(sys *System) (stiffSplit, bool) {
	return stiffDescriptorPartsRiders(sys, nil)
}

// stiffDescriptorPartsRiders is stiffDescriptorParts with the riders of
// stiffExplicitSplitRiders.
func stiffDescriptorPartsRiders(sys *System, riders *mat.Dense) (stiffSplit, bool) {
	return stiffDescriptorPartsCore(sys, riders, splitDefault)
}

func stiffDescriptorPartsCore(sys *System, riders *mat.Dense, use stiffSplitUse) (stiffSplit, bool) {
	if !sys.IsDescriptor() || sys.HasDelay() {
		return stiffSplit{}, false
	}
	sp, ok := stiffExplicitSplitCore(sys, riders, use)
	if !ok || sp.deflated {
		return stiffSplit{foldUncertified: sp.eCond >= illConditionedECond}, false
	}
	return sp, true
}

// foldAccurateECond is the 1-norm condition estimate of E below which C2D
// impulse (with or without I/O delays) takes the LU fold E⁻¹A
// (ToExplicit) of a full-rank E even when stiffDescriptorParts applies.
// The fold's error follows ε·‖E⁻¹A‖, not cond(E)·ε, so it is not bounded
// below this estimate (FW6QOL). Internal-delay descriptors take the split
// of G from illConditionedECond instead (stiffLFTSplit.band), and so do
// descriptors with only I/O delays take the split of their delay-free core
// in C2D, Step, Lsim, Impulse and Initial (ioDelayBand, 6PQQWO); there
// only certified parts return a nil error from the time responses.
// Delay-free ZOH, FOH and Tustin C2D (c2dDescriptorGated)
// and the delay-free Step, Lsim, Impulse and Initial (newPencilRoute) take
// the parts from the stiffPencilSplit gate (cond(E) 1e4) instead; a split
// those refuse below foldAccurateECond returns the fold unverified, above
// it the error. From illConditionedECond the delay-free time responses
// never return the LU fold with a nil error: where the parts do not apply
// (stiffSplit.foldUncertified, a diagonal E included) the fold's response
// is unverified.
const foldAccurateECond = 1e6

// foldInaccurateParts is stiffDescriptorParts for an E whose LU condition
// estimate is foldAccurateECond or more.
func foldInaccurateParts(sys *System) (stiffSplit, bool) {
	return foldInaccuratePartsRiders(sys, nil)
}

// foldInaccuratePartsRiders is foldInaccurateParts with the riders of
// stiffExplicitSplitRiders.
func foldInaccuratePartsRiders(sys *System, riders *mat.Dense) (stiffSplit, bool) {
	if !sys.IsDescriptor() {
		return stiffSplit{}, false
	}
	var lu mat.LU
	lu.Factorize(sys.E)
	if lu.Cond() < foldAccurateECond {
		return stiffSplit{}, false
	}
	return stiffDescriptorPartsRiders(sys, riders)
}

// splitFastPencil returns explicit parts of the fast descriptor part of
// stiffPencilSplit, split again by the ordered generalized Schur form at the
// stiffCut of the moduli of its fold, nominally |λ| < qzLargeRatio·ρ, into
// the modes below the cut and the rest, recursively. Folded whole by
// svdExplicit, a fast part with two stiff singular values of E keeps its
// slower stiff pole only to ε·‖E⁻¹A‖ (1e-6 relative at |λ| ~ 1e4 beside
// 1e15), while the generalized Schur form resolves it to ε relative and the
// triangular fold of the leading block keeps it. zeta is the largest ζ″ of
// the certified splits. A split with modes on both sides of its cut that
// fails or is not certified returns err (errStiffInseparable) with the
// fold, which only TransferFunction, judging the sum, takes. ok is false
// when the fold is exactly singular (deflated).
func splitFastPencil(fast *System) (parts []*System, zeta float64, err error, ok bool) {
	parts, zeta, err, ok, _ = splitFastPencilRiders(fast, nil)
	return
}

// splitFastPencilRiders is splitFastPencil also taking riders (n×r B-like
// columns of fast, nil for none) through each part's transformations, one
// per part.
func splitFastPencilRiders(fast *System, riders *mat.Dense) (parts []*System, zeta float64, err error, ok bool, pr []*mat.Dense) {
	folded, fr, ok := svdExplicitRiders(fast, riders)
	if !ok {
		return nil, 0, nil, false, nil
	}
	whole := func(err error) ([]*System, float64, error, bool, []*mat.Dense) {
		if riders == nil {
			return []*System{folded}, 0, err, true, nil
		}
		return []*System{folded}, 0, err, true, []*mat.Dense{fr}
	}
	n, _, _ := fast.Dims()
	if n == 1 {
		return whole(nil)
	}
	var eig storedEigen
	if !eig.Factorize(folded.A, mat.EigenNone) {
		return whole(nil)
	}
	rho := 0.0
	mods := make([]float64, 0, n)
	for _, l := range eig.Values(nil) {
		rho = math.Max(rho, cmplx.Abs(l))
		mods = append(mods, cmplx.Abs(l))
	}
	cut := stiffCut(mods, qzLargeRatio*rho)
	slow, rest, zeta, rs, rr, err := decomposeGeneralizedQZZetaRiders(fast, func(l complex128) bool {
		return cmplx.Abs(l) < cut
	}, nil, riders)
	if err != nil {
		if !splitsBothSides(mods, cut) {
			return whole(nil)
		}
		return whole(stiffSplitRefusal(err))
	}
	n1, _, _ := slow.Dims()
	n2, _, _ := rest.Dims()
	if n1 == 0 || n2 == 0 {
		return whole(nil)
	}
	restParts, rz, rerr, ok, restRiders := splitFastPencilRiders(rest, rr)
	if !ok {
		return whole(nil)
	}
	if riders != nil {
		pr = append([]*mat.Dense{rs}, restRiders...)
	}
	return append([]*System{slow}, restParts...), math.Max(zeta, rz), rerr, true, pr
}

// discretizeStiffDescriptor discretizes the descriptor sys from its
// stiffDescriptorParts. ZOH, FOH, impulse and Tustin are linear in the
// model, so each part is discretized on its own and the results are
// connected in parallel, with the metadata of sys; the state
// coordinates are those of the parts, so state names are dropped. Matched
// maps the poles and zeros of the transfer function of the pencil.
func discretizeStiffDescriptor(sys *System, parts []*System, dt float64, opts C2DOptions) (*System, error) {
	if opts.Method == C2DMethodMatched {
		return sys.discretizeMatched(dt, sys)
	}
	disc := make([]*System, len(parts))
	for i, part := range parts {
		var d *System
		var err error
		switch opts.Method {
		case C2DMethodTustin:
			d, err = part.discretizeTustin(dt, opts.PrewarpFrequency)
		case C2DMethodFOH:
			d, err = part.discretizeModifiedFOH(dt)
		case C2DMethodImpulse:
			d, err = part.discretizeImpulseParity(dt, nil)
		default:
			d, err = part.discretizeZOH(dt)
		}
		if err != nil {
			return nil, err
		}
		disc[i] = d
	}
	out, err := parallelExplicit(disc)
	if err != nil {
		return nil, err
	}
	out.Dt = dt
	propagateNames(out, sys)
	out.StateName = nil
	return out, nil
}

// stiffDescriptorExplicit returns, for a continuous descriptor with I/O
// delays and no internal ones (with internal ones, stiffLFTExplicit), the
// parallel connection of the stiffDescriptorParts of its delay-free core
// (from an LU condition estimate of E of illConditionedECond; for impulse,
// as for a delay-free descriptor, its foldInaccurateParts), each in real
// Schur form, with
// the delays and names of sys and no state names: an explicit model with
// the transfer function and poles of the pencil for the delay paths of
// C2D (and so of Step and Lsim, which discretize through it), which would
// otherwise fold E⁻¹A. Upper quasi-triangular, it lets
// the hold discretize its stiff and slow modes separately
// (stiffModalHold). Matched is left to newC2DPlan, which keeps the
// transfer function of the pencil. A split not certified within limit
// (stiffSplit.within) returns its error, as bandSplitRefused below
// foldAccurateECond: the caller then takes the LU fold, unverified. A
// non-nil rec records the map of the descriptor state into the state of
// the result.
func stiffDescriptorExplicit(sys *System, method C2DMethod, limit float64, rec *c2dCoords) (*System, bool, error) {
	if method == C2DMethodMatched || !sys.IsDescriptor() || !sys.HasDelay() {
		return nil, false, nil
	}
	if sys.LFT != nil {
		if method == C2DMethodImpulse {
			return nil, false, nil
		}
		return stiffLFTExplicitWithin(sys, limit, rec)
	}
	route := stiffDescriptorPartsRiders
	if method == C2DMethodImpulse {
		route = foldInaccuratePartsRiders
	}
	sp, ok := route(ioDelayFreeCore(sys), rec.riders(sys))
	if !ok {
		return nil, false, nil
	}
	if err := sp.within(limit); err != nil {
		if sp.eCond < foldAccurateECond {
			return nil, false, bandSplitRefused{err}
		}
		return nil, false, err
	}
	parts := slices.Clone(sp.parts)
	zs := make([]*mat.Dense, len(parts))
	for i, part := range parts {
		if parts[i], zs[i], ok = realSchurPartZ(part); !ok {
			return nil, false, nil
		}
	}
	out, err := parallelExplicit(parts)
	if err != nil {
		return nil, false, nil
	}
	propagateNames(out, sys)
	out.StateName = nil
	delays := sys.Copy()
	out.Delay, out.InputDelay, out.OutputDelay = delays.Delay, delays.InputDelay, delays.OutputDelay
	rec.setSchurParts(sp, zs)
	return out, true, nil
}

// ioDelayFreeCore returns sys without its I/O delays (Delay, InputDelay,
// OutputDelay) when it has no LFT; otherwise sys itself.
func ioDelayFreeCore(sys *System) *System {
	if sys.LFT != nil {
		return sys
	}
	core := *sys
	core.Delay, core.InputDelay, core.OutputDelay = nil, nil, nil
	return &core
}

// realSchurPart returns the explicit part, if its A is not already upper
// quasi-triangular, in the coordinates of the real Schur form of A.
func realSchurPart(part *System) (*System, bool) {
	out, _, ok := realSchurPartZ(part)
	return out, ok
}

// realSchurPartZ is realSchurPart also returning the Schur vectors Z (the
// part's state is Z times the result's); nil when part is returned as is.
func realSchurPartZ(part *System) (*System, *mat.Dense, bool) {
	if upperQuasiTriangular(part.A) {
		return part, nil, true
	}
	n, m, p := part.Dims()
	t, z, ok := realSchur(part.A)
	if !ok {
		return nil, nil, false
	}
	Z := mat.NewDense(n, n, z)
	out := part.Copy()
	out.A = mat.NewDense(n, n, t)
	if m > 0 {
		out.B.Mul(Z.T(), part.B)
	}
	if p > 0 {
		out.C.Mul(part.C, Z)
	}
	out.StateName = nil
	return out, Z, true
}

// parallelExplicit returns the explicit parallel connection of parts with
// equal input and output counts: block-diagonal A, stacked B, adjacent C
// columns and summed D.
func parallelExplicit(parts []*System) (*System, error) {
	_, m, p := parts[0].Dims()
	n := 0
	for _, part := range parts {
		k, _, _ := part.Dims()
		n += k
	}
	A, B, C, D := newDense(n, n), newDense(n, m), newDense(p, n), newDense(p, m)
	off := 0
	for _, part := range parts {
		k, _, _ := part.Dims()
		if k > 0 {
			A.Slice(off, off+k, off, off+k).(*mat.Dense).Copy(part.A)
			if m > 0 {
				B.Slice(off, off+k, 0, m).(*mat.Dense).Copy(part.B)
			}
			if p > 0 {
				C.Slice(0, p, off, off+k).(*mat.Dense).Copy(part.C)
			}
		}
		if p > 0 && m > 0 {
			D.Add(D, part.D)
		}
		off += k
	}
	return newNoCopy(A, B, C, D, parts[0].Dt)
}

func discretizeWithInternalDelay(sys *System, dt float64, opts C2DOptions) (*System, error) {
	return discretizeInternalModel(sys, dt, opts)
}

func isStrictlyUpperTriangular(m *mat.Dense) bool {
	if m == nil {
		return true
	}
	raw := m.RawMatrix()
	for i := 0; i < raw.Rows; i++ {
		bound := min(raw.Cols-1, i)
		row := raw.Data[i*raw.Stride:]
		for j := 0; j <= bound; j++ {
			if row[j] != 0 {
				return false
			}
		}
	}
	return true
}

// D2COptions mirrors MATLAB d2cOptions. The zero Method selects zero-order
// hold, the MATLAB default; PrewarpFrequency is in rad/s, applies only to
// Tustin, and must be below Nyquist.
type D2COptions struct {
	Method           C2DMethod
	PrewarpFrequency float64
}

// D2C converts a discrete-time model to continuous time, as MATLAB
// sysc = d2c(sysd,opts); see
// https://www.mathworks.com/help/control/ref/dynamicsystem.d2c.html.
// Methods are zoh (the zero-value default), tustin, foh and matched.
// Delays of k samples become delays of k·Ts seconds; internal delays stay
// internal, inverting C2D, except that matched rejects them as MATLAB does.
// Matched maps poles and zeros by s = log(z)/Ts and matches the DC gain to
// DCGain of sys at z = 1 under the contract of C2D's matched method, with
// M = (I − A)⁻¹ and the pencil term ‖A‖ + ‖E‖ (‖E‖ = √n for E = I) in the
// bar; the model is returned with an error wrapping ErrAccuracyUnverified
// in the cases C2D lists. An already continuous model returns
// ErrWrongDomain. A result with an Inf or NaN entry in any matrix or
// delay returns ErrOverflow. Folding a full-rank descriptor with an LU condition
// estimate of E of 1e4 or more returns the converted model with
// ErrAccuracyUnverified. Every other error comes with a nil model.
func (sys *System) D2C(opts D2COptions) (*System, error) {
	if err := requireFiniteSystem("D2C", sys); err != nil {
		return nil, err
	}
	out, err := sys.d2c(opts)
	if carriesModel(err) {
		return out, fmt.Errorf("D2C: %v: %w", err, ErrAccuracyUnverified)
	}
	if err != nil {
		return nil, fmt.Errorf("D2C: %w", err)
	}
	return out, discreteFoldWarning("D2C", sys)
}

// Judge the source after conversion so a warning cannot interrupt the
// second half of D2D or discard a state map. Singular descriptors take the reduction path.
func discreteFoldWarning(op string, sys *System) error {
	if !sys.IsDescriptor() {
		return nil
	}
	var lu mat.LU
	lu.Factorize(sys.E)
	if lu.Cond() < illConditionedECond || eRankDeficient(sys.E, &lu) {
		return nil
	}
	return fmt.Errorf("%s: LU condition estimate of E %.3g in discrete descriptor fold: %w", op, lu.Cond(), ErrAccuracyUnverified)
}

// d2c is the exit shared by D2C, D2CMap and D2D.
func (sys *System) d2c(opts D2COptions) (*System, error) {
	plan, err := newD2CPlan(sys, opts)
	if err != nil {
		return nil, err
	}
	out, err := plan.run()
	if err != nil && !carriesModel(err) {
		return nil, err
	}
	if err := finiteConvertedModel(out); err != nil {
		return nil, err
	}
	return out, err
}

func (sys *System) d2cZOH() (*System, error) {
	return sys.d2cZOHRobust()
}

func d2cPropagateDelays(out, sys *System, dt float64) {
	policy := newDelayConversionPolicy(dt)
	policy.applyContinuousDelayFields(out, sys)
}

// D2DOptions mirrors MATLAB d2dOptions. The zero Method selects zero-order
// hold, the MATLAB default; PrewarpFrequency is in rad/s and applies only to
// Tustin.
type D2DOptions struct {
	Method           C2DMethod
	PrewarpFrequency float64
}

// D2D resamples a discrete-time model to sample time dt, as MATLAB
// sys1 = d2d(sys,Ts,opts); see
// https://www.mathworks.com/help/control/ref/dynamicsystem.d2d.html. It
// converts with D2C and back with C2D using opts.Method, which must be zoh
// (the zero-value default) or tustin; a same-rate request returns a copy.
// The C2D of an explicit intermediate takes no DC check: D2D does not
// certify the DC gain of its result. When the rate changes, folding an
// ill-conditioned descriptor returns the resampled model with
// ErrAccuracyUnverified under the same rule as D2C.
func (sys *System) D2D(dt float64, opts D2DOptions) (*System, error) {
	if err := requireFiniteSystem("D2D", sys); err != nil {
		return nil, err
	}
	plan, err := newD2DPlan(sys, dt, C2DOptions{Method: opts.Method, PrewarpFrequency: opts.PrewarpFrequency})
	if err == nil {
		var out *System
		if out, err = plan.run(); err == nil {
			if out.Dt == sys.Dt {
				return out, nil
			}
			return out, discreteFoldWarning("D2D", sys)
		}
	}
	return nil, fmt.Errorf("D2D: %w", err)
}
