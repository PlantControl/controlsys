package controlsys

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"slices"
	"sort"
	"sync/atomic"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/mat"
)

// NormH2 selects the H2 norm in Norm; pass math.Inf(1) for the L∞ norm.
const NormH2 = 2

// Norm returns the H2 norm (normType 2) or the L∞ norm (normType +Inf) of
// sys, following MATLAB norm
// (https://www.mathworks.com/help/control/ref/dynamicsystem.norm.html).
//
// For a stable model the H2 norm is H2Norm's, with its error, so it carries
// H2Norm's accuracy contract. The H2 norm of an unstable model is +Inf,
// with a nil error, where unstable means IsStable is false, which holds
// within rounding of its band: a model
// within that rounding of the band edge can return +Inf although its exact
// poles are stable, or a finite norm although they are not. The L∞ norm is the peak gain
// over frequency without regard to stability; it equals the H∞ norm for
// stable models and is +Inf when a pole lies on the stability boundary
// (imaginary axis or unit circle). I/O delays are handled as in HinfNorm.
// For continuous internal-delay models the
// peak is computed as HinfNorm describes, stable or not; it is +Inf when the
// characteristic function det(sI−A)·det(I − H22(s)Δ(s)) has a root on the
// imaginary axis, which like the rational case counts hidden modes.
//
// A descriptor model with nonsingular E is reduced to (E⁻¹A, E⁻¹B, C, D),
// which has the same transfer function and poles. Singular E, or E whose
// condition estimate exceeds 1/√eps after exact power-of-two row and column
// equilibration of the pencil, returns ErrDescriptorUnsupported wrapping
// ErrDescriptorSingular. The same holds for H2Norm and HinfNorm.
func Norm(sys *System, normType float64) (float64, error) {
	if err := requireFiniteSystem("Norm", sys); err != nil {
		return 0, err
	}
	if normType == 2 {
		norm, err := H2Norm(sys)
		if errors.Is(err, ErrUnstable) {
			return math.Inf(1), nil
		}
		return norm, err
	}
	if math.IsInf(normType, 1) {
		norm, _, err := linfNorm(sys)
		return norm, err
	}
	return 0, fmt.Errorf("Norm: normType is %g, want 2 or Inf: %w", normType, ErrInvalidArgument)
}

// H2Norm computes the H2 norm of a stable LTI system. A model IsStable
// rejects, within IsStable's rounding of its band, returns ErrUnstable.
//
// For continuous systems with D ≠ 0, or with a delayed direct feedthrough
// through internal delays, the H2 norm is infinite. Input, output and I/O
// delays do not change the H2 norm. Discrete internal delays are absorbed
// exactly; continuous strictly proper internal-delay models return
// ErrContinuousInternalDelay. Descriptor models are handled as in Norm.
// A norm beyond float64 range returns ErrOverflow.
//
// The observability gramian comes from Lyap or DLyap and carries their
// certificate: a gramian equation within the singular band returns
// ErrSingularEquation, an uncertified one the norm with
// ErrAccuracyUnverified.
//
// With a nil error the norm is accurate to 10⁻⁵ relative. A norm that the
// float64 gramian cannot resolve is recomputed from the refined
// double-double observability gramian; when it is below that resolution
// too, about 1.6·10⁻¹²·√(n/4)·‖B‖_F·‖Wo‖_F^½, or the refined gramian fails,
// the value is returned with ErrAccuracyUnverified. A model whose strictly
// proper part C·(sI − A)⁻¹·B is exactly zero on the stored data, decided in
// exact arithmetic for up to 32 states, returns 0 (‖D‖_F when discrete)
// with a nil error.
func H2Norm(sys *System) (float64, error) {
	return h2Norm(sys, false)
}

// h2Norm is H2Norm, with the gramian's Lyapunov certificate skipped when
// uncertified is set (H2Syn's closed-loop Gamma when H2Norm bands).
func h2Norm(sys *System, uncertified bool) (float64, error) {
	h, _, err := h2NormRouted(sys, uncertified)
	return h, err
}

// h2NormRouted is h2Norm with the route of its result (hsvRoute values:
// the tiers are HSV's). The uncertified path keeps the plain computation.
func h2NormRouted(sys *System, uncertified bool) (float64, hsvRoute, error) {
	base := hsvRouteBase
	if err := requireFiniteSystem("H2Norm", sys); err != nil {
		return 0, base, err
	}
	sys, err := normExplicitForm(sys, "H2Norm")
	if err != nil {
		return 0, base, err
	}
	if sys.HasInternalDelay() && sys.IsContinuous() &&
		(!allZeroDense(sys.D) || lftHasDirectFeedthrough(sys.LFT)) {
		return math.Inf(1), base, nil
	}
	sys, err = finiteDimensionalModel(sys, "H2Norm")
	if err != nil {
		return 0, base, err
	}
	policy := newEnergyAnalysisPolicy(sys)
	policy.uncertified = uncertified
	n, m, p := policy.n, policy.m, policy.p

	if n == 0 || m == 0 || p == 0 {
		if sys.IsContinuous() && !allZeroDense(sys.D) {
			return math.Inf(1), base, nil
		}
		norm := frobNormD(sys.D, p, m)
		if math.IsInf(norm, 0) {
			return 0, base, fmt.Errorf("H2Norm: norm exceeds float64 range: %w", ErrOverflow)
		}
		return norm, base, nil
	}

	if err := policy.requireStable(ErrUnstable); err != nil {
		return 0, base, err
	}

	if sys.IsContinuous() && !allZeroDense(sys.D) {
		return math.Inf(1), base, nil
	}

	sys, _, _ = normIOBasis(sys, gramianIOExponents)
	policy.sys = sys
	B, eB := pow2Scaled(sys.B)
	X, eC, err := policy.scaledGramian(GramObservability)
	err, unv := unverifiedLyapunov(err)
	if err != nil {
		return 0, base, err
	}

	xb := make([]float64, n*m)
	xRaw := X.RawMatrix()
	bRaw := B.RawMatrix()
	blas64.Gemm(blas.NoTrans, blas.NoTrans, 1,
		blas64.General{Rows: n, Cols: n, Stride: xRaw.Stride, Data: xRaw.Data},
		blas64.General{Rows: n, Cols: m, Stride: bRaw.Stride, Data: bRaw.Data},
		0, blas64.General{Rows: n, Cols: m, Stride: m, Data: xb})

	tr := 0.0
	for i := range n {
		for j := range m {
			tr += bRaw.Data[i*bRaw.Stride+j] * xb[i*m+j]
		}
	}
	if tr < 0 {
		tr = 0
	}
	norm := math.Ldexp(math.Sqrt(tr), eB+eC)
	if sys.IsDiscrete() {
		norm = math.Hypot(norm, frobNormD(sys.D, p, m))
	}
	if math.IsInf(norm, 0) || math.IsNaN(norm) {
		return 0, base, fmt.Errorf("H2Norm: norm exceeds float64 range: %w", ErrOverflow)
	}
	if unv != nil {
		return norm, base, fmt.Errorf("H2Norm: %w", unv)
	}
	if uncertified {
		return norm, base, nil
	}
	if zeroDense(sys.B) || zeroDense(sys.C) {
		return norm, hsvRouteZero, nil
	}
	e := eB + eC
	bn := mat.Norm(B, 2)
	dn := frobNormD(sys.D, p, m)
	if !sys.IsDiscrete() {
		dn = 0
	}
	if h2PlainResolved(n, math.Ldexp(norm, -e), bn*bn*mat.Norm(X, 2)) {
		return norm, hsvRoutePlain, nil
	}
	hs, terms, eR, err := refinedH2(sys)
	if err != nil {
		return norm, hsvRouteCoreFailed, fmt.Errorf("H2Norm: refined gramian failed (%v), plain-path value not verified: %w", err, ErrAccuracyUnverified)
	}
	refined := math.Hypot(math.Ldexp(hs, eR), dn)
	if math.IsInf(refined, 0) || math.IsNaN(refined) {
		return 0, base, fmt.Errorf("H2Norm: norm exceeds float64 range: %w", ErrOverflow)
	}
	if h2DDResolved(n, math.Hypot(hs, math.Ldexp(dn, -eR)), terms) {
		return refined, hsvRouteCore, nil
	}
	if exactZeroTransfer(sys.A, sys.B, sys.C) == transferZero {
		return dn, hsvRouteZero, nil
	}
	return refined, hsvRouteFloor, fmt.Errorf("H2Norm: norm below the double-double resolution of the observability gramian, not resolved to %g relative: %w", hsvTau, ErrAccuracyUnverified)
}

// pow2Scaled returns M·2⁻ᵉ and e, with 2ᵉ the power of two just above
// max|M|, so that quadratic forms in the result cannot overflow; e = 0 for
// a zero matrix.
func pow2Scaled(M *mat.Dense) (*mat.Dense, int) {
	amax := maxAbsDense(M)
	if !(amax > 0) || math.IsInf(amax, 0) {
		return M, 0
	}
	_, e := math.Frexp(amax)
	r, c := M.Dims()
	raw := M.RawMatrix()
	data := make([]float64, r*c)
	for i := range r {
		for j, x := range raw.Data[i*raw.Stride : i*raw.Stride+c] {
			data[i*c+j] = math.Ldexp(x, -e)
		}
	}
	return mat.NewDense(r, c, data), e
}

// HSV computes the Hankel singular values of a stable LTI system in descending order.
//
// Discrete internal delays are absorbed exactly, so the result has one value
// per original state plus one per delay sample. Continuous internal-delay
// models return ErrContinuousInternalDelay. A value beyond float64 range
// returns ErrOverflow. The gramians carry Lyap's (DLyap's) certificate: an
// equation within its singular band returns ErrSingularEquation, an
// uncertified gramian the values with ErrAccuracyUnverified.
//
// With a nil error σ₁ is accurate to 10⁻⁵ relative, and every value to
// max(10⁻⁵·σ₁, 4·√n·2⁻⁵⁰·T), T = √(‖Wc‖_F·‖Wo‖_F) the gramian scale in the
// stored coordinates. Values that float64 gramians cannot resolve are
// recomputed from Balreal's refined double-double gramians; when σ₁ is
// below their resolution too, about 1.6·10⁻¹²·√(n/4)·T, or the refined
// gramians fail, the values are returned with ErrAccuracyUnverified. A
// model whose transfer function is exactly zero on the stored data,
// decided in exact arithmetic for up to 32 states, returns zeros with a
// nil error.
func HSV(sys *System) ([]float64, error) {
	hsv, _, err := hsvRouted(sys)
	return hsv, err
}

// hsvRoute names how HSV produced its result.
type hsvRoute int

const (
	// hsvRouteBase: an error, a model with no states, or Lyap's uncertified
	// values, all as before the resolution tiers.
	hsvRouteBase hsvRoute = iota
	// hsvRoutePlain: float64 gramians with both Cholesky factors, within γₙ.
	hsvRoutePlain
	// hsvRouteCore: Balreal's refined gramian path, σ̃₁ resolved.
	hsvRouteCore
	// hsvRouteFloor: σ̃₁ below the double-double resolution, not exactly zero.
	hsvRouteFloor
	// hsvRouteZero: the transfer function is exactly zero.
	hsvRouteZero
	// hsvRouteCoreFailed: the refined gramian path returned an error.
	hsvRouteCoreFailed
	// hsvRouteDelayed: Covar of a continuous model with external delays
	// below the plain gate; it has no refined path.
	hsvRouteDelayed
)

func hsvRouted(sys *System) ([]float64, hsvRoute, error) {
	hsv, route, err := hsvTiered(sys)
	for _, s := range hsv {
		if !isFinite(s) {
			return nil, route, fmt.Errorf("HSV: Hankel singular value exceeds float64 range: %w", ErrOverflow)
		}
	}
	return hsv, route, err
}

func hsvTiered(sys *System) ([]float64, hsvRoute, error) {
	base := hsvRouteBase
	if err := requireFiniteSystem("HSV", sys); err != nil {
		return nil, base, err
	}
	if err := newDescriptorPolicy(sys).requireStandard("HSV"); err != nil {
		return nil, base, err
	}
	sys, err := finiteDimensionalModel(sys, "HSV")
	if err != nil {
		return nil, base, err
	}
	policy := newEnergyAnalysisPolicy(sys)
	n := policy.n
	if n == 0 {
		return nil, base, nil
	}

	if err := policy.requireStable(ErrUnstable); err != nil {
		return nil, base, err
	}

	Wc, eB, err := policy.scaledGramian(GramControllability)
	err, unvC := unverifiedLyapunov(err)
	if err != nil {
		return nil, base, err
	}
	Wo, eC, err := policy.scaledGramian(GramObservability)
	err, unvO := unverifiedLyapunov(err)
	if err != nil {
		return nil, base, err
	}

	hsv, chol, err := hsvFromGramians(Wc, Wo, n, eB+eC)
	if err != nil {
		return nil, base, err
	}
	if unv := cmp.Or(unvC, unvO); unv != nil {
		return hsv, base, fmt.Errorf("HSV: %w", unv)
	}
	if policy.m == 0 || policy.p == 0 || zeroDense(sys.B) || zeroDense(sys.C) {
		return make([]float64, n), hsvRouteZero, nil
	}
	if chol && hsvPlainResolved(n, math.Sqrt(mat.Norm(Wc, 2))*math.Sqrt(mat.Norm(Wo, 2)), math.Ldexp(hsv[0], -(eB+eC))) {
		return hsv, hsvRoutePlain, nil
	}
	f, err := newBalancedFactors("HSV", sys, hsvPlainGate(n), false)
	if err != nil {
		return hsv, hsvRouteCoreFailed, fmt.Errorf("HSV: refined gramians failed (%v), plain-path values not verified: %w", err, ErrAccuracyUnverified)
	}
	resolved := f.resolved()
	ldexpFinite(f.s, f.eB+f.eC)
	if resolved {
		return f.s, hsvRouteCore, nil
	}
	if exactZeroTransfer(sys.A, sys.B, sys.C) == transferZero {
		return make([]float64, n), hsvRouteZero, nil
	}
	return f.s, hsvRouteFloor, fmt.Errorf("HSV: σ₁ below the double-double resolution of the gramians, values not resolved to %g relative: %w", hsvTau, ErrAccuracyUnverified)
}

// hsvFromGramians returns the Hankel singular values of gramians Wc·4ᵉᴮ and
// Wo·4ᵉᶜ, given Wc, Wo and e = eB+eC.
func hsvFromGramians(Wc, Wo *mat.Dense, n, e int) (hsv []float64, chol bool, err error) {
	wcRaw := Wc.RawMatrix()
	lc := make([]float64, n*n)
	copyStrided(lc, n, wcRaw.Data, wcRaw.Stride, n, n)

	if !impl.Dpotrf(blas.Lower, n, lc, n) {
		hsv, err = eigenvalueHSV(Wc, Wo, n, e)
		return hsv, false, err
	}
	for i := range n {
		for j := i + 1; j < n; j++ {
			lc[i*n+j] = 0
		}
	}

	woRaw := Wo.RawMatrix()
	lo := make([]float64, n*n)
	copyStrided(lo, n, woRaw.Data, woRaw.Stride, n, n)

	if !impl.Dpotrf(blas.Lower, n, lo, n) {
		hsv, err = eigenvalueHSV(Wc, Wo, n, e)
		return hsv, false, err
	}
	for i := range n {
		for j := i + 1; j < n; j++ {
			lo[i*n+j] = 0
		}
	}

	mData := make([]float64, n*n)
	blas64.Gemm(blas.Trans, blas.NoTrans, 1,
		blas64.General{Rows: n, Cols: n, Stride: n, Data: lo},
		blas64.General{Rows: n, Cols: n, Stride: n, Data: lc},
		0, blas64.General{Rows: n, Cols: n, Stride: n, Data: mData})

	s := make([]float64, n)
	wq := make([]float64, 1)
	impl.Dgesvd(lapack.SVDNone, lapack.SVDNone, n, n, mData, n, s, nil, 1, nil, 1, wq, -1)
	work := make([]float64, int(wq[0]))
	if !impl.Dgesvd(lapack.SVDNone, lapack.SVDNone, n, n, mData, n, s, nil, 1, nil, 1, work, len(work)) {
		return nil, false, fmt.Errorf("HSV: singular value iteration did not converge: %w", ErrSchurFailed)
	}
	ldexpFinite(s, e)
	return s, true, nil
}

func eigenvalueHSV(Wc, Wo *mat.Dense, n, e int) ([]float64, error) {
	wcRaw := Wc.RawMatrix()
	woRaw := Wo.RawMatrix()
	prod := make([]float64, n*n)
	blas64.Gemm(blas.NoTrans, blas.NoTrans, 1,
		blas64.General{Rows: n, Cols: n, Stride: wcRaw.Stride, Data: wcRaw.Data},
		blas64.General{Rows: n, Cols: n, Stride: woRaw.Stride, Data: woRaw.Data},
		0, blas64.General{Rows: n, Cols: n, Stride: n, Data: prod})
	// The QR iteration deflates against absolute thresholds, so it is not
	// exactly scale-invariant: undo the scaling whenever it is exact.
	if unscaled, ok := ldexpExact(prod, 2*e); ok {
		prod, e = unscaled, 0
	}

	var eig mat.Eigen
	ok := eig.Factorize(mat.NewDense(n, n, prod), mat.EigenNone)
	if !ok {
		return nil, fmt.Errorf("HSV: eigenvalue iteration did not converge: %w", ErrSchurFailed)
	}
	vals := eig.Values(nil)
	hsv := make([]float64, n)
	for i, v := range vals {
		r := real(v)
		if r < 0 {
			r = 0
		}
		hsv[i] = math.Ldexp(math.Sqrt(r), e)
	}
	sort.Sort(sort.Reverse(sort.Float64Slice(hsv)))
	return hsv, nil
}

// ldexpExact returns data·2ᵉ and whether every entry is scaled without
// overflow or rounding, that is, scaling back by 2⁻ᵉ recovers it.
func ldexpExact(data []float64, e int) ([]float64, bool) {
	out := make([]float64, len(data))
	for i, x := range data {
		y := math.Ldexp(x, e)
		if !isFinite(y) || math.Ldexp(y, -e) != x {
			return nil, false
		}
		out[i] = y
	}
	return out, true
}

// HinfNorm computes the H∞ norm (peak gain) of an LTI system and the
// frequency at which it occurs, to 1e-10 relative accuracy. A continuous
// model whose gain approaches its peak σ_max(D) only as ω → ∞ returns
// omega = +Inf; the Nyquist frequency π/T plays that role for discrete
// models. The algorithm is that of MATLAB getPeakGain
// (https://www.mathworks.com/help/control/ref/dynamicsystem.getpeakgain.html):
// Bruinsma–Steinbuch iteration on the γ-crossings of the extended pencil.
//
// Unstable models, including poles on the stability boundary, return
// norm = omega = +Inf and a nil error, as MATLAB hinfnorm
// (https://www.mathworks.com/help/robust/ref/dynamicsystem.hinfnorm.html)
// does. The test is IsStable's band on the computed poles, so it holds
// within IsStable's rounding: a model within that rounding of the band edge
// can return +Inf although its exact poles are stable, or the finite peak
// gain of its stored data although they are not. Use Norm(sys, math.Inf(1))
// for the L∞ peak gain of an unstable
// model.
//
// Input and output delays multiply the response by unitary diagonal
// matrices, leaving its singular values unchanged. The same holds for
// an I/O delay matrix that splits into input and output delays. Other
// I/O delays change relative phases. For a static 2×2 gain, the peak
// follows from the relative phase of the two determinant terms. Larger
// static gains with continuous delays use one period of the response
// or return ErrDelayUnsupported if no exact, tractable period is found.
// Other models include the remaining I/O delays as internal delays.
// Discrete internal delays are absorbed exactly. Descriptor models are
// handled as in Norm.
//
// Continuous internal delays leave infinitely many poles, the roots of the
// entire function χ(s) = det(sI−A)·det(I − H22(s)Δ(s)), with
// H22 = D22 + C2(sI−A)⁻¹B2 and Δ = diag(e^{−sτ}). Stability is decided
// exactly by counting the right-half-plane roots of χ with the argument
// principle on a delay-aware adaptive grid (the Nyquist test of DiskMargin),
// and an unstable model, including a root on the imaginary axis, returns
// +Inf as above. The peak of a stable model is searched on that grid with
// the exact delay factors e^{−jωτ}, each local maximum refined by
// golden-section search; past the grid a resolvent bound on the delay LFT
// certifies that the gain stays below the peak. Between grid points the peak
// is certified to a relative 1e-9: second-order Taylor bounds from the
// descriptor form of the delay LFT, with Neumann-series bounds on its
// resolvent that hold for non-normal A, are bisected until no interval can
// exceed it, so a resonance narrower than the grid spacing is not missed.
// When a delayed feedthrough keeps the gain from settling as ω → ∞ and a
// higher peak further out cannot be ruled out, the larger of the peak found
// and the high-frequency gain, the latter at omega = +Inf, is returned with
// ErrAccuracyUnverified. A neutral-type
// model is decided when its difference operator I − D22·Δ(s) is certified
// stable (strongly, or for equal delays ρ(D22) < 1) or is shown to have a root
// in Re s > 0, which gives +Inf. Other neutral-type models, whose difference
// operator is not provably stable or unstable, and cases the grid cannot
// resolve or certify within its point budget, return ErrDelayUnsupported
// rather than an approximate answer. The MathWorks pages define the norm of
// an unstable model as Inf but say nothing specific about delays; this
// follows the exact-delay frequency response that MATLAB's frequency
// analysis of delay models uses.
func HinfNorm(sys *System) (norm float64, omega float64, err error) {
	if err := requireFiniteSystem("HinfNorm", sys); err != nil {
		return 0, 0, err
	}
	sys, err = peakGainModel(sys, "HinfNorm")
	if err != nil {
		return 0, 0, err
	}
	if sys.IsContinuous() && sys.HasInternalDelay() {
		norm, omega, _, err = hinfNormDelayed(sys)
		if err != nil {
			return norm, omega, fmt.Errorf("HinfNorm: %w", err)
		}
		return norm, omega, nil
	}
	sys, err = finiteDimensionalModel(sys, "HinfNorm")
	if err != nil {
		return 0, 0, err
	}
	policy := newEnergyAnalysisPolicy(sys)
	n, m, p := policy.n, policy.m, policy.p

	if n == 0 || m == 0 || p == 0 {
		sv, w, err := staticPeakGain(sys)
		if err != nil {
			return 0, 0, fmt.Errorf("HinfNorm: %w", err)
		}
		return sv, w, nil
	}

	poles, err := sys.storedPencilPoles()
	if err != nil {
		return 0, 0, fmt.Errorf("HinfNorm: %w", err)
	}
	for _, pole := range poles {
		if poleOnOrOutsideStabilityBoundary(pole, sys.IsContinuous(), poleStabilityTolerance(pole)) {
			return math.Inf(1), math.Inf(1), nil
		}
	}
	norm, omega, err = peakGain(sys, poles)
	if err != nil {
		return 0, 0, fmt.Errorf("HinfNorm: %w", err)
	}
	return norm, omega, nil
}

// linfNorm returns the L∞ norm (peak gain regardless of stability) and the
// frequency at which it occurs. Poles on the stability boundary give +Inf at
// the frequency of that pole.
func linfNorm(sys *System) (norm float64, omega float64, err error) {
	sys, err = peakGainModel(sys, "Norm")
	if err != nil {
		return 0, 0, err
	}
	if sys.IsContinuous() && sys.HasInternalDelay() {
		norm, omega, err := linfNormDelayed(sys)
		if err != nil {
			return norm, omega, fmt.Errorf("Norm: %w", err)
		}
		return norm, omega, nil
	}
	sys, err = finiteDimensionalModel(sys, "Norm")
	if err != nil {
		return 0, 0, err
	}
	n, m, p := sys.Dims()
	if n == 0 || m == 0 || p == 0 {
		sv, w, err := staticPeakGain(sys)
		if err != nil {
			return 0, 0, fmt.Errorf("Norm: %w", err)
		}
		return sv, w, nil
	}
	poles, err := sys.storedPencilPoles()
	if err != nil {
		return 0, 0, fmt.Errorf("Norm: %w", err)
	}
	for _, pole := range poles {
		if !poleOnStabilityBoundary(pole, sys.IsContinuous(), poleStabilityTolerance(pole)) {
			continue
		}
		if sys.IsContinuous() {
			return math.Inf(1), math.Abs(imag(pole)), nil
		}
		return math.Inf(1), math.Abs(cmplx.Phase(pole)) / sys.Dt, nil
	}
	norm, omega, err = peakGain(sys, poles)
	if err != nil {
		return 0, 0, fmt.Errorf("Norm: %w", err)
	}
	return norm, omega, nil
}

// peakGainModel removes unitary input and output phases. Any remaining
// relative phase must enter the peak search and its bounds together.
func peakGainModel(sys *System, op string) (*System, error) {
	sys, err := normExplicitForm(sys, op)
	if err != nil || !hasExternalDelay(sys, true) {
		return sys, err
	}
	core := *sys
	core.InputDelay, core.OutputDelay, core.Delay = nil, nil, nil
	n, m, p := sys.Dims()
	if sys.Delay == nil || m < 2 || p < 2 {
		return &core, nil
	}

	if n == 0 && m == 2 && p == 2 && !sys.HasInternalDelay() {
		core.Delay = sys.Delay
		return &core, nil
	}

	// Require exact offsets even in continuous time. A tiny residual
	// delay can reverse the phase of a feedthrough at high frequency.
	delay := relativePeakDelay(sys.Delay)
	byRow := p < m
	groups, _ := residualDelayGroups(delay, byRow, n, true)
	if len(groups) == 1 {
		return &core, nil
	}
	for i := range groups {
		g := &groups[i]
		// Members differ only by a row or column phase. Keep one
		// representative as stored, without rounding a delay split.
		if byRow {
			g.inputDelay, g.outputDelay = mat.Row(nil, g.members[0], delay), nil
		} else {
			g.inputDelay, g.outputDelay = nil, mat.Col(nil, g.members[0], delay)
		}
	}
	split := residualDelaySplit{byRow: byRow, n: n, groups: groups}
	lifted, err := split.apply(&core, (*System).pullDelaysToLFT)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", op, err)
	}
	if n == 0 && sys.IsContinuous() && !sys.HasInternalDelay() && lifted.HasInternalDelay() {
		// A static gain with delays k*h is a polynomial in exp(-jωh).
		// Search one period, preserving a finite maximizing frequency.
		tau := lifted.LFT.Tau
		shifts := commensurateMultiples(tau)
		if shifts == nil {
			return nil, fmt.Errorf("%s: %w", op, errDelayPeakUnsupported)
		}
		h := tau[0] / float64(shifts[0])
		if !isFinite(math.Pi / h) {
			return nil, fmt.Errorf("%s: %w", op, errDelayPeakUnsupported)
		}
		for i, k := range shifts {
			if math.FMA(h, float64(k), -tau[i]) != 0 {
				return nil, fmt.Errorf("%s: %w", op, errDelayPeakUnsupported)
			}
			tau[i] = float64(k)
		}
		lifted.Dt = h
	}
	return lifted, nil
}

func relativePeakDelay(delay *mat.Dense) *mat.Dense {
	in, out, res := splitDelayMatrix(delay, true)
	raw := delay.RawMatrix()
	for i, d := range out {
		row := raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols]
		for j, r := range res.RawRowView(i) {
			if (dd{hi: row[j]}).addExact(-in[j]) != (dd{hi: r}).addExact(d) {
				return delay
			}
		}
	}
	return res
}

// peakGain computes sup_ω σ_max(G(jω)) (G(e^{jωT}) for discrete models) of a
// model with no poles on the stability boundary from the γ-crossings of its
// extended pencil; stability is not required. A sampled peak, climbed to
// its local maximum since on stiff models QZ can push the crossings near it
// out of the near-axis band, or σ_max(D) at ω = ∞ for continuous models, is
// first certified by one probe just
// above it; when the probe is inconclusive, the upper-bound search may still
// certify a raised peak, and bisection runs only if it does not. A
// continuous peak approached only as ω → ∞ returns omega = +Inf. A higher
// gain found by refinedPeak replaces the result, raised by certifyPeak probes,
// so the result is never below that of the crossing search alone.
//
// A model with B = 0 or C = 0 is the static gain D, with omega = 0 as for a
// stateless model. A model whose B, C or D lies far outside unit scale is
// searched as 2⁻ˢ·G, exactly scaled by powers of two, and the peak scaled
// back; a peak beyond float64 range returns ErrOverflow.
func peakGain(sys *System, poles []complex128) (norm float64, omega float64, err error) {
	if allZeroDense(sys.B) || allZeroDense(sys.C) {
		return staticPeakGain(sys)
	}
	scaled, s := ioScaledSystem(sys)
	if scaled == nil {
		return searchPeakGain(sys, poles)
	}
	if allZeroDense(scaled.B) || allZeroDense(scaled.C) {
		return staticPeakGain(sys)
	}
	norm, omega, err = searchPeakGain(scaled, poles)
	if err != nil {
		return 0, 0, err
	}
	norm = math.Ldexp(norm, s)
	if sys.IsContinuous() {
		sd, err := maxSingularValue(sys.D)
		if err != nil {
			return 0, 0, err
		}
		if sd > norm {
			norm, omega = sd, math.Inf(1)
		}
	}
	if !isFinite(norm) {
		return 0, 0, fmt.Errorf("peak gain exceeds float64 range: %w", ErrOverflow)
	}
	return norm, omega, nil
}

// staticPeakGain returns the peak of a constant matrix up to row and
// column phases, or of a 2×2 gain with an additional relative delay.
func staticPeakGain(sys *System) (float64, float64, error) {
	d := sys.D
	w := 0.
	if sys.Delay != nil {
		var err error
		w, err = staticGainPhase(sys)
		if err != nil {
			return 0, 0, err
		}
		if w != 0 {
			d = mat.DenseCopyOf(d)
			r := d.RawMatrix()
			r.Data[r.Stride+1] = -r.Data[r.Stride+1]
		}
	}
	sv, err := maxSingularValue(d)
	if err != nil {
		return 0, 0, err
	}
	if !isFinite(sv) {
		return 0, 0, fmt.Errorf("peak gain exceeds float64 range: %w", ErrOverflow)
	}
	return sv, w, nil
}

// staticGainPhase locates a largest singular value of a real 2×2
// gain. Row and column phases leave one relative phase. At fixed
// Frobenius norm the largest singular value peaks at minimum |det|,
// when the two determinant products have the same phase.
func staticGainPhase(sys *System) (float64, error) {
	r := sys.D.RawMatrix()
	flip := false
	for i := range 2 {
		for _, d := range r.Data[i*r.Stride : i*r.Stride+2] {
			if d == 0 {
				return 0, nil
			}
			if d < 0 {
				flip = !flip
			}
		}
	}
	if !flip {
		return 0, nil
	}
	t := sys.Delay.RawMatrix()
	a := dd{hi: t.Data[0]}.addExact(-t.Data[1])
	b := dd{hi: t.Data[t.Stride]}.addExact(-t.Data[t.Stride+1])
	if a == b {
		return 0, nil
	}

	// Each offset is exact in two words. Only their difference can
	// overflow, in which case halve both before subtracting.
	delta := math.Abs(a.add(b.neg()).hi)
	w := math.Pi / delta
	if !isFinite(delta) {
		w = (math.Pi / 2) / math.Abs(a.hi/2-b.hi/2)
	}
	if sys.IsDiscrete() {
		w /= sys.Dt
	}
	if !(w > 0) || !isFinite(w) {
		return 0, errDelayPeakUnsupported
	}
	return w, nil
}

// peakGainScaleLimit bounds the binary exponents of max|B|, max|C|, max|D|
// and max|B|·max|C| that peakGain searches without scaling. The pencil and
// the σ_max evaluator form γ and C·(sI−A)⁻¹·B as they are, which overflow or
// underflow far outside unit scale; inside the limit the search is left
// untouched, since I/O scaling changes its rounding.
const peakGainScaleLimit = 400

// ioScaledSystem scales the transfer by 2⁻ˢ, returning nil when the
// original system is already in working range.
func ioScaledSystem(sys *System) (*System, int) {
	src, eB, eC := normIOBasis(sys, peakIOExponents)
	if eB == 0 && eC == 0 {
		if src == sys {
			return nil, 0
		}
		return src, 0
	}
	s := eB + eC
	cp := *src
	cp.B = ldexpCopy(src.B, -eB)
	cp.C = ldexpCopy(src.C, -eC)
	if src.D != nil {
		cp.D = ldexpCopy(src.D, -s)
	}
	return &cp, s
}

// peakIOExponents sets 2ᵉᴮ just above max|B| and 2ˢ, s = eB+eC, just
// above the larger of max|D| and max|B|·max|C|, capped at 2⁹⁶⁰·max|D|
// for nonzero D to keep its precision. In working range both shifts are zero.
func peakIOExponents(sys *System) (int, int) {
	eB, eC := gramianIOExponents(sys)
	var dmax float64
	if sys.D != nil {
		dmax = maxAbsDense(sys.D)
	}
	_, eD := math.Frexp(dmax)
	if max(eB, eC, eD, eB+eC) <= peakGainScaleLimit && min(eB, eC, eD, eB+eC) >= -peakGainScaleLimit {
		return 0, 0
	}
	s := eB + eC
	if dmax > 0 {
		s = min(max(s, eD), eD+960)
	}
	return eB, s - eB
}

func ldexpCopy(M *mat.Dense, e int) *mat.Dense {
	cp := mat.DenseCopyOf(M)
	ldexpDense(cp, e)
	return cp
}

// searchPeakGain is peakGain on a model in working range.
func searchPeakGain(sys *System, poles []complex128) (norm float64, omega float64, err error) {
	n, m, p := sys.Dims()
	ws := newHamiltonianWS(sys, n, m, p)
	norm, omega, err = ws.crossingPeak(poles)
	if err != nil {
		return 0, 0, err
	}
	if g, w := ws.refinedPeak(poles, norm, omega); g > norm {
		const tol = 1e-10
		g, w, _ = ws.certifyPeak(g, w, tol)
		return g * (1 + tol/2), w, nil
	}
	return norm, omega, nil
}

// crossingPeak is the γ-crossing search of peakGain. When every seed sample
// is zero and no level shows an attained gain, as for C(sI−A)⁻¹B ≡ 0, the
// peak is 0 rather than the last bisection level.
func (ws *hamiltonianWS) crossingPeak(poles []complex128) (norm float64, omega float64, err error) {
	sys := ws.sys
	gammaLow, omegaPeak := ws.lowerBound(poles)
	if gammaLow > 0 {
		gammaLow, omegaPeak = ws.climb(gammaLow, omegaPeak)
	}
	if sys.IsContinuous() {
		sd, err := maxSingularValue(sys.D)
		if err != nil {
			return 0, 0, err
		}
		if sd > gammaLow {
			gammaLow, omegaPeak = sd, math.Inf(1)
		}
	}

	const tol = 1e-10
	gammaLow, omegaPeak, certified := ws.certifyPeak(gammaLow, omegaPeak, tol)
	if certified {
		return gammaLow * (1 + tol/2), omegaPeak, nil
	}

	gammaLow, gammaHigh, omegaPeak, certified := ws.upperBound(gammaLow, omegaPeak, tol)
	if certified {
		return gammaLow * (1 + tol/2), omegaPeak, nil
	}

	for range 100 {
		if gammaHigh-gammaLow < tol*gammaHigh {
			break
		}
		mid := (gammaLow + gammaHigh) / 2
		if !ws.hasImagEigs(mid) {
			gammaHigh = mid
			continue
		}
		peak, w, err := ws.candidatePeak()
		if err != nil {
			gammaLow = mid
			continue
		}
		if peak < mid {
			gammaHigh = mid
			continue
		}
		gammaLow, omegaPeak, certified = ws.certifyPeak(peak, w, tol)
		if certified {
			return gammaLow * (1 + tol/2), omegaPeak, nil
		}
	}

	if gammaLow == 0 && len(ws.seeds) > 0 {
		return 0, 0, nil
	}
	return gammaHigh, omegaPeak, nil
}

// certifyPeak tries to prove that the attained gain gammaLow is within tol
// of the peak: no γ-crossing at gammaLow·(1+tol/2) makes that level an upper
// bound. Crossings found there raise gammaLow through their interval
// midpoints (Boyd–Balakrishnan, Bruinsma–Steinbuch), and climb carries each
// raise to the local maximum, so the next probe usually certifies it.
// Candidates whose evaluated gains stay below the probe count as no
// crossing, the rule the bisection applies at every level. It reports false
// when the candidates cannot be evaluated, leaving the bisection to settle
// the peak.
func (ws *hamiltonianWS) certifyPeak(gammaLow, omegaPeak, tol float64) (float64, float64, bool) {
	for range 20 {
		if !(gammaLow > 0) || math.IsInf(gammaLow, 1) {
			return gammaLow, omegaPeak, false
		}
		probe := gammaLow * (1 + tol/2)
		if !ws.hasImagEigs(probe) {
			return gammaLow, omegaPeak, true
		}
		peak, w, err := ws.candidatePeak()
		if err != nil {
			return gammaLow, omegaPeak, false
		}
		if peak < probe {
			return gammaLow, omegaPeak, true
		}
		gammaLow, omegaPeak = ws.climb(peak, w)
	}
	return gammaLow, omegaPeak, false
}

// upperBound doubles gammaHigh from 2·gammaLow until the crossing test
// shows no crossing there, under the candidate rule of certifyPeak and the
// bisection: candidates whose evaluated gains stay below gammaHigh do not
// count. The pencil eigenvalues of a lightly damped mode stay inside the
// near-axis band at every level, so without that rule they would be flagged
// at every level. A candidate gain at or above gammaHigh raises gammaLow
// through certifyPeak, which may settle the peak outright.
func (ws *hamiltonianWS) upperBound(gammaLow, omegaPeak, tol float64) (float64, float64, float64, bool) {
	gammaHigh := math.Max(gammaLow*2, 1e-10)
	for range 50 {
		if !ws.hasImagEigs(gammaHigh) {
			break
		}
		peak, w, err := ws.candidatePeak()
		if err == nil && peak < gammaHigh {
			break
		}
		if err == nil {
			var certified bool
			gammaLow, omegaPeak, certified = ws.certifyPeak(peak, w, tol)
			if certified {
				return gammaLow, gammaLow * (1 + tol/2), omegaPeak, true
			}
		}
		gammaHigh = 2 * math.Max(gammaHigh, gammaLow)
	}
	return gammaLow, gammaHigh, omegaPeak, false
}

// hamiltonianWS holds the extended pencil of the γ-crossing test, reused
// across levels, and the evaluator that confirms its candidates.
//
// σ_i(G(jω)) = γ exactly when jω is a finite eigenvalue of the pencil
//
//	λ·[I 0 0 0; 0 I 0 0; 0 0 0 0; 0 0 0 0] − [A 0 B 0; 0 −Aᵀ 0 −Cᵀ; C 0 D −γI; 0 Bᵀ −γI Dᵀ]
//
// in (x, z, u, y); for discrete models e^{jωT} is an eigenvalue of
//
//	z·[I 0 0 0; 0 Aᵀ 0 Cᵀ; 0 0 0 0; 0 0 0 0] − [A 0 B 0; 0 I 0 0; C 0 D −γI; 0 Bᵀ −γI Dᵀ].
//
// An orthogonal transformation from the right compresses the algebraic rows,
// leaving a 2n×2n pencil for QZ (as SLICOT AB13DD). Unlike the Hamiltonian
// matrix, the pencil never inverts R = γ²I − DᵀD, so it keeps its accuracy
// as γ approaches σ_max(D); it also never forms BBᵀ/γ² and CᵀC, whose
// imbalance on near-optimal closed loops pushes crossings off the axis.
// Discrete models are tested on the unit circle directly, without a Tustin
// map whose rounding would shift lightly damped peaks.
type hamiltonianWS struct {
	sys     *System
	n, m, p int
	nn, nc  int
	k       int

	top, topE            []float64 // nn×nc
	botInit, bot         []float64 // nc×k: the algebraic rows, transposed
	tau                  []float64
	pae                  []float64 // 2nn×nc: top over topE
	a2, e2               []float64 // nn×nn
	alphar, alphai, beta []float64
	work                 []float64

	cands []float64
	freqs []float64
	seeds []refinedSeed // the samples of lowerBound
	eval  *sigmaEvaluator
}

func newHamiltonianWS(sys *System, n, m, p int) *hamiltonianWS {
	nn, k := 2*n, m+p
	nc := nn + k
	ws := &hamiltonianWS{
		sys: sys, n: n, m: m, p: p, nn: nn, nc: nc, k: k,
		top: make([]float64, nn*nc), topE: make([]float64, nn*nc),
		botInit: make([]float64, nc*k), bot: make([]float64, nc*k),
		tau: make([]float64, k),
		pae: make([]float64, 2*nn*nc),
		a2:  make([]float64, nn*nn), e2: make([]float64, nn*nn),
		alphar: make([]float64, nn), alphai: make([]float64, nn), beta: make([]float64, nn),
		eval: newSigmaEvaluator(sys, n, m, p),
	}
	a, b, c := sys.A.RawMatrix(), sys.B.RawMatrix(), sys.C.RawMatrix()
	alpha := pencilIOScale(b, c, n, m, p)
	top, topE, bot := ws.top, ws.topE, ws.botInit
	continuous := sys.IsContinuous()
	for i := range n {
		copy(top[i*nc:i*nc+n], a.Data[i*a.Stride:i*a.Stride+n])
		for j := range m {
			top[i*nc+nn+j] = alpha * b.Data[i*b.Stride+j]
		}
		topE[i*nc+i] = 1
		row := (n + i) * nc
		if continuous {
			topE[row+n+i] = 1
		} else {
			top[row+n+i] = 1
		}
		sign, dual := -1.0, top
		if !continuous {
			sign, dual = 1, topE
		}
		for j := range n {
			dual[row+n+j] = sign * a.Data[j*a.Stride+i]
		}
		for j := range p {
			dual[row+nn+m+j] = sign * c.Data[j*c.Stride+i] / alpha
		}
		for j := range m {
			bot[(n+i)*k+p+j] = alpha * b.Data[i*b.Stride+j]
		}
	}
	for q := range p {
		for j := range n {
			bot[j*k+q] = c.Data[q*c.Stride+j] / alpha
		}
	}
	if sys.D != nil {
		d := sys.D.RawMatrix()
		for q := range p {
			for j := range m {
				bot[(nn+j)*k+q] = d.Data[q*d.Stride+j]
				bot[(nn+m+q)*k+p+j] = d.Data[q*d.Stride+j]
			}
		}
	}

	ws.work = make([]float64, 8*nn)
	return ws
}

// pencilIOScale returns the power of two α for the state scaling x̂ = αx
// (B̂ = αB, Ĉ = C/α) that brings ‖B̂‖_F and ‖Ĉ‖_F within a factor 4 of each
// other. The transfer function is unchanged, but the crossings of a model
// with ‖C‖ ≪ ‖B‖ are otherwise lost in the rounding of the x–z coupling: a
// slow resonance next to a fast pole drops out of the near-axis band and the
// peak is certified 30% low.
func pencilIOScale(b, c blas64.General, n, m, p int) float64 {
	var sb, sc float64
	for i := range n {
		for _, v := range b.Data[i*b.Stride : i*b.Stride+m] {
			sb = math.Hypot(sb, v)
		}
	}
	for i := range p {
		for _, v := range c.Data[i*c.Stride : i*c.Stride+n] {
			sc = math.Hypot(sc, v)
		}
	}
	if !(sb > 0) || !(sc > 0) || math.IsInf(sb, 0) || math.IsInf(sc, 0) {
		return 1
	}
	_, eb := math.Frexp(sb)
	_, ec := math.Frexp(sc)
	return math.Ldexp(1, (ec-eb)/2)
}

// hamiltonianEvals counts hasImagEigs calls, one QZ decomposition each.
var hamiltonianEvals atomic.Int64

// nearAxisTol is the relative distance |Re λ|/|λ| (|ln|z||/|ln z| for
// discrete models) within which a pencil eigenvalue is taken as a crossing
// candidate. A near-optimal H∞ closed loop has σ_max flat to 1e-8 over
// decades, and unstructured QZ moves its crossings off the axis: by 1e-4
// relative on the TI6YYN loop and by 1e-3 to 1e-2 on a 50th-order
// mixed-sensitivity loop. The band is wide because it costs only σ_max
// evaluations: candidates steer the sampling, and every decision rests on an
// evaluated σ_max.
const nearAxisTol = 0.1

// hasImagEigs reports whether the pencil at level gamma has eigenvalues on or
// near the imaginary axis (unit circle) and records their frequencies as
// candidates for candidatePeak. A failed QZ counts as a crossing with no
// candidates.
func (ws *hamiltonianWS) hasImagEigs(gamma float64) bool {
	hamiltonianEvals.Add(1)
	nn, nc, k, m, p := ws.nn, ws.nc, ws.k, ws.m, ws.p
	ws.cands = ws.cands[:0]

	copy(ws.bot, ws.botInit)
	for q := range p {
		ws.bot[(nn+m+q)*k+q] = -gamma
	}
	for j := range m {
		ws.bot[(nn+j)*k+p+j] = -gamma
	}
	// Minimal workspaces: gonum's noasm GemvT clears all of y, so Dlarf
	// clears the whole work slice on every reflector (gonum ergo 2S5Y7S).
	impl.Dgeqrf(nc, k, ws.bot, k, ws.tau, ws.work[:k], k)
	copy(ws.pae, ws.top)
	copy(ws.pae[nn*nc:], ws.topE)
	impl.Dormqr(blas.Right, blas.NoTrans, 2*nn, nc, k, ws.bot, k, ws.tau, ws.pae, nc, ws.work[:2*nn], 2*nn)
	copyStrided(ws.a2, nn, ws.pae[k:], nc, nn, nn)
	copyStrided(ws.e2, nn, ws.pae[nn*nc+k:], nc, nn, nn)

	if !impl.Dggev(lapack.LeftEVNone, lapack.RightEVNone, nn, ws.a2, nn, ws.e2, nn,
		ws.alphar, ws.alphai, ws.beta, nil, 1, nil, 1, ws.work, len(ws.work)) {
		return true
	}

	dt := ws.sys.Dt
	for i := range nn {
		lam := complex(ws.alphar[i], ws.alphai[i]) / complex(ws.beta[i], 0)
		if ws.sys.IsDiscrete() {
			lam = cmplx.Log(lam)
		}
		if cmplx.IsInf(lam) || cmplx.IsNaN(lam) || imag(lam) < 0 {
			continue
		}
		if math.Abs(real(lam)) <= nearAxisTol*cmplx.Abs(lam) {
			w := imag(lam)
			if ws.sys.IsDiscrete() {
				w /= dt
			}
			ws.cands = append(ws.cands, w)
		}
	}
	return len(ws.cands) > 0
}

// candidatePeak evaluates σ_max at the candidate crossings found by
// hasImagEigs, at ω = 0 (and π/T for discrete models), and at the midpoints
// of the intervals they bound (Bruinsma and Steinbuch). Candidates only
// propose frequencies: a crossing counts when an evaluated σ_max reaches the
// level.
func (ws *hamiltonianWS) candidatePeak() (peak, omega float64, err error) {
	if len(ws.cands) == 0 {
		return 0, 0, ErrSchurFailed
	}
	slices.Sort(ws.cands)
	freqs := append(ws.freqs[:0], 0)
	freqs = append(freqs, ws.cands...)
	if ws.sys.IsDiscrete() {
		freqs = append(freqs, math.Pi/ws.sys.Dt)
	}
	freqs = slices.Compact(freqs)
	for i := range len(freqs) - 1 {
		freqs = append(freqs, (freqs[i]+freqs[i+1])/2)
	}
	ws.freqs = freqs
	return ws.eval.peak(freqs, 1e-6)
}

// climb maximises σ_max by Brent's method between the candidate points of
// candidatePeak that bracket w, where σ_max(w) = peak. One crossing test
// costs as much as tens of evaluations, and landing on the local maximum
// usually lets the next probe certify it. It returns the larger of peak and
// the refined gain at the maximiser.
func (ws *hamiltonianWS) climb(peak, w float64) (float64, float64) {
	a, b := math.Inf(-1), math.Inf(1)
	for _, f := range ws.freqs {
		if f < w {
			a = math.Max(a, f)
		} else if f > w {
			b = math.Min(b, f)
		}
	}
	if math.IsInf(a, 0) || math.IsInf(b, 0) {
		return peak, w
	}
	return ws.brentMax(peak, w, a, b, false)
}

// brentMax maximises σ_max on [a, b] from w by Brent's method, on GEPP gains
// or refined ones, and returns the larger of peak and the refined gain at
// the maximiser.
func (ws *hamiltonianWS) brentMax(peak, w, a, b float64, refine bool) (float64, float64) {
	f := func(x float64) float64 {
		sv, err := ws.eval.sigma(x, refine)
		if err != nil || math.IsNaN(sv) {
			return math.Inf(1)
		}
		return -sv
	}
	const cgold = 0.3819660112501051
	xtol := 1e-7 * (b - a)
	x, v, u := w, w, w
	fx := f(x)
	fv, fu := fx, fx
	wv, fw := w, fx
	var d, e float64
	for range 40 {
		m := (a + b) / 2
		tol := xtol + 4*eps()*math.Abs(x)
		if math.Abs(x-m) <= 2*tol-(b-a)/2 {
			break
		}
		parabolic := false
		if math.Abs(e) > tol {
			r := (x - wv) * (fx - fv)
			q := (x - v) * (fx - fw)
			pp := (x-v)*q - (x-wv)*r
			q = 2 * (q - r)
			if q > 0 {
				pp = -pp
			}
			q = math.Abs(q)
			if math.Abs(pp) < math.Abs(q*e/2) && pp > q*(a-x) && pp < q*(b-x) {
				e, d = d, pp/q
				parabolic = true
				if u = x + d; u-a < 2*tol || b-u < 2*tol {
					d = math.Copysign(tol, m-x)
				}
			}
		}
		if !parabolic {
			if x >= m {
				e = a - x
			} else {
				e = b - x
			}
			d = cgold * e
		}
		if math.Abs(d) >= tol {
			u = x + d
		} else {
			u = x + math.Copysign(tol, d)
		}
		fu = f(u)
		if fu <= fx {
			if u >= x {
				a = x
			} else {
				b = x
			}
			v, fv, wv, fw = wv, fw, x, fx
			x, fx = u, fu
			continue
		}
		if u < x {
			a = u
		} else {
			b = u
		}
		if fu <= fw || wv == x {
			v, fv, wv, fw = wv, fw, u, fu
		} else if fu <= fv || v == x || v == wv {
			v, fv = u, fu
		}
	}
	if sv, err := ws.eval.sigma(x, true); err == nil && sv > peak {
		return sv, x
	}
	return peak, w
}

// refinedPeak backs up the crossing search on near-optimal H∞ loops, whose
// σ_max is flat to 1e-8 to 1e-3 over decades: QZ scatters the γ-crossings of
// their near-coincident lightly damped pole pairs, so neither the seed grid
// nor the crossing midpoints need land on the highest hump, and GEPP noise
// of 1e-8 picks the wrong seed of a broad hump and stalls its climb. It
// refines the eight highest samples within 1e-4 of level, or above it, of
// two sets: the seed grid of lowerBound, each bracketed by its neighbours,
// and ω₀ + k·|σ|/4, |k| ≤ 8, around each lightly damped pole σ + jω₀
// (|σ| < 0.1·ω₀; ln z/T for discrete models), each bracketed by ±|σ|/4.
// From each refined local maximum it climbs on refined gains when
// refinedRise sees the gain rise, tested at at (where the crossing search
// ended) when the bracket holds it. It returns the highest gain found and
// where, or 0.
func (ws *hamiltonianWS) refinedPeak(poles []complex128, level, at float64) (peak, omega float64) {
	sys := ws.sys
	res := make([]refinedSeed, 0, 17*len(poles))
	wmax := math.Inf(1)
	if sys.IsDiscrete() {
		wmax = math.Pi / sys.Dt
	}
	for _, pole := range poles {
		if sys.IsDiscrete() {
			pole = cmplx.Log(pole) / complex(sys.Dt, 0)
		}
		wc, h := imag(pole), math.Abs(real(pole))/4
		if !(wc > 0) || !(h < 0.025*wc) {
			continue
		}
		for k := -8; k <= 8; k++ {
			w := wc + float64(k)*h
			if w > 0 && w < wmax {
				res = append(res, refinedSeed{w: w, a: math.Max(w-h, 0), b: math.Min(w+h, wmax)})
			}
		}
	}
	slices.SortFunc(res, func(x, y refinedSeed) int { return cmp.Compare(x.w, y.w) })
	starts := make([]refinedSeed, 0, 16)
	top := make([]int, 0, max(len(ws.seeds), len(res)))
	for k, set := range [2][]refinedSeed{ws.seeds, res} {
		top = top[:0]
		for i := range set {
			if k == 1 {
				v, err := ws.eval.sigma(set[i].w, false)
				if err != nil || math.IsNaN(v) {
					return 0, 0
				}
				set[i].v = v
			}
			set[i].refined = false
			if set[i].v >= level*(1-1e-4) {
				top = append(top, i)
			}
		}
		slices.SortFunc(top, func(i, j int) int { return cmp.Compare(set[j].v, set[i].v) })
		for _, i := range top[:min(len(top), 8)] {
			v, err := ws.eval.sigma(set[i].w, true)
			if err != nil {
				return 0, 0
			}
			set[i].v, set[i].refined = v, true
		}
		below := func(j int, v float64) bool {
			if j < 0 || j == len(set) {
				return true
			}
			if set[j].refined {
				return set[j].v <= v
			}
			return set[j].v <= v*(1+1e-6)
		}
		for i, s := range set {
			if s.refined && below(i-1, s.v) && below(i+1, s.v) {
				starts = append(starts, s)
			}
		}
	}
	slices.SortFunc(starts, func(x, y refinedSeed) int { return cmp.Compare(y.v, x.v) })
	for _, s := range starts[:min(len(starts), 8)] {
		v, w := s.v, s.w
		x := s.w
		if s.a <= at && at <= s.b {
			x = at
		}
		if s.a < s.b && ws.refinedRise(s.a, s.b, x) {
			v, w = ws.brentMax(v, w, s.a, s.b, true)
		}
		if v > peak {
			peak, omega = v, w
		}
	}
	return peak, omega
}

// refinedRise reports whether the refined gain rises by more than 1e-13
// relative from σ_max(x) at x ± h, h = 1e-6·(b − a) or 1e-3·(b − a): whether
// the climb that ended at x may have stalled short of the local maximum on
// GEPP noise, next to a sharp peak or on a broad hump.
func (ws *hamiltonianWS) refinedRise(a, b, x float64) bool {
	sv, err := ws.eval.sigma(x, true)
	if err != nil {
		return true
	}
	for _, rel := range [2]float64{1e-6, 1e-3} {
		h := rel * (b - a)
		for _, u := range [2]float64{x - h, x + h} {
			if u < a || u > b || u < 0 {
				continue
			}
			if s, err := ws.eval.sigma(u, true); err != nil || s > sv*(1+1e-13) {
				return true
			}
		}
	}
	return false
}

// refinedSeed is a start of refinedPeak: σ_max(w) = v, refined or by GEPP
// alone, climbed on [a, b].
type refinedSeed struct {
	w, a, b, v float64
	refined    bool
}

// seedFreqs appends to freqs ω = 0 and 50 log-spaced frequencies spanning
// the magnitudes of poles; discrete models use the magnitudes of their Tustin
// equivalents, warped back to the unit circle, and add the Nyquist frequency.
func (ws *hamiltonianWS) seedFreqs(poles []complex128, freqs []float64) []float64 {
	sys := ws.sys
	dt := sys.Dt
	wmin, wmax := math.Inf(1), 0.0
	for _, pole := range poles {
		if sys.IsDiscrete() {
			pole = complex(2/dt, 0) * (pole - 1) / (pole + 1)
		}
		w := cmplx.Abs(pole)
		if w > 0 && !math.IsInf(w, 0) && !math.IsNaN(w) {
			wmin = math.Min(wmin, w)
			wmax = math.Max(wmax, w)
		}
	}
	if wmax == 0 {
		wmin, wmax = 0.01, 100
	}
	wmin /= 10
	wmax *= 10

	freqs = append(freqs, 0)
	for i := range 50 {
		w := wmin * math.Pow(wmax/wmin, float64(i)/49)
		if sys.IsDiscrete() {
			w = 2 * math.Atan(w*dt/2) / dt
		}
		freqs = append(freqs, w)
	}
	if sys.IsDiscrete() {
		freqs = append(freqs, math.Pi/dt)
	}
	return freqs
}

// lowerBound samples σ_max at the seedFreqs frequencies. It is only a seed:
// when a sample hits a singular resolvent it returns the trivial bound 0, and
// the Hamiltonian search still finds the peak.
func (ws *hamiltonianWS) lowerBound(poles []complex128) (gammaLow, omegaPeak float64) {
	freqs := ws.seedFreqs(poles, ws.freqs[:0])
	ws.freqs = freqs
	ws.seeds = slices.Grow(ws.seeds[:0], len(freqs))
	peak, w, err := ws.eval.peak(freqs, 0)
	if err != nil {
		return 0, 0
	}
	for i, f := range freqs {
		ws.seeds = append(ws.seeds, refinedSeed{w: f, a: freqs[max(i-1, 0)], b: freqs[min(i+1, len(freqs)-1)], v: ws.eval.vals[i]})
	}
	return peak, w
}

// sigmaEvaluator computes σ_max(G) at single frequencies to near working
// precision. GEPP alone loses accuracy in proportion to the condition number
// of the resolvent, about 1/(ζω₀) next to a lightly damped pole; two
// refinement steps with the residual, and C·X + D, accumulated in
// compensated (FMA) arithmetic recover it. Each frequency is solved at
// timeDomain.frequencyPoint as (sI − A)⁻¹ = −q·(pI + qA)⁻¹, exactly on the
// unit circle for discrete models.
type sigmaEvaluator struct {
	sys     *System
	n, m, p int
	lu      []complex128
	piv     []int
	x, dx   []complex128 // n×m
	g       []complex128 // p×m
	vals    []float64
	svd     *complexSVDWorkspace
}

func newSigmaEvaluator(sys *System, n, m, p int) *sigmaEvaluator {
	e := &sigmaEvaluator{
		sys: sys, n: n, m: m, p: p,
		lu: make([]complex128, n*n), piv: make([]int, n),
		x: make([]complex128, n*m), dx: make([]complex128, n*m),
		g: make([]complex128, p*m),
	}
	if p > 2 || m > 2 {
		e.svd = newComplexSVDWorkspace(p, m)
	}
	return e
}

// peak returns the largest σ_max over freqs and where it occurs. Every
// frequency is solved by GEPP alone; those within the relative band of the
// largest are refined, so the result is an accurately evaluated gain.
func (e *sigmaEvaluator) peak(freqs []float64, band float64) (peak, omega float64, err error) {
	vals := e.vals[:0]
	top := math.Inf(-1)
	for _, w := range freqs {
		sv, err := e.sigma(w, false)
		if err != nil {
			return 0, 0, err
		}
		vals = append(vals, sv)
		if sv > top || math.IsNaN(sv) {
			top = sv
		}
	}
	e.vals = vals
	if math.IsNaN(top) {
		return 0, 0, ErrSingularEquation
	}
	peak = math.Inf(-1)
	for i, w := range freqs {
		if vals[i] < top*(1-band) {
			continue
		}
		sv, err := e.sigma(w, true)
		if err != nil {
			return 0, 0, err
		}
		if sv > peak || math.IsNaN(sv) {
			peak, omega = sv, w
		}
	}
	if math.IsNaN(peak) {
		return 0, 0, ErrSingularEquation
	}
	return peak, omega, nil
}

// sigma evaluates σ_max(G) at w, refined as the type comment describes or by
// GEPP alone.
func (e *sigmaEvaluator) sigma(w float64, refine bool) (float64, error) {
	n, m, p := e.n, e.m, e.p
	pt := newTimeDomain(e.sys.Dt).frequencyPoint(w)
	sp, sq, sc := pt.p, pt.q, pt.scale()
	if err := e.factor(sp, sq); err != nil {
		return 0, err
	}
	b := e.sys.B.RawMatrix()
	for i := range n {
		for j := range m {
			e.x[i*m+j] = complex(b.Data[i*b.Stride+j], 0)
		}
	}
	e.solve(e.x)
	if refine {
		for step := range 2 {
			e.residual(sp, sq)
			e.solve(e.dx)
			if step == 0 {
				for i, v := range e.dx {
					e.x[i] += v
				}
			}
		}
		e.output(sc)
	} else {
		e.outputPlain(sc)
	}
	if err := applyIODelayAtS(e.sys, pt, e.g, p, m, true); err != nil {
		return 0, err
	}
	return e.svd.maximumFromFlat(e.g, 0, p, m)
}

// factor computes the GEPP factorization of pI + qA.
func (e *sigmaEvaluator) factor(sp, sq complex128) error {
	n, lu := e.n, e.lu
	a := e.sys.A.RawMatrix()
	for i := range n {
		for j := range n {
			lu[i*n+j] = sq * complex(a.Data[i*a.Stride+j], 0)
		}
		lu[i*n+i] += sp
	}
	if !cLUFactor(lu, e.piv, n) {
		return ErrSingularEquation
	}
	return nil
}

// solve overwrites the n×m right-hand side x with (pI + qA)⁻¹x.
func (e *sigmaEvaluator) solve(x []complex128) {
	cLUSolve(e.lu, e.piv, x, e.n, e.m)
}

// residual sets dx = B − (p·x + q·A·x) in compensated arithmetic.
func (e *sigmaEvaluator) residual(sp, sq complex128) {
	a, b := e.sys.A.RawMatrix(), e.sys.B.RawMatrix()
	for j := range e.m {
		pencilResidual(e.dx[j:], e.x[j:], e.m, a.Data, nil, a.Stride, b.Data[j:], b.Stride, e.n, sp, sq, 1)
	}
}

// output sets g = c·C·(x + dx) + D in compensated arithmetic.
func (e *sigmaEvaluator) output(sc complex128) {
	n, m, p := e.n, e.m, e.p
	c := e.sys.C.RawMatrix()
	cr, ci := real(sc), imag(sc)
	for i := range p {
		crow := c.Data[i*c.Stride : i*c.Stride+n]
		for j := range m {
			var ur, ui compensatedSum
			for k, cv := range crow {
				x, dx := e.x[k*m+j], e.dx[k*m+j]
				ur.addProd(cv, real(x))
				ur.addProd(cv, real(dx))
				ui.addProd(cv, imag(x))
				ui.addProd(cv, imag(dx))
			}
			var re, im compensatedSum
			if e.sys.D != nil {
				d := e.sys.D.RawMatrix()
				re.add(d.Data[i*d.Stride+j])
			}
			re.addScaled(cr, ur)
			re.addScaled(-ci, ui)
			im.addScaled(cr, ui)
			im.addScaled(ci, ur)
			e.g[i*m+j] = complex(re.value(), im.value())
		}
	}
}

// outputPlain sets g = c·C·x + D in working precision.
func (e *sigmaEvaluator) outputPlain(sc complex128) {
	n, m, p := e.n, e.m, e.p
	c := e.sys.C.RawMatrix()
	for i := range p {
		crow := c.Data[i*c.Stride : i*c.Stride+n]
		for j := range m {
			var re, im float64
			for k, cv := range crow {
				x := e.x[k*m+j]
				re += cv * real(x)
				im += cv * imag(x)
			}
			g := sc * complex(re, im)
			if e.sys.D != nil {
				d := e.sys.D.RawMatrix()
				g += complex(d.Data[i*d.Stride+j], 0)
			}
			e.g[i*m+j] = g
		}
	}
}

// compensatedSum accumulates sums and products with error-free
// transformations (Ogita, Rump and Oishi, Dot2): the result is as accurate
// as if computed in twice the working precision.
type compensatedSum struct{ s, c float64 }

func (a *compensatedSum) add(v float64) {
	t := a.s + v
	bp := t - a.s
	a.c += (a.s - (t - bp)) + (v - bp)
	a.s = t
}

func (a *compensatedSum) addProd(x, y float64) {
	// The conversion forbids fusing x*y into the sum, which would make the
	// FMA residual below meaningless.
	h := float64(x * y)
	a.add(h)
	a.c += math.FMA(x, y, -h)
}

// addScaled adds x times the unrounded value of b.
func (a *compensatedSum) addScaled(x float64, b compensatedSum) {
	a.addProd(x, b.s)
	a.addProd(x, b.c)
}

func (a *compensatedSum) value() float64 { return a.s + a.c }

func allZeroDense(m *mat.Dense) bool {
	if m == nil {
		return true
	}
	raw := m.RawMatrix()
	for i := range raw.Rows {
		for j := range raw.Cols {
			if raw.Data[i*raw.Stride+j] != 0 {
				return false
			}
		}
	}
	return true
}

func frobNormD(D *mat.Dense, p, m int) float64 {
	if D == nil || p == 0 || m == 0 {
		return 0
	}
	raw := D.RawMatrix()
	return impl.Dlange(lapack.Frobenius, raw.Rows, raw.Cols, raw.Data, raw.Stride, nil)
}

// maxSingularValue returns σ_max(M), 0 for a nil or empty matrix.
func maxSingularValue(M *mat.Dense) (float64, error) {
	if M == nil || M.IsEmpty() {
		return 0, nil
	}
	sv, ok, _ := svdMaxInto(M, nil)
	if !ok {
		return 0, fmt.Errorf("singular value iteration did not converge: %w", ErrSchurFailed)
	}
	return sv, nil
}

// svdMaxInto returns the computed σ_max of a non-empty m, using buf (grown as
// needed and returned for reuse) for the copy, singular values and minimum
// Dgesvd workspace.
func svdMaxInto(m *mat.Dense, buf []float64) (float64, bool, []float64) {
	r, c := m.Dims()
	k := min(r, c)
	need := r*c + k + max(3*k+max(r, c), 5*k)
	if cap(buf) < need {
		buf = make([]float64, need)
	}
	buf = buf[:need]
	data, sv, work := buf[:r*c], buf[r*c:r*c+k], buf[r*c+k:]
	raw := m.RawMatrix()
	copyStrided(data, c, raw.Data, raw.Stride, r, c)
	ok := impl.Dgesvd(lapack.SVDNone, lapack.SVDNone, r, c, data, c, sv, nil, 1, nil, 1, work, len(work))
	return sv[0], ok, buf
}
