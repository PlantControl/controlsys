package controlsys

import "fmt"

// StabsepResult is the result of Stabsep: sys = Stable + Unstable.
type StabsepResult struct {
	Stable   *System
	Unstable *System
}

// Stabsep splits sys = Stable + Unstable (MATLAB stabsep). Stable holds the
// modes inside the stability boundary and clear of the boundary band of
// IsStable (Re λ < −tol or |λ| < 1 − tol, tol = 1e-10·max(1, |λ|)); a mode
// within the band goes to Unstable. The band is a deliberate departure from
// MATLAB's strict Re λ < 0 / |λ| < 1, since float64 cannot certify the side
// of an eigenvalue within it. Stable is always proper and carries
// the feedthrough D; Unstable holds the remaining finite modes and, for
// singular-E descriptors, the infinite (nondynamic/improper) modes.
//
// For explicit models, and descriptors with a well-conditioned nonsingular E
// (split through the fold E⁻¹A, the model the bar refers to), a nil error
// means Stable + Unstable equals sys within MATLAB's default SepTol = 10
// times the normwise rounding accuracy of the response,
// ‖G − Stable − Unstable‖_F ≤ 10·u·(‖C‖‖M‖‖A‖‖M‖‖B‖ + ‖C‖‖M‖‖B‖ + ‖D‖),
// M = (sI − A)⁻¹, u = 4(n+5)ε, at every s; this is certified from the
// Sylvester decoupling, not sampled. The split is the stable/unstable
// split of a model within that rounding of sys: a pole's side is promised
// only beyond rounding of the band, so a pole within it, in particular
// within about (Kε)^(1/k)·‖A‖_F (K = 4(n+5)) of a defective cluster of k poles there,
// may land in either part, and the parts' poles may differ from
// Poles(sys) by as much. When the certificate fails, roughly when
// ‖X‖_F·‖C̃1‖‖B̃2‖/(‖C‖‖B‖) exceeds 72(n+5)/(n+2) for the decoupling X
// and the Schur-coordinate blocks C̃1 (outputs of the stable modes) and B̃2
// (inputs to the unstable ones), as for clusters straddling the boundary,
// Stabsep returns ErrSchurFailed ("cannot be separated reliably"), even
// when the split would have been accurate. MATLAB instead warns and keeps
// such modes together, and offers a SepTol option this API does not.
// For descriptors split by the generalized Schur form (singular E, or
// cond₁(E) ≥ 1e4), a nil error means
// ‖G − Stable − Unstable‖_F(s) ≤ 10·u·(‖C‖‖M‖(‖A‖ + |s|‖E‖)‖M‖‖B‖ + ‖C‖‖M‖‖B‖ + ‖D‖),
// M = (sE − A)⁻¹, u = 4(n+5)ε, Frobenius norms of the stored data, to
// first order, at every s with u·(‖A‖ + |s|‖E‖)·‖M(s)‖ ≤ 0.1. Stabsep returns
// ErrSchurFailed instead when (i) the coupling of the retained and
// discarded modes, weighted by ‖C̃1‖‖B̃2‖/(‖C‖‖B‖), exceeds that budget,
// (ii) the cut falls inside a 2×2 block of the generalized Schur form (a
// near-defective real pair on the stability boundary), or (iii) the reduction to that
// form, including the staircase rank decisions and the stiff-mode β edit,
// is not within the budget of an ε-rounding of (A, E).
// An unresolved input fold can return the original descriptor unchanged
// in one part, or an estimated split with ErrAccuracyUnverified.
// On a graded descriptor the Schur form of E⁻¹A can put a stable pole
// in Unstable even when the fold is exact. For these folds and when
// balancing recovers finite poles, Stabsep checks the split against
// Poles. On disagreement it can keep a one-sided pencil intact.
// A split requiring balanced coordinates comes with ErrAccuracyUnverified
// if it lacks a certificate in the stored coordinates, as does a split
// whose counts cannot be confirmed.
// A part without states on a model with no inputs or no outputs would be a
// p×0 or 0×m static gain, which cannot be stored: ErrDimensionMismatch.
// See https://www.mathworks.com/help/control/ref/dynamicsystem.stabsep.html.
func Stabsep(sys *System) (*StabsepResult, error) {
	if err := requireFiniteSystem("Stabsep", sys); err != nil {
		return nil, err
	}
	isStable := func(ev complex128) bool {
		return poleInsideStabilityBoundary(ev, sys.IsContinuous(), poleStabilityTolerance(ev))
	}

	stable, unstable, err := decomposeByEigenvalues("Stabsep", sys, isStable, true)
	if sys.IsDescriptor() && !sys.HasDelay() {
		if result, rerr := recoveredStabsep(sys, isStable, stable, unstable, err); result != nil {
			return result, rerr
		}
	}
	if stable == nil || unstable == nil {
		return nil, fmt.Errorf("Stabsep: %w", err)
	}

	return &StabsepResult{Stable: stable, Unstable: unstable}, err
}

func recoveredStabsep(sys *System, stable func(complex128) bool, a, b *System, splitErr error) (*StabsepResult, error) {
	folded := splitErr == nil && !descriptorFoldInaccurate(sys.E)
	if !folded && !descriptorERankDeficient(sys.E) {
		return nil, nil
	}
	n, _, _ := sys.Dims()
	bp, ok := newBalancedPencil(sys.A, sys.E, n)
	if !ok || bp.lossy {
		return nil, nil
	}
	poles, err := sys.Poles()
	if err != nil {
		return nil, nil
	}
	full := len(poles) == n && (folded || eFullRank(bp.e, n))
	if !full {
		stored, err := sys.storedPencilPoles()
		if err != nil || len(poles) <= len(stored) {
			return nil, nil
		}
	}
	ns := 0
	for _, z := range poles {
		if stable(z) {
			ns++
		}
	}
	if folded && (ns == 0 || ns == n) && a.n() == ns {
		return nil, nil
	}
	policy := newRealizationTransformPolicy(sys)
	switch {
	case ns == 0:
		if d, err := policy.zeroOrderOriginalFeedthrough(); err == nil {
			return &StabsepResult{Stable: d, Unstable: policy.copyWithZeroFeedthrough()}, nil
		}
	case ns == n && full:
		if d, err := policy.zeroOrderZeroFeedthrough(); err == nil {
			return &StabsepResult{Stable: sys.Copy(), Unstable: d}, nil
		}
	}
	matches := func(part *System, count int, wantStable bool) bool {
		p, err := part.Poles()
		if err != nil || len(p) != count {
			return false
		}
		for _, z := range p {
			if stable(z) != wantStable {
				return false
			}
		}
		return true
	}
	valid := func(a, b *System) bool {
		return a != nil && b != nil && matches(a, ns, true) && matches(b, len(poles)-ns, false)
	}
	if valid(a, b) {
		return &StabsepResult{Stable: a, Unstable: b}, nil
	}
	if eq, ok := bp.model(sys); ok {
		x, y, err := decomposeByEigenvalues("Stabsep", eq, stable, true)
		if err == nil && valid(x, y) {
			return &StabsepResult{Stable: x, Unstable: y}, fmt.Errorf("Stabsep: split certified in balanced coordinates only: %w", ErrAccuracyUnverified)
		}
	}
	if a != nil && b != nil {
		return &StabsepResult{Stable: a, Unstable: b}, fmt.Errorf("Stabsep: split disagrees with the finite poles: %w", ErrAccuracyUnverified)
	}
	return nil, nil
}
