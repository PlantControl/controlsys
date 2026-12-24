package controlsys

import (
	"fmt"

	"plantcontrol.org/v1/gonum/mat"
)

// GramType selects the gramian or gramian factor Gram computes, like the
// type argument of MATLAB gram: 'c', 'o', 'cf' and 'of'.
type GramType int

const (
	// GramControllability is the controllability gramian Wc ('c').
	GramControllability GramType = iota
	// GramObservability is the observability gramian Wo ('o').
	GramObservability
	// GramControllabilityFactor is the upper triangular Rc with Wc = Rcᵀ·Rc ('cf').
	GramControllabilityFactor
	// GramObservabilityFactor is the upper triangular Ro with Wo = Roᵀ·Ro ('of').
	GramObservabilityFactor
)

// Gram computes the controllability or observability gramian of a stable LTI
// system, or its Cholesky factor, like MATLAB gram(sys,type).
//
// Controllability gramian Wc satisfies:
//
//	Continuous: A·Wc + Wc·A' + B·B' = 0
//	Discrete:   A·Wc·A' - Wc + B·B' = 0
//
// Observability gramian Wo satisfies:
//
//	Continuous: A'·Wo + Wo·A + C'·C = 0
//	Discrete:   A'·Wo·A - Wo + C'·C = 0
//
// The factor types return an upper triangular R with W = Rᵀ·R; a semidefinite
// gramian (uncontrollable or unobservable model) still has such a factor.
//
// The factor is computed directly, by Hammarling's method, and keeps the
// small eigenvalues of W that a factorization of W itself would lose.
//
// An unknown type returns ErrInvalidArgument, an unstable model
// ErrUnstableGramian and a model without states ErrDimensionMismatch. Like
// MATLAB gram, models with internal delays (either domain) return
// ErrInternalDelayUnsupported; absorb or approximate the delays first. An
// entry beyond float64 range returns ErrOverflow. A gramian so sensitive to
// the rounding of A that it is not accurate to 1e-6 is returned with
// ErrAccuracyUnverified.
// See https://www.mathworks.com/help/control/ref/statespacemodel.gram.html.
func Gram(sys *System, typ GramType) (*mat.Dense, error) {
	if err := requireFiniteSystem("Gram", sys); err != nil {
		return nil, err
	}
	base := typ
	switch typ {
	case GramControllability, GramObservability:
	case GramControllabilityFactor:
		base = GramControllability
	case GramObservabilityFactor:
		base = GramObservability
	default:
		return nil, fmt.Errorf("Gram: unknown type %d: %w", typ, ErrInvalidArgument)
	}
	policy := newEnergyAnalysisPolicy(sys)
	if err := policy.requireStandard("Gram"); err != nil {
		return nil, err
	}
	if sys.HasInternalDelay() {
		return nil, fmt.Errorf("Gram: %w", ErrInternalDelayUnsupported)
	}
	n := policy.n
	if n == 0 {
		return nil, fmt.Errorf("Gram: system has no states: %w", ErrDimensionMismatch)
	}

	if err := policy.requireStable(ErrUnstableGramian); err != nil {
		return nil, fmt.Errorf("Gram: %w", err)
	}
	solve := controllabilityGramian
	if base == GramObservability {
		solve = observabilityGramian
	}
	g, unverified := solve("Gram", sys)
	if g == nil {
		return nil, unverified
	}
	name, X := "factor", g.factor()
	if typ == base {
		name, X = "gramian", mat.NewDense(n, n, g.x)
		if g.xCorr <= lyapunovTau {
			unverified = nil
		}
		ldexpDense(X, 2*g.e)
	}
	if err := finiteDense("Gram", name, X, ErrOverflow); err != nil {
		return nil, err
	}
	return X, unverified
}
