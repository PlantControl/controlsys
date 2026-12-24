package controlsys

import (
	"fmt"
	"math"
	"math/cmplx"
)

// ModsepResult is the slow/fast split sys = Slow + Fast returned by Modsep.
type ModsepResult struct {
	Slow *System
	Fast *System
}

// Modsep splits sys = Slow + Fast around cutoff (MATLAB freqsep). Slow holds
// the modes with natural frequency below cutoff; Fast holds the rest, the
// feedthrough D and, for singular-E descriptors, the infinite modes. The
// natural frequency is |s| for continuous and |ln z|/Ts for discrete models.
// cutoff must be positive and finite (ErrInvalidArgument).
// A part without states on a model with no inputs or no outputs would be a
// p×0 or 0×m static gain, which cannot be stored: ErrDimensionMismatch.
//
// The sum is checked as for Stabsep: parts that do not add up to the response
// of sys come with ErrAccuracyUnverified, and modes that cannot be separated at
// all return ErrSchurFailed. A mode within rounding of cutoff may land in
// either part.
// See https://www.mathworks.com/help/control/ref/dynamicsystem.freqsep.html.
func Modsep(sys *System, cutoff float64) (*ModsepResult, error) {
	if err := requireFiniteSystem("Modsep", sys); err != nil {
		return nil, err
	}
	if !(cutoff > 0) || math.IsInf(cutoff, 1) {
		return nil, fmt.Errorf("Modsep: cutoff must be positive and finite, got %g: %w", cutoff, ErrInvalidArgument)
	}

	isSlow := func(ev complex128) bool {
		return cmplx.Abs(ev) < cutoff
	}
	if sys.IsDiscrete() {
		dt := complex(sys.Dt, 0)
		isSlow = func(ev complex128) bool {
			return cmplx.Abs(cmplx.Log(ev)/dt) < cutoff
		}
	}

	slow, fast, err := decomposeByEigenvalues("Modsep", sys, isSlow, false)
	if slow == nil || fast == nil {
		return nil, err
	}

	return &ModsepResult{Slow: slow, Fast: fast}, err
}
