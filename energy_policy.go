package controlsys

import (
	"fmt"
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

type energyAnalysisPolicy struct {
	sys     *System
	n, m, p int
}

func newEnergyAnalysisPolicy(sys *System) energyAnalysisPolicy {
	n, m, p := sys.Dims()
	return energyAnalysisPolicy{sys: sys, n: n, m: m, p: p}
}

func (p energyAnalysisPolicy) requireStandard(context string) error {
	return newDescriptorPolicy(p.sys).requireStandard(context)
}

func (p energyAnalysisPolicy) requireStable(errUnstable error) error {
	stable, err := p.sys.isStable(polesStoredPencil)
	if err != nil {
		return err
	}
	if !stable {
		return errUnstable
	}
	return nil
}

// ldexpFinite multiplies every entry of data by 2ᵉ in place and reports
// whether all results are finite.
func ldexpFinite(data []float64, e int) bool {
	ok := true
	for i, x := range data {
		data[i] = math.Ldexp(x, e)
		ok = ok && isFinite(data[i])
	}
	return ok
}

// ldexpDense multiplies every entry of M by 2ᵉ in place.
func ldexpDense(M *mat.Dense, e int) {
	if e == 0 {
		return
	}
	raw := M.RawMatrix()
	for i := range raw.Rows {
		row := raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols]
		for j, x := range row {
			row[j] = math.Ldexp(x, e)
		}
	}
}

// finiteDimensionalModel returns sys with discrete internal delays folded
// into the state exactly. Continuous internal delays give infinitely many
// poles and no finite-order Lyapunov form, so they are rejected with
// ErrContinuousInternalDelay.
func finiteDimensionalModel(sys *System, context string) (*System, error) {
	if !sys.HasInternalDelay() {
		return sys, nil
	}
	if sys.IsContinuous() {
		return nil, fmt.Errorf("%s: %w", context, ErrContinuousInternalDelay)
	}
	return absorbInternalDelay(sys)
}

// lftHasDirectFeedthrough reports whether some D12·D22^k·D21 is nonzero, i.e.
// the internal delays carry a non-decaying u→y path.
func lftHasDirectFeedthrough(lft *LFTDelay) bool {
	if lft == nil || nonEmptyDense(lft.D12) == nil || nonEmptyDense(lft.D21) == nil {
		return false
	}
	path := mat.DenseCopyOf(lft.D21)
	for range lft.Tau {
		var g mat.Dense
		g.Mul(lft.D12, path)
		if !allZeroDense(&g) {
			return true
		}
		if lft.D22 == nil {
			return false
		}
		var next mat.Dense
		next.Mul(lft.D22, path)
		path = &next
	}
	return false
}
