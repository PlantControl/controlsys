package controlsys

import (
	"fmt"
	"math"
	"math/big"

	"plantcontrol.org/v1/gonum/mat"
)

func delaySumFits(v dd, discrete bool) bool {
	return (v.hi < math.MaxFloat64 || v.hi == math.MaxFloat64 && v.lo <= 0) && (!discrete || v.lo == 0)
}

// A sum of three nonnegative binary64 values spans at most 2100 bits,
// including subnormals. Round only once, even when the first two terms
// land on a midpoint and the third decides the rounding.
func (sys *System) wideDelayTotal(i, j int) (float64, bool) {
	var t, term big.Float
	t.SetPrec(2100)
	if sys.Delay != nil {
		r := sys.Delay.RawMatrix()
		t.SetFloat64(r.Data[i*r.Stride+j])
	}
	if sys.InputDelay != nil {
		t.Add(&t, term.SetFloat64(sys.InputDelay[j]))
	}
	if sys.OutputDelay != nil {
		t.Add(&t, term.SetFloat64(sys.OutputDelay[i]))
	}
	v, acc := t.Float64()
	if v == math.MaxFloat64 && acc == big.Below {
		return math.Inf(1), false
	}
	return v, acc == big.Exact
}

func (sys *System) checkedDelayTotals(p, m int) (*mat.Dense, error) {
	data := effectiveIODelayData(sys, p, m, true)
	discrete := sys.IsDiscrete()
	var warning error
	for k, d := range data {
		if d < math.MaxFloat64 && (!discrete || d < 1<<53 || ioDelaySum(sys, k/m, k%m).lo == 0) {
			continue
		}
		v, exact := sys.wideDelayTotal(k/m, k%m)
		if !isFinite(v) {
			return nil, fmt.Errorf("TotalDelay: delay (%d,%d) exceeds float64 range: %w", k/m, k%m, ErrOverflow)
		}
		data[k] = v
		if discrete && !exact && warning == nil {
			warning = fmt.Errorf("TotalDelay: rounded sample count at (%d,%d): %w", k/m, k%m, ErrAccuracyUnverified)
		}
	}
	return mat.NewDense(p, m, data), warning
}

// Rounded channel totals may agree even when one path has an extra sample.
// Also check that factoring out the common boundary kept the same total.
func (plan interconnectionDelayPlan) preservesTotals(a, b *System, totals *mat.Dense) bool {
	c := &System{Delay: plan.ioDelay, InputDelay: plan.inputDelay, OutputDelay: plan.outputDelay}
	raw := totals.RawMatrix()
	for i := range raw.Rows {
		for j, d := range raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols] {
			if d >= math.MaxFloat64 {
				return false
			}
			if a.IsDiscrete() && d >= 1<<53 {
				want := dd{hi: d}
				if ioDelaySum(a, i, j) != want || ioDelaySum(b, i, j) != want || ioDelaySum(c, i, j) != want {
					return false
				}
			}
		}
	}
	return true
}

// Keep the delay matrix and the two boundary delays in separate LFT
// channels when adding the three could lose a sample or overflow.
func (sys *System) separateDelayLayers() bool {
	if sys.InputDelay == nil && sys.OutputDelay == nil {
		return false
	}
	limit := math.MaxFloat64 / 4
	if sys.IsDiscrete() {
		limit = 1 << 51
	}
	return max(maxAbsDense(sys.Delay), maxAbsSlice(sys.InputDelay), maxAbsSlice(sys.OutputDelay)) > limit
}

func (sys *System) pullDelayLayers() (*System, error) {
	core := *sys
	core.InputDelay, core.OutputDelay = nil, nil
	lifted, err := core.pullDelaysToLFT()
	if err != nil {
		return nil, err
	}
	lifted.Delay = nil
	lifted.InputDelay, lifted.OutputDelay = sys.InputDelay, sys.OutputDelay
	return lifted.pullDelaysToLFT()
}

// For a separable matrix the input share is the column minimum. Its
// difference from a larger delay need not fit in one float (2^60-1).
// Emit nonnegative output shifts, preserving the split seen by x0.
func (sys *System) pullWideSampleSplit(in []float64) (*System, error) {
	raw := sys.Delay.RawMatrix()
	offsets := make([]dd, raw.Rows)
	for i := range offsets {
		offsets[i] = dd{hi: raw.Data[i*raw.Stride]}.addExact(-in[0])
	}
	core := *sys
	core.Delay, core.InputDelay = nil, in
	for {
		more := false
		core.OutputDelay = make([]float64, raw.Rows)
		for i, v := range offsets {
			if v.lo < 0 {
				// Take the preceding float. The remaining difference
				// has at least 52 fewer bits before the binary point.
				part := math.Nextafter(v.hi, 0)
				core.OutputDelay[i] = part
				offsets[i] = dd{hi: v.hi - part}.addExact(v.lo)
			} else {
				core.OutputDelay[i] = v.hi
				offsets[i] = dd{hi: v.lo}
			}
			more = more || offsets[i].hi != 0
		}
		next, err := core.pullDelaysToLFT()
		if err != nil || !more {
			return next, err
		}
		core = *next
	}
}
