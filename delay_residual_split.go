package controlsys

import (
	"fmt"
	"math"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// residualDelaySplit realizes a system whose total IO delay has no
// input+output decomposition as a column sum or row stack of copies whose
// delay sub-blocks decompose exactly. Each copy holds its own states and
// internal delays, since every group's response is delayed differently.
type residualDelaySplit struct {
	byRow  bool
	n      int
	groups []residualDelayGroup
}

type residualDelayGroup struct {
	members     []int
	inputDelay  []float64
	outputDelay []float64
}

// newResidualDelaySplit groups inputs (or outputs, when that needs fewer
// added states) whose total-delay columns (rows) differ by a constant. Every
// piece copies the internal delays, so a tie goes to fewer pieces.
func newResidualDelaySplit(sys *System) residualDelaySplit {
	n, _, _ := sys.Dims()
	total := newDelayTopology(sys).totalExternal(true)
	cols, colCost := residualDelayGroups(total, false, n, sys.IsDiscrete())
	rows, rowCost := residualDelayGroups(total, true, n, sys.IsDiscrete())
	if rowCost < colCost || rowCost == colCost && sys.internalDelayCount() > 0 && len(rows) < len(cols) {
		return residualDelaySplit{byRow: true, n: n, groups: rows}
	}
	return residualDelaySplit{n: n, groups: cols}
}

func residualDelayGroups(total *mat.Dense, byRow bool, n int, discrete bool) ([]residualDelayGroup, float64) {
	raw := total.RawMatrix()
	p, m := raw.Rows, raw.Cols
	lines, width := m, p
	at := func(line, k int) float64 { return raw.Data[k*raw.Stride+line] }
	if byRow {
		lines, width = p, m
		at = func(line, k int) float64 { return raw.Data[line*raw.Stride+k] }
	}

	keys := make([]dd, lines*width)
	scale := 0.0
	for l := range lines {
		mn := math.Inf(1)
		for k := range width {
			mn = min(mn, at(l, k))
			scale = max(scale, math.Abs(at(l, k)))
		}
		for k := range width {
			keys[l*width+k] = dd{hi: at(l, k)}.addExact(-mn)
		}
	}

	var groups []residualDelayGroup
	for l := range lines {
		key := keys[l*width : l*width+width]
		placed := false
		for g := range groups {
			ref := groups[g].members[0]
			if delayKeysEqual(key, keys[ref*width:ref*width+width], scale, discrete) {
				groups[g].members = append(groups[g].members, l)
				placed = true
				break
			}
		}
		if !placed {
			groups = append(groups, residualDelayGroup{members: []int{l}})
		}
	}

	cost := 0.0
	for g := range groups {
		in, out, _ := splitDelayMatrix(splitDelayBlock(total, byRow, groups[g].members), discrete)
		groups[g].inputDelay, groups[g].outputDelay = in, out
		cost += float64(n)
		for _, v := range in {
			cost += v
		}
		for _, v := range out {
			cost += v
		}
	}
	return groups, cost
}

func delayKeysEqual(a, b []dd, scale float64, discrete bool) bool {
	if discrete {
		return slices.Equal(a, b)
	}
	for k := range a {
		if !delaysEqual(a[k].hi, b[k].hi, scale) {
			return false
		}
	}
	return true
}

func splitDelayBlock(total *mat.Dense, byRow bool, members []int) *mat.Dense {
	p, m := total.Dims()
	if byRow {
		out := mat.NewDense(len(members), m, nil)
		for k, i := range members {
			out.SetRow(k, total.RawRowView(i))
		}
		return out
	}
	out := mat.NewDense(p, len(members), nil)
	for k, j := range members {
		for i := range p {
			out.Set(i, k, total.At(i, j))
		}
	}
	return out
}

// states is the state count of the stacked model when each group's delays
// are absorbed as discrete shifts.
func (s residualDelaySplit) states() float64 {
	total := 0.0
	for _, g := range s.groups {
		total += float64(s.n)
		for _, v := range g.inputDelay {
			total += math.Round(v)
		}
		for _, v := range g.outputDelay {
			total += math.Round(v)
		}
	}
	return total
}

// apply realizes each separable group with realize, which must leave no
// external delay, and reassembles the pieces.
func (s residualDelaySplit) apply(sys *System, realize func(*System) (*System, error)) (*System, error) {
	_, m, p := sys.Dims()
	wide := sys.IsDiscrete() && sys.Delay != nil && sys.InputDelay == nil && sys.OutputDelay == nil && maxAbsDense(sys.Delay) > 1<<53
	parts := make([]pathPart, len(s.groups))
	for g, group := range s.groups {
		var piece *System
		if s.byRow {
			piece = pathRows(sys, group.members)
		} else {
			piece = pathCols(sys, group.members)
		}
		if wide {
			// Retain the stored offsets for pullWideSampleSplit. A rounded
			// output share can be off by whole samples.
			piece.Delay = splitDelayBlock(sys.Delay, s.byRow, group.members)
		} else {
			piece.InputDelay, piece.OutputDelay = group.inputDelay, group.outputDelay
		}
		realized, err := realize(piece)
		if err != nil {
			return nil, err
		}
		if delayMatrixHasNonzero(realized.Delay) || delaySliceHasNonzero(realized.InputDelay) || delaySliceHasNonzero(realized.OutputDelay) {
			return nil, fmt.Errorf("residual delay split: piece kept external delay: %w", ErrFeedbackDelay)
		}
		parts[g] = pathPart{sys: realized, lines: group.members}
	}
	out := stackPathParts(parts, s.byRow, m, p, sys.Dt)
	propagateIONames(out, sys)
	return out, nil
}

func absorbDecomposedDelay(sys *System) (*System, error) {
	cur, err := absorbInputDelay(sys)
	if err != nil {
		return nil, err
	}
	return absorbOutputDelay(cur)
}
