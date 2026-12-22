package controlsys

import (
	"context"
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

// An isolated fast mode can produce a thin transient at every delay
// boundary. Start each interval with cells no longer than its time
// constant and double the width until only the slow dynamics need
// resolution. Right Radau damps the fast mode on those larger cells.
func gradedDelayCollocation(ctx context.Context, sys, ex *System, tau, dt float64, steps int, x0 *mat.VecDense) (*mat.Dense, bool) {
	n, m, p := ex.Dims()
	fast, slow := 0., 0.
	for i := range n {
		isolated := ex.A.At(i, i) < 0
		norm := 0.
		for j, x := range ex.A.RawRowView(i) {
			if i != j && (x != 0 || ex.A.At(j, i) != 0) {
				isolated = false
			}
			norm += math.Abs(x)
		}
		if isolated {
			fast = math.Max(fast, norm)
		} else {
			slow = math.Max(slow, norm)
		}
	}
	if !(fast > slow && fast*dt > 1) {
		return nil, false
	}
	parts := math.Max(1, math.Ceil(slow*tau/(delayOrderLow/4)))
	if !(parts <= float64(steps)) {
		return nil, false
	}
	h := tau / parts
	levels := 0
	for h*fast > 1 {
		h *= .5
		levels++
	}
	if !(h > 0) {
		return nil, false
	}
	waves := math.Ceil(float64(steps-1)*(dt/tau)) + 1
	count := parts + float64(levels)
	runs := m
	if x0 != nil {
		runs = 1
	}
	work := func(r, pieces int) float64 {
		size, width := float64(n*r), float64(n+m+r+1)
		rows := float64(n + (p+1)*(r+1))
		setup := 2 * size * size * math.Max(size, width) * float64(levels+1)
		sampling := float64(p) * float64(steps) * float64(6*r+1)
		return setup + float64(runs)*(rows*width*count*float64(pieces)*waves+sampling)
	}
	// The transient from the jth delay can move away from the
	// boundary as the feedback recirculates. If the orders disagree,
	// try four cells per original cell within the remaining budget.
	budget := float64(delayChainMaxWork)
	for _, pieces := range []int{1, 4} {
		budget -= work(delayOrderLow, pieces) + work(delayOrderHigh, pieces)
		if !(budget >= 0) {
			break
		}
		cell := h / float64(pieces)
		if !(cell > 0) {
			break
		}
		solve := func(r int) (*mat.Dense, bool) {
			maps := make([]*mat.Dense, levels+1)
			for l := range maps {
				if ctx.Err() != nil {
					return nil, false
				}
				a, ok := delayCollocationMap(ex, math.Ldexp(cell, l), r, true)
				if !ok {
					return nil, false
				}
				maps[l] = a
			}
			out := mat.NewDense(p*runs, steps, nil)
			for u := range runs {
				if !delayLayerRun(ctx, sys, ex, tau, dt, steps, x0, u, r, int(count)*pieces, pieces, cell, maps, out) {
					return nil, false
				}
			}
			return out, allFiniteDense(out)
		}
		if y, ok := checkDelayOrders(solve); ok {
			return y, true
		}
		if ctx.Err() != nil {
			return nil, false
		}
	}
	return nil, false
}

func delayLayerRun(ctx context.Context, sys, ex *System, tau, dt float64, steps int, x0 *mat.VecDense, u, r, count, pieces int, h float64, maps []*mat.Dense, out *mat.Dense) bool {
	n, m, p := ex.Dims()
	z := make([]float64, n+m+r+1)
	if x0 == nil {
		z[n+u] = 1
	} else {
		for i := range n {
			z[i] = x0.AtVec(i)
		}
	}
	next := make([]float64, n+(p+1)*(r+1))
	history := make([]float64, count*(r+1))
	indices := make([]int, p)
	shifts := make([]float64, p)
	jump := make([]float64, p)
	for i := range p {
		shift := outputDelayAt(sys, i)
		if x0 == nil {
			shift = inputShiftAt(sys, i, u)
		}
		if !(shift >= 0) {
			return false
		}
		shifts[i] = shift
		indices[i] = int(math.Min(float64(steps), math.Ceil(shift/dt-gridTol)))
	}
	dot := func(v []float64) float64 {
		sum := 0.
		for i, x := range v {
			sum += x * z[i]
		}
		return sum
	}
	var delayed float64
	limit := int(math.Ceil(float64(steps-1)*(dt/tau))) + 1
	for wave := range limit {
		for i := range p {
			jump[i] = dot(ex.C.RawRowView(i)) + ex.LFT.D12.At(i, 0)*delayed
			if x0 == nil {
				jump[i] += ex.D.At(i, u)
			}
		}
		delayed = dot(ex.LFT.C2.RawRowView(0))
		if x0 == nil {
			delayed += ex.LFT.D21.At(0, u)
		}
		left := 0.
		for j := range count {
			if sampleContextErr(ctx, j) != nil {
				return false
			}
			// The first two groups of cells have the same length so the graded
			// portion spans exactly one of the largest cells.
			l := min(max(0, j/pieces-1), len(maps)-1)
			width := math.Ldexp(h, l)
			right := left + width
			last := j == count-1
			if last {
				right = tau
			}
			a := maps[l].RawMatrix()
			mem := history[j*(r+1) : (j+1)*(r+1)]
			copy(z[n+m:], mem)
			delayRows(next, a.Data, a.Stride, z)
			for i := range p {
				y := out.RawRowView(u*p + i)
				coef := next[n+(i+1)*(r+1) : n+(i+2)*(r+1)]
				k := indices[i]
				for ; k < steps; k++ {
					if sampleContextErr(ctx, k) != nil {
						return false
					}
					t := math.FMA(-float64(wave), tau, math.FMA(float64(k), dt, -shifts[i]))
					if t >= right || last && t >= tau-gridTol*dt {
						break
					}
					if j == 0 && math.Abs(t) <= gridTol*dt {
						y[k] = jump[i]
					} else {
						if t < left {
							return false
						}
						y[k] = delayLegendre(coef, (t-left)/width)
					}
				}
				indices[i] = k
			}
			copy(z[:n], next[:n])
			copy(mem, next[n:])
			left = right
		}
	}
	for _, k := range indices {
		if k != steps {
			return false
		}
	}
	return true
}
