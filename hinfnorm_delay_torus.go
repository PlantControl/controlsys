package controlsys

import (
	"cmp"
	"math"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// torusMaximum is a local maximiser θ of σ_max(G∞(θ)) on the torus of
// phases, with its value.
type torusMaximum struct {
	theta []float64
	value float64
	fixed bool // θ ∈ {0, π}^dim, see snapFixedPoints
}

// torusMaxima returns the local maxima of σ_max(G∞) on the torus of hf
// reached by Newton ascent from the largest few cells of torusGrid, the
// largest first. Each value is a sample of G∞, a lower bound on its sup.
func torusMaxima(hf *highFrequencyGain) []torusMaximum {
	const starts = 12
	cells, _ := hf.torusGrid()
	nd := hf.dim
	vals := hf.gridValues()
	var out []torusMaximum
	for _, i := range sortedCells(vals, starts) {
		if math.IsInf(vals[i], 0) || math.IsNaN(vals[i]) {
			continue
		}
		th, v := torusAscent(hf.at, cells[i*nd:(i+1)*nd], vals[i])
		dup := false
		for _, o := range out {
			if torusDistance(o.theta, th) < 1e-6 {
				dup = true
				break
			}
		}
		if !dup {
			out = append(out, torusMaximum{theta: th, value: v})
		}
	}
	slices.SortFunc(out, func(a, b torusMaximum) int { return cmp.Compare(b.value, a.value) })
	return out
}

func torusDistance(a, b []float64) float64 {
	d := 0.0
	for i := range a {
		x := math.Mod(math.Abs(a[i]-b[i]), 2*math.Pi)
		d = max(d, min(x, 2*math.Pi-x))
	}
	return d
}

// torusAscent climbs f = gain² from θ0, gain(θ0) = v0, by Newton steps on central
// differences, falling back to gradient steps where the Hessian is not
// negative definite, each step halved until f increases.
func torusAscent(gain func([]float64) float64, theta0 []float64, v0 float64) ([]float64, float64) {
	nd := len(theta0)
	th := slices.Clone(theta0)
	tmp := make([]float64, nd)
	f := func(x []float64) float64 { v := gain(x); return v * v }
	at := func(d ...float64) float64 {
		for i := range nd {
			tmp[i] = th[i] + d[i]
		}
		return f(tmp)
	}
	best := v0 * v0
	g := make([]float64, nd)
	hess := mat.NewSymDense(nd, nil)
	step := make([]float64, nd)
	off := make([]float64, nd)
	for range 60 {
		const h = 1e-4
		for i := range nd {
			off[i] = h
			fp := at(off...)
			off[i] = -h
			fm := at(off...)
			off[i] = 0
			g[i] = (fp - fm) / (2 * h)
			hess.SetSym(i, i, (fp-2*best+fm)/(h*h))
			for j := range i {
				off[i], off[j] = h, h
				pp := at(off...)
				off[j] = -h
				pm := at(off...)
				off[i] = -h
				mm := at(off...)
				off[j] = h
				mp := at(off...)
				off[i], off[j] = 0, 0
				hess.SetSym(i, j, (pp-pm-mp+mm)/(4*h*h))
			}
		}
		var neg mat.SymDense
		neg.ScaleSym(-1, hess)
		var ch mat.Cholesky
		newton := ch.Factorize(&neg)
		if newton {
			sv := mat.NewVecDense(nd, step)
			if ch.SolveVecTo(sv, mat.NewVecDense(nd, g)) != nil {
				newton = false
			}
		}
		if !newton {
			n := floats2Norm(g)
			if n == 0 {
				break
			}
			for i := range nd {
				step[i] = 0.05 * g[i] / n
			}
		}
		moved := false
		for range 40 {
			for i := range nd {
				tmp[i] = th[i] + step[i]
			}
			if v := f(tmp); v > best {
				copy(th, tmp)
				best, moved = v, true
				break
			}
			for i := range step {
				step[i] /= 2
			}
		}
		if !moved || floats2Norm(step) < 1e-13 {
			break
		}
	}
	return th, math.Sqrt(best)
}

func floats2Norm(v []float64) float64 {
	s := 0.0
	for _, x := range v {
		s = math.Hypot(s, x)
	}
	return s
}

// snapFixedPoints moves each maximiser within 1e-6 of a fixed point
// θ ∈ {0, π}^dim onto it, where G∞(−θ) = conj G∞(θ) makes S stationary, when
// S there is not lower, marks it fixed and sorts ms again, largest first.
func snapFixedPoints(hf *highFrequencyGain, ms []torusMaximum) {
	th := make([]float64, hf.dim)
	for i := range ms {
		m := &ms[i]
		near := true
		for c, t := range m.theta {
			r := math.Remainder(t, math.Pi)
			if math.Abs(r) > 1e-6 {
				near = false
				break
			}
			th[c] = math.Pi * math.Round((t-r)/math.Pi)
		}
		if !near {
			continue
		}
		if v := hf.at(th); v >= m.value*(1-1e-12) {
			m.theta, m.value, m.fixed = slices.Clone(th), max(v, m.value), true
		}
	}
	slices.SortStableFunc(ms, func(a, b torusMaximum) int { return cmp.Compare(b.value, a.value) })
}

// sortedCells returns the indices of the n largest vals, largest first.
func sortedCells(vals []float64, n int) []int {
	idx := make([]int, len(vals))
	for i := range idx {
		idx[i] = i
	}
	slices.SortFunc(idx, func(a, b int) int { return cmp.Compare(vals[b], vals[a]) })
	return idx[:min(n, len(idx))]
}
