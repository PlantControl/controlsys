package controlsys

import (
	"math"
	"math/cmplx"
	"slices"
	"sort"
)

// pidLoopGrid holds a plant's response on one frequency grid, so that every
// controller tried on it is checked without another plant evaluation, but for
// the refinement of crossovers and peaks.
type pidLoopGrid struct {
	dt float64
	at func(float64) complex128
	w  []float64
	g  []complex128
	// fast is the frequency past which the grid no longer resolves the delay
	// phase, where |S| is read at its worst over all phases, 1/(1−|L|).
	fast  float64
	integ [3][]complex128
}

const (
	pidGridPerDecade = 60
	// pidGridDelayStep is the delay phase, in radians, a grid step turns.
	pidGridDelayStep = math.Pi / 8
	pidGridDelaySpan = 200
)

// newPIDLoopGrid samples at log-spaced frequencies over [lo, hi], closer
// where the loop delay tau turns the phase and beside the lightly damped
// modes, dropping the points where at is not finite.
func newPIDLoopGrid(dt, lo, hi, tau float64, modes []complex128, at func(float64) complex128) *pidLoopGrid {
	q := &pidLoopGrid{dt: dt, at: at, fast: math.Inf(1)}
	var w []float64
	ratio := math.Pow(10, 1./pidGridPerDecade)
	if tau > 0 && hi*tau > pidGridDelaySpan {
		q.fast = pidGridDelaySpan / tau
	}
	for x := lo; x < hi; {
		w = append(w, x)
		next := x * ratio
		if tau > 0 && x < q.fast {
			next = min(next, x+pidGridDelayStep/tau)
		}
		x = next
	}
	w = append(w, hi)
	for _, m := range modes {
		d := math.Max(math.Abs(real(m)), 1e-6*imag(m))
		for k := -8.; k <= 8; k++ {
			if x := imag(m) + k*d/2; x > lo && x < hi {
				w = append(w, x)
			}
		}
	}
	q.sample(w)
	return q
}

func (q *pidLoopGrid) sample(w []float64) {
	slices.Sort(w)
	for _, x := range slices.Compact(w) {
		if g := q.at(x); pidFiniteComplex(g) {
			q.w, q.g = append(q.w, x), append(q.g, g)
		}
	}
}

func (q *pidLoopGrid) integrator(f PIDFormula) []complex128 {
	if q.integ[f] == nil {
		v := make([]complex128, len(q.w))
		for k, w := range q.w {
			v[k] = pidtuneIntegrator(f, w, q.dt)
		}
		q.integ[f] = v
	}
	return q.integ[f]
}

// pidLoopMargins are a loop's gain crossovers, with their phase margins in
// (−180°, 180°], and its largest |S| on a grid.
type pidLoopMargins struct {
	crossovers, margins []float64
	peak                float64
}

// least returns the smallest margin. On a loop known to be stable a crossover
// keeps the distance |m| from −1 either way round the circle.
func (m *pidLoopMargins) least(stable bool) float64 {
	least := math.Inf(1)
	for _, v := range m.margins {
		if stable {
			v = math.Abs(v)
		}
		least = min(least, v)
	}
	return least
}

// mayTouchUnity reports whether |L|, with |L|² − 1 = a, b, c at three
// successive samples on one side of 0 dB, can cross it and return between
// them, as at a sharp resonance or notch: |L| or its inverse bends towards 1
// at b, and the steeper of its slopes would carry it there.
func mayTouchUnity(a, b, c float64) bool {
	if math.Abs(b) > math.Abs(a) || math.Abs(b) > math.Abs(c) {
		return false
	}
	u, v := math.Sqrt(1+b), math.Sqrt(1+math.Max(a, c))
	if b < 0 {
		u, v = 1/u, 1/math.Sqrt(1+math.Min(a, c))
	}
	return 2*u-v < 1
}

func (q *pidLoopGrid) margins(c *PID2) pidLoopMargins {
	var m pidLoopMargins
	loop := func(w float64) complex128 { return q.at(w) * pidTuningFeedback(*c, w) }
	excess := func(w float64) float64 { return cmplx.Abs(loop(w)) - 1 }
	i, d := q.integrator(c.IFormula), q.integrator(c.DFormula)
	least := math.Inf(1)
	cross := func(lo, hi, sign float64) {
		w := bisectCrossing(lo, hi, sign, 24, excess)
		pm := 180 + cmplx.Phase(loop(w))*180/math.Pi
		if pm > 180 {
			pm -= 360
		}
		m.crossovers, m.margins = append(m.crossovers, w), append(m.margins, pm)
	}
	var e0, e1, s0, s1 float64
	for k, g := range q.g {
		f := complex(c.Kp, 0) + complex(c.Ki, 0)*i[k]
		if c.Kd != 0 {
			f += complex(c.Kd, 0) / (complex(c.Tf, 0) + d[k])
		}
		l := g * f
		e, s := pidAbsSquared(l)-1, pidAbsSquared(1+l)
		if q.w[k] > q.fast {
			s = math.Pow(max(0, 1-math.Sqrt(e+1)), 2)
		}
		if k > 0 && e1*e < 0 {
			cross(q.w[k-1], q.w[k], e1)
		} else if k > 1 && e0*e1 > 0 && mayTouchUnity(e0, e1, e) {
			sign := math.Copysign(1, e1)
			if x, v := pidTuningGoldenMax(func(w float64) float64 { return -sign * excess(w) }, q.w[k-2], q.w[k]); v > 0 {
				cross(q.w[k-2], x, e1)
				cross(x, q.w[k], -e1)
			}
		}
		if k > 1 && s1 <= s0 && s1 <= s && s1 < 1.6*least && q.w[k] <= q.fast {
			_, v := pidTuningGoldenMax(func(w float64) float64 { return 1 / cmplx.Abs(1+loop(w)) }, q.w[k-2], q.w[k])
			least = min(least, 1/(v*v))
		}
		least = min(least, s)
		e0, e1, s0, s1 = e1, e, s1, s
	}
	m.peak = 1 / math.Sqrt(least)
	return m
}

// band returns the grid's points in [lo, hi] thinned to about n.
func (q *pidLoopGrid) band(lo, hi float64, n int) (w []float64, g []complex128) {
	a, b := sort.SearchFloat64s(q.w, lo), sort.SearchFloat64s(q.w, hi)
	ratio := math.Pow(hi/lo, 1/float64(n))
	for k := a; k < b; k++ {
		if len(w) == 0 || q.w[k] >= w[len(w)-1]*ratio*(1-1e-9) {
			w, g = append(w, q.w[k]), append(g, q.g[k])
		}
	}
	return w, g
}
