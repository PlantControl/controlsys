package controlsys

import (
	"cmp"
	"fmt"
	"math"
	"math/cmplx"
	"slices"
)

// errDelayLoopUnsupported reports a delay loop the Nyquist test cannot
// decide; it wraps ErrDelayUnsupported.
var errDelayLoopUnsupported = fmt.Errorf("delay loop outside Nyquist test scope: %w", ErrDelayUnsupported)

const delayLoopMaxPoints = 1 << 21

// delayLoop is a function 1+L(s) that is analytic in Re s ≥ 0 but for the
// poles of L and tends to a disk around 1 without 0 as |s| → ∞. The test
// follows F = (1+L)·Π(s−p)/(s+max(|p|, 1/τ)), which has the zeros of 1+L and those of
// the poles that L cancels, and no pole: along the axis from 0 to ∞ it turns
// by −π per zero in the right half-plane, wherever the poles lie.
type delayLoop struct {
	// at returns 1+L(jω) and a bound on |L(jω)| for any phase of the delays.
	at    func(w float64) (v complex128, size float64, err error)
	poles []complex128
	errs  []float64
	tail  func(w float64) float64 // bound on |L(s)|, Re s ≥ 0, |s| ≥ w
	tau   float64                 // total delay
	// scales are further frequencies at which L may change.
	scales []float64
	// sampling, when set, adds a uniform grid of step π/(8·sampling) for a
	// caller that searches the samples; the count refines where it needs to.
	sampling float64
}

// delayCount is the number of zeros of 1+L with Re s > 0, or with axisRoot
// set a zero at ±j·axisW, and the frequencies sampled.
type delayCount struct {
	roots    int
	axisRoot bool
	axisW    float64
	w        []float64
}

func (c delayCount) stable() bool { return c.roots == 0 && !c.axisRoot }

func newDelayLoop(sys *System, poles []complex128) *delayLoop {
	if len(poles) == 0 {
		return &delayLoop{}
	}
	errs := poleErrors(sys, poles)
	spread := make([]float64, len(poles))
	for i := range poles {
		spread[i] = poleSplit(poles, errs, i)
	}
	return &delayLoop{poles: poles, errs: spread}
}

// poleSplit estimates how far rounding moves pole i: by errs[i], but where
// that reaches other poles, by at most the split ε^(1/k) of a k-fold pole, k
// the smallest number that covers the poles within that split.
func poleSplit(poles []complex128, errs []float64, i int) float64 {
	radius := 0.0
	for _, p := range poles {
		radius = max(radius, cmplx.Abs(p))
	}
	within := func(r float64) (k int) {
		for _, p := range poles {
			if cmplx.Abs(p-poles[i]) <= r {
				k++
			}
		}
		return k
	}
	if within(errs[i]) <= 1 {
		return errs[i]
	}
	for k := 2; ; k++ {
		split := radius * math.Pow(2*float64(len(poles))*eps(), 1/float64(k))
		if split >= errs[i] || k >= within(split) {
			return min(errs[i], split)
		}
	}
}

// poleFactor returns Π(s−p)/(s+max(|p|, 1/τ)) at s = jω, ok false within the
// rounding of a pole.
func (l *delayLoop) poleFactor(w float64) (f complex128, ok bool) {
	f, ok = 1, true
	s := complex(0, w)
	for i, p := range l.poles {
		if cmplx.Abs(s-p) <= 10*max(l.errs[i], 1e-12*cmplx.Abs(p)) {
			ok = false
		}
		f *= (s - p) / (s + l.mirror(p))
	}
	return f, ok
}

// poleTurn is the phase that Π(s−p)/(s+max(|p|, 1/τ)) gains from ω = a to b.
// ok is false when one of the poles lies on the axis between them.
func (l *delayLoop) poleTurn(a, b float64) (turn float64, ok bool) {
	ok = true
	for i, p := range l.poles {
		x, y := real(p), imag(p)
		if math.Abs(x) <= 10*l.errs[i] && a < y && y < b {
			ok = false
		}
		d := math.Atan2(b-y, math.Abs(x)) - math.Atan2(a-y, math.Abs(x))
		m := real(l.mirror(p))
		turn += math.Copysign(d, -x) - math.Atan2(b, m) + math.Atan2(a, m)
	}
	return turn, ok
}

func (l *delayLoop) mirror(p complex128) complex128 {
	r := cmplx.Abs(p)
	if l.tau > 0 {
		r = max(r, 1/l.tau)
	}
	return complex(cmp.Or(r, 1), 0)
}

func (l *delayLoop) count() (delayCount, error) {
	limit := l.tail(math.Inf(1))
	if !(limit < 1) {
		return delayCount{}, fmt.Errorf("neutral delay loop, |L(j∞)| may reach 1: %w", errDelayLoopUnsupported)
	}
	lo, end := 1.0, 1.0
	scales := slices.Clone(l.scales)
	for _, p := range l.poles {
		scales = append(scales, cmplx.Abs(p), math.Abs(imag(p)))
	}
	scales = slices.DeleteFunc(scales, func(s float64) bool { return !(s > 0) })
	for _, s := range scales {
		lo, end = min(lo, s), max(end, 10*s)
	}
	for range 200 {
		if l.tail(end) <= (1+limit)/2 {
			break
		}
		end *= 2
	}
	if !(l.tail(end) <= (1+limit)/2) || math.IsInf(end, 1) {
		return delayCount{}, fmt.Errorf("no finite frequency bound for |L|: %w", errDelayLoopUnsupported)
	}
	if end*l.sampling*8/math.Pi > delayLoopMaxPoints {
		return delayCount{}, fmt.Errorf("delay grid exceeds %d points: %w", delayLoopMaxPoints, errDelayLoopUnsupported)
	}
	// The function is real at 0; start where it is nearly so.
	low := 1e-3 * lo
	for range 12 {
		if p, err := l.sample(low); err != nil || p.ok && !p.zero && math.Abs(math.Remainder(cmplx.Phase(p.f), math.Pi)) <= 0.1 {
			break
		}
		low /= 10
	}
	walk := phaseWalk{at: l.sample, poleTurn: l.poleTurn, delay: l.tau, budget: delayLoopMaxPoints}
	if err := walk.run(delayGrid(0, end, low, l.sampling, scales, l.poles)); err != nil {
		return delayCount{}, err
	}
	if walk.root {
		return delayCount{axisRoot: true, axisW: walk.rootW, w: walk.w}, nil
	}
	if len(walk.w) == 0 {
		return delayCount{}, fmt.Errorf("no point of the axis is clear of the open-loop poles: %w", errDelayLoopUnsupported)
	}
	start := math.Round(cmplx.Phase(walk.first)/math.Pi) * math.Pi
	if off := math.Abs(cmplx.Phase(walk.first) - start); !(off <= math.Pi/4) {
		// A zero at the origin turns F by π/2 at the lowest frequency.
		if walk.w[0] > lo || !(off >= 3*math.Pi/8) {
			return delayCount{}, fmt.Errorf("response at ω=%g is lost beside open-loop poles: %w", walk.w[0], errDelayLoopUnsupported)
		}
		return delayCount{axisRoot: true}, nil
	}
	// Past the grid 1+L stays right of 0 and each factor tends to 1.
	f, _, err := l.at(end)
	if err != nil {
		return delayCount{}, err
	}
	rest := cmplx.Phase(f)
	for _, p := range l.poles {
		s := complex(0, end)
		rest += cmplx.Phase((s - p) / (s + l.mirror(p)))
	}
	turns := (start + rest - cmplx.Phase(walk.first) - walk.turn) / math.Pi
	roots := math.Round(turns)
	if math.Abs(turns-roots) > 0.25 || roots < 0 {
		return delayCount{}, fmt.Errorf("root count %.3g is not resolved: %w", turns, errDelayLoopUnsupported)
	}
	return delayCount{roots: int(roots), w: walk.w}, nil
}

// sample is F at ω. It is plain where |L| < 1 at any phase of the delays.
func (l *delayLoop) sample(w float64) (phasePoint, error) {
	f, ok := l.poleFactor(w)
	if !ok {
		return phasePoint{w: w}, nil
	}
	v, size, err := l.at(w)
	if err != nil {
		if !l.nearPole(w) {
			return phasePoint{}, err
		}
		return phasePoint{w: w}, nil
	}
	a := cmplx.Abs(v)
	return phasePoint{
		w: w, f: v * f, v: v, ok: true, zero: !(a > 0x1p-46*(1+cmplx.Abs(v-1))),
		plain: size < 0.99, calm: l.tail(w) < 1,
	}, nil
}

// nearPole reports a pole close enough to jω for the response to be
// singular in double precision when poles cluster there.
func (l *delayLoop) nearPole(w float64) bool {
	return slices.ContainsFunc(l.poles, func(p complex128) bool {
		return cmplx.Abs(p-complex(0, w)) <= 1e-2*max(1, cmplx.Abs(p))
	})
}

// phasePoint is a sample of a walk. ok is false where the function cannot be
// evaluated and zero marks a value within rounding of 0. Between plain samples
// the factor v of f stays in the right half-plane;
// calm points have only plain ones after them.
type phasePoint struct {
	w                     float64
	f, v                  complex128
	ok, zero, plain, calm bool
}

// phaseWalk follows the phase of a function along a grid, halving each step
// until it turns by at most π/4 and its middle lies near its chord: a
// multiple root beside the path can turn the function by 2π within a step,
// but not without a dip at the middle.
type phaseWalk struct {
	at func(w float64) (phasePoint, error)
	// poleTurn is the phase that f/v gains between two plain points.
	poleTurn func(a, b float64) (turn float64, ok bool)
	delay    float64 // steps are at most π/4/delay long unless plain
	budget   int

	w     []float64
	first complex128
	turn  float64
	root  bool // a zero on the path at rootW
	rootW float64
}

func (p *phaseWalk) run(grid []float64) error {
	var prev phasePoint
	var stack []phasePoint
	for _, w := range grid {
		next, err := p.at(w)
		if err != nil {
			return err
		}
		if !next.ok {
			continue
		}
		stack = append(stack[:0], next)
		for len(stack) > 0 {
			b := stack[len(stack)-1]
			if b.zero || cmplx.IsNaN(b.f) || cmplx.IsInf(b.f) {
				if !b.zero {
					return fmt.Errorf("response at ω=%g is not finite: %w", b.w, ErrOverflow)
				}
				p.root, p.rootW = true, b.w
				return nil
			}
			if !prev.ok {
				p.first, prev, stack = b.f, b, stack[:0]
				p.w = append(p.w, b.w)
				break
			}
			d := cmplx.Phase(b.f / prev.f)
			calm := prev.calm && b.calm
			if prev.plain && b.plain && !calm {
				m, err := p.at((prev.w + b.w) / 2)
				if err != nil {
					return err
				}
				calm = m.ok && m.plain
			}
			if calm {
				turn, ok := p.poleTurn(prev.w, b.w)
				if !ok {
					p.root, p.rootW = true, (prev.w+b.w)/2
					return nil
				}
				d = turn + cmplx.Phase(b.v) - cmplx.Phase(prev.v)
			} else {
				m, err := p.at((prev.w + b.w) / 2)
				if err != nil {
					return err
				}
				fine := math.Abs(d) <= math.Pi/4
				if m.ok {
					fine = fine && (b.w-prev.w)*p.delay <= math.Pi/4 && !m.zero &&
						cmplx.Abs(m.f-(prev.f+b.f)/2) <= min(cmplx.Abs(prev.f), cmplx.Abs(b.f))/4
				}
				if !fine {
					if !m.ok || b.w-prev.w <= 1e-13*b.w {
						p.root, p.rootW = true, m.w
						return nil
					}
					if len(p.w)+len(stack) > p.budget {
						return fmt.Errorf("refined grid exceeds %d points: %w", p.budget, errDelayLoopUnsupported)
					}
					stack = append(stack, m)
					continue
				}
			}
			p.turn += d
			p.w = append(p.w, b.w)
			prev, stack = b, stack[:len(stack)-1]
		}
	}
	return nil
}

// delayGrid returns the frequencies from a to b: 64 per decade from lo,
// spaced by π/(8τ), and around the given scales and lightly damped poles.
func delayGrid(a, b, lo, tau float64, scales []float64, poles []complex128) []float64 {
	grid := []float64{a, b}
	add := func(w float64) {
		if w > a && w < b {
			grid = append(grid, w)
		}
	}
	first := max(0, math.Floor(64*math.Log10(a/lo)))
	for i := first; ; i++ {
		w := lo * math.Pow(10, i/64)
		if !(w < b) {
			break
		}
		add(w)
	}
	if tau > 0 {
		step := math.Pi / (8 * tau)
		for k := math.Floor(a/step) + 1; k*step < b; k++ {
			grid = append(grid, k*step)
		}
	}
	for _, s := range scales {
		for _, d := range []float64{-0.3, -0.1, -1e-2, -1e-3, 0, 1e-3, 1e-2, 0.1, 0.3} {
			add(s * (1 + d))
		}
	}
	for _, p := range poles {
		if re, im := math.Abs(real(p)), imag(p); im > 0 && re < 0.1*im {
			for _, k := range []float64{-4, -2, -1, -0.5, 0.5, 1, 2, 4} {
				add(im + k*re)
			}
		}
	}
	slices.Sort(grid)
	return slices.Compact(grid)
}

// goldenMax refines a maximum of g bracketed by [a, b], starting from the
// sample (w0, g0), by golden-section search.
func goldenMax(a, b, w0, g0 float64, g func(float64) float64) (float64, float64) {
	const phi = 0.6180339887498949
	x1, x2 := b-phi*(b-a), a+phi*(b-a)
	f1, f2 := g(x1), g(x2)
	for range 100 {
		if d := (b - a) / max(math.Abs(a), math.Abs(b)); d <= 1e-12 || d <= 1e-8 && math.Abs(f1-f2) <= 1e-13*math.Abs(f1) {
			break
		}
		if f1 > f2 {
			b, x2, f2 = x2, x1, f1
			x1 = b - phi*(b-a)
			f1 = g(x1)
		} else {
			a, x1, f1 = x1, x2, f2
			x2 = a + phi*(b-a)
			f2 = g(x2)
		}
	}
	for _, c := range []struct{ w, f float64 }{{x1, f1}, {x2, f2}} {
		if c.f > g0 {
			w0, g0 = c.w, c.f
		}
	}
	return w0, g0
}

// sisoLoopDelay is the total delay of a SISO loop.
func sisoLoopDelay(sys *System) float64 {
	tau := 0.0
	for _, d := range [][]float64{sys.InputDelay, sys.OutputDelay} {
		for _, t := range d {
			tau += t
		}
	}
	if sys.Delay != nil {
		tau += sys.Delay.At(0, 0)
	}
	if sys.LFT != nil {
		for _, t := range sys.LFT.Tau {
			tau += t
		}
	}
	return tau
}

func delayFeedbackCycle(nd int, edge func(i, j int) bool) bool {
	const (
		visiting = 1
		visited  = 2
	)
	state := make([]byte, nd)
	var cycle func(i int) bool
	cycle = func(i int) bool {
		if state[i] != 0 {
			return state[i] == visiting
		}
		state[i] = visiting
		for j := range nd {
			if state[j] != visited && edge(i, j) && cycle(j) {
				return true
			}
		}
		state[i] = visited
		return false
	}
	for i := range nd {
		if cycle(i) {
			return true
		}
	}
	return false
}
