package controlsys

import (
	"cmp"
	"fmt"
	"math"
	"math/cmplx"
	"slices"
)

// A static acyclic delay network sums c·exp(−iθd) over its paths.
// Each d ≤ tau including I/O delays, and M = lftEnvelope bounds Σ|c|,
// so |L″| ≤ tau²M. On a step h the chord misses L by at most (h·tau)²M/8.
// With endpoint phases of 1+L within π/4, the chord stays at least half
// the smaller endpoint distance from −1. A closer approach can hide an
// entire turn between the samples near a repeated closed-loop root.
func (p *nyquistPath) delayChordClear(f func(float64) complex128, a, b nyquistSample) bool {
	if p.sys.IsContinuous() {
		sa, sb := f(a.t), f(b.t)
		if real(sa) != 0 || real(sb) != 0 || imag(sa) >= p.wDelay {
			return true
		}
		return p.dynamicChord.twiceError(imag(sa), imag(sb), p.tau) < min(cmplx.Abs(1+a.v), cmplx.Abs(1+b.v))
	}
	if !p.unitCircle {
		return true
	}
	m := max(a.env, b.env)
	if m < 1-nyquistOnContourTol {
		return true
	}
	dist := min(cmplx.Abs(1+a.v), cmplx.Abs(1+b.v))
	if p.dynamicChord != nil {
		return p.dynamicChord.twiceError(a.t, b.t, p.tau) < dist
	}
	step := (b.t - a.t) * p.tau
	return step*step*(m/4) < dist
}

const nyquistChordBudget = delayNyquistMaxPoints / 64

type nyquistDynamicChord struct {
	static                       float64
	terms                        []nyquistChordTerm
	continuous, scalar, negative bool
	splits                       int
}

type nyquistChordTerm struct{ a, b, c, axisGap float64 }

// delayPathMayRepeat treats the state resolvent as dense. A path
// through it twice would contain a delay cycle, so every path is either
// static, or an input path, one resolvent, and an output path. Bound the
// two sets of paths separately so a slow pole does not penalize static gains.
func newNyquistDynamicChord(sys *System, r *rationalTailBound) *nyquistDynamicChord {
	k := r.nd + 1
	h, work := slices.Clone(r.d), make([]float64, 2*r.nd)
	d := &nyquistDynamicChord{static: delayPathBound(h, r.nd, work), continuous: sys.IsContinuous(), scalar: sys.n() == 1}
	if d.scalar {
		d.negative = sys.A.RawMatrix().Data[0] < 0
	}
	for _, t := range r.reals {
		copy(h, t.b)
		b := delayPathBound(h, r.nd, work)
		copy(h, r.d[:k])
		for i, v := range t.c {
			h[i*k] = v
		}
		c := delayPathBound(h, r.nd, work)
		for i := range k {
			h[i*k] = r.d[i*k]
		}
		if b == 0 || c == 0 {
			d.terms = nil
			return d
		}
		if d.continuous || d.scalar || t.normA < 1 {
			d.terms = append(d.terms, nyquistChordTerm{t.normA, b, c, t.axisGap})
		}
	}
	if len(d.terms) != 0 {
		return d
	}
	// A disconnected state can spoil the norm without affecting the walk.
	plant, tau, err := sys.getDelayModel()
	if err != nil {
		return nil
	}
	keep := structuralStates(plant, true, true)
	if len(keep) == 0 {
		return d
	}
	if len(keep) == sys.n() {
		return nil
	}
	plant.A, plant.B, plant.C = structuralSubsystem(plant, keep)
	core, err := setDelayModel(plant, tau)
	if err != nil {
		return nil
	}
	bound, err := newRationalTailBound(core)
	if err != nil {
		return nil
	}
	return newNyquistDynamicChord(core, bound)
}

func (d *nyquistDynamicChord) continuousGap(t nyquistChordTerm, lo float64) float64 {
	if d.scalar {
		return math.Hypot(t.a, lo)
	}
	return max(t.axisGap, lo-t.a)
}

func (d *nyquistDynamicChord) subunit(lo float64) bool {
	if len(d.terms) == 0 {
		return d.static < 1-nyquistOnContourTol
	}
	for _, t := range d.terms {
		if gap := d.continuousGap(t, lo); gap > 0 && d.static+delayTailTerm(t.c, t.b, gap) < 1-nyquistOnContourTol {
			return true
		}
	}
	return false
}

// For R=(zI−A)⁻¹, z=exp(iθ), ‖R‖≤1/g, ‖R′‖≤1/g² and
// ‖R″‖=‖z(zI+A)R³‖≤(1+‖A‖)/g³. On a scalar real pole the closest
// endpoint gives the gap on [0,π]. Twice the interpolation error is
// bounded both by h² max|L″|/4 and by four times the magnitude bound.
func (d *nyquistDynamicChord) twiceError(lo, hi, tau float64) float64 {
	h := hi - lo
	step := h * tau
	base := 0.
	if d.static != 0 {
		base = step * step * (d.static / 4)
	}
	if len(d.terms) == 0 {
		return base
	}
	best := math.Inf(1)
	for _, t := range d.terms {
		gap := 1 - t.a
		curvature := math.Sqrt(1 + t.a)
		// On s=iω, R′=−iR² and R″=−2R³. Here h is a frequency
		// difference even when sampling on a logarithmic grid.
		if d.continuous {
			curvature = math.Sqrt2
			gap = d.continuousGap(t, lo)
		} else if d.scalar {
			w := lo
			if d.negative {
				w = math.Pi - hi
			}
			gap = math.Hypot(gap, 2*math.Sqrt(t.a)*math.Sin(w/2))
		}
		if !(gap > 0) {
			continue
		}
		term := delayTailTerm(t.c, t.b, gap)
		q := step + h*curvature/gap
		best = min(best, min(4, q*q/4)*term)
	}
	return base + best
}

// Poles sets internal delays to zero. With feedback through a shift
// register even a static gain can have unstable poles it does not see.
func nyquistLoopPoles(sys *System) (loop *System, poles []complex128, unverified, err error) {
	loop = sys
	if sys.IsDiscrete() && sys.HasInternalDelay() && delayPathMayRepeat(sys) {
		l := sys.LFT
		if n, _, _ := sys.Dims(); n == 0 && len(l.Tau) == 1 && l.Tau[0] <= MaxAbsorbedDelayStates {
			// z^d = D22. Close to the unit circle, leave the pole
			// error bounds and indentation to the absorbed realization.
			d, a := l.Tau[0], l.D22.At(0, 0)
			r := math.Pow(math.Abs(a), 1/d)
			if math.Abs(r-1) > math.Cbrt(eps())*max(1, r) {
				poles = make([]complex128, int(d))
				phase := 0.0
				if a < 0 {
					phase = math.Pi
				}
				for k := range poles {
					poles[k] = cmplx.Rect(r, (phase+2*math.Pi*float64(k))/d)
				}
				return sys, poles, nil, nil
			}
		}
		if absorbed, aerr := absorbedDiscrete(sys); aerr == nil {
			loop = absorbed
		} else {
			unverified = fmt.Errorf("Nyquist: unresolved poles of discrete internal delay feedback (%v): %w", aerr, ErrAccuracyUnverified)
		}
	}
	poles, issue, err := nyquistPoles(loop)
	return loop, poles, cmp.Or(unverified, issue), err
}

// delayPathMayRepeat detects a possible cycle in the delay channels.
// Treat the state resolvent as dense, including for a nonidentity E. A
// small return path can close a cycle through an arbitrarily large gain.
func delayPathMayRepeat(sys *System) bool {
	l := sys.LFT
	if allZeroDense(l.D22) && (allZeroDense(l.B2) || allZeroDense(l.C2)) {
		return false
	}
	nd := len(l.Tau)
	in, out := make([]bool, nd), make([]bool, nd)
	if n, _, _ := sys.Dims(); n > 0 {
		b, c := l.B2.RawMatrix(), l.C2.RawMatrix()
		for i := range nd {
			for k := range n {
				in[i] = in[i] || b.Data[k*b.Stride+i] != 0
				out[i] = out[i] || c.Data[i*c.Stride+k] != 0
			}
		}
	}
	d := l.D22.RawMatrix()
	return delayFeedbackCycle(nd, func(i, j int) bool {
		return d.Data[i*d.Stride+j] != 0 || out[i] && in[j]
	})
}
