package controlsys

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"slices"
	"sort"
	"strings"
)

// pidTuningMaxSensitivity bounds |S|, which keeps at least 2.5 dB of gain
// margin and 14° of phase margin at every frequency.
const pidTuningMaxSensitivity = 4

// pidTuningGoalSensitivity is the |S| peak a search aims for before it ranks
// designs by performance.
const pidTuningGoalSensitivity = 2

const pidTuningMaxEvaluations = 4096

// pidTuner searches PID gains on one plant for TunePID and TunePIDFRD.
type pidTuner struct {
	op   string
	grid *pidLoopGrid
	// lo and hi bound the crossover and the objective's band.
	lo, hi float64
	// sign, if nonzero, is the sign every nonzero gain takes.
	sign float64
	// screen returns the stability test of candidates at a crossover, nil
	// when there is none. certified marks a test on a model, not on samples.
	screen    func(wc float64) (func(*PID2) (bool, error), PIDStabilityEvidence, error)
	certified bool
	// limit, if set, returns |S(∞)| under an ideal derivative.
	limit    func(*PID2) float64
	warnings []string

	family PidtuneType
	opts   PIDTuningOptions
	// used counts the evaluations and budget is where the current search ends.
	used, budget int
	// anyMargin lets a P or I loop keep whatever margin it gets.
	anyMargin bool
}

func (t *pidTuner) invalid(format string, args ...any) error {
	return fmt.Errorf("%s: %s: %w", t.op, fmt.Sprintf(format, args...), ErrInvalidArgument)
}

func (t *pidTuner) setOptions(dt float64, family PidtuneType, o PIDTuningOptions) error {
	t.family, t.opts = PidtuneType(strings.ToUpper(string(family))), o
	if _, _, _, _, ok := pidTuningTerms(t.family); !ok {
		return t.invalid("unsupported family %q", family)
	}
	if o.PhaseMargin != 0 && !(o.PhaseMargin > 0 && o.PhaseMargin < 180) {
		return t.invalid("phase margin %g must be between 0 and 180 degrees", o.PhaseMargin)
	}
	switch o.Focus {
	case "", PIDFocusBalanced, PIDFocusTracking, PIDFocusRejection:
	default:
		return t.invalid("unknown focus %q", o.Focus)
	}
	if o.IFormula < ForwardEuler || o.IFormula > Trapezoidal || o.DFormula < ForwardEuler || o.DFormula > Trapezoidal {
		return t.invalid("unknown discrete formula")
	}
	if dt > 0 && o.DFormula == ForwardEuler && pidTuningIdealDerivative(t.family) {
		t.opts.DFormula = BackwardEuler
	}
	if w := o.Weights; w != nil {
		for _, v := range []*float64{w.FixedB, w.FixedC} {
			if v != nil && !finitePID(*v) {
				return t.invalid("fixed weights must be finite")
			}
		}
	}
	if o.MaxEvaluations < 0 || o.MaxEvaluations > pidTuningMaxEvaluations {
		return t.invalid("evaluation bound %d must be 1..%d", o.MaxEvaluations, pidTuningMaxEvaluations)
	}
	if o.MaxEvaluations == 0 {
		t.opts.MaxEvaluations = pidTuningMaxEvaluations
	}
	if wc := o.CrossoverFrequency; !finitePID(wc) || wc < 0 {
		return t.invalid("crossover %g must be positive and finite", wc)
	}
	return nil
}

// tune designs at the requested crossover, or at the default wc0 under the
// |S| bound, moving it when no design keeps that: down by half octaves to
// wc0/1024, then up to 1024·wc0.
func (t *pidTuner) tune(ctx context.Context, wc0 float64) (*PIDTuningResult, error) {
	explicit := t.opts.CrossoverFrequency != 0
	if explicit {
		wc0 = t.opts.CrossoverFrequency
	}
	if !(wc0 > t.lo && wc0 < t.hi) {
		return nil, t.invalid("crossover %g needs frequency coverage on both sides of (%g, %g)", wc0, t.lo, t.hi)
	}
	if t.zeroGain(wc0) {
		return nil, t.invalid("plant gain %v at crossover %g is zero or not finite", t.grid.at(wc0), wc0)
	}
	t.budget = t.opts.MaxEvaluations
	bound := math.Inf(1)
	if !explicit {
		bound = pidTuningMaxSensitivity
	}
	bands := 5
	if explicit {
		bands = 30
	}
	pm := cmp.Or(t.opts.PhaseMargin, 60)
	res, first := t.at(ctx, wc0, bound, bands)
	if explicit || first != nil && !errors.Is(first, ErrPIDTuningTargetUnattainable) {
		return res, first
	}
	move := func(list []float64, bands int) (*PIDTuningResult, error) {
		t.budget = t.used + t.opts.MaxEvaluations
		for _, wc := range list {
			if t.used >= t.budget {
				break
			}
			if !(wc > t.lo && wc < t.hi) || t.zeroGain(wc) {
				continue
			}
			res, err := t.at(ctx, wc, bound, bands)
			if err == nil {
				res.Evidence.Warnings = append(res.Evidence.Warnings, fmt.Sprintf("Default crossover %.4g moved to %.4g rad/s to meet the targets.", wc0, wc))
			}
			if err == nil || !errors.Is(err, ErrPIDTuningTargetUnattainable) {
				return res, err
			}
		}
		return nil, first
	}
	near := t.phaseCrossovers(wc0)
	if first == nil {
		// PD only adds lead: a plant with phase to spare crosses faster.
		if (t.family == PidtunePD || t.family == PidtunePDF) && res.Evidence.AchievedPhaseMargin > pm+3+1e-6 {
			bound = pidTuningGoalSensitivity
			if faster, err := move(near, 1); faster != nil || err != nil && !errors.Is(err, ErrPIDTuningTargetUnattainable) {
				return faster, err
			}
		}
		return res, nil
	}
	var lower, raise []float64
	for j := 1.; j <= 20; j++ {
		lower, raise = append(lower, wc0*math.Pow(2, -j/2)), append(raise, wc0*math.Pow(2, j/2))
	}
	lists := [][]float64{near, lower, raise}
	for _, list := range lists {
		if res, err := move(list, 2); err == nil || !errors.Is(err, ErrPIDTuningTargetUnattainable) {
			return res, err
		}
	}
	if (t.family == PidtuneP || t.family == PidtuneI) && t.opts.PhaseMargin == 0 {
		t.anyMargin = true
		var best *PIDTuningResult
		for _, wc := range slices.Concat(lists...) {
			res, err := move([]float64{wc}, 2)
			if err != nil && !errors.Is(err, ErrPIDTuningTargetUnattainable) {
				return nil, err
			}
			if err == nil && (best == nil || res.Evidence.AchievedPhaseMargin > best.Evidence.AchievedPhaseMargin) {
				best = res
			}
		}
		if best != nil {
			best.Evidence.Evaluations = t.used
			return best, nil
		}
	}
	if te, ok := errors.AsType[*PIDTuningError](first); ok {
		te.Evidence.Evaluations = t.used
	}
	return nil, first
}

// phaseCrossovers returns the frequencies nearest wc0, at most 1024 times
// away, where the plant's phase
// leaves a family without both I and D action a lead it can supply for the
// phase margin. On a resonance they lie too close together for the half
// octaves.
func (t *pidTuner) phaseCrossovers(wc0 float64) (list []float64) {
	var leads []float64
	switch t.family {
	case PidtuneP:
		leads = []float64{0}
	case PidtuneI:
		leads = []float64{-90}
	case PidtunePI:
		leads = []float64{-15, -30, -45, -60}
	case PidtunePD, PidtunePDF:
		leads = []float64{15, 30, 45, 60}
	}
	pm := cmp.Or(t.opts.PhaseMargin, 60)
	q := t.grid
	for _, lead := range leads {
		for _, sign := range []float64{1, -1} {
			if t.sign == -sign {
				continue
			}
			turn := cmplx.Rect(sign, (180-pm+lead)*math.Pi/180)
			best := 0.
			for k := 1; k < len(q.w); k++ {
				a, b := q.g[k-1]*turn, q.g[k]*turn
				if imag(a)*imag(b) > 0 || real(a) < 0 || real(b) < 0 {
					continue
				}
				w := bisectCrossing(q.w[k-1], q.w[k], imag(a), 30, func(w float64) float64 { return imag(q.at(w) * turn) })
				if best == 0 || math.Abs(math.Log(w/wc0)) < math.Abs(math.Log(best/wc0)) {
					best = w
				}
			}
			if best > wc0/1024 && best < wc0*1024 {
				list = append(list, best)
			}
		}
	}
	return list
}

// zeroGain reports a plant zero, up to rounding, at wc.
func (t *pidTuner) zeroGain(wc float64) bool {
	g := cmplx.Abs(t.grid.at(wc))
	// Not 2·wc: a default wc is half a pole's frequency, and G is infinite at
	// an undamped one.
	near := math.Max(cmplx.Abs(t.grid.at(wc/3)), cmplx.Abs(t.grid.at(3*wc)))
	return !finitePID(g) || g == 0 || g < 1e-15*near
}

// at designs at wc for the phase margin within ±3°, then for the nearest 6°
// band above that has a design, trying at most bands of those the gains reach.
func (t *pidTuner) at(ctx context.Context, wc, bound float64, bands int) (*PIDTuningResult, error) {
	pm := cmp.Or(t.opts.PhaseMargin, 60)
	s, err := t.newSearch(wc, pm-3, bound)
	if err != nil {
		return nil, err
	}
	if !s.hasD && s.hasP != s.hasI {
		return s.oneGain(ctx, pm)
	}
	for target := pm; target < 180 && bands > 0; target += 6 {
		used := t.used
		res, err := s.run(ctx, target)
		if err != nil {
			return nil, err
		}
		if res != nil {
			res.Evidence.RequestedPhaseMargin = pm
			if target > pm {
				res.Evidence.Warnings = append(res.Evidence.Warnings, fmt.Sprintf("Phase margin %g° is a floor: no design met it within ±3°, so the nearest feasible band above, %g°±3°, was targeted.", pm, target))
			}
			return res, nil
		}
		if t.used > used {
			bands--
		}
	}
	return nil, s.unattainable(pm)
}

// pidSearch is the search at one crossover. Every candidate has |L(wc)| = 1
// and its phase there within 3° of the target.
type pidSearch struct {
	*pidTuner
	hasP, hasI, hasD, filtered bool
	wc, floor, bound           float64
	h                          complex128
	stable                     func(*PID2) (bool, error)
	evidence                   PIDTuningEvidence
	w                          []float64
	g                          []complex128
	tracking                   float64
	norms                      PIDTuningObjective
	// what the rejected candidates failed
	offSign, offMargin, offBound, offStable bool
}

// pidCandidate ranks by ok, whether it meets the targets, then by excess, how
// far it misses the margin floor and pidTuningGoalSensitivity, then by score.
type pidCandidate struct {
	pidPoint
	c             PID2
	excess, score float64
	ok            bool
	parts         PIDTuningObjective
	loop          pidLoopMargins
}

func (a *pidCandidate) better(b *pidCandidate) bool {
	if a.ok != b.ok {
		return a.ok
	}
	return cmp.Or(cmp.Compare(a.excess, b.excess), cmp.Compare(a.score, b.score)) < 0
}

// pidPoint is a candidate's place in the search: the loop phase at wc off its
// target in degrees, Kd·wc·|G(wc)|, and the derivative filter time.
type pidPoint struct{ phase, kd, tf float64 }

func (t *pidTuner) newSearch(wc, floor, bound float64) (*pidSearch, error) {
	stable, kind, err := t.screen(wc)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", t.op, err)
	}
	s := &pidSearch{pidTuner: t, wc: wc, floor: floor, bound: bound, h: t.grid.at(wc), stable: stable, tracking: .5}
	s.hasP, s.hasI, s.hasD, s.filtered, _ = pidTuningTerms(t.family)
	switch t.opts.Focus {
	case PIDFocusTracking:
		s.tracking = .95
	case PIDFocusRejection:
		s.tracking = .05
	}
	s.w, s.g = t.grid.band(max(t.lo, wc/100), min(t.hi, wc*100), 240)
	n := len(t.grid.w)
	s.evidence = PIDTuningEvidence{RequestedCrossover: wc, Stability: kind, Termination: PIDTerminationConverged, SeedObjective: math.Inf(1),
		FrequencyBand: [2]float64{t.grid.w[0], t.grid.w[n-1]}, Warnings: append([]string(nil), t.warnings...)}
	return s, nil
}

// gains solves for the controller at p; ok is false when a gain has the wrong
// sign or is not finite.
func (s *pidSearch) gains(target float64, p pidPoint) (PID2, bool) {
	c := PID2{Tf: p.tf, Dt: s.grid.dt, IFormula: s.opts.IFormula, DFormula: s.opts.DFormula, B: 1, C: 1}
	want := cmplx.Rect(1, (-180+target+p.phase)*math.Pi/180) / s.h
	i, d := pidTuningBasis(c, s.wc)
	if s.hasI {
		c.Kd = p.kd / (s.wc * cmplx.Abs(s.h))
		c.Ki = (imag(want) - c.Kd*imag(d)) / imag(i)
		c.Kp = real(want) - c.Ki*real(i) - c.Kd*real(d)
	} else {
		c.Kd = imag(want) / imag(d)
		c.Kp = real(want) - c.Kd*real(d)
	}
	if !finitePID(c.Kp) || !finitePID(c.Ki) || !finitePID(c.Kd) || s.hasI && c.Ki == 0 {
		return c, false
	}
	if s.sign != 0 && (c.Kp*s.sign < 0 || c.Ki*s.sign < 0 || c.Kd*s.sign < 0) {
		s.offSign = true
		return c, false
	}
	return c, true
}

// evaluate returns c as a candidate when it is stable and beats best.
func (s *pidSearch) evaluate(ctx context.Context, c PID2, best *pidCandidate) (*pidCandidate, error) {
	if s.used >= s.budget {
		return nil, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("%s: %w", s.op, err)
	}
	s.used++
	pidTuningSolveWeights(&c, s.opts.Weights, s.w, s.g, s.wc)
	v := &pidCandidate{c: c, parts: s.components(c)}
	if s.norms == (PIDTuningObjective{}) {
		n := v.parts
		if !finitePID(n.Tracking + n.Rejection + n.Effort) {
			return nil, nil
		}
		s.norms = PIDTuningObjective{Tracking: max(n.Tracking, 1e-3), Rejection: max(n.Rejection, 1e-3), Effort: max(n.Effort, 1e-3)}
	}
	v.score = s.tracking*v.parts.Tracking/s.norms.Tracking + (1-s.tracking)*v.parts.Rejection/s.norms.Rejection + .001*v.parts.Effort/s.norms.Effort
	if !finitePID(v.score) || best != nil && best.excess == 0 && v.score >= best.score {
		return nil, nil
	}
	v.loop = s.grid.margins(&c)
	short := max(0, s.floor-1e-6-v.loop.least(s.certified && s.stable != nil))
	if s.limit != nil {
		v.loop.peak = max(v.loop.peak, s.limit(&c))
	}
	v.excess = short/10 + max(0, v.loop.peak-pidTuningGoalSensitivity)
	v.ok = short == 0 && v.loop.peak <= s.bound
	s.offMargin, s.offBound = s.offMargin || short > 0, s.offBound || v.loop.peak > s.bound
	if math.IsNaN(v.excess) || math.IsInf(v.excess, 1) || best != nil && !v.better(best) {
		return nil, nil
	}
	if s.stable != nil {
		ok, err := s.stable(&c)
		if err != nil {
			return nil, fmt.Errorf("%s: stability check: %w", s.op, err)
		}
		if !ok {
			s.offStable = true
			return nil, nil
		}
	}
	return v, nil
}

// components are the objective's terms: tracking of the model wc/(s+wc),
// load disturbance rejection, and control effort.
func (s *pidSearch) components(c PID2) PIDTuningObjective {
	var v PIDTuningObjective
	for k, w := range s.w {
		r, g := pidTuningReference(c, w), s.g[k]
		den := 1 + g*pidTuningFeedback(c, w)
		v.Tracking += pidAbsSquared(g*r/den - complex(s.wc, 0)/complex(s.wc, w))
		v.Rejection += pidAbsSquared(g / den)
		v.Effort += pidAbsSquared(r/den) / (1 + w*w/(s.wc*s.wc))
	}
	n := float64(len(s.w))
	return PIDTuningObjective{Tracking: v.Tracking / n, Rejection: v.Rejection / n, Effort: v.Effort / n}
}

// run is a pattern search for the band target±3° from the best of a few
// seeds, or nil when it finds no design.
func (s *pidSearch) run(ctx context.Context, target float64) (*PIDTuningResult, error) {
	tfs, kds := []float64{0}, []float64{0}
	least, most := max(.001/s.wc, s.grid.dt*.51), 10/s.wc
	if s.filtered {
		tfs = []float64{max(.1/s.wc, least), least}
	}
	side := s.sign
	if side == 0 {
		side = math.Copysign(1, math.Cos((-180+target)*math.Pi/180-cmplx.Phase(s.h)))
	}
	if s.hasD && s.hasI {
		kds = []float64{side, 0, .25 * side, .5 * side, 2 * side}
	}
	var best *pidCandidate
	try := func(p pidPoint) (bool, error) {
		if math.Abs(p.phase) > 3 || s.filtered && !(p.tf >= least && p.tf <= most) {
			return false, nil
		}
		c, ok := s.gains(target, p)
		if !ok {
			return false, nil
		}
		v, err := s.evaluate(ctx, c, best)
		if v == nil {
			return false, err
		}
		v.pidPoint, best = p, v
		return true, nil
	}
	for _, tf := range tfs {
		for _, kd := range kds {
			for _, phase := range []float64{0, -3, 3} {
				if _, err := try(pidPoint{phase: phase, kd: kd, tf: tf}); err != nil {
					return nil, err
				}
			}
		}
	}
	if best == nil {
		return nil, nil
	}
	if best.ok {
		s.evidence.SeedObjective = best.score
	}
	for step := .5; step > 1e-4 && (best.ok || step > .02) && s.used < s.budget; {
		moved := false
		for axis := range 3 {
			if axis == 1 && !(s.hasD && s.hasI) || axis == 2 && !s.filtered {
				continue
			}
			for _, sign := range []float64{-1, 1} {
				p := best.pidPoint
				switch axis {
				case 0:
					p.phase = min(3, max(-3, p.phase+6*sign*step))
				case 1:
					p.kd += sign * step
				case 2:
					p.tf = min(most, max(least, p.tf*math.Exp(2*sign*step)))
				}
				ok, err := try(p)
				if err != nil {
					return nil, err
				}
				moved = moved || ok
			}
		}
		if !moved {
			step /= 2
		}
	}
	if !best.ok {
		return nil, nil
	}
	return s.result(best), nil
}

// oneGain designs a P or I loop, whose crossover fixes its phase margin, so
// at an explicit crossover any margin will do unless one is requested.
func (s *pidSearch) oneGain(ctx context.Context, pm float64) (*PIDTuningResult, error) {
	if s.anyMargin || s.opts.PhaseMargin == 0 && s.opts.CrossoverFrequency != 0 {
		s.floor = 1e-3
	}
	var best *pidCandidate
	for _, sign := range []float64{1, -1} {
		if s.sign == -sign {
			continue
		}
		c := PID2{Dt: s.grid.dt, IFormula: s.opts.IFormula, DFormula: s.opts.DFormula, B: 1, C: 1}
		if s.hasI {
			i, _ := pidTuningBasis(c, s.wc)
			c.Ki = sign / cmplx.Abs(s.h*i)
		} else {
			c.Kp = sign / cmplx.Abs(s.h)
		}
		v, err := s.evaluate(ctx, c, best)
		if err != nil {
			return nil, err
		}
		if v != nil && v.ok {
			best = v
		}
	}
	if best == nil {
		return nil, s.unattainable(pm)
	}
	res := s.result(best)
	res.Evidence.RequestedPhaseMargin = pm
	if s.opts.PhaseMargin == 0 {
		res.Evidence.RequestedPhaseMargin = math.Abs(math.Remainder(180+cmplx.Phase(s.h*pidTuningFeedback(best.c, s.wc))*180/math.Pi, 360))
	}
	return res, nil
}

func (s *pidSearch) result(v *pidCandidate) *PIDTuningResult {
	ev := s.evidence
	if s.used >= s.budget {
		ev.Termination = PIDTerminationEvaluationLimit
	}
	if math.IsInf(ev.SeedObjective, 1) {
		ev.SeedObjective = v.score
	}
	ev.Objective, ev.Components, ev.Normalizers, ev.Evaluations = v.score, v.parts, s.norms, s.used
	ev.AchievedCrossover = s.wc
	if !slices.ContainsFunc(v.loop.crossovers, func(w float64) bool { return math.Abs(w/s.wc-1) < 1e-6 }) {
		// |L| can touch 1 at wc without crossing it.
		pm := math.Remainder(180+cmplx.Phase(s.h*pidTuningFeedback(v.c, s.wc))*180/math.Pi, 360)
		k := sort.SearchFloat64s(v.loop.crossovers, s.wc)
		v.loop.crossovers, v.loop.margins = slices.Insert(v.loop.crossovers, k, s.wc), slices.Insert(v.loop.margins, k, pm)
	}
	ev.GainCrossovers, ev.PhaseMargins = v.loop.crossovers, v.loop.margins
	ev.AchievedPhaseMargin = v.loop.least(s.certified && s.stable != nil)
	if v.loop.peak > pidTuningMaxSensitivity {
		ev.Warnings = append(ev.Warnings, fmt.Sprintf("|S| peaks at %.3g, above %d (2.5 dB gain margin); an explicit crossover does not bound it.", v.loop.peak, pidTuningMaxSensitivity))
	}
	ev.Warnings = append(ev.Warnings, "Margins describe the recorded finite analysis band; unresolved crossings outside that band are not excluded.")
	return &PIDTuningResult{Controller: &v.c, Evidence: ev}
}

func (s *pidSearch) unattainable(pm float64) error {
	ev := s.evidence
	ev.RequestedPhaseMargin, ev.Evaluations = pm, s.used
	if s.used >= s.budget {
		ev.Termination = PIDTerminationEvaluationLimit
	}
	for _, r := range []struct {
		hit bool
		why string
	}{
		{s.offSign, "needed gains of a sign opposite to the plant's"},
		{s.offMargin, fmt.Sprintf("crossed 0 dB again with a margin below %.4g°", s.floor)},
		{s.offBound, fmt.Sprintf("had a sensitivity peak above %g", s.bound)},
		{s.offStable, "gave an unstable closed loop"},
	} {
		if r.hit {
			ev.Warnings = append(ev.Warnings, "Candidates meeting the phase target "+r.why+".")
		}
	}
	return &PIDTuningError{Op: s.op, Evidence: ev}
}
