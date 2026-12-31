package controlsys

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"slices"
	"strings"
)

// PidtuneOptions holds the optional settings of Pidtune, as MATLAB
// pidtuneOptions; nil or zero fields select the defaults.
type PidtuneOptions struct {
	// PhaseMargin is the target phase margin in degrees, in (0, 180). 0
	// means a best-effort 60°; an explicit margin the controller family
	// cannot reach at wc returns ErrPIDTuningTargetUnattainable.
	PhaseMargin float64
}

// PidtuneType names a PID controller family, as the MATLAB pidtune type
// argument; case is ignored.
type PidtuneType string

const (
	PidtuneP    PidtuneType = "P"
	PidtuneI    PidtuneType = "I"
	PidtunePI   PidtuneType = "PI"
	PidtunePD   PidtuneType = "PD"
	PidtunePDF  PidtuneType = "PDF"
	PidtunePID  PidtuneType = "PID"
	PidtunePIDF PidtuneType = "PIDF"
)

// Pidtune tunes a PID of family pidType for the SISO plant at crossover wc,
// as MATLAB pidtune(sys,type,wc,opts)
// (https://www.mathworks.com/help/control/ref/dynamicsystem.pidtune.html).
// The gains place |L(wc)| = 1 and the phase margin with the controller's own
// response, a discrete one's included. PD is the ideal Kp + Kd·s; PIDF takes
// Tf = Td/10 and PDF Tf = 0.1/wc. A discrete derivative uses backward Euler
// for PD and PID and where a forward-Euler filter would be unstable.
//
// An explicit wc gives that design whenever the closed loop is stable; its
// margins at other crossovers are the caller's to check, as with AllMargin.
// wc = 0 picks the crossover from the plant's dynamics: half the slowest pole
// of an integrating plant; of another its gain crossover, else its bandwidth,
// else half its slowest pole; all capped by the loop delay. A design there must also keep
// PM − 1.5° at every gain crossover and |S| <= 4; when it does not, the
// crossover is lowered and then raised.
//
// Without a requested margin a family that cannot reach 60° takes the nearest
// phase it can. The gains share one sign, that of a stable plant's DC gain.
// The result is ErrPIDTuningTargetUnattainable when no design is stable, when
// rounding of the closed loop could make each one unstable, or when a
// requested margin cannot be reached, and ErrInvalidArgument for a negative or
// non-finite wc or a phase margin outside (0, 180).
func Pidtune(plant *System, pidType PidtuneType, wc float64, opts *PidtuneOptions) (*PID, error) {
	if err := requireFiniteSystem("Pidtune", plant); err != nil {
		return nil, err
	}
	if _, err := newSISOLoopModel(plant, "Pidtune"); err != nil {
		return nil, err
	}
	if !finitePID(wc) || wc < 0 {
		return nil, fmt.Errorf("Pidtune: wc %g must be finite and nonnegative (0 = automatic): %w", wc, ErrInvalidArgument)
	}
	r := &pidtuneRun{plant: pidTuningExplicitPlant(plant), family: PidtuneType(strings.ToUpper(string(pidType))), pm: 60}
	if opts != nil && opts.PhaseMargin != 0 {
		r.pm, r.explicit = opts.PhaseMargin, true
	}
	if !finitePID(r.pm) || r.pm <= 0 || r.pm >= 180 {
		return nil, fmt.Errorf("Pidtune: phase margin %g must be in (0, 180) degrees: %w", r.pm, ErrInvalidArgument)
	}
	if _, _, _, _, ok := pidTuningTerms(r.family); !ok {
		return nil, fmt.Errorf("Pidtune: unsupported type %q: %w", pidType, ErrInvalidArgument)
	}
	pid, err := r.tune(wc)
	if errors.Is(err, ErrSingularTransform) && !errors.Is(err, ErrInvalidArgument) {
		return nil, fmt.Errorf("Pidtune: plant realization too ill-conditioned to evaluate: %w: %w", err, ErrInvalidArgument)
	}
	if err != nil {
		return nil, fmt.Errorf("Pidtune: %w", err)
	}
	return pid, nil
}

type pidtuneRun struct {
	plant    *System
	eval     *sisoEval
	screen   *pidStabilityScreen
	grid     *pidLoopGrid
	family   PidtuneType
	pm       float64
	explicit bool
	signs    []float64
}

const (
	pidtuneStepsPerDecade = 20
	pidtuneMoveDecades    = 3
	// pidtuneAcceptSlack is how far, in degrees, a margin at a default
	// crossover may fall short of the target.
	pidtuneAcceptSlack = 1.5
	pidtuneMarginTol   = 0.5
)

func (r *pidtuneRun) tune(wc float64) (*PID, error) {
	auto := wc == 0
	if auto {
		var err error
		if wc, err = autoCrossover(r.plant, r.pm); err != nil {
			return nil, err
		}
	}
	var err error
	if r.eval, err = newSISOEval(r.plant); err != nil {
		return nil, err
	}
	if r.screen, err = newPIDStabilityScreen(r.plant, r.eval, 1); err != nil {
		return nil, err
	}
	_, hasI, _, _, _ := pidTuningTerms(r.family)
	if hasI && pidtuneZeroAtIntegrator(r.plant) {
		return nil, fmt.Errorf("%s: %s: %w", r.family, pidZeroAtIntegrator, ErrPIDTuningTargetUnattainable)
	}
	screened, _, err := r.screen.at(wc, r.family)
	sign, rule := pidtuneGainSign(r.plant, r.eval.resolve, wc, hasI)
	if r.signs = []float64{sign}; rule != pidtuneSignFixed && (screened != nil || err != nil) {
		r.signs = append(r.signs, -sign)
	}
	if !auto {
		return r.at(wc, false, r.variants()...)
	}
	lowest := wc * math.Pow(10, -pidtuneMoveDecades)
	if slow, _ := pidTuningDynamicsSpan(r.screen.model); slow > 0 {
		lowest = max(min(lowest, slow/100), wc*1e-6)
	}
	highest := wc * math.Pow(10, pidtuneMoveDecades)
	if r.plant.Dt > 0 {
		highest = min(highest, .99*math.Pi/r.plant.Dt)
	}
	list := []float64{wc}
	for _, dir := range []float64{-1, 1} {
		for k := 1; ; k++ {
			w := wc * math.Pow(10, dir*float64(k)/pidtuneStepsPerDecade)
			if !(w >= lowest && w <= highest) {
				break
			}
			list = append(list, w)
		}
	}
	var first error
	for _, v := range r.variants() {
		for _, w := range list {
			pid, err := r.at(w, true, v)
			if err == nil || !errors.Is(err, ErrPIDTuningTargetUnattainable) {
				return pid, err
			}
			first = cmp.Or(first, err)
		}
	}
	return nil, first
}

// variants lists the ways to choose a PIDF's filter: Tf = Td/10, or 0.1/wc.
func (r *pidtuneRun) variants() []int {
	if r.family == PidtunePIDF {
		return []int{0, 1}
	}
	return []int{0}
}

// at returns the first design at wc that passes check.
func (r *pidtuneRun) at(wc float64, auto bool, variants ...int) (*PID, error) {
	h, err := r.plant.FreqResponse([]float64{wc})
	if err != nil {
		return nil, err
	}
	if r.plant.Dt > 0 && wc >= math.Pi/r.plant.Dt {
		return nil, fmt.Errorf("crossover %g must be below the Nyquist frequency %g: %w", wc, math.Pi/r.plant.Dt, ErrInvalidArgument)
	}
	g := h.At(0, 0, 0)
	if mag := cmplx.Abs(g); !finitePID(mag) || mag == 0 {
		return nil, fmt.Errorf("plant has zero or infinite gain at wc=%g: %w", wc, ErrPIDTuningTargetUnattainable)
	}
	var first error
	for _, sign := range r.signs {
		list := r.designs(wc, g*complex(sign, 0))
		for _, v := range variants {
			if v >= len(list) {
				continue
			}
			pid := list[v]
			pid.Kp, pid.Ki, pid.Kd = sign*pid.Kp, sign*pid.Ki, sign*pid.Kd
			err := r.check(pid, wc, g, auto)
			if err == nil {
				return pid, nil
			}
			if !errors.Is(err, ErrPIDTuningTargetUnattainable) {
				return nil, err
			}
			first = cmp.Or(first, err)
		}
	}
	return nil, cmp.Or(first, fmt.Errorf("%s cannot give the loop its phase at wc=%g: %w", r.family, wc, ErrPIDTuningTargetUnattainable))
}

// check rejects a design whose requested margin was clamped, whose closed
// loop is unstable or, at a default crossover, that is not robust there.
func (r *pidtuneRun) check(pid *PID, wc float64, g complex128, auto bool) error {
	c := *pidFeedback2(pid)
	stable, _, err := r.screen.at(wc, r.family)
	if err != nil && !errors.Is(err, ErrContinuousInternalDelay) {
		return err
	}
	if r.explicit {
		pm := math.Remainder(180+cmplx.Phase(g*pidTuningFeedback(c, wc))*180/math.Pi, 360)
		if math.Abs(pm-r.pm) > pidtuneMarginTol {
			return fmt.Errorf("phase margin %g° unreachable by %s at wc=%g (achievable %.3g°): %w", r.pm, r.family, wc, pm, ErrPIDTuningTargetUnattainable)
		}
	}
	if auto {
		if r.grid == nil {
			r.grid = newPIDPlantGrid(r.plant, r.screen.model, r.eval, wc)
		}
		m := r.grid.margins(&c)
		if m.peak > pidTuningMaxSensitivity {
			return fmt.Errorf("%s design at wc=%g has sensitivity peak %.3g: %w", r.family, wc, m.peak, ErrPIDTuningTargetUnattainable)
		}
		if pm := m.least(stable != nil); !(pm >= r.pm-pidtuneAcceptSlack) {
			return fmt.Errorf("%s design at wc=%g has phase margin %.3g° at a gain crossover: %w", r.family, wc, pm, ErrPIDTuningTargetUnattainable)
		}
	}
	if stable == nil {
		return nil
	}
	ok, err := stable(&c)
	if err := cmp.Or(err, r.eval.err); err != nil {
		return err
	}
	if !ok {
		return fmt.Errorf("%s design at wc=%g gives an unstable closed loop: %w", r.family, wc, ErrPIDTuningTargetUnattainable)
	}
	if !r.screen.resolved(&c) {
		return fmt.Errorf("%s design at wc=%g gives a closed loop whose stability depends on rounding: %w", r.family, wc, ErrPIDTuningTargetUnattainable)
	}
	return nil
}

func pidFeedback2(p *PID) *PID2 {
	return &PID2{Kp: p.Kp, Ki: p.Ki, Kd: p.Kd, Tf: p.Tf, Dt: p.Dt, IFormula: p.IFormula, DFormula: p.DFormula}
}

// designs returns the family's designs with positive gains for the plant
// response g at wc, best first.
func (r *pidtuneRun) designs(wc float64, g complex128) []*PID {
	phase := math.Remainder(-180+r.pm-cmplx.Phase(g)*180/math.Pi, 360) * math.Pi / 180
	t := pidtuneTerms{wc: wc, dt: r.plant.Dt, mag: cmplx.Abs(g)}
	if r.family == PidtunePD || r.family == PidtunePID {
		t.dFormula = BackwardEuler
	}
	list := t.family(r.family, phase)
	if r.plant.Dt > 0 && t.dFormula == ForwardEuler {
		for i, pid := range list {
			if pid.Kd != 0 && pid.Tf <= r.plant.Dt/2 {
				t.dFormula = BackwardEuler
				if alt := t.family(r.family, phase); i < len(alt) {
					list[i] = alt[i]
				}
				t.dFormula = ForwardEuler
			}
		}
	}
	for _, pid := range list {
		pid.Dt = r.plant.Dt
	}
	return list
}

// pidtuneSlowestRoot returns the smallest natural frequency (|ln z|/Dt for
// discrete plants) of roots farther than tol from at, or +Inf when there is
// none.
func pidtuneSlowestRoot(plant *System, roots []complex128, at complex128, tol float64) float64 {
	slow := math.Inf(1)
	for _, p := range roots {
		if cmplx.Abs(p-at) <= tol {
			continue
		}
		w := cmplx.Abs(p)
		if plant.Dt > 0 {
			w = cmplx.Abs(cmplx.Log(p)) / plant.Dt
		}
		if w > 0 && w < slow {
			slow = w
		}
	}
	return slow
}

// pidtuneIntegratorTol returns the integrator location, s = 0 or z = 1, and
// the distance within which pidtuneNearIntegrator counts a pole as one.
func pidtuneIntegratorTol(plant *System, poles []complex128, wc float64) (complex128, float64) {
	if plant.Dt > 0 {
		return 1, max(1e-6*wc*plant.Dt, 1e-8)
	}
	tol := 1e-6 * wc
	for _, p := range poles {
		tol = max(tol, 1e-8*cmplx.Abs(p))
	}
	return 0, tol
}

// pidtuneSignRule says how pidtuneGainSign chose its sign, and so whether
// the mirrored design may be tried when the signed one fails.
type pidtuneSignRule int

const (
	// pidtuneSignFixed: the DC gain sign of a stable plant; never
	// mirrored.
	pidtuneSignFixed pidtuneSignRule = iota
	// pidtuneSignStable: a stable plant without a DC gain sign takes the
	// sign the other rules give; mirrored, and backed off as Fixed.
	pidtuneSignStable
	// pidtuneSignForced: K·N(0)/a > 0, which a stable loop needs whenever
	// its characteristic polynomial's leading coefficient has the sign of
	// a; mirrored when that coefficient may flip.
	pidtuneSignForced
	// pidtuneSignGuessed: the sign of N/a's term largest at wc, or 1; no
	// rule.
	pidtuneSignGuessed
)

// pidtuneGainSign returns the sign of every Pidtune gain: that of the DC
// gain of a stable plant, else of N(0)/a for the minimal G = N/D with D's
// leading coefficient a (N(1)/a in z) when it is forced, else of c/a for
// N's term c·sᵏ largest at |s| = wc (c·zᵏ largest at |z| = 1). The closed-loop
// polynomial P = D·Dc + N·Nc of a stable loop keeps the sign of its leading
// coefficient on [0, ∞) (z ≥ 1), where P(0) is D(0) + K·N(0) for P/PD and K·N(0) under integral action.
// When that leading coefficient has the sign of a, as for every loop whose
// L(∞) is 0, K·N(0)/a > 0 is forced if D(0)/a ≤ 0 (an integrator or an odd
// count of unstable real poles) or integral is set: the DC gain sign of G
// with integrators removed and unstable poles reflected. A stable plant
// with no DC sign and a pole at the integrator (pidtuneNearIntegrator) takes
// this rule too; one without such a pole, a zero-DC plant, takes the same
// signs under pidtuneSignStable, so −G gets −sign and either is mirrored.
func pidtuneGainSign(plant *System, try func(float64) (complex128, bool), wc float64, integral bool) (float64, pidtuneSignRule) {
	if s := pidTuningDCSign(plant, try, wc); s != 0 {
		return s, pidtuneSignFixed
	}
	stable, err := plant.isStable(polesStoredPencil)
	if err != nil {
		return 1, pidtuneSignFixed
	}
	if stable && !pidtuneNearIntegrator(plant, wc) {
		s, _ := pidtuneForcedSign(plant, wc, integral)
		return s, pidtuneSignStable
	}
	return pidtuneForcedSign(plant, wc, integral)
}

// pidtuneForcedSign returns pidtuneGainSign's sign and rule past the DC
// gain of a stable plant.
func pidtuneForcedSign(plant *System, wc float64, integral bool) (float64, pidtuneSignRule) {
	res, err := plant.rationalTransferFunction(nil)
	if err != nil {
		return 1, pidtuneSignGuessed
	}
	num, den := res.TF.Num[0][0], res.TF.Den[0]
	if len(num) == 0 || len(den) == 0 || den[0] == 0 {
		return 1, pidtuneSignGuessed
	}
	x := 1.0
	if plant.Dt == 0 {
		x = wc
	}
	// atOrigin returns p(0) (p(1) in z) and whether it is nonzero relative
	// to the terms of p at |s| = wc (|z| = 1).
	atOrigin := func(p []float64) (float64, bool) {
		v, scale := 0.0, 0.0
		for i, c := range p {
			if plant.Dt > 0 {
				v += c
			} else if i == len(p)-1 {
				v = c
			}
			scale += math.Abs(c) * math.Pow(x, float64(len(p)-1-i))
		}
		return v, finitePID(v) && finitePID(scale) && math.Abs(v) > 1e3*0x1p-52*scale
	}
	n0, nOK := atOrigin(num)
	d0, dOK := atOrigin(den)
	a := math.Copysign(1, den[0])
	if integral || !dOK || d0*a < 0 {
		if !nOK {
			return 1, pidtuneSignGuessed
		}
		return math.Copysign(1, n0*a), pidtuneSignForced
	}
	dom, scale := 0.0, 0.0
	for i, c := range num {
		if v := math.Abs(c) * math.Pow(x, float64(len(num)-1-i)); v > scale {
			dom, scale = c, v
		}
	}
	if !finitePID(scale) || scale == 0 {
		return 1, pidtuneSignGuessed
	}
	return math.Copysign(1, dom) * a, pidtuneSignGuessed
}

// pidtuneNearIntegrator returns whether plant has more poles than zeros
// within 1e-6·wc of s = 0 (1e-6·wc·Dt of z = 1), or within 1e-8 of it
// relative to the largest pole (to 1): rounding can leave an integrator just
// inside the stability boundary, where it still acts as one over the design
// band unless a zero there cancels it.
func pidtuneNearIntegrator(plant *System, wc float64) bool {
	model, err := finiteDimensionalModel(plant, "Pidtune")
	if err != nil {
		return false
	}
	poles, err := model.storedPencilPoles()
	if err != nil {
		return false
	}
	zeros, _ := model.zerosValue()
	at, tol := pidtuneIntegratorTol(plant, poles, wc)
	near := 0
	for _, p := range poles {
		if cmplx.Abs(p-at) <= tol {
			near++
		}
	}
	for _, z := range zeros {
		if cmplx.Abs(z-at) <= tol {
			near--
		}
	}
	return near > 0
}

const pidZeroAtIntegrator = "a plant zero at the integrator cancels the integral term, leaving a closed-loop pole on the stability boundary"

// pidtuneZeroAtIntegrator returns whether plant has more zeros than poles at
// s = 0 (z = 1) up to rounding, counted
// with the root scale of poles and zeros together: G vanishes there, and an
// integral term's pole cancels against the zero into a closed-loop pole at
// the integrator for every gain. A zero strictly inside the stability
// region, however close, leaves that pole strictly stable.
func pidtuneZeroAtIntegrator(plant *System) bool {
	model, err := finiteDimensionalModel(plant, "Pidtune")
	if err != nil {
		return false
	}
	poles, err := model.storedPencilPoles()
	if err != nil {
		return false
	}
	zeros, err := model.zerosValue()
	if err != nil {
		return false
	}
	at, scale := complex128(0), 0.0
	if plant.Dt > 0 {
		at, scale = 1, 1
	} else {
		for _, r := range slices.Concat(poles, zeros) {
			scale = max(scale, cmplx.Abs(r))
		}
	}
	return pidtuneClusterSize(zeros, at, scale) > pidtuneClusterSize(poles, at, scale)
}

// autoCrossover infers a design crossover. An integrating plant without
// unstable poles takes pidtuneIntegratingCrossover, whatever its gain; another,
// or one with nothing but integrators, its first gain crossover below the
// Nyquist frequency, else its bandwidth, else half its slowest pole. A total
// loop delay τ caps it at (180°−pm)/(2τ), so the delay lag spends at most
// half the phase left after the margin.
func autoCrossover(plant *System, pm float64) (float64, error) {
	all, err := allMargin(plant)
	if err != nil {
		return 0, err
	}
	lo, hi := poleStabilityTolerance(1), math.Inf(1)
	if plant.Dt > 0 {
		lo, hi = lo/plant.Dt, math.Pi/plant.Dt
	}
	wc := 0.0
	if pidtuneIntegrating(plant) {
		wc, _ = pidtuneIntegratingCrossover(plant)
	}
	if wc > 0 {
		// Taken from the poles or zeros.
	} else if k := slices.IndexFunc(all.GainCrossFreqs, func(w float64) bool { return w > lo && w < hi }); k >= 0 {
		wc = all.GainCrossFreqs[k]
	} else if wc, err = noGainCrossover(plant); err != nil {
		return 0, err
	}
	if tau := sisoLoopDelay(plant); tau > 0 {
		if plant.Dt > 0 {
			tau *= plant.Dt
		}
		wc = math.Min(wc, (180-pm)*math.Pi/180/(2*tau))
	}
	return wc, nil
}

// pidtuneIntegrating returns whether plant has more poles than zeros within
// pidtuneIntegratorReach of s = 0 (z = 1) and every other pole is stable.
func pidtuneIntegrating(plant *System) bool {
	model, err := finiteDimensionalModel(plant, "Pidtune")
	if err != nil {
		return false
	}
	poles, err := model.storedPencilPoles()
	if err != nil {
		return false
	}
	zeros, err := model.zerosValue()
	if err != nil {
		return false
	}
	at, tol := pidtuneIntegratorReach(plant, poles)
	near := 0
	for _, p := range poles {
		if cmplx.Abs(p-at) <= tol {
			near++
		} else if poleOutsideStabilityBoundary(p, plant.IsContinuous(), poleStabilityTolerance(p)) {
			return false
		}
	}
	for _, z := range zeros {
		if cmplx.Abs(z-at) <= tol {
			near--
		}
	}
	return near > 0
}

// pidtuneIntegratorReach returns the integrator location and the distance
// within which a pole counts as one: rounding moves the pole of an
// integrator, most beside other slow poles, and the distance it moved must
// not pass for the plant's slowest pole.
func pidtuneIntegratorReach(plant *System, poles []complex128) (complex128, float64) {
	at, tol := pidtuneIntegratorTol(plant, poles, 0)
	_, cluster := pidtuneIntegratorCluster(plant, poles)
	return at, max(tol, cluster)
}

// noGainCrossover is autoCrossover for a plant without a gain crossover.
func noGainCrossover(plant *System) (float64, error) {
	dc, err := plant.integratingDCGain()
	if err == nil && math.IsInf(dc.At(0, 0), 0) {
		wc, err := pidtuneIntegratingCrossover(plant)
		return wc, err
	}
	poles, perr := plant.storedPencilPoles()
	if perr != nil {
		return 0, perr
	}
	if err != nil || dc.At(0, 0) != 0 && !pidtuneZeroAtIntegrator(plant) {
		bw, err := Bandwidth(plant, -3)
		if err != nil {
			return 0, err
		}
		fast := 0.0
		for _, p := range poles {
			if plant.Dt > 0 {
				p = cmplx.Log(p) / complex(plant.Dt, 0)
			}
			fast = max(fast, cmplx.Abs(p))
		}
		// A band far past every pole is measured from a DC gain next to zero.
		if bw > 0 && bw <= 1e3*fast {
			return bw, nil
		}
	}

	at, tol := pidtuneIntegratorCluster(plant, poles)
	if w := pidtuneSlowestRoot(plant, poles, at, tol); !math.IsInf(w, 1) {
		w *= 0.5
		if plant.Dt > 0 {
			w = math.Min(w, 0.1*math.Pi/plant.Dt)
		}
		return w, nil
	}
	if tol > 0 {
		wc, err := pidtuneIntegratingCrossover(plant)
		return wc, err
	}

	return 0, fmt.Errorf("no gain crossover, bandwidth or nonzero pole to infer a crossover from; pass wc > 0: %w", ErrInvalidArgument)
}

// pidtuneIntegratingCrossover picks the crossover of an integrating plant,
// whose bandwidth is undefined: half the slowest
// natural frequency of a pole, else of a zero, away from s = 0 (z = 1),
// capped for discrete plants a decade below Nyquist, which is also the pick
// when there is neither.
func pidtuneIntegratingCrossover(plant *System) (float64, error) {
	model, err := finiteDimensionalModel(plant, "Pidtune")
	if err != nil {
		return 0, err
	}
	poles, err := model.storedPencilPoles()
	if err != nil {
		return 0, err
	}
	at, tol := pidtuneIntegratorReach(plant, poles)
	w := pidtuneSlowestRoot(plant, poles, at, tol)
	if math.IsInf(w, 1) {
		zeros, err := model.zerosValue()
		if err != nil {
			return 0, err
		}
		at, tol = pidtuneIntegratorCluster(plant, zeros)
		w = pidtuneSlowestRoot(plant, zeros, at, tol)
	}
	w *= 0.5
	if plant.Dt > 0 {
		w = math.Min(w, 0.1*math.Pi/plant.Dt)
	}
	if math.IsInf(w, 1) {
		return 0, fmt.Errorf("integrating plant without gain crossover or nonintegrating pole or zero to infer a crossover from; pass wc > 0: %w", ErrInvalidArgument)
	}
	return w, nil
}

// pidtuneIntegratorCluster returns the integrator location, s = 0 or z = 1,
// and a radius holding the pidtuneClusterSize roots it counts there, within
// 100·ε^(1/m)·scale of it, ε the machine epsilon: rounding splits an m-fold
// root by about ε^(1/m) relative to the root scale (1 for z = 1, the largest
// root magnitude for s = 0).
func pidtuneIntegratorCluster(plant *System, roots []complex128) (complex128, float64) {
	at, scale := complex128(0), 0.0
	if plant.Dt > 0 {
		at, scale = 1, 1
	} else {
		for _, r := range roots {
			scale = max(scale, cmplx.Abs(r))
		}
	}
	m := pidtuneClusterSize(roots, at, scale)
	if m == 0 {
		return at, 0
	}
	return at, pidtuneClusterRadius(m, scale)
}

// pidtuneClusterSize returns the largest m such that the m roots nearest at
// lie within pidtuneClusterRadius(m, scale) of it and their mean lies within
// pidtuneClusterCentroid·scale of it. Rounding splits an m-fold root into a
// ring whose mean, the trace, stays accurate; distinct roots swept in by the
// radius, which grows with m, move the mean off at.
func pidtuneClusterSize(roots []complex128, at complex128, scale float64) int {
	r := slices.Clone(roots)
	slices.SortFunc(r, func(a, b complex128) int {
		return cmp.Compare(cmplx.Abs(a-at), cmplx.Abs(b-at))
	})
	var sum complex128
	sums := make([]complex128, len(r))
	for i, x := range r {
		sum += x - at
		sums[i] = sum
	}
	for m := len(r); m > 0; m-- {
		if cmplx.Abs(r[m-1]-at) <= pidtuneClusterRadius(m, scale) &&
			cmplx.Abs(sums[m-1])/float64(m) <= pidtuneClusterCentroid*scale {
			return m
		}
	}
	return 0
}

const pidtuneClusterCentroid = 1e-6

// pidtuneClusterRadius is 100·ε^(1/m)·scale, capped at 1e-2·scale so that
// a cluster never reaches the roots that set scale.
func pidtuneClusterRadius(m int, scale float64) float64 {
	return min(100*math.Pow(0x1p-52, 1/float64(m)), 1e-2) * scale
}

// pidtuneTerms are the controller's integral and derivative responses at wc,
// for a plant gain mag there.
type pidtuneTerms struct {
	wc, dt, mag float64
	dFormula    PIDFormula
}

func pidtuneIntegrator(f PIDFormula, w, dt float64) complex128 {
	if dt == 0 {
		return complex(0, -1/w)
	}
	z1 := newTimeDomain(dt).frequencyPoint(w).shift(1)
	return complex(dt, 0) * (1/z1 + complex(pidFormulaWeight(f), 0))
}

func (t pidtuneTerms) integral() complex128 { return pidtuneIntegrator(ForwardEuler, t.wc, t.dt) }

func (t pidtuneTerms) derivative(tf float64) complex128 {
	return 1 / (complex(tf, 0) + pidtuneIntegrator(t.dFormula, t.wc, t.dt))
}

// pidtuneLeastPhase keeps a design this far, in radians, inside the phases
// its family can give.
const pidtuneLeastPhase = 0.05

// family returns the family's designs of response 1/mag at the given phase,
// clamped to what it can give.
func (t pidtuneTerms) family(f PidtuneType, phase float64) []*PID {
	pid := &PID{DFormula: t.dFormula}
	within := func(lo, hi float64) float64 {
		return min(max(phase, lo+pidtuneLeastPhase), hi-pidtuneLeastPhase)
	}
	i := t.integral()
	switch f {
	case PidtuneP:
		pid.Kp = 1 / t.mag
	case PidtuneI:
		pid.Ki = 1 / (t.mag * cmplx.Abs(i))
	case PidtunePI:
		want := cmplx.Rect(1/t.mag, within(cmplx.Phase(i), 0))
		pid.Ki = imag(want) / imag(i)
		pid.Kp = real(want) - pid.Ki*real(i)
	case PidtunePD, PidtunePDF:
		if f == PidtunePDF {
			pid.Tf = .1 / t.wc
		}
		d := t.derivative(pid.Tf)
		want := cmplx.Rect(1/t.mag, within(0, min(cmplx.Phase(d), math.Pi/2)))
		pid.Kd = imag(want) / imag(d)
		pid.Kp = real(want) - pid.Kd*real(d)
	case PidtunePID:
		pid.Kp, pid.Ki, pid.Kd = pidFromPhase(t, within(-math.Pi/2, math.Pi/2), 0)
	case PidtunePIDF:
		phase = within(-math.Pi/2, math.Pi/2)
		pid = t.filtered(phase)
		alt := &PID{DFormula: t.dFormula, Tf: .1 / t.wc}
		alt.Kp, alt.Ki, alt.Kd = pidFromPhase(t, phase, alt.Tf)
		if !(alt.Kp >= 0 && alt.Ki >= 0 && alt.Kd >= 0) {
			break
		}
		if t.misses(pid, phase) {
			return []*PID{alt, pid}
		}
		return []*PID{pid, alt}
	}
	return []*PID{pid}
}

func (t pidtuneTerms) misses(pid *PID, phase float64) bool {
	c := complex(pid.Kp, 0) + complex(pid.Ki, 0)*t.integral() + complex(pid.Kd, 0)*t.derivative(pid.Tf)
	return !(math.Abs(cmplx.Phase(c)-phase) <= pidtuneMarginTol*math.Pi/180)
}

// filtered designs a PIDF with Tf = Td/10, repeating the PID design with the
// phase the filter takes added back.
func (t pidtuneTerms) filtered(phase float64) *PID {
	pid := &PID{DFormula: t.dFormula}
	i, adjusted := t.integral(), phase
	for range 100 {
		pid.Kp, pid.Ki, pid.Kd = pidFromPhase(t, adjusted, 0)
		if pid.Tf = .1 / t.wc; pid.Kd > 0 && pid.Kp > 0 {
			pid.Tf = pid.Kd / pid.Kp / 10
		}
		c := complex(pid.Kp, 0) + complex(pid.Ki, 0)*i + complex(pid.Kd, 0)*t.derivative(pid.Tf)
		if c == 0 {
			break
		}
		scale := 1 / (cmplx.Abs(c) * t.mag)
		pid.Kp, pid.Ki, pid.Kd = scale*pid.Kp, scale*pid.Ki, scale*pid.Kd
		miss := phase - cmplx.Phase(c)
		if math.Abs(miss) < 1e-12 {
			break
		}
		adjusted = min(max(adjusted+miss, -math.Pi/2+pidtuneLeastPhase), math.Pi/2-pidtuneLeastPhase)
	}
	return pid
}

// pidFromPhase solves Kp + Ki*I + Kd*D = target with Ki = Kp*wc/b and D the
// derivative filtered by tf, relaxing the integral ratio and finally dropping
// Kd when the derivative turns negative.
func pidFromPhase(terms pidtuneTerms, phase, tf float64) (Kp, Ki, Kd float64) {
	const b = 5
	target := cmplx.Rect(1/terms.mag, phase)
	i, d := terms.integral(), terms.derivative(tf)
	solve := func(ratio float64) (kp, kd float64) {
		a11, a12 := 1+ratio*real(i), real(d)
		a21, a22 := ratio*imag(i), imag(d)
		det := a11*a22 - a12*a21
		kp = (real(target)*a22 - a12*imag(target)) / det
		kd = (a11*imag(target) - a21*real(target)) / det
		return kp, kd
	}

	ratio := terms.wc / b
	Kp, Kd = solve(ratio)
	if Kd < 0 {
		ratio = terms.wc / (b * 2)
		Kp, Kd = solve(ratio)
	}
	if Kd >= 0 {
		return Kp, Kp * ratio, Kd
	}
	Kd = 0
	Ki = imag(target) / imag(i)
	Kp = real(target) - Ki*real(i)
	if Ki < 0 {
		ratio = terms.wc / (b * 4)
		Kp = real(target) / (1 + ratio*real(i))
		Ki = Kp * ratio
	}
	return Kp, Ki, Kd
}
