package controlsys

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"slices"
	"strings"
	"sync"

	"plantcontrol.org/v1/gonum/mat"
)

// PIDDesignFocus weights reference tracking against disturbance rejection,
// as MATLAB pidtuneOptions DesignFocus.
type PIDDesignFocus string

const (
	PIDFocusBalanced  PIDDesignFocus = "balanced"
	PIDFocusTracking  PIDDesignFocus = "tracking"
	PIDFocusRejection PIDDesignFocus = "rejection"
)

// PIDStabilityEvidence names how a TunePID design's closed-loop stability was
// checked.
type PIDStabilityEvidence string

const (
	// PIDStabilityClosedLoopPoles checks the closed-loop poles of a
	// delay-free (or delay-absorbed discrete) plant.
	PIDStabilityClosedLoopPoles PIDStabilityEvidence = "closed-loop-poles"
	// PIDStabilityNyquist counts Nyquist encirclements of a continuous delayed
	// plant on a delay-aware adaptive grid.
	PIDStabilityNyquist PIDStabilityEvidence = "nyquist-encirclement"
	// PIDStabilitySampledOnly checks only sampled frequencies; it is not a
	// global stability certificate.
	PIDStabilitySampledOnly PIDStabilityEvidence = "sampled-frequency-only"
)

// PIDTuningTermination names why the TunePID search stopped.
type PIDTuningTermination string

const (
	PIDTerminationConverged       PIDTuningTermination = "converged"
	PIDTerminationRoundLimit      PIDTuningTermination = "round-limit"
	PIDTerminationEvaluationLimit PIDTuningTermination = "evaluation-limit"
)

// PIDTuningError reports a TunePID or TunePIDFRD search that met no
// candidate satisfying the target and stability checks. It unwraps to
// ErrPIDTuningTargetUnattainable and carries the search evidence.
type PIDTuningError struct {
	Op       string
	Evidence PIDTuningEvidence
	// excess: least |S| excess among candidates meeting the margins; 0 if
	// none did or the bound was off.
	excess float64
	// unstable: candidates met the margins, and the stability check
	// rejected every one.
	unstable bool
}

func (e *PIDTuningError) Error() string {
	return e.Op + ": " + ErrPIDTuningTargetUnattainable.Error()
}

func (e *PIDTuningError) Unwrap() error { return ErrPIDTuningTargetUnattainable }

// PIDTuningWeights enables two-degree-of-freedom tuning. A nil field is free in
// [0,1]; a nonnil field is fixed exactly. Nil options.Weights means b=c=1.
type PIDTuningWeights struct{ FixedB, FixedC *float64 }

// PIDTuningOptions holds the TunePID targets; zero values select defaults.
type PIDTuningOptions struct {
	// CrossoverFrequency is the target gain crossover in rad/s; 0 picks it
	// from the plant, capped by its delay phase budget (TunePID), or the
	// geometric band centre (TunePIDFRD).
	CrossoverFrequency float64
	// PhaseMargin in degrees, in (0, 180); 0 means 60, or the plant's own
	// margin for the one-gain P and I families. TunePID treats it as a
	// floor, as pidtune does: it targets PM±3° and, failing that, the
	// nearest feasible margin above.
	PhaseMargin        float64
	Focus              PIDDesignFocus
	IFormula, DFormula PIDFormula
	Weights            *PIDTuningWeights
	// MaxEvaluations bounds candidate evaluations of each TunePID search,
	// 1..4096; 0 means 4096. The ±3° attempt and each moved crossover are
	// searches; the floor bands at one crossover share one, as do all
	// backed-off crossovers, and all raised ones. Retries for the refined
	// crossing check or a single PIDF crossover share the search's budget.
	// Evidence counts the whole call.
	MaxEvaluations int
	// UnstablePoles is optional user knowledge for TunePIDFRD; nil means
	// unknown. TunePID rejects it with ErrOptionUnsupported.
	UnstablePoles *int
}

// PIDTuningObjective holds the frequency-averaged tracking, rejection and
// effort terms of the tuning objective.
type PIDTuningObjective struct{ Tracking, Rejection, Effort float64 }

// PIDTuningEvidence records the targets, achieved margins and search of a
// TunePID design. AchievedCrossover equals RequestedCrossover because every
// candidate is gain-normalized at it. SeedObjective is +Inf in a
// PIDTuningError when no seed was feasible.
type PIDTuningEvidence struct {
	RequestedCrossover, RequestedPhaseMargin float64
	AchievedCrossover, AchievedPhaseMargin   float64
	GainCrossovers, PhaseMargins             []float64
	FrequencyBand                            [2]float64
	Objective, SeedObjective                 float64
	Components, Normalizers                  PIDTuningObjective
	Evaluations                              int
	Termination                              PIDTuningTermination
	// Stability names the check applied to every accepted candidate.
	// Discrete delays are absorbed into the closed-loop poles. Continuous
	// delayed plants use a Nyquist encirclement count on a delay-aware
	// adaptive grid when the plant is standard with an acyclic delay network;
	// otherwise only sampled frequencies are checked, which is deliberately
	// not a global stability certificate, and TunePID returns the design
	// with ErrAccuracyUnverified. TunePIDFRD always reports it; its
	// warnings, not this field, say whether it certified the design.
	Stability PIDStabilityEvidence
	Warnings  []string
}

// PIDTuningResult is a feasible TunePID or TunePIDFRD design and its
// evidence. It comes with a nil error when the design is certified, or with
// one wrapping ErrAccuracyUnverified when its closed-loop stability, phase
// margins or sensitivity peak are not; Evidence then says why.
type PIDTuningResult struct {
	Controller *PID2
	Evidence   PIDTuningEvidence
	// unverified names the checks left uncertified.
	unverified pidTuningUnverified
}

// pidTuningUnverified flags the uncertified parts of a design.
type pidTuningUnverified struct{ stability, margins, peak bool }

// pidTuningVerdict returns res with nil when it is certified and with an
// error wrapping ErrAccuracyUnverified naming what is not; every other err
// comes with a nil result.
func pidTuningVerdict(op string, res *PIDTuningResult, err error, u pidTuningUnverified) (*PIDTuningResult, error) {
	if err != nil {
		return nil, err
	}
	var why []string
	if u.stability {
		why = append(why, "stability")
	}
	if u.margins {
		why = append(why, "phase margin")
	}
	if u.peak {
		why = append(why, "sensitivity peak")
	}
	if len(why) == 0 {
		return res, nil
	}
	return res, fmt.Errorf("%s: %s not certified: %w", op, strings.Join(why, ", "), ErrAccuracyUnverified)
}

// pidTuningDCSign returns the sign of the DC gain of a stable plant, or 0
// when the plant is not known to be stable, Pidtune recognises an
// integrator, or its DC gain is zero relative to the peak of |G| sampled
// over six decades around wc. Pidtune recognises an integrator itself, by
// integratingDCGain, whose transfer limit takes a DC gain at coefficient
// rounding for infinite: DCGain, like MATLAB dcgain, is finite for an
// integrator rounded inside the unit circle. A pole radius alone cannot
// tell: rounded integrators lie up to 3e-4 from z = 1, beside genuine slow
// poles. A frequency response at DC is no substitute either: next to such
// an integrator it is finite, and the samples below wc then fail. A sample
// try cannot resolve is skipped, so it never fails the design.
func pidTuningDCSign(plant *System, try func(float64) (complex128, bool), wc float64) float64 {
	if stable, err := plant.isStable(polesLegacy); err != nil || !stable {
		return 0
	}
	g, err := plant.integratingDCGain()
	if err != nil {
		return 0
	}
	dc := g.At(0, 0)
	if !finitePID(dc) {
		return 0
	}
	peak := math.Abs(dc)
	for k := -3; k <= 3; k++ {
		w := wc * math.Pow(10, float64(k))
		if plant.Dt > 0 && w >= math.Pi/plant.Dt {
			break
		}
		if h, ok := try(w); ok && finitePID(cmplx.Abs(h)) {
			peak = math.Max(peak, cmplx.Abs(h))
		}
	}
	if math.Abs(dc) <= 1e3*0x1p-52*peak {
		return 0
	}
	return math.Copysign(1, dc)
}

// pidTuningDCAdmissible reports whether c leaves the characteristic
// polynomial of the loop with a stable plant of DC gain dc the same sign at
// s = 0 (z = 1) as at +∞, where it has the signs of 1 + L(0⁺) and of
// 1 + L(∞). A sign change puts a real closed-loop root in the right half
// plane (outside the unit circle). 1 + L(0⁺) has the sign of Ki·dc with
// integral action, else of 1 + Kp·dc. 1 + L(∞) is read off the top sample
// wHi of response gHi: positive where the loop has rolled off, |L| < 1;
// else, continuous only, that of 1 + Re L where L lies within 30° of the
// real axis, as an ideal derivative on a relative-degree-one plant leaves
// it. There |1 + L| < 0.1 rejects c: its sign is unresolved and |S| > 10.
// The discrete top sample is z = −1, not +∞. Otherwise 1 + L(∞) is
// unknown, which accepts c, as does dc = 0.
func pidTuningDCAdmissible(c PID2, dc, wHi float64, gHi complex128) bool {
	if dc == 0 {
		return true
	}
	l := gHi * pidTuningFeedback(c, wHi)
	inf := 1.
	if !(cmplx.Abs(l) < 1) {
		if c.Dt > 0 || !(math.Abs(imag(l)) <= .5*cmplx.Abs(l)) {
			return true
		}
		if cmplx.Abs(1+l) < .1 {
			return false
		}
		inf = 1 + real(l)
	}
	zero := 1 + c.Kp*dc
	if c.Ki != 0 {
		zero = c.Ki * dc
	}
	return zero*inf > 0
}

// TunePID designs a SISO negative-feedback PID controller by a bounded search
// over the gains with |L(wc)| = 1 at the crossover wc. Among the designs that
// meet the targets it minimizes a mean over frequency of the tracking error
// against wc/(s+wc) and the load disturbance response, weighted by Focus.
//
// The phase margin is met within ±3° or, failing that, exceeded by as little
// as possible, and every other gain crossover keeps at least PM−3°. A zero
// PhaseMargin is 60°, but a P or I loop, whose crossover fixes the margin,
// then takes the margin it has. The loop also keeps |S| <= 4 on a grid over
// the plant's dynamics. An explicit CrossoverFrequency at which no design does
// is designed without that bound and carries a warning; a default one, chosen
// as by Pidtune, moves instead, first down to 1/1024 and then up to 1024 times
// itself.
//
// On a plant stable but for integrators every nonzero gain takes the sign of
// the DC gain or the integrators' residue, as in MATLAB pidtune.
//
// A nil error means the closed loop is stable by its poles or a Nyquist count
// (Evidence.Stability). A design checked only at sampled frequencies
// (PIDStabilitySampledOnly) is returned with ErrAccuracyUnverified. An
// unattainable target returns a *PIDTuningError, which wraps
// ErrPIDTuningTargetUnattainable and carries the search evidence.
func TunePID(ctx context.Context, plant *System, family PidtuneType, opts PIDTuningOptions) (*PIDTuningResult, error) {
	if ctx == nil {
		return nil, fmt.Errorf("TunePID: nil context: %w", ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("TunePID: %w", err)
	}
	if err := requireFiniteSystem("TunePID", plant); err != nil {
		return nil, err
	}
	if _, err := newSISOLoopModel(plant, "TunePID"); err != nil {
		return nil, err
	}
	if opts.UnstablePoles != nil {
		return nil, fmt.Errorf("TunePID: UnstablePoles applies only to TunePIDFRD: %w", ErrOptionUnsupported)
	}
	t := &pidTuner{op: "TunePID", certified: true}
	if err := t.setOptions(family, opts); err != nil {
		return nil, err
	}
	plant = pidTuningExplicitPlant(plant)
	wc := opts.CrossoverFrequency
	if wc == 0 {
		pm := opts.PhaseMargin
		if pm == 0 {
			pm = 60
		}
		var err error
		if wc, _, err = autoCrossover(plant, pm); err != nil {
			return nil, fmt.Errorf("TunePID: %w", err)
		}
	}
	eval, err := newSISOEval(plant)
	if err != nil {
		return nil, fmt.Errorf("TunePID: %w", err)
	}
	screen, err := newPIDStabilityScreen(plant, eval, pidTuningMaxTail)
	if err != nil {
		return nil, fmt.Errorf("TunePID: %w", err)
	}
	t.grid = newPIDPlantGrid(plant, screen.model, eval, wc)
	t.lo, t.hi = t.grid.w[0], t.grid.w[len(t.grid.w)-1]
	t.limit = screen.returnSensitivity
	t.screen = func(wc float64) (func(*PID2) (bool, error), PIDStabilityEvidence, error) {
		return screen.at(wc, t.family)
	}
	_, hasI, _, _, _ := pidTuningTerms(t.family)
	if sign, rule := pidtuneGainSign(plant, eval.resolve, wc, hasI); rule == pidtuneSignFixed || rule == pidtuneSignForced {
		t.sign = sign
	}
	eval.err = nil
	res, err := t.tune(ctx, wc)
	if err == nil && res.Evidence.Stability == PIDStabilitySampledOnly {
		res.Evidence.Warnings = append(res.Evidence.Warnings, "Exact delay retained; finite frequency samples do not certify global closed-loop stability.")
		return res, fmt.Errorf("TunePID: stability not certified: %w", ErrAccuracyUnverified)
	}
	return res, err
}

// newPIDPlantGrid samples plant for crossovers within three decades of wc,
// over at least a decade past its poles and zeros. model is plant with
// discrete delays absorbed.
func newPIDPlantGrid(plant, model *System, eval *sisoEval, wc float64) *pidLoopGrid {
	at := func(w float64) complex128 {
		g, ok := eval.resolve(w)
		if !ok {
			return cmplx.NaN()
		}
		return g
	}
	slow, fast := pidTuningDynamicsSpan(model)
	lo, hi := min(wc*1e-5, slow/10), max(wc*1e5, fast*10)
	tau := sisoLoopDelay(plant)
	if plant.Dt > 0 {
		hi = .9999 * math.Pi / plant.Dt
		tau *= plant.Dt
	}
	return newPIDLoopGrid(plant.Dt, lo, hi, tau, pidTuningModes(model), at)
}

// pidTuningTerms reports the terms of an upper-case family.
func pidTuningTerms(family PidtuneType) (hasP, hasI, hasD, filtered, ok bool) {
	switch family {
	case PidtuneP:
		return true, false, false, false, true
	case PidtuneI:
		return false, true, false, false, true
	case PidtunePI:
		return true, true, false, false, true
	case PidtunePD:
		return true, false, true, false, true
	case PidtunePDF:
		return true, false, true, true, true
	case PidtunePID:
		return true, true, true, false, true
	case PidtunePIDF:
		return true, true, true, true, true
	}
	return false, false, false, false, false
}

func pidTuningBasis(c PID2, w float64) (integral, derivative complex128) {
	if c.Dt == 0 {
		s := complex(0, w)
		return 1 / s, s / (1 + complex(c.Tf, 0)*s)
	}
	return pidtuneIntegrator(c.IFormula, w, c.Dt), pidTuningDiscreteDerivative(c, 1/pidtuneIntegrator(c.DFormula, w, c.Dt))
}

// pidTuningDiscreteDerivative is the filtered derivative term for d, the
// inverse of the derivative formula's integrator.
func pidTuningDiscreteDerivative(c PID2, d complex128) complex128 {
	return d / (1 + complex(c.Tf, 0)*d)
}

func pidTuningFeedback(c PID2, w float64) complex128 {
	i, d := pidTuningBasis(c, w)
	return complex(c.Kp, 0) + complex(c.Ki, 0)*i + complex(c.Kd, 0)*d
}

// pidTuningDiscreteFeedback is pidTuningFeedback of a discrete c from its
// integral term and the inverse d of its derivative formula's integrator.
func pidTuningDiscreteFeedback(c PID2, integral, d complex128) complex128 {
	return complex(c.Kp, 0) + complex(c.Ki, 0)*integral + complex(c.Kd, 0)*pidTuningDiscreteDerivative(c, d)
}
func pidTuningReference(c PID2, w float64) complex128 {
	i, d := pidTuningBasis(c, w)
	return complex(c.B*c.Kp, 0) + complex(c.Ki, 0)*i + complex(c.C*c.Kd, 0)*d
}
func pidFiniteComplex(v complex128) bool { return finitePID(real(v)) && finitePID(imag(v)) }
func pidAbsSquared(v complex128) float64 { return real(v)*real(v) + imag(v)*imag(v) }

// Solve the two-dimensional box least squares exactly by checking the interior
// and faces. Fixed weights are removed from the equations, not rounded to a grid.
func pidTuningSolveWeights(c *PID2, o *PIDTuningWeights, omega []float64, plant []complex128, wc float64) {
	if o == nil {
		c.B = 1
		c.C = 1
		return
	}
	bFixed, cFixed := o.FixedB, o.FixedC
	if c.Kp == 0 && bFixed == nil {
		v := 1.
		bFixed = &v
	}
	if c.Kd == 0 && cFixed == nil {
		v := 1.
		cFixed = &v
	}
	aa, ab, bb, ay, by := 0., 0., 0., 0., 0.
	for k, w := range omega {
		ib, db := pidTuningBasis(*c, w)
		den := 1 + plant[k]*pidTuningFeedback(*c, w)
		a := plant[k] * complex(c.Kp, 0) / den
		b := plant[k] * complex(c.Kd, 0) * db / den
		y := complex(wc, 0)/complex(wc, w) - plant[k]*complex(c.Ki, 0)*ib/den
		aa += pidAbsSquared(a)
		bb += pidAbsSquared(b)
		ab += real(cmplx.Conj(a) * b)
		ay += real(cmplx.Conj(a) * y)
		by += real(cmplx.Conj(b) * y)
	}
	clamp := func(v float64) float64 { return math.Max(0, math.Min(1, v)) }
	if bFixed != nil && cFixed != nil {
		c.B = *bFixed
		c.C = *cFixed
		return
	}
	if bFixed != nil {
		c.B = *bFixed
		c.C = clamp((by - ab*c.B) / math.Max(bb, 1e-30))
		return
	}
	if cFixed != nil {
		c.C = *cFixed
		c.B = clamp((ay - ab*c.C) / math.Max(aa, 1e-30))
		return
	}
	best := math.Inf(1)
	accept := func(b, d float64) {
		if b < 0 || b > 1 || d < 0 || d > 1 {
			return
		}
		j := aa*b*b + 2*ab*b*d + bb*d*d - 2*ay*b - 2*by*d
		if j < best {
			best = j
			c.B = b
			c.C = d
		}
	}
	determinant := aa*bb - ab*ab
	if determinant > 1e-14*aa*bb {
		accept((ay*bb-by*ab)/determinant, (by*aa-ay*ab)/determinant)
	}
	for _, v := range []float64{0, 1} {
		accept(v, clamp((by-ab*v)/math.Max(bb, 1e-30)))
		accept(clamp((ay-ab*v)/math.Max(aa, 1e-30)), v)
	}
}

// pidTuningDynamicsSpan returns the least and greatest |s| over the plant
// poles and zeros, discrete ones mapped by s = ln(z)/dt, ignoring those
// below 1e-9 of the greatest as rounded zeros; +Inf and 0 when there are
// none.
func pidTuningDynamicsSpan(plant *System) (lo, hi float64) {
	lo = math.Inf(1)
	poles, err := plant.timeResponsePoles()
	if err != nil {
		return lo, 0
	}
	zeros, err := plant.zerosValueOpt(true)
	if err != nil {
		zeros = nil
	}
	var mags []float64
	for _, m := range slices.Concat(poles, zeros) {
		if plant.Dt > 0 {
			m = cmplx.Log(m) / complex(plant.Dt, 0)
		}
		if a := cmplx.Abs(m); finitePID(a) {
			mags = append(mags, a)
			hi = math.Max(hi, a)
		}
	}
	for _, a := range mags {
		if a > 1e-9*hi {
			lo = math.Min(lo, a)
		}
	}
	return lo, hi
}

// A near-zero band width must not force arbitrarily fine spacing
// outside it. 65536 samples cover the float64 range at 100 per decade.
const pidExtensionLimit = 1 << 16

// pidTuningModes returns the plant poles and zeros σ+jω₀ with |σ| < 0.05·ω₀,
// discrete ones mapped by s = ln(z)/dt, for the |S| grid; nil when unknown.
// Better damped modes never cut its 1% step.
func pidTuningModes(plant *System) []complex128 {
	// Scaling a graded A into the eigensolver's range can erase the
	// smaller coupling of a resonant pair before balancing.
	plant = pidTuningBalancedPlant(plant)
	var modes []complex128
	poles, err := plant.timeResponsePoles()
	if err != nil {
		return nil
	}
	zeros, err := plant.zerosValueOpt(true)
	if err != nil {
		zeros = nil
	}
	for _, m := range slices.Concat(poles, zeros) {
		if plant.Dt > 0 {
			m = cmplx.Log(m) / complex(plant.Dt, 0)
		}
		if pidFiniteComplex(m) && math.Abs(real(m)) < .05*imag(m) {
			modes = append(modes, m)
		}
	}
	return modes
}

// The full float64 range takes fewer than 150000 one-percent
// steps. Bound the additional work for delays and sharp modes.
const pidSensitivityLimit = 1 << 18

// pidTuningTailReach and pidTuningTailPoints cap the |S| scan's extension
// past its band.
const (
	pidTuningTailReach  = 1e4
	pidTuningTailPoints = 4096
)

// pidTuningSensNyquist is the discrete |S| scan's top as a fraction of π/Dt,
// short of a pole at z = −1 that p.nyquistEdge resolves.
const pidTuningSensNyquist = .9999

// pidTuningGoldenMax returns the largest f found by golden-section search
// over log ω in [lo, hi], where f is unimodal, and its ω.
func pidTuningGoldenMax(f func(float64) float64, lo, hi float64) (float64, float64) {
	const r = 0.6180339887498949
	a, b := math.Log(lo), math.Log(hi)
	x1, x2 := b-r*(b-a), a+r*(b-a)
	f1, f2 := f(math.Exp(x1)), f(math.Exp(x2))
	for range 24 {
		if f1 >= f2 {
			b, x2, f2 = x2, x1, f1
			x1 = b - r*(b-a)
			f1 = f(math.Exp(x1))
		} else {
			a, x1, f1 = x1, x2, f2
			x2 = a + r*(b-a)
			f2 = f(math.Exp(x2))
		}
	}
	if f1 >= f2 {
		return math.Exp(x1), f1
	}
	return math.Exp(x2), f2
}

func pidTuningIdealDerivative(family PidtuneType) bool {
	f := PidtuneType(strings.ToUpper(string(family)))
	return f == PidtunePD || f == PidtunePID
}

// pidMarkovTail bounds |s^p·C(sI−A)⁻¹B|, p ∈ {0, 1}, for Re s ≥ 0, |s| ≥ w of
// a SISO plant, delays and D excluded. Expanding (sI−A)⁻¹ to order k gives
// Σ_{j<k} |CAʲB|·w^{p−j−1} + ‖CAᵏ‖‖B‖·w^{p−k}/(w−‖A‖); the minimum over
// k = 0..n decays like the plant's relative degree, so the delay grid ends
// near crossover instead of where a first-order bound falls below 1. Both
// the given and the balanced realization give a bound and the smaller is
// used: a companion form's ‖A‖ can exceed its spectral radius by orders of
// magnitude, which would stretch the linear delay grid to ‖A‖.
type pidMarkovTail struct {
	reals []pidMarkovRealization
}

type pidMarkovRealization struct {
	normA  float64
	markov []float64 // |CAʲB|
	rem    []float64 // ‖CAᵏ‖‖B‖
}

func newPIDMarkovTail(plant *System) *pidMarkovTail {
	n, _, _ := plant.Dims()
	if n == 0 {
		return &pidMarkovTail{}
	}
	br := newBalancedRealization(plant, n, 1, 1)
	return &pidMarkovTail{reals: []pidMarkovRealization{
		newPIDMarkovRealization(plant.A, plant.B, plant.C),
		newPIDMarkovRealization(mat.NewDense(n, n, br.a), mat.NewDense(n, 1, br.b), mat.NewDense(1, n, br.c)),
	}}
}

func newPIDMarkovRealization(a, b, c *mat.Dense) pidMarkovRealization {
	n, _ := a.Dims()
	r := pidMarkovRealization{markov: make([]float64, n), rem: make([]float64, n+1), normA: spectralNorm(a)}
	normB := spectralNorm(b)
	ca := mat.DenseCopyOf(c)
	var next, v mat.Dense
	for k := range n + 1 {
		normCA := spectralNorm(ca)
		r.rem[k] = normCA * normB
		if normCA != 0 && normB != 0 && r.rem[k] < 0x1p-1022 {
			r.rem[k] = math.Inf(1)
		}
		if k == n {
			break
		}
		v.Mul(ca, b)
		r.markov[k] = math.Abs(v.At(0, 0))
		next.Mul(ca, a)
		ca.Copy(&next)
	}
	return r
}

func (t *pidMarkovTail) at(w float64, p int) float64 {
	if len(t.reals) == 0 {
		return 0
	}
	best := math.Inf(1)
	for i := range t.reals {
		best = min(best, t.reals[i].at(w, p))
	}
	return best
}

func (t *pidMarkovRealization) at(w float64, p int) float64 {
	if math.IsInf(w, 1) {
		if p == 1 {
			return t.markov[0]
		}
		return 0
	}
	best, sum, f := math.Inf(1), 0.0, math.Pow(w, float64(p-1))
	for k := range t.rem {
		// A rounded-away power of 1/w makes higher terms look like zero
		// even when their coefficients are large.
		if k > 0 && (f < 0x1p-1022 || !finitePID(f) || !finitePID(t.rem[k-1])) {
			break
		}
		if t.rem[k] == 0 {
			if sum < best {
				best = sum
			}
			break
		}
		if w > t.normA {
			if bound := sum + t.rem[k]*f*w/(w-t.normA); bound < best {
				best = bound
			}
		}
		if k < len(t.markov) {
			sum += t.markov[k] * f
			f /= w
		}
	}
	return best
}

// pidTuningMaxTail bounds limsup |L(jω)| of a delayed loop with an ideal
// derivative. Above 1 the loop is unstable; near 1 the neutral root chain at
// Re s = ln|L(j∞)|/τ that Kd·CB sets is barely damped, which no finite-band
// phase margin reveals. 1 − 1/pidTuningMaxSensitivity keeps |S| along the
// chain within the bound used for default designs. Other candidates need
// only limsup |L| < 1.
const pidTuningMaxTail = 1 - 1.0/pidTuningMaxSensitivity

// pidTuningDelayStability returns a Nyquist stability test for loops
// C(s)·P(s) with a continuous delayed plant, or false when the plant is
// outside the test's scope. Ideal derivative controllers need no internal
// delays; with D ≠ 0, |Kd·s·P(s)| is unbounded, so every Kd ≠ 0 is rejected.
// A candidate loop outside the Nyquist test's scope, or an ideal derivative
// whose high-frequency gain exceeds maxTail (≤ 1), is rejected; other
// failures are errors.
func pidTuningDelayStability(plant *System, eval *sisoEval, wc float64, idealDerivative bool, maxTail float64) (func(*PID2) (bool, error), bool, error) {
	return pidTuningDelayStabilityBudget(plant, eval, wc, idealDerivative, maxTail, 0)
}

// pidTuningLeastZero returns the least invariant zero magnitude of a
// continuous plant, delays set to zero; +Inf when there is none or on
// failure. An integrator cancels a zero at s = 0: the characteristic
// s·den(s) + (Kp·s+Ki)·num(s)·e^{−τs} keeps the root s = 0 for any Ki, which
// L, and so the Nyquist test, hides: r→u is not asymptotically stable. A
// zero within 1e-9·wc of the origin is taken as there; one further out
// leaves a visible closed-loop root.
func pidTuningLeastZero(plant *System) float64 {
	zeros, err := plant.zerosValueOpt(true)
	least := math.Inf(1)
	if err != nil {
		return least
	}
	for _, m := range zeros {
		least = math.Min(least, cmplx.Abs(m))
	}
	return least
}

// pidTuningDelayStabilityBudget is pidTuningDelayStability with the Nyquist
// grid capped at maxPoints; 0 selects delayNyquistMaxPoints.
func pidTuningDelayStabilityBudget(plant *System, eval *sisoEval, wc float64, idealDerivative bool, maxTail float64, maxPoints int) (func(*PID2) (bool, error), bool, error) {
	if !plant.IsContinuous() {
		return nil, false, nil
	}
	base, err := delayLoopFromSystem(plant, "delay loop")
	if errors.Is(err, errDelayLoopUnsupported) {
		return nil, false, nil
	}
	if err != nil {
		return nil, false, err
	}
	base.maxPoints = maxPoints
	base.countOnly()
	plantTail, plantLimit := base.tail, base.tailLimit
	var derivTail func(float64) float64
	if !plant.HasInternalDelay() {
		markov, d := newPIDMarkovTail(plant), math.Abs(plant.D.At(0, 0))
		plantTail = func(w float64) float64 { return min(base.tail(w), d+markov.at(w, 0)) }
		if d == 0 {
			derivTail = func(w float64) float64 { return markov.at(w, 1) }
		}
	}
	if idealDerivative && plant.HasInternalDelay() {
		return nil, false, nil
	}
	leastZero := sync.OnceValue(func() float64 { return pidTuningLeastZero(plant) })
	origin := sync.OnceValue(func() pidTuningOrigin { return newPIDTuningOrigin(plant, wc) })
	samples := map[float64]complex128{}
	plantAt := func(w float64) complex128 {
		g, ok := samples[w]
		if !ok {
			g = eval.at(w)
			if eval.err == nil && len(samples) < 1<<16 {
				samples[w] = g
			}
		}
		return g
	}
	return func(c *PID2) (bool, error) {
		if c.Ki != 0 && leastZero() <= 1e-9*wc {
			return false, nil
		}
		l := *base
		l.atS, l.clusters = nil, nil
		l.axis = slices.Clone(base.axis)
		l.scales = append(slices.Clone(base.scales), wc)
		if c.Ki != 0 {
			l.addAxisPole(0)
		}
		kp, ki, kd := math.Abs(c.Kp), math.Abs(c.Ki), math.Abs(c.Kd)
		cand := *c
		l.eval = eval
		l.at = func(w float64) complex128 {
			s := complex(0, w)
			c := complex(cand.Kp, 0)
			if cand.Ki != 0 {
				c += complex(cand.Ki, 0) / s
			}
			if cand.Kd != 0 {
				c += complex(cand.Kd, 0) * s / (1 + complex(cand.Tf, 0)*s)
			}
			return plantAt(w) * c
		}
		switch {
		case kd == 0 || c.Tf > 0:
			gain := kp
			if kd != 0 {
				gain += kd / c.Tf
				// A power of two keeps the grid, and so the samples, across candidates.
				l.scales = append(l.scales, math.Exp2(math.Round(-math.Log2(c.Tf))))
			}
			l.tail = func(w float64) float64 { return (gain + ki/w) * plantTail(w) }
			l.tailLimit = gain * plantLimit
		case derivTail != nil:
			l.tail = func(w float64) float64 { return (kp+ki/w)*plantTail(w) + kd*derivTail(w) }
			l.tailLimit = kp*plantLimit + kd*derivTail(math.Inf(1))
		default:
			return false, nil
		}
		if l.tailLimit > maxTail {
			return false, nil
		}
		if l.tailLimit < 1 && origin().unstable(c) {
			return false, nil
		}
		stable, err := l.stableClosedLoop()
		if errors.Is(err, errDelayLoopUnsupported) {
			return false, nil
		}
		return stable, err
	}, true, nil
}

// pidTuningOrigin holds N(0) and D(0) of a continuous plant G = N/D without
// internal delays, signed by D's leading coefficient, with their rounding
// scales Σ|cₖ|·wcᵏ.
type pidTuningOrigin struct {
	n0, d0, nScale, dScale float64
	ok                     bool
}

func newPIDTuningOrigin(plant *System, wc float64) pidTuningOrigin {
	if plant.E != nil || plant.HasInternalDelay() || !plant.IsContinuous() {
		return pidTuningOrigin{}
	}
	res, err := plant.rationalTransferFunction(nil)
	if err != nil {
		return pidTuningOrigin{}
	}
	num, den := res.TF.Num[0][0], res.TF.Den[0]
	if len(num) == 0 || len(den) == 0 || den[0] == 0 {
		return pidTuningOrigin{}
	}
	scale := func(q []float64) float64 {
		v := 0.0
		for i, c := range q {
			v += math.Abs(c) * math.Pow(wc, float64(len(q)-1-i))
		}
		return v
	}
	a := math.Copysign(1, den[0])
	o := pidTuningOrigin{n0: a * num[len(num)-1], d0: a * den[len(den)-1], nScale: scale(num), dScale: scale(den)}
	o.ok = finitePID(o.n0) && finitePID(o.d0) && finitePID(o.nScale) && finitePID(o.dScale)
	return o
}

// unstable reports a real closed-loop root in [0, ∞) by the sign of the
// characteristic P(s) = s·D·(1+Tf·s) + ((Kp·s+Ki)(1+Tf·s) + Kd·s)·N·e^{−sτ}
// (without the s and Kp·s factors when Ki = 0), real on the real axis.
// When limsup |L| < 1 there, P/a > 0 as s → +∞, so P(0)/a = Ki·N(0)/a, or
// (D(0) + Kp·N(0))/a, below its rounding is certainly unstable. The Nyquist
// grid can miss such a root far below wc: an indentation merging the
// integrator with a pair at 2.2e-7 enclosed the root 5e-8 that a zero at
// +5e-8 leaves under a PI crossing at 0.83.
func (o pidTuningOrigin) unstable(c *PID2) bool {
	if !o.ok {
		return false
	}
	p0, scale := c.Ki*o.n0, math.Abs(c.Ki)*o.nScale
	if c.Ki == 0 {
		p0, scale = o.d0+c.Kp*o.n0, o.dScale+math.Abs(c.Kp)*o.nScale
	}
	return finitePID(p0) && -p0 > 1e3*0x1p-52*scale
}
