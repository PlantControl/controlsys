package controlsys

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/cmplx"

	"plantcontrol.org/v1/gonum/mat"
)

// FreqResponseMatrix holds a sampled frequency response: Data is row-major
// per frequency, Data[k*P*M + i*M + j] being the response from input j to
// output i at Omega[k]; NFreq == len(Omega).
type FreqResponseMatrix struct {
	Data       []complex128
	Omega      []float64
	NFreq      int
	P, M       int
	InputName  []string
	OutputName []string
}

// At returns the response from input to output at Omega[freq]. It panics if
// any index is out of range.
func (f *FreqResponseMatrix) At(freq, output, input int) complex128 {
	checkResponseIndex("FreqResponseMatrix.At", freq, output, input, f.NFreq, f.P, f.M)
	return newSampledComplexResponse(f.Data, f.Omega, f.P, f.M).at(freq, output, input)
}

func newFreqResponseMatrix(data []complex128, omega []float64, p, m int, inputName, outputName []string) *FreqResponseMatrix {
	return &FreqResponseMatrix{
		Data:       data,
		Omega:      omega,
		NFreq:      len(omega),
		P:          p,
		M:          m,
		InputName:  copyStringSlice(inputName),
		OutputName: copyStringSlice(outputName),
	}
}

func newFreqResponseMatrixOwned(data []complex128, omega []float64, p, m int, inputName, outputName []string) *FreqResponseMatrix {
	return newFreqResponseMatrix(data, copyFloatSlice(omega), p, m, inputName, outputName)
}

// BodeResult holds the magnitude (dB) and unwrapped phase (degrees) of a
// frequency response at Omega.
type BodeResult struct {
	Omega      []float64
	magDB      []float64
	phase      []float64
	p, m       int
	InputName  []string
	OutputName []string
}

// MagDBAt returns the magnitude in dB from input to output at Omega[freq]. It
// panics if any index is out of range.
func (b *BodeResult) MagDBAt(freq, output, input int) float64 {
	checkResponseIndex("BodeResult.MagDBAt", freq, output, input, len(b.Omega), b.p, b.m)
	return newSampledScalarResponse(b.magDB, b.Omega, b.p, b.m).at(freq, output, input)
}

// PhaseAt returns the unwrapped phase in degrees from input to output at
// Omega[freq]. It panics if any index is out of range.
func (b *BodeResult) PhaseAt(freq, output, input int) float64 {
	checkResponseIndex("BodeResult.PhaseAt", freq, output, input, len(b.Omega), b.p, b.m)
	return newSampledScalarResponse(b.phase, b.Omega, b.p, b.m).at(freq, output, input)
}

func bodeResultFromResponse(omega []float64, data []complex128, p, m int, inputName, outputName []string) *BodeResult {
	response := newSampledComplexResponse(data, omega, p, m)
	return bodeResultFromAccessor(omega, p, m, inputName, outputName, response.at)
}

func bodeResultFromAccessor(omega []float64, p, m int, inputName, outputName []string, at func(k, i, j int) complex128) *BodeResult {
	nw := len(omega)
	pm := p * m
	magDB := make([]float64, nw*pm)
	phase := make([]float64, nw*pm)
	mag := newSampledScalarResponse(magDB, omega, p, m)
	phaseResp := newSampledScalarResponse(phase, omega, p, m)

	for k := range omega {
		for i := range p {
			for j := range m {
				h := at(k, i, j)
				mag.set(k, i, j, 20*math.Log10(cmplx.Abs(h)))
				phaseResp.set(k, i, j, cmplx.Phase(h)*180/math.Pi)
			}
		}
	}

	unwrapBodePhase(phase, p, m, nw)

	return &BodeResult{
		Omega:      omega,
		magDB:      magDB,
		phase:      phase,
		p:          p,
		m:          m,
		InputName:  inputName,
		OutputName: outputName,
	}
}

func unwrapBodePhase(phase []float64, p, m, nw int) {
	response := newSampledScalarResponse(phase, nil, p, m)
	for i := range p {
		for j := range m {
			prev := math.NaN()
			for k := range nw {
				cur := response.layout.offset(k, i, j)
				if math.IsNaN(phase[cur]) || math.IsInf(phase[cur], 0) {
					continue
				}
				if diff := phase[cur] - prev; math.Abs(diff) > 180 {
					turns := math.Floor((diff + 180) / 360)
					// MATLAB unwrap resolves a positive jump of an odd multiple of 180 to +180, not -180.
					if diff-360*turns == -180 && diff > 0 {
						turns--
					}
					phase[cur] -= 360 * turns
				}
				prev = phase[cur]
			}
		}
	}
}

// FreqResponse evaluates the response at each omega (rad/s; z = e^{jωDt} for
// discrete models). A discrete z is taken exactly on the unit circle, as
// z = (1+jν)/(1−jν) with ν = tan(ωDt/2), rather than as e^{jωDt} rounded to
// complex128, which lies up to ε off the circle and would move the response
// by about ε/d relative at distance d from a lightly damped pole. Near such a
// pole the solve is refined against the exact pencil.
//
// For an explicit model without internal delays the response is within
// terms: a nil error certifies each entry ĥ within the rounding of the
// stored data's terms, |ĥ − h| ≤ δ/(1−η) for the stored model's exact
// response h, with δ = u(|c||M||A||M||b| + |c||M||b| + |D|), M = (λI − A)⁻¹
// at the exact point λ, η = u·ρ(|M||A|) < 1 and u = n·ε. The double solve's
// value stands where an a posteriori certificate proves |ĥ − h| ≤ δ;
// elsewhere the point takes the double-double response where it is
// componentwise verified and passes the same certificate, then for n ≤ 16
// the exact response. A point none of these settles keeps its best
// estimate: the result is returned in full with ErrAccuracyUnverified,
// naming the first such ω. At DC (ω = 0: s = 0, or z = 1) the response is
// DCGain's gain where DCGain returns nil, DCGain's value and error where
// DCGain is unverified and λI − A is exactly singular there, and otherwise
// the chain above. An entry is infinite only at an exact pole of the
// stored model, λI − A exactly singular (for n > 16 shown on a diagonal
// block of order up to 16 of its block-triangular form): a pencil singular
// only within rounding is no pole, and its response is finite.
//
// As MATLAB freqresp and evalfr return Inf rather than failing at a pole, a
// frequency at a pole of the model is not an error, for descriptor and
// internal-delay realizations and at an exact pole of an explicit one:
// entries the pole reaches are
// infinite (cmplx.IsInf reports true; their phase is meaningless), and the
// other entries keep their finite values, extrapolated from nearby points to
// about 1e-12 relative accuracy (1e-9 at a repeated pole). A pole of the delay-free plant that an
// internal delay loop moves, such as an integrator inside the loop, is not a
// pole of the model and evaluates to its finite value. Where the pencil is
// singular to working precision the delay-free response is solved in
// double-double arithmetic, and the frequency is a pole where that is
// singular too or puts a pole within about 2e-15 times the largest pole
// magnitude of the frequency. A
// frequency merely near a pole, as beside a lightly damped pair, gives large
// finite values. ErrSingularTransform remains for models singular at every
// frequency near omega, such as det(sE-A) ≡ 0.
//
// For a delay-free descriptor model the response is within terms as for a
// model with internal delays (below) with N = 0: a nil error certifies
// each entry ĥ within δ = u(|C||M||P_d||M||B| + |C||M||B| + |D|),
// M = (λE − A)⁻¹ at the exact point λ, |P_d| = |λ||E| + |A|, u = 4(n+5)ε.
// A point the double solve does not certify is solved again in
// double-double, its error bounded through the computed inverse, and
// certified there where that bound is within δ. An entry is infinite only
// where λE − A is exactly singular (shown on a diagonal block of order up
// to 16 of its block-triangular form), where it takes the pole limit. A
// point none of these settles keeps its best estimate with
// ErrAccuracyUnverified, and a sweep holding one is returned in full with
// the error, naming the first such ω. At DC (s = 0, z = 1) it returns
// DCGain's gain where DCGain returns nil; otherwise the pole-limit
// evaluation, with ErrAccuracyUnverified unless the DC pencil is exactly
// singular (n ≤ 16).
//
// For a model without internal delays, explicit or descriptor, off DC, an
// entry whose modulus lies below float64's normal range (2⁻¹⁰²²), its I/O
// delay applied, keeps a nil error only where its rounding bound
// u·(terms) is itself normal, or where it is the exact response: D_ij
// where output i reads no state input j reaches (for a descriptor model,
// no perfect matching joins them), or a value proved equal to the exact
// response by a solve of order up to 16. Otherwise it is returned with
// ErrAccuracyUnverified: a rounding there errs by up to 2⁻¹⁰⁷⁴
// absolutely, beyond a relative bound that underflows too. On an
// I/O-delayed channel this check precedes multiplication, since a factor
// that lifts a tiny entry into the normal range also lifts its rounding
// error. A delayed product below the normal range is unverified unless
// it is an exact zero.
//
// For a model with internal delays the response is the stored model's at
// the exact point λ (jω, or the exact on-circle z) with each internal delay
// factor Δ_k = e^{−λτ_k} (z^{−τ_k}) for the stored τ_k exactly, formed
// within a few ε, at any ωτ: h = c·P⁻¹·b + D of the closed pencil
// P = [λE − A, −B2·Δ; −C2, I − D22·Δ], b = [B; D21], c = [C, D12·Δ]. It is
// within terms: a nil error certifies each entry ĥ within
// δ = u(|c||M||P_d||M||b| + |c||M||b| + |D|), M = P⁻¹, u = 4(n+N+5)ε,
// |P_d| = [|λ||E| + |A|, |B2||Δ|; |C2|, |D22||Δ|]: only stored entries get
// room, and the delay loop's identity, a missing E's identity, λ and Δ are
// exact. Where C2, D21 and D22 are zero the delays do not reach the
// response, and it is the delay-free core's under the core's own promise.
// At DC (s = 0, z = 1) the response is DCGain's value and Inf pattern where
// DCGain returns nil, its value and error where DCGain is unverified, and,
// where DCGain finds I − D22 singular and returns no value, the computed
// response with ErrAccuracyUnverified. An entry is infinite only where the
// closed pencil is exactly singular, shown on a diagonal block of order up
// to 16 of its block-triangular form that no delay channel enters; a
// pencil singular only within rounding, or near-singular where I − D22·Δ
// nearly vanishes, is no pole, and its response is finite. A point not
// certified keeps its best estimate: the result is returned in full with
// ErrAccuracyUnverified, naming the first such ω. Margin, AllMargin,
// HinfNorm, Nyquist's encirclement count and Pidtune's evaluator keep
// their own route for internal-delay models and may differ from
// FreqResponse by rounding there.
//
// I/O delays (InputDelay, OutputDelay, Delay) are exact: each channel's
// factor e^{−sτ} (z^{−k} discrete) is formed within a few ε of its exact
// value for the stored ω and the unrounded sum τ of its stored delays, at
// any ωτ (z^{−k} for k < 2⁴⁵), so the phase does not drift by ε·ωτ. Where a
// factor is not finite, as where ω·τ overflows or at ω = ±Inf, where
// e^{−jωτ} has no limit, the call returns ErrOverflow and no value. For an
// explicit or descriptor model a nil error also covers the delay. The
// delayed entry is within |f|δ of its exact value. A point is unverified where
// that charge does not fit δ, as for a summed delay at ωτ beyond about
// 1e15, a factor of 2⁵² samples or more, or (EvalFr) a factor modulus
// e^{−Re(s)τ} below the normal range. An overflowing product of finite
// operands keeps its value with ErrAccuracyUnverified.
//
// An empty omega returns ErrInvalidArgument. The result owns a copy of omega.
func (sys *System) FreqResponse(omega []float64) (*FreqResponseMatrix, error) {
	return sys.FreqResponseContext(context.Background(), omega)
}

// FreqResponseContext is like [System.FreqResponse] with cancellation between frequencies.
// The full grid selects the same solver as FreqResponse.
// Cancellation returns nil and ctx.Err(). A nil context returns ErrInvalidArgument.
func (sys *System) FreqResponseContext(ctx context.Context, omega []float64) (*FreqResponseMatrix, error) {
	return runResponse(ctx, "FreqResponse", func() (*FreqResponseMatrix, error) {
		e, err := validFrequencyEvaluator(sys, "FreqResponse")
		if err != nil {
			return nil, err
		}
		if len(omega) == 0 {
			return nil, fmt.Errorf("FreqResponse: empty frequency vector: %w", ErrInvalidArgument)
		}
		return e.response(ctx, copyFloatSlice(omega))
	})
}

// FreqResponsePointwise evaluates the frequency response with guaranteed
// per-frequency single-point arithmetic: the value at each omega[k] is
// bit-identical to FreqResponse([]float64{omega[k]}), regardless of
// len(omega). FreqResponse may evaluate multi-point sweeps of delay-free
// state-space models with A not upper Hessenberg and n large relative to the
// input count through one Hessenberg reduction of A, whose values agree with the single-point path
// to componentwise rounding but are not bit-identical;
// FreqResponsePointwise never does, at the cost of one dense solve per
// frequency. Use it when downstream comparisons require sweep results to
// reproduce single-point evaluations exactly. An empty omega returns
// ErrInvalidArgument. The result owns a copy of omega.
func (sys *System) FreqResponsePointwise(omega []float64) (*FreqResponseMatrix, error) {
	e, err := validFrequencyEvaluator(sys, "FreqResponsePointwise")
	if err != nil {
		return nil, err
	}
	if len(omega) == 0 {
		return nil, fmt.Errorf("FreqResponsePointwise: empty frequency vector: %w", ErrInvalidArgument)
	}
	return e.responsePointwise(copyFloatSlice(omega))
}

// Bode returns the magnitude (dB) and phase (deg) of sys at omega. A nil
// omega evaluates on DefaultFrequencyGrid(nPoints); a non-nil empty omega
// returns ErrInvalidArgument. The result owns a copy of omega. Where
// FreqResponse leaves a point unverified, the result is returned in full
// with its ErrAccuracyUnverified.
func (sys *System) Bode(omega []float64, nPoints int) (*BodeResult, error) {
	resp, err := sys.freqResponseOnGrid("Bode", omega, nPoints)
	if resp == nil {
		return nil, err
	}

	return bodeResultFromResponse(resp.Omega, resp.Data, resp.P, resp.M,
		copyStringSlice(sys.InputName),
		copyStringSlice(sys.OutputName),
	), err
}

// EvalFr evaluates the response at the complex point s (z for discrete
// models), as given. At a pole it follows the FreqResponse contract, as it
// does on an internal-delay model at any s, with |Δ_k| = e^{−Re(s)τ_k} in
// δ: a value it does not certify comes with ErrAccuracyUnverified. For
// continuous models EvalFr(jω) is bit-identical to FreqResponse at ω. A
// discrete FreqResponse evaluates on the unit circle. EvalFr generally
// receives a rounded z for e^{jωDt}, so agreement depends on the
// conditioning of G at z. If a point off DC inside the DC rounding disk
// makes the explicit state pencil exactly singular, EvalFr can return
// channel limits with ErrAccuracyUnverified. A pole gives an infinite
// response and a removable singularity keeps its finite limit.
//
// I/O delay factors are exact as in FreqResponse, including e^{−Re(s)τ}.
// Where an I/O delay amplifies a response below the normal range, a
// small exact solve can postpone rounding until after multiplication.
// At z = 0, an exact pole of z^{−k}, each delayed entry is Inf with a nil
// error. Any other non-finite factor, including at an infinite s, returns
// ErrOverflow.
func (sys *System) EvalFr(s complex128) ([][]complex128, error) {
	e, err := validFrequencyEvaluator(sys, "EvalFr")
	if err != nil {
		return nil, err
	}
	return e.eval(s)
}

type frequencyEvaluator struct {
	sys *System
	n   int
	m   int
	p   int
}

// validFrequencyEvaluator rejects hand-built systems whose exported fields
// disagree in shape, which the kernels index unchecked, and non-finite
// models, whose response would be NaN.
func validFrequencyEvaluator(sys *System, op string) (frequencyEvaluator, error) {
	if err := requireFiniteSystem(op, sys); err != nil {
		return frequencyEvaluator{}, err
	}
	return newFrequencyEvaluator(sys), nil
}

func newFrequencyEvaluator(sys *System) frequencyEvaluator {
	n, m, p := sys.Dims()
	return frequencyEvaluator{sys: sys, n: n, m: m, p: p}
}

// freqResponseOnGrid evaluates sys at omega, or at DefaultFrequencyGrid(nPoints)
// when omega is nil, for the plotting operation op. A response FreqResponse
// leaves unverified comes with its error; any other error with nil.
func (sys *System) freqResponseOnGrid(op string, omega []float64, nPoints int) (*FreqResponseMatrix, error) {
	if omega == nil {
		if err := requireSystem(op, sys); err != nil {
			return nil, err
		}
		var err error
		omega, err = sys.DefaultFrequencyGrid(nPoints)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", op, err)
		}
	}
	if len(omega) == 0 {
		return nil, fmt.Errorf("%s: empty frequency vector: %w", op, ErrInvalidArgument)
	}
	resp, err := sys.FreqResponse(omega)
	if err != nil {
		return unverifiedResponse(resp, fmt.Errorf("%s: %w", op, err))
	}
	return resp, nil
}

// unverifiedResponse keeps resp with err when err is ErrAccuracyUnverified,
// and drops it for any other error.
func unverifiedResponse[T any](resp *T, err error) (*T, error) {
	if resp == nil || !errors.Is(err, ErrAccuracyUnverified) {
		return nil, err
	}
	return resp, err
}

func (e frequencyEvaluator) response(ctx context.Context, omega []float64) (*FreqResponseMatrix, error) {
	if e.sys.HasInternalDelay() {
		return e.lftResponse(ctx, omega, false)
	}

	data := make([]complex128, len(omega)*e.p*e.m)
	if e.sys.IsDescriptor() {
		unverified, first, err := e.descriptorSweepInto(ctx, omega, data)
		if err != nil {
			return nil, err
		}
		at, warning, err := applyIODelayPhase(ctx, e.sys, omega, data, e.p, e.m, true)
		if err != nil {
			return nil, err
		}
		if warning != nil && at < first {
			unverified = sweepPointErr(omega[at], warning)
		}
		return e.matrix(data, omega), unverified
	}
	if err := e.sweepInto(ctx, omega, data, e.pointSolver(len(omega))); err != nil {
		if errors.Is(err, ErrAccuracyUnverified) {
			return e.matrix(data, omega), err
		}
		return nil, err
	}
	return e.matrix(data, omega), nil
}

// responsePointwise evaluates each frequency exactly as response would for
// a one-element sweep: balanced dense solve, the pole limit where it is
// singular, then the I/O delay phase.
func (e frequencyEvaluator) responsePointwise(omega []float64) (*FreqResponseMatrix, error) {
	if e.sys.HasInternalDelay() {
		return e.lftResponse(context.Background(), omega, true)
	}
	if e.sys.IsDescriptor() {
		// This path already evaluates one frequency at a time with
		// batch-size-independent arithmetic.
		return e.response(context.Background(), omega)
	}

	data := make([]complex128, len(omega)*e.p*e.m)
	if err := e.sweepInto(context.Background(), omega, data, e.pointSolver(1)); err != nil {
		if errors.Is(err, ErrAccuracyUnverified) {
			return e.matrix(data, omega), err
		}
		return nil, err
	}
	return e.matrix(data, omega), nil
}

// frequencyPointSolver evaluates the delay-free explicit response at one
// complex frequency, failing when the frequency is numerically a pole.
type frequencyPointSolver interface {
	evalInto(pt frequencyPoint, dst []complex128) error
}

// sweepInto evaluates each frequency with solver (sweepPoint). A point
// left unverified (ErrAccuracyUnverified) keeps its estimate and the sweep
// goes on: it returns the first such error, naming its ω, once every point
// is filled, and any other error at once.
func (e frequencyEvaluator) sweepInto(ctx context.Context, omega []float64, data []complex128, solver frequencyPointSolver) error {
	pm := e.p * e.m
	sp := e.sweepPoint(solver)
	var unverified error
	for k, w := range omega {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := sp.into(w, data[k*pm:(k+1)*pm]); err != nil {
			if !errors.Is(err, ErrAccuracyUnverified) {
				return err
			}
			if unverified == nil {
				unverified = err
			}
		}
	}
	return unverified
}

// sweepPoint is FreqResponse's evaluation of one frequency of a model
// without internal delays: DCGain's route at DC (dcResponseInto), else eval
// with the pole limit where the pencil is singular, then the I/O delay
// phase.
type sweepPoint struct {
	e     frequencyEvaluator
	eval  func(frequencyPoint, []complex128) error
	delay *mat.Dense
}

func (e frequencyEvaluator) sweepPoint(solver frequencyPointSolver) sweepPoint {
	return sweepPoint{e: e, eval: e.withinTerms(solver), delay: effectiveIODelayMatrix(e.sys, e.p, e.m, true)}
}

// into sets dst to the response at w. An unverified point keeps its
// estimate in dst and returns its error naming ω; an I/O delay overflow
// supersedes it.
func (s sweepPoint) into(w float64, dst []complex128) error {
	pt := s.e.pointAt(w)
	if done, err := dcResponseInto(s.e.sys, pt, dst); done {
		return sweepPointErr(w, err)
	}
	err := s.eval(pt, dst)
	if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		return atFrequency(w, err)
	}
	if s.delay != nil {
		warning, derr := applyIODelayMatrixChecked(s.e.sys, pt, dst, s.e.p, s.e.m, s.delay)
		if derr != nil {
			return atFrequency(w, derr)
		}
		if err == nil {
			err = warning
		}
	}
	return sweepPointErr(w, err)
}

func sweepPointErr(w float64, err error) error {
	if errors.Is(err, ErrAccuracyUnverified) {
		return fmt.Errorf("at ω = %g: %w", w, err)
	}
	return atFrequency(w, err)
}

func (e frequencyEvaluator) eval(s complex128) ([][]complex128, error) {
	if e.sys.HasInternalDelay() {
		return e.lftEval(s)
	}
	return e.evalPoint(pointAt(s), true)
}

// evalPoint evaluates one frequency point. At a pole of the model it
// returns the pole limit (see FreqResponse), or with poleLimit false the
// solver's ErrSingularTransform.
func (e frequencyEvaluator) evalPoint(pt frequencyPoint, poleLimit bool) ([][]complex128, error) {
	data := make([]complex128, e.p*e.m)
	if poleLimit && !e.sys.HasInternalDelay() && !e.sys.IsDescriptor() {
		if done, err := dcResponseInto(e.sys, pt, data); done {
			if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
				return nil, err
			}
			return complexFlatToGrid(data, e.p, e.m), err
		}
		err := e.withinTerms(e.pointSolver(1))(pt, data)
		if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			if errors.Is(err, errStateUnderflow) || errors.Is(err, errPoleUnresolved) {
				err = fmt.Errorf("at s = %v: %w", pt.value(), err)
			}
			return nil, err
		}
		return e.delayedPoint(pt, data, err, true)
	}
	var unverified error
	descriptor := poleLimit && e.sys.IsDescriptor() && !e.sys.HasInternalDelay()
	switch {
	case !poleLimit:
		if err := e.pointEval()(pt, data); err != nil {
			return nil, err
		}
	default:
		var err error
		if descriptor {
			var dp descriptorPoint
			err = dp.into(e, pt, data)
		} else {
			err = evalWithPoleLimit(e.pointEval(), e.sys, pt, data)
		}
		if errors.Is(err, ErrAccuracyUnverified) {
			unverified, err = err, nil
		}
		if err != nil {
			if errors.Is(err, errStateUnderflow) || errors.Is(err, errPoleUnresolved) {
				err = fmt.Errorf("at s = %v: %w", pt.value(), err)
			}
			return nil, err
		}
	}
	return e.delayedPoint(pt, data, unverified, descriptor)
}

// pointEval returns a single-point evaluator of the response without I/O
// delays; it fails at a pole.
func (e frequencyEvaluator) pointEval() func(frequencyPoint, []complex128) error {
	if !e.sys.HasInternalDelay() {
		return e.pointSolver(1).evalInto
	}
	N := e.sys.internalDelayCount()
	ws := newLFTWorkspace(e.sys, e.n, N, e.p, e.m)
	return func(pt frequencyPoint, dst []complex128) error {
		if err := evalFrLFTInto(ws, e.sys, pt, N, e.p, e.m); err != nil {
			return err
		}
		copy(dst, ws.g[:e.p*e.m])
		return nil
	}
}

// withinTerms returns the point evaluation of the sweep with solver:
// evalWithinTerms for an explicit model without internal delays, else
// evalWithPoleLimit.
func (e frequencyEvaluator) withinTerms(solver frequencyPointSolver) func(frequencyPoint, []complex128) error {
	if ts, ok := solver.(termsSolver); ok && !e.sys.HasInternalDelay() && !e.sys.IsDescriptor() {
		return func(pt frequencyPoint, dst []complex128) error {
			return evalWithinTerms(ts, e.sys, pt, dst)
		}
	}
	return func(pt frequencyPoint, dst []complex128) error {
		return evalWithPoleLimit(solver.evalInto, e.sys, pt, dst)
	}
}

func (e frequencyEvaluator) pointAt(w float64) frequencyPoint {
	return newTimeDomain(e.sys.Dt).frequencyPoint(w)
}

// pointSolver picks the delay-free solver for an nw-point sweep. Both solve
// the balanced realization with componentwise-stable arithmetic; the
// Hessenberg sweep pays an O(n³) reduction once to make each point O(n²m)
// and handles only explicit models. The dense solver of a delay-free model
// takes the double-double response where its refinement stalls.
// FreqResponsePointwise and EvalFr use the nw=1 choice so single points stay
// bit-identical across entry points.
func (e frequencyEvaluator) pointSolver(nw int) frequencyPointSolver {
	if e.sys.IsDescriptor() || e.useDenseSweep(nw) {
		bd := newBalancedDense(e.sys, e.n, e.m, e.p)
		if e.sys.internalDelayCount() == 0 {
			bd.sys = e.sys
		}
		return bd
	}
	return newHessenbergSweep(e.sys, e.n, e.m, e.p)
}

// useDenseSweep reports whether per-point GEPP (n³/3 per point) beats the
// refined Hessenberg sweep for an nw-point grid. In dense points, the sweep
// costs a setup sigma = s0 + s1/n for the O(n³) reduction plus
// rho = kappa·c/n + rho0 per point with c = 8m+8 (O(n²m) solves, products
// with Q, one refinement step), so dense is kept while sigma/nw + rho >= 1.
// The constants depend on Gonum's kernels (backend_asm.go, backend_noasm.go):
// pure Go has a large setup and rho near c/n, so n <= 0.9c stays dense;
// amd64 assembly switches for n > 0.6c, after 3-6 points once n >= c.
// When A is already upper Hessenberg,
// GEPP skips the zero multipliers, costs O(n²) per point like the sweep, and
// needs no orthogonal reduction or refinement.
func (e frequencyEvaluator) useDenseSweep(nw int) bool {
	c := 8*max(e.m, 1) + 8
	excess := (20-sweepPointFloor20)*e.n - sweepPoint20*c
	return excess <= 0 || nw <= (sweepSetup20*e.n+sweepSetupFixed20)/excess || isUpperHessenberg(e.sys.A)
}

func isUpperHessenberg(a *mat.Dense) bool {
	raw := a.RawMatrix()
	for i := 2; i < raw.Rows; i++ {
		for _, v := range raw.Data[i*raw.Stride : i*raw.Stride+i-1] {
			if v != 0 {
				return false
			}
		}
	}
	return true
}

// descriptorSweepInto evaluates each frequency of a delay-free descriptor
// model by descriptorPoint. A point left unverified keeps its value and
// the sweep goes on; it returns as unverified, naming the first such ω, at
// index first (len(omega) for none), once every point is filled. Any other
// error is err, at once.
func (e frequencyEvaluator) descriptorSweepInto(ctx context.Context, omega []float64, dst []complex128) (unverified error, first int, err error) {
	pm := e.p * e.m
	first = len(omega)
	var dp descriptorPoint
	for k, w := range omega {
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		derr := dp.into(e, e.pointAt(w), dst[k*pm:(k+1)*pm])
		switch {
		case derr == nil:
		case !errors.Is(derr, ErrAccuracyUnverified):
			return nil, 0, atFrequency(w, derr)
		case unverified == nil:
			unverified, first = sweepPointErr(w, derr), k
		}
	}
	return unverified, first, nil
}

// descriptorPoint evaluates a delay-free descriptor model at one point: at
// DC by descriptorDCInto, elsewhere by the closed-pencil certificate at
// N = 0 (closedLFT.pointInto). Its solvers are built on first use and kept
// across the points of a sweep.
type descriptorPoint struct {
	eval func(frequencyPoint, []complex128) error
	cl   *closedLFT
}

func (dp *descriptorPoint) into(e frequencyEvaluator, pt frequencyPoint, dst []complex128) error {
	if e.m == 0 || e.p == 0 {
		return nil
	}
	if pt.value() == dcPoint(e.sys) {
		if dp.eval == nil {
			dp.eval = e.pointSolver(1).evalInto
		}
		_, err := e.descriptorDCInto(dp.eval, pt, dst)
		return err
	}
	if dp.cl == nil {
		dp.cl = newClosedLFT(e.sys)
	}
	_, err := dp.cl.pointInto(pt, dst)
	if err == errOffDCSingular {
		return offDCPoleLimit(dp.cl.valueAt, e.sys, pt, dst)
	}
	if err == errDescriptorUnverified && dp.cl.exactTinyResponse(pt, dst) {
		return nil
	}
	if err == nil && dp.cl.belowRange(pt, dst) {
		return errBelowNormalRange
	}
	return err
}

// descriptorDCInto sets dst to the response of a delay-free descriptor
// model at its DC point (s = 0, or z = 1): DCGain's gain where DCGain
// returns nil; otherwise the pole-limit evaluation, nil where the DC pencil
// is exactly singular (a pole at DC, descriptorDCPencilSingular) and with
// ErrAccuracyUnverified elsewhere, or its error where it has no value. done
// is false off DC and for a model without inputs or outputs.
func (e frequencyEvaluator) descriptorDCInto(eval func(frequencyPoint, []complex128) error, pt frequencyPoint, dst []complex128) (done bool, err error) {
	if e.m == 0 || e.p == 0 || pt.value() != dcPoint(e.sys) {
		return false, nil
	}
	g, gerr := e.sys.DCGain()
	if gerr == nil {
		raw := g.RawMatrix()
		for i := range e.p {
			for j := range e.m {
				dst[i*e.m+j] = complex(raw.Data[i*raw.Stride+j], 0)
			}
		}
		return true, nil
	}
	if err := evalWithPoleLimit(eval, e.sys, pt, dst); err != nil || descriptorDCPencilSingular(e.sys) {
		return true, err
	}
	return true, fmt.Errorf("at DC, where %v: %w", gerr, ErrAccuracyUnverified)
}

// atFrequency names ω in an unverified state underflow (errStateUnderflow)
// or pole (errPoleUnresolved), which fails the whole sweep.
func atFrequency(w float64, err error) error {
	if errors.Is(err, errStateUnderflow) || errors.Is(err, errPoleUnresolved) {
		return fmt.Errorf("at ω = %g: %w", w, err)
	}
	return err
}

func (e frequencyEvaluator) matrix(data []complex128, omega []float64) *FreqResponseMatrix {
	return newFreqResponseMatrix(data, omega, e.p, e.m, e.sys.InputName, e.sys.OutputName)
}

// DefaultFrequencyGrid returns the frequency grid (rad per time unit) that
// Bode, Sigma and Nichols evaluate on when omega is nil, without evaluating
// the response. nPoints <= 0 selects 200 points. The points are
// log-spaced from one decade below the smallest to one decade above the
// largest natural frequency among the poles, zeros and delay corners 1/τ of
// sys; poles and zeros at s=0, z=1 or z=0 carry no feature, and without
// features the range is [0.01, 100]. For discrete models the grid ends exactly
// at the Nyquist frequency π/Dt and starts at least two decades below it. A
// single point (nPoints == 1) is the lower end of the range. Each call returns
// a fresh slice.
//
// MATLAB has no standalone equivalent; the grid plays the role of the wout
// output of [mag,phase,wout] = bode(sys), whose range likewise follows the
// system dynamics and stops at the Nyquist frequency; see
// https://www.mathworks.com/help/control/ref/dynamicsystem.bode.html.
func (sys *System) DefaultFrequencyGrid(nPoints int) ([]float64, error) {
	if err := requireFiniteSystem("DefaultFrequencyGrid", sys); err != nil {
		return nil, err
	}
	if nPoints <= 0 {
		nPoints = 200
	}
	poles, err := sys.storedPencilPoles()
	if err != nil {
		return nil, err
	}
	zeros, err := sys.zerosValue()
	if err != nil {
		return nil, err
	}
	roots := make([]complex128, 0, len(poles)+len(zeros))
	roots = append(append(roots, poles...), zeros...)
	wMin, wMax := autoFreqRange(sys, roots, systemDelays(sys))
	omega := logspace(math.Log10(wMin), math.Log10(wMax), nPoints)
	if nPoints > 1 {
		omega[nPoints-1] = wMax
	}
	return omega, nil
}

// autoFreqRange spans one decade below and above the natural frequencies of
// roots and the corners 1/τ of delays (seconds). Roots at s=0, z=1 and z=0
// (a pure delay) carry no feature. Without features the range is [0.01, 100].
// Discrete ranges end at π/Dt and start at least two decades below it.
func autoFreqRange(sys *System, roots []complex128, delays []float64) (wMin, wMax float64) {
	td := newTimeDomain(sys.Dt)
	lo, hi := math.Inf(1), 0.0
	add := func(wn float64) {
		if wn > 0 && !math.IsInf(wn, 0) {
			lo = min(lo, wn)
			hi = max(hi, wn)
		}
	}
	for _, r := range roots {
		add(td.naturalFrequency(r))
	}
	for _, tau := range delays {
		if tau > 0 {
			add(1 / tau)
		}
	}
	wMin, wMax = 0.01, 100.0
	if hi > 0 {
		wMin, wMax = lo/10, hi*10
	}
	if sys.IsDiscrete() && sys.Dt > 0 {
		wMax = math.Pi / sys.Dt
		wMin = min(wMin, wMax/100)
	}
	return wMin, wMax
}

// systemDelays lists the total I/O delay of each channel and each internal
// delay of sys, in seconds.
func systemDelays(sys *System) []float64 {
	scale := 1.0
	if sys.IsDiscrete() && sys.Dt > 0 {
		scale = sys.Dt
	}
	_, m, p := sys.Dims()
	var taus []float64
	for i := range p {
		for j := range m {
			taus = append(taus, ioDelayTotal(sys, i, j)*scale)
		}
	}
	if sys.LFT != nil {
		for _, tau := range sys.LFT.Tau {
			taus = append(taus, tau*scale)
		}
	}
	return taus
}

func logspace(start, stop float64, n int) []float64 {
	if n == 1 {
		return []float64{math.Pow(10, start)}
	}
	out := make([]float64, n)
	step := (stop - start) / float64(n-1)
	for i := range out {
		out[i] = math.Pow(10, start+float64(i)*step)
	}
	return out
}

func ioDelayTotal(sys *System, i, j int) float64 {
	return ioDelaySum(sys, i, j).hi
}

// applyIODelayPhase applies the delays to the entire sweep and records
// the first unverified product. A nonfinite factor fails the sweep.
func applyIODelayPhase(ctx context.Context, sys *System, omega []float64, data []complex128, p, m int, includeDelayMatrix bool) (first int, unverified, err error) {
	first = len(omega)
	delay := effectiveIODelayMatrix(sys, p, m, includeDelayMatrix)
	if delay == nil {
		return first, nil, nil
	}
	pm := p * m
	td := newTimeDomain(sys.Dt)
	for k, w := range omega {
		if err := ctx.Err(); err != nil {
			return 0, nil, err
		}
		warning, err := applyIODelayMatrixChecked(sys, td.frequencyPoint(w), data[k*pm:(k+1)*pm], p, m, delay)
		if err != nil {
			return 0, nil, atFrequency(w, err)
		}
		if warning != nil && unverified == nil {
			first, unverified = k, warning
		}
	}
	return first, unverified, nil
}

// dcResponseInto sets dst to the response at the DC point of an explicit
// sys without internal delays (s = 0, or z = 1 discrete), where every
// delay factor is exactly 1: DCGain's gain where DCGain returns nil, and
// DCGain's value and error where it is unverified and pI + qA is exactly
// singular there (for n > exactDetMaxOrder on a small diagonal block,
// blockSingularAt); any other DCGain error is returned. done is false off
// DC, for a model without inputs or outputs, for descriptor and
// internal-delay models, and where DCGain is unverified at a pencil not
// shown exactly singular: there FreqResponse runs its own chain
// (evalWithinTerms).
func dcResponseInto(sys *System, pt frequencyPoint, dst []complex128) (done bool, err error) {
	_, m, p := sys.Dims()
	if m == 0 || p == 0 || sys.internalDelayCount() > 0 || sys.IsDescriptor() || pt.value() != dcPoint(sys) {
		return false, nil
	}
	g, err := sys.DCGain()
	if errors.Is(err, ErrAccuracyUnverified) && !dcPencilSingular(sys, pt) {
		return false, nil
	}
	if g == nil {
		for i := range dst {
			dst[i] = complex(math.NaN(), math.NaN())
		}
		return true, err
	}
	raw := g.RawMatrix()
	for i := range p {
		for j := range m {
			dst[i*m+j] = complex(raw.Data[i*raw.Stride+j], 0)
		}
	}
	return true, err
}

// dcPencilSingular reports whether pI + qA of the explicit sys is exactly
// singular at the DC point pt.
func dcPencilSingular(sys *System, pt frequencyPoint) bool {
	n, _, _ := sys.Dims()
	if n > exactDetMaxOrder {
		return blockSingularAt(sys, pt)
	}
	_, _, ok := exactResponseOf(sys, pt)
	return !ok
}

func applyIODelayChecked(sys *System, pt frequencyPoint, data []complex128, p, m int) (warning, err error) {
	delay := effectiveIODelayMatrix(sys, p, m, true)
	if delay == nil {
		return nil, nil
	}
	return applyIODelayMatrixChecked(sys, pt, data, p, m, delay)
}

func applyIODelayAtS(sys *System, pt frequencyPoint, data []complex128, p, m int, includeDelayMatrix bool) error {
	delay := effectiveIODelayMatrix(sys, p, m, includeDelayMatrix)
	if delay == nil {
		return nil
	}
	return applyIODelayMatrixAtS(sys, pt, data, p, m, delay)
}

// applyIODelayMatrixAtS multiplies each entry of data by its channel's I/O
// delay factor at pt for the stored delays exactly: delayFactorSum of the
// unrounded total ioDelaySum (continuous), sampleDelayFactor (discrete).
// delay is effectiveIODelayMatrix(sys, p, m, true); its zero entries are
// skipped. At z = 0, an exact pole of z^{−k}, a delayed entry is Inf. Any
// other non-finite factor, where sτ or e^{−Re(s)τ} overflows or ω is
// infinite, returns ErrOverflow. An infinite entry, a pole of the
// delay-free response, stays infinite where the factor underflowed to 0.
func applyIODelayMatrixAtS(sys *System, pt frequencyPoint, data []complex128, p, m int, delay *mat.Dense) error {
	_, err := applyIODelayMatrixChecked(sys, pt, data, p, m, delay)
	return err
}

var (
	errDelayProductOverflow = fmt.Errorf("I/O delay product overflow: %w", ErrAccuracyUnverified)
	errDelayFactorTiny      = fmt.Errorf("I/O delay factor below float64's normal range: %w", ErrAccuracyUnverified)
)

// A warning keeps every entry, including a product that overflows
// despite both operands being finite. A nonfinite factor is a hard error.
func applyIODelayMatrixChecked(sys *System, pt frequencyPoint, data []complex128, p, m int, delay *mat.Dense) (warning, err error) {
	s := pt.value()
	dRaw := delay.RawMatrix()
	var lastK float64
	var lastF complex128
	for i := range p {
		for j := range m {
			tau := dRaw.Data[i*dRaw.Stride+j]
			if tau == 0 {
				continue
			}
			var f complex128
			switch {
			case !sys.IsContinuous() && pt.p == 0 && math.Round(tau) >= 1:
				data[i*m+j] = cmplx.Inf()
				continue
			case sys.IsContinuous():
				f = delayFactorSum(s, ioDelaySum(sys, i, j))
			case tau == lastK:
				f = lastF
			default:
				f = pt.sampleDelayFactor(tau)
				lastK, lastF = tau, f
			}
			if cmplx.IsInf(f) || cmplx.IsNaN(f) {
				return nil, fmt.Errorf("I/O delay factor at s = %v for delay %g is %v: %w", s, tau, f, ErrOverflow)
			}
			x := data[i*m+j]
			v := delayedEntry(x, f)
			switch {
			case !finiteComplex(v):
				if finiteComplex(x) {
					warning = errDelayProductOverflow
				} else if cmplx.IsInf(x) && !cmplx.IsInf(v) {
					v = cmplx.Inf()
				}
			case x != 0 && subnormalModulus(f):
				v = tinyFactorProduct(sys, pt, i, j, x, v)
				if warning == nil {
					warning = errDelayFactorTiny
				}
			case x != 0 && subnormalModulus(v) && warning == nil:
				warning = errBelowNormalRange
			}
			data[i*m+j] = v
		}
	}
	return warning, nil
}

// delayedEntry is x·f, with the products fused as the arm64 compiler fuses
// x *= f where f is a call result, so a factor bitwise equal to the
// rounded-argument one leaves the entry bitwise unchanged; compiled in
// place the fusion depends on the surrounding code.
func delayedEntry(x, f complex128) complex128 {
	if !hasFMA {
		return x * f
	}
	a, b, c, d := real(x), imag(x), real(f), imag(f)
	return complex(math.FMA(-b, d, float64(a*c)), math.FMA(a, d, float64(b*c)))
}

func fillComplexPencil(dst []complex128, a []float64, aStride int, e []float64, eStride int, s complex128, n int) {
	for i := range n {
		row := i * n
		aRow := i * aStride
		if e == nil {
			for j := range n {
				dst[row+j] = -complex(a[aRow+j], 0)
			}
			dst[row+i] += s
			continue
		}
		eRow := i * eStride
		for j := range n {
			dst[row+j] = s*complex(e[eRow+j], 0) - complex(a[aRow+j], 0)
		}
	}
}

func copyRealMatrixToComplex(dst []complex128, src []float64, stride, rows, cols int) {
	if src == nil {
		clear(dst[:rows*cols])
		return
	}
	for i := range rows {
		for j := range cols {
			dst[i*cols+j] = complex(src[i*stride+j], 0)
		}
	}
}

func cSolveInPlace(a, b []complex128, n, nrhs int) error {
	_, err := cSolveGrowthInPlace(a, b, n, nrhs)
	return err
}

// cSolveGrowthInPlace is cSolveInPlace that also returns the ratio of the
// largest entry of a to its smallest GEPP pivot.
func cSolveGrowthInPlace(a, b []complex128, n, nrhs int) (float64, error) {
	if n == 1 {
		if a[0] == 0 {
			return 0, fmt.Errorf("singular complex matrix: %w", ErrSingularTransform)
		}
		for j := range nrhs {
			b[j] /= a[0]
		}
		return 1, nil
	}

	maxAbs := 0.0
	for _, v := range a[:n*n] {
		if av := cmplx.Abs(v); av > maxAbs {
			maxAbs = av
		}
	}
	tol := float64(n) * maxAbs * eps()
	if tol == 0 {
		tol = 1e-15
	}

	minPivot := math.Inf(1)
	for k := range n {
		pivot := k
		best := cmplx.Abs(a[k*n+k])
		for i := k + 1; i < n; i++ {
			if candidate := cmplx.Abs(a[i*n+k]); candidate > best {
				best = candidate
				pivot = i
			}
		}
		if best < tol {
			return 0, fmt.Errorf("singular complex matrix: %w", ErrSingularTransform)
		}
		minPivot = min(minPivot, best)
		if pivot != k {
			for j := range n {
				a[k*n+j], a[pivot*n+j] = a[pivot*n+j], a[k*n+j]
			}
			for j := range nrhs {
				b[k*nrhs+j], b[pivot*nrhs+j] = b[pivot*nrhs+j], b[k*nrhs+j]
			}
		}

		akk := a[k*n+k]
		for i := k + 1; i < n; i++ {
			factor := a[i*n+k] / akk
			a[i*n+k] = factor
			for j := k + 1; j < n; j++ {
				a[i*n+j] -= factor * a[k*n+j]
			}
		}
	}

	for i := 1; i < n; i++ {
		for k := 0; k < i; k++ {
			factor := a[i*n+k]
			for j := range nrhs {
				b[i*nrhs+j] -= factor * b[k*nrhs+j]
			}
		}
	}
	for i := n - 1; i >= 0; i-- {
		for k := i + 1; k < n; k++ {
			factor := a[i*n+k]
			for j := range nrhs {
				b[i*nrhs+j] -= factor * b[k*nrhs+j]
			}
		}
		diag := a[i*n+i]
		for j := range nrhs {
			b[i*nrhs+j] /= diag
		}
	}
	return maxAbs / minPivot, nil
}

// complexFlatToGrid returns the rows of the row-major p×m data, aliasing it.
func complexFlatToGrid(data []complex128, p, m int) [][]complex128 {
	result := make([][]complex128, p)
	for i := range p {
		result[i] = data[i*m : (i+1)*m : (i+1)*m]
	}
	return result
}

type lftWorkspace struct {
	bd    *balancedDense
	h     []complex128 // (p+N)×(m+N) [H11 H12; H21 H22]
	delta []complex128
	lhs   []complex128 // I - H22·Δ
	x     []complex128 // N×m
	g     []complex128

	absorbed    *balancedDense // discrete delays as states, built on first use
	absorbedErr error
	closed      []complex128         // closedLoopInto's result, allocated on first use
	frozen      []complex128         // evalFrLFTFrozenInto's buffers, allocated on first use
	frozenPiv   []int                // frozenRefine's pivots, allocated on first use
	frozenLoop  []compensatedComplex // frozenResidual's loop sums
	hOK         bool                 // h holds H at the last evalFrLFTInto point
}

// newLFTWorkspace balances the augmented plant [|A|+|E| B B2; C C2 ·] so
// the delay channels are solved on the same well-scaled realization as the
// I/O channels.
func newLFTWorkspace(sys *System, n, N, p, m int) *lftWorkspace {
	br := newRealizationCopy(sys, n, m, p)
	lft := sys.LFT
	mN, pN := m+N, p+N
	b := make([]float64, n*mN)
	c := make([]float64, pN*n)
	for i := range n {
		copy(b[i*mN:i*mN+m], br.b[i*m:(i+1)*m])
	}
	copy(c, br.c)
	if n > 0 {
		b2 := lft.B2.RawMatrix()
		copyStrided(b[m:], mN, b2.Data, b2.Stride, n, N)
		c2 := lft.C2.RawMatrix()
		copyStrided(c[p*n:], n, c2.Data, c2.Stride, N, n)
	}
	d := make([]float64, pN*mN)
	for _, blk := range []struct {
		src  *mat.Dense
		r, c int
	}{{sys.D, 0, 0}, {lft.D12, 0, m}, {lft.D21, p, 0}, {lft.D22, p, m}} {
		if blk.src == nil || blk.src.IsEmpty() {
			continue
		}
		raw := blk.src.RawMatrix()
		copyStrided(d[blk.r*mN+blk.c:], mN, raw.Data, raw.Stride, raw.Rows, raw.Cols)
	}
	br.m, br.p, br.b, br.c, br.d, br.dStride = mN, pN, b, c, d, mN
	br.balance(nil)
	cs := make([]complex128, pN*mN+N+N*N+N*m+p*m)
	return &lftWorkspace{
		bd:    newBalancedDenseOf(br),
		h:     cs[: pN*mN : pN*mN],
		delta: cs[pN*mN : pN*mN+N : pN*mN+N],
		lhs:   cs[pN*mN+N : pN*mN+N+N*N : pN*mN+N+N*N],
		x:     cs[pN*mN+N+N*N : pN*mN+N+N*N+N*m : pN*mN+N+N*N+N*m],
		g:     cs[pN*mN+N+N*N+N*m:],
	}
}

// evalFrLFTInto sets ws.g to G = H11 + H12·Δ·(I - H22·Δ)⁻¹·H21, or, where H
// or I - H22·Δ is singular, to the frozen-delay closed loop at s. Where a
// discrete I - H22·Δ is ill-conditioned, or an entry of G cancels terms over
// lftCancelLimit times its size, it takes closedLoopInto's response.
func evalFrLFTInto(ws *lftWorkspace, sys *System, pt frequencyPoint, N, p, m int) error {
	s := pt.value()
	cont := sys.IsContinuous()
	for j, tau := range sys.LFT.Tau {
		if cont {
			ws.delta[j] = delayFactor(s, tau)
		} else {
			ws.delta[j] = pt.delayFactor(tau)
		}
	}
	h := ws.h
	ws.hOK = false
	if err := ws.bd.evalInto(pt, h); err != nil {
		return evalFrLFTFrozenInto(ws, pt, N, p, m)
	}
	ws.hOK = true
	mN := m + N
	var loopMax, rhsMax float64
	for i := range N {
		hRow := h[(p+i)*mN:]
		for j := range N {
			ws.lhs[i*N+j] = -hRow[m+j] * ws.delta[j]
			loopMax = max(loopMax, cabs1(hRow[m+j]))
		}
		ws.lhs[i*N+i] += 1
		copy(ws.x[i*m:(i+1)*m], hRow[:m])
		for _, v := range hRow[:m] {
			rhsMax = max(rhsMax, cabs1(v))
		}
	}
	if err := cSolveInPlace(ws.lhs, ws.x, N, m); err != nil {
		return evalFrLFTFrozenInto(ws, pt, N, p, m)
	}
	if !cont {
		xMax := 0.0
		for _, v := range ws.x {
			xMax = max(xMax, cabs1(v))
		}
		if xMax*(1+loopMax) > refineCondition*rhsMax {
			if bd := ws.absorbedSolver(sys); bd != nil {
				if err := bd.evalInto(pt, ws.g); err != nil {
					return evalFrLFTFrozenInto(ws, pt, N, p, m)
				}
				return nil
			}
		}
	}
	cancels := false
	for i := range p {
		hRow := h[i*mN:]
		for j := range m {
			v := hRow[j]
			terms := cabs1(v)
			for k := range N {
				t := hRow[m+k] * ws.delta[k] * ws.x[k*m+j]
				v += t
				terms += cabs1(t)
			}
			ws.g[i*m+j] = v
			cancels = cancels || terms > lftCancelLimit*cabs1(v)
		}
	}
	if cancels {
		ws.closedLoopInto(sys, pt, N, p, m)
	}
	return nil
}

// lftCancelLimit is the ratio of the magnitudes summed into an entry of the
// LFT to the entry above which the sum's rounding exceeds the closed loop's.
const lftCancelLimit = 16

// closedLoopInto replaces ws.g, the LFT of the open-loop H, with the
// closed-loop response at pt where that evaluates, else leaves it: the
// absorbed realization for discrete delays, the frozen-delay closed loop
// otherwise. Next to an open-loop pole that the delay loop moves, H is of
// order 1/d and the LFT cancels it to the closed-loop response, losing ε/d
// relative accuracy however accurately H is solved; the rounding of Δ
// alone, times H22, costs that much.
func (ws *lftWorkspace) closedLoopInto(sys *System, pt frequencyPoint, N, p, m int) {
	lft := ws.g
	if ws.closed == nil {
		ws.closed = make([]complex128, len(lft))
	}
	g := ws.closed
	if !sys.IsContinuous() {
		if bd := ws.absorbedSolver(sys); bd != nil && bd.evalInto(pt, g) == nil {
			copy(lft, g)
			return
		}
	}
	ws.g = g
	err := evalFrLFTFrozenInto(ws, pt, N, p, m)
	ws.g = lft
	if err == nil {
		copy(lft, g)
	}
}

// maxAbsorbedStates bounds the states of the absorbed realization, whose
// dense solve costs O(n³) per point.
const maxAbsorbedStates = 256

// absorbedSolver returns the solver of sys with its discrete internal delays
// absorbed as shift states, or nil when they cannot be or would need more
// than maxAbsorbedStates states. Near a lightly damped pole of the delay
// loop, I − H22·Δ is nearly singular, and near an open-loop pole that the
// loop moves, H is large; either way the rounding of H and of Δ = z^{-k},
// which no complex128 holds on the unit circle, costs about kε/d relative
// accuracy at distance d. The absorbed pencil holds the delays exactly and
// its solver refines to the exact response.
func (ws *lftWorkspace) absorbedSolver(sys *System) *balancedDense {
	if ws.absorbed == nil && ws.absorbedErr == nil {
		abs, err := absorbedDiscrete(sys)
		if err != nil {
			ws.absorbedErr = err
			return nil
		}
		n, m, p := abs.Dims()
		ws.absorbed = newBalancedDense(abs, n, m, p)
	}
	return ws.absorbed
}

// absorbedDiscrete returns sys with its discrete internal delays absorbed
// as shift states, or an error when that would need more than
// maxAbsorbedStates states.
func absorbedDiscrete(sys *System) (*System, error) {
	n, _, _ := sys.Dims()
	total := float64(n)
	for _, tau := range sys.LFT.Tau {
		total += math.Round(tau)
	}
	if !(total <= maxAbsorbedStates) {
		return nil, fmt.Errorf("%g absorbed states: %w", total, ErrInvalidArgument)
	}
	return absorbInternalDiscreteDelay(sys)
}

func cMulInto(dst, a, b []complex128, ar, ac, bc int) {
	for i := range ar {
		for j := range bc {
			var sum complex128
			for k := range ac {
				sum += a[i*ac+k] * b[k*bc+j]
			}
			dst[i*bc+j] = sum
		}
	}
}

// NicholsResult holds Nichols chart data: open-loop phase (degrees) vs magnitude (dB).
type NicholsResult struct {
	Omega      []float64
	magDB      []float64
	phase      []float64
	p, m       int
	InputName  []string
	OutputName []string
}

// MagDBAt returns the open-loop gain in dB from input to output at
// Omega[freq].
func (r *NicholsResult) MagDBAt(freq, output, input int) float64 {
	checkResponseIndex("NicholsResult.MagDBAt", freq, output, input, len(r.Omega), r.p, r.m)
	return newSampledScalarResponse(r.magDB, r.Omega, r.p, r.m).at(freq, output, input)
}

// PhaseAt returns the open-loop phase in degrees from input to output at
// Omega[freq], shifted so the first point lies in (-360, 0].
func (r *NicholsResult) PhaseAt(freq, output, input int) float64 {
	checkResponseIndex("NicholsResult.PhaseAt", freq, output, input, len(r.Omega), r.p, r.m)
	return newSampledScalarResponse(r.phase, r.Omega, r.p, r.m).at(freq, output, input)
}

// Nichols returns the open-loop gain (dB) and phase (deg) of sys at omega.
// A nil omega evaluates on DefaultFrequencyGrid(nPoints); a non-nil empty
// omega returns ErrInvalidArgument. The result owns a copy of omega. Where
// FreqResponse leaves a point unverified, the result is returned in full
// with its ErrAccuracyUnverified.
func (sys *System) Nichols(omega []float64, nPoints int) (*NicholsResult, error) {
	resp, err := sys.freqResponseOnGrid("Nichols", omega, nPoints)
	if resp == nil {
		return nil, err
	}
	bode := bodeResultFromResponse(resp.Omega, resp.Data, resp.P, resp.M,
		copyStringSlice(sys.InputName), copyStringSlice(sys.OutputName))

	phase := bode.phase
	p, m := bode.p, bode.m
	nw := len(bode.Omega)
	phaseResp := newSampledScalarResponse(phase, bode.Omega, p, m)

	for i := range p {
		for j := range m {
			base := phaseResp.at(0, i, j)
			shift := math.Ceil(base/360) * 360
			for k := range nw {
				phaseResp.set(k, i, j, phaseResp.at(k, i, j)-shift)
			}
		}
	}

	return &NicholsResult{
		Omega:      bode.Omega,
		magDB:      bode.magDB,
		phase:      phase,
		p:          p,
		m:          m,
		InputName:  bode.InputName,
		OutputName: bode.OutputName,
	}, err
}

// SigmaResult holds singular value frequency response data.
type SigmaResult struct {
	Omega      []float64
	sv         []float64
	nSV        int
	InputName  []string
	OutputName []string
}

// At returns the svIndex-th largest singular value at Omega[freq]. It panics
// if either index is out of range.
func (r *SigmaResult) At(freq, svIndex int) float64 {
	if freq < 0 || freq >= len(r.Omega) || svIndex < 0 || svIndex >= r.nSV {
		panic(fmt.Sprintf("controlsys: SigmaResult.At(%d, %d) index out of range [%d freqs, %d singular values]", freq, svIndex, len(r.Omega), r.nSV))
	}
	return r.sv[freq*r.nSV+svIndex]
}

// NSV returns the number of singular values per frequency, min(p, m).
func (r *SigmaResult) NSV() int {
	return r.nSV
}

// Sigma returns the singular values of the frequency response of sys at
// omega. A nil omega evaluates on DefaultFrequencyGrid(nPoints); a non-nil
// empty omega returns ErrInvalidArgument. A model with no inputs or no outputs
// has no singular values and returns ErrDimensionMismatch. The result owns a
// copy of omega. Where FreqResponse leaves a point unverified, the result is
// returned in full with its ErrAccuracyUnverified.
func (sys *System) Sigma(omega []float64, nPoints int) (*SigmaResult, error) {
	if err := requireFiniteSystem("Sigma", sys); err != nil {
		return nil, err
	}
	_, m, p := sys.Dims()
	nSV := min(p, m)
	if nSV == 0 {
		return nil, fmt.Errorf("Sigma: model is %d×%d, has no singular values: %w", p, m, ErrDimensionMismatch)
	}

	resp, unverified := sys.freqResponseOnGrid("Sigma", omega, nPoints)
	if resp == nil {
		return nil, unverified
	}

	data := resp.Data
	omega = resp.Omega

	nw := len(omega)
	response := newSampledComplexResponse(data, omega, p, m)
	allSV := make([]float64, nw*nSV)
	var ws *complexSVDWorkspace
	if p != 1 || m != 1 {
		ws = newComplexSVDWorkspace(p, m)
	}

	for k := range nw {
		if err := response.singularValues(allSV[k*nSV:(k+1)*nSV], ws, k); err != nil {
			return nil, fmt.Errorf("Sigma: %w", err)
		}
	}

	return &SigmaResult{Omega: omega, sv: allSV, nSV: nSV, InputName: copyStringSlice(sys.InputName), OutputName: copyStringSlice(sys.OutputName)}, unverified
}

func cInvertInto(dst, aug, src []complex128, n int) error {
	if n == 0 {
		return nil
	}
	if n == 1 {
		if src[0] == 0 {
			return fmt.Errorf("singular complex matrix: %w", ErrSingularTransform)
		}
		dst[0] = 1 / src[0]
		return nil
	}

	w := 2 * n
	for i := range n {
		row := i * w
		copy(aug[row:row+n], src[i*n:(i+1)*n])
		for j := n; j < w; j++ {
			aug[row+j] = 0
		}
		aug[row+n+i] = 1
	}

	maxAbs := 0.0
	for _, v := range src[:n*n] {
		if a := cmplx.Abs(v); a > maxAbs {
			maxAbs = a
		}
	}
	tol := float64(n) * maxAbs * eps()
	if tol == 0 {
		tol = 1e-15
	}

	for col := range n {
		pivot := -1
		best := 0.0
		for row := col; row < n; row++ {
			v := cmplx.Abs(aug[row*w+col])
			if v > best {
				best = v
				pivot = row
			}
		}
		if best < tol {
			return fmt.Errorf("singular complex matrix: %w", ErrSingularTransform)
		}
		if pivot != col {
			for j := range w {
				aug[col*w+j], aug[pivot*w+j] = aug[pivot*w+j], aug[col*w+j]
			}
		}
		inv := 1 / aug[col*w+col]
		for j := col; j < w; j++ {
			aug[col*w+j] *= inv
		}
		for row := range n {
			if row == col {
				continue
			}
			factor := aug[row*w+col]
			if factor == 0 {
				continue
			}
			for j := col; j < w; j++ {
				aug[row*w+j] -= factor * aug[col*w+j]
			}
		}
	}

	for i := range n {
		copy(dst[i*n:(i+1)*n], aug[i*w+n:i*w+w])
	}
	return nil
}
