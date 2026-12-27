package controlsys

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"runtime"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// TimeResponse is a sampled time response. T holds the sample times and Y
// one row per output channel and one column per sample. For Step and
// Impulse the rows are input-major: row input*p+output is the response of
// output to input, p the number of outputs.
type TimeResponse struct {
	T          []float64
	Y          *mat.Dense
	OutputName []string
}

type standardInputResponse uint8

const (
	stepResponse standardInputResponse = iota
	impulseResponse
)

// DampInfo describes one pole as MATLAB damp
// (https://www.mathworks.com/help/control/ref/dynamicsystem.damp.html). For a
// discrete pole z the values refer to s = ln(z)/Ts. Wn = |s|; Zeta =
// -cos(∠s), so a pole at the origin has Zeta = -1 and an unstable pole a
// negative Zeta; Tau = 1/(Wn·Zeta) = -1/Re(s) is negative for an unstable
// pole, +Inf for a pole on the stability boundary (no decay) and 0 for z = 0.
type DampInfo struct {
	Pole complex128
	Wn   float64
	Zeta float64
	Tau  float64
}

const (
	autoHorizonTimeConstants = 7.0
	// autoSimilarPoles is how far apart, relative to their size, poles s
	// still delay each other. Rounding alone parts eight equal ones by 2%.
	autoSimilarPoles       = 0.5
	autoMaxHorizon         = 1e4
	autoMaxSamples         = 100001
	autoMinDiscreteSamples = 10
	gridTol                = 1e-9
)

// timeForm is the explicit model a time response simulates.
type timeForm struct {
	*System
	x0 *mat.VecDense
	// reduced reports a singular E, whose algebraic states are gone.
	reduced bool
	// unverified is an ErrAccuracyUnverified of the reduction to this form.
	unverified error
}

// timeResponseForm returns sys without E for time-domain simulation, as
// MATLAB's step, impulse, initial and lsim do for dss models. Invertible E
// keeps the state coordinates, so x0 carries over unchanged. Singular E is
// reduced by properExplicitForm, whose state is the slow subsystem only;
// as in MATLAB, a nonzero x0 is then rejected with ErrDescriptorInitialState
// and the returned x0 is nil. A nonzero x0 moves the output share of Delay
// into OutputDelay.
func (sys *System) timeResponseForm(x0 *mat.VecDense) (timeForm, error) {
	n, _, _ := sys.Dims()
	if x0 != nil && x0.Len() != n {
		return timeForm{}, fmt.Errorf("x0 length %d != state dimension %d: %w", x0.Len(), n, ErrDimensionMismatch)
	}
	sys, err := sys.splitIODelayForInitialState(x0)
	if err != nil {
		return timeForm{}, err
	}
	if !sys.IsDescriptor() {
		return timeForm{System: sys, x0: x0}, nil
	}
	explicit, err := sys.foldExplicit("explicit form")
	if err == nil {
		if err := systemMatricesFinite(explicit, ErrOverflow); err != nil {
			return timeForm{}, fmt.Errorf("explicit form: %w", err)
		}
		return timeForm{System: explicit, x0: x0, unverified: illConditionedFold(sys)}, nil
	}
	if !errors.Is(err, ErrDescriptorSingular) {
		return timeForm{}, err
	}
	if bp := sys.recoveredPencil(); bp != nil {
		if out, err := bp.explicit(sys); out != nil {
			return timeForm{System: out, x0: x0, unverified: err}, nil
		}
	}
	if x0 != nil && !allZeroVec(x0) {
		return timeForm{}, fmt.Errorf("%w: %w", ErrDescriptorInitialState, ErrDescriptorSingular)
	}
	reduced, err := sys.properExplicitForm()
	if err != nil {
		return timeForm{}, err
	}
	form := timeForm{System: reduced, reduced: true}
	if sys.reductionUnverified() {
		form.unverified = fmt.Errorf("descriptor reduction: %w", ErrAccuracyUnverified)
	}
	return form, nil
}

// response is the result of op with samples Y and their error, or ErrOverflow
// when they exceed float64 range.
func (f timeForm) response(op string, t []float64, Y *mat.Dense, err error) (*TimeResponse, error) {
	if Y == nil {
		return nil, fmt.Errorf("%s: %w", op, err)
	}
	if !allFiniteDense(Y) {
		return nil, fmt.Errorf("%s: response exceeds float64 range: %w", op, ErrOverflow)
	}
	resp := &TimeResponse{T: t, Y: Y, OutputName: copyStringSlice(f.OutputName)}
	if err = cmp.Or(f.unverified, err); err != nil {
		return resp, fmt.Errorf("%s: %w", op, err)
	}
	return resp, nil
}

func allFiniteDense(m *mat.Dense) bool {
	r := m.RawMatrix()
	for i := range r.Rows {
		for _, v := range r.Data[i*r.Stride : i*r.Stride+r.Cols] {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return false
			}
		}
	}
	return true
}

// discretePoleLog is log z, also for a z whose modulus overflows.
func discretePoleLog(z complex128) complex128 {
	s := cmplx.Log(z)
	if math.IsInf(real(s), 1) {
		return cmplx.Log(z*0.5) + math.Ln2
	}
	return s
}

// autoTimeScales returns the automatic horizon of sys from its poles and
// delays, the largest pole modulus, and unstableTf, the horizon seven time
// constants of the fastest-growing pole, 0 when no pole grows.
func autoTimeScales(sys *System) (tFinal, maxWn, unstableTf float64, err error) {
	n, _, _ := sys.Dims()
	var poles []complex128
	if n > 0 {
		poles, err = sys.storedPencilPoles()
		if err != nil && (poles == nil || !errors.Is(err, ErrAccuracyUnverified)) {
			return 0, 0, 0, err
		}
	}
	rates := slices.Clone(poles)
	if sys.IsDiscrete() {
		for i, p := range poles {
			rates[i] = discretePoleLog(p) / complex(sys.Dt, 0)
		}
	}
	fastest := math.Inf(1)
	for _, s := range rates {
		wn := cmplx.Abs(s)
		if !isFinite(wn) || wn <= 1e-10 {
			continue
		}
		maxWn = math.Max(maxWn, wn)
		horizon := autoHorizonTimeConstants / wn
		if sigma := -real(s); sigma > 1e-10*wn {
			similar := 0
			for _, q := range rates {
				if cmplx.Abs(q-s) <= autoSimilarPoles*wn {
					similar++
				}
			}
			horizon = float64(similar) * autoHorizonTimeConstants / sigma
		} else if -sigma > 1e-10*wn {
			fastest = math.Min(fastest, autoHorizonTimeConstants/-sigma)
		}
		tFinal = math.Max(tFinal, horizon)
	}
	if tFinal == 0 {
		tFinal = 1
		if sys.IsDiscrete() {
			tFinal = 100 * sys.Dt
		}
	}
	span := responseDelaySpan(sys)
	bound := func(tf float64) float64 {
		tf = math.Min(tf+span, autoMaxHorizon)
		if sys.IsDiscrete() {
			minSamples := float64(max(autoMinDiscreteSamples, n+1))
			tf = math.Min(math.Max(tf, minSamples*sys.Dt), float64(autoMaxSamples-1)*sys.Dt)
		}
		return tf
	}
	if !math.IsInf(fastest, 1) {
		unstableTf = bound(fastest)
	}
	return bound(tFinal), maxWn, unstableTf, nil
}

func responseDelaySpan(sys *System) float64 {
	span := 0.0
	if total := newDelayTopology(sys).totalExternal(true); total != nil {
		span = mat.Max(total)
	}
	if sys.LFT != nil {
		for _, tau := range sys.LFT.Tau {
			span += tau
		}
	}
	if sys.IsDiscrete() {
		span *= sys.Dt
	}
	return span
}

func gridSampleCount(span, dt float64, inputs, outputs int) (int, error) {
	if !isFinite(span) || span < 0 || !isFinite(dt) || dt <= 0 {
		return 0, fmt.Errorf("time grid has span %g and step %g: %w", span, dt, ErrInvalidArgument)
	}
	steps, err := checkedGridCount(math.Floor(span/dt+gridTol), inputs, outputs)
	if err != nil {
		return 0, err
	}
	// Endpoint tolerance can admit an extra point just beyond MaxFloat64.
	if !isFinite(float64(steps-1) * dt) {
		steps--
	}
	return steps, nil
}

func checkedGridCount(intervals float64, inputs, outputs int) (int, error) {
	// T and Y must fit the heap address space (runtime/malloc.go) and
	// signed byte counts. This also keeps the sample indices exact.
	bits := 48
	if runtime.GOARCH == "wasm" {
		bits = 32
	} else if runtime.GOOS == "ios" && runtime.GOARCH == "arm64" {
		bits = 40
	}
	limit := int(min(uint64(math.MaxInt), (uint64(1)<<bits)-1) / 8)
	if !(intervals >= 0 && intervals < float64(limit)) {
		return 0, fmt.Errorf("time grid has %g intervals: %w", intervals, ErrDimensionMismatch)
	}
	steps := int(intervals) + 1
	if max(inputs, 1) > (limit/steps-1)/max(outputs, 1) {
		return 0, fmt.Errorf("time grid has %d inputs, %d outputs and %d samples: %w", inputs, outputs, steps, ErrDimensionMismatch)
	}
	return steps, nil
}

// validateTimeHorizon accepts a finite tFinal >= 0; 0 selects the automatic
// horizon.
func validateTimeHorizon(tFinal float64) error {
	if !isFinite(tFinal) || tFinal < 0 {
		return fmt.Errorf("final time %g must be finite and non-negative (0 = automatic): %w", tFinal, ErrInvalidArgument)
	}
	return nil
}

// requireTimeResponse validates the model and final time of the standard
// response op, which needs at least one input and one output.
func requireTimeResponse(op string, sys *System, tFinal float64) error {
	if err := requireFiniteSystem(op, sys); err != nil {
		return err
	}
	if err := validateTimeHorizon(tFinal); err != nil {
		return fmt.Errorf("%s: %w", op, err)
	}
	return requireInputsOutputs(op, sys)
}

func requireInputsOutputs(op string, sys *System) error {
	if _, m, p := sys.Dims(); m == 0 || p == 0 {
		return fmt.Errorf("%s: model has %d inputs and %d outputs, need at least one of each: %w", op, m, p, ErrDimensionMismatch)
	}
	return nil
}

// responseGrid returns the sample times of a response of the explicit sys and
// their spacing. tFinal = 0 selects the horizon from the poles and delays, or
// from the growing poles of an unstable model, so that its response shows the
// divergence without leaving float64 range. The poles of a model with
// internal delays are those of its zero-delay approximation, which can grow
// on a stable model, so IsStable decides.
func responseGrid(sys *System, tFinal float64) (t []float64, dt float64, err error) {
	_, m, p := sys.Dims()
	if tFinal == 0 || sys.IsContinuous() {
		tf, maxWn, unstableTf, err := autoTimeScales(sys)
		if err != nil {
			return nil, 0, err
		}
		if tFinal == 0 {
			tFinal = tf
			if unstableTf > 0 {
				stable := false
				if sys.HasInternalDelay() {
					if stable, err = sys.isStable(polesStoredPencil); err != nil {
						stable = true
					}
				}
				if !stable {
					tFinal = unstableTf
				}
			}
		}
		dt = tFinal / 100
		if maxWn > 0 {
			dt = math.Min(dt, 1/(20*maxWn))
		}
		dt = math.Max(dt, tFinal/(autoMaxSamples-1))
	}
	if sys.IsDiscrete() {
		steps, err := gridSampleCount(tFinal, sys.Dt, m, p)
		if err != nil {
			return nil, 0, err
		}
		return makeTimeVector(steps, sys.Dt), sys.Dt, nil
	}
	if !(dt > 0) {
		return nil, 0, fmt.Errorf("time grid has span %g and step %g: %w", tFinal, dt, ErrInvalidArgument)
	}
	steps, err := checkedGridCount(max(math.Ceil(tFinal/dt-gridTol), 1), m, p)
	if err != nil {
		return nil, 0, err
	}
	dt = tFinal / float64(steps-1)
	t = makeTimeVector(steps, dt)
	t[steps-1] = tFinal
	return t, dt, nil
}

func makeTimeVector(steps int, dt float64) []float64 {
	t := make([]float64, steps)
	for k := range t {
		t[k] = float64(k) * dt
	}
	return t
}

func (kind standardInputResponse) fill(row []float64) {
	if kind != stepResponse {
		row[0] = 1
		return
	}
	for sample := range row {
		row[sample] = 1
	}
}

// inputResponses simulates the discrete sim for the standard signal kind at
// each input, stacked by input.
func inputResponses(ctx context.Context, sim *System, steps int, kind standardInputResponse) (*mat.Dense, error) {
	_, m, p := sim.Dims()
	if m > 1 && !sim.HasDelay() {
		return batchedInputResponse(ctx, sim, steps, kind)
	}
	Y := mat.NewDense(p*m, steps, nil)
	for j := range m {
		u := mat.NewDense(m, steps, nil)
		kind.fill(u.RawRowView(j))
		resp, err := sim.simulate(ctx, u, nil, nil)
		if err != nil {
			return nil, fmt.Errorf("input %d: %w", j, err)
		}
		setBlock(Y, j*p, 0, resp.Y)
	}
	return Y, nil
}

func batchedInputResponse(ctx context.Context, sim *System, steps int, kind standardInputResponse) (*mat.Dense, error) {
	states, inputs, outputs := sim.Dims()
	Y := mat.NewDense(outputs*inputs, steps, nil)
	yRaw := Y.RawMatrix()
	dRaw := sim.D.RawMatrix()

	if states == 0 {
		for sample := range steps {
			if err := sampleContextErr(ctx, sample); err != nil {
				return nil, err
			}
			if kind == impulseResponse && sample > 0 {
				break
			}
			for input := range inputs {
				for output := range outputs {
					yRaw.Data[(input*outputs+output)*yRaw.Stride+sample] = dRaw.Data[output*dRaw.Stride+input]
				}
			}
		}
		return Y, nil
	}

	x := make([]float64, states*inputs)
	nextX := make([]float64, states*inputs)
	aRaw := sim.A.RawMatrix()
	bRaw := sim.B.RawMatrix()
	cRaw := sim.C.RawMatrix()

	for sample := range steps {
		if err := sampleContextErr(ctx, sample); err != nil {
			return nil, err
		}
		inputActive := kind == stepResponse || sample == 0
		for input := range inputs {
			xInput := x[input*states : (input+1)*states]
			nextInput := nextX[input*states : (input+1)*states]
			for output := range outputs {
				value := 0.0
				if inputActive {
					value = dRaw.Data[output*dRaw.Stride+input]
				}
				cRow := cRaw.Data[output*cRaw.Stride : output*cRaw.Stride+states]
				for state, coefficient := range cRow {
					value += coefficient * xInput[state]
				}
				yRaw.Data[(input*outputs+output)*yRaw.Stride+sample] = value
			}
			for state := range states {
				value := 0.0
				if inputActive {
					value = bRaw.Data[state*bRaw.Stride+input]
				}
				aRow := aRaw.Data[state*aRaw.Stride : state*aRaw.Stride+states]
				for column, coefficient := range aRow {
					value += coefficient * xInput[column]
				}
				nextInput[state] = value
			}
		}
		x, nextX = nextX, x
	}

	return Y, nil
}

func validateUniformTimeGrid(context string, t []float64) (float64, error) {
	dt := t[1] - t[0]
	if dt <= 0 {
		return 0, fmt.Errorf("%s: time step must be positive, got %g: %w", context, dt, ErrInvalidArgument)
	}
	for k := 2; k < len(t); k++ {
		dk := t[k] - t[k-1]
		if math.Abs(dk-dt)/dt > 1e-6 {
			return 0, fmt.Errorf("%s: non-uniform time grid at index %d (dt=%g, expected %g); uniform grid required: %w", context, k, dk, dt, ErrInvalidArgument)
		}
	}
	return dt, nil
}

func signInt(v float64) int {
	if math.Signbit(v) {
		return -1
	}
	return 1
}

// dampLogRate expresses log|z|/dt as a quotient, preserving its reciprocal.
// Near the unit circle the rounded modulus can lose the entire decay rate.
func dampLogRate(z complex128, logRadius, dt float64) (num, den float64) {
	if real(z) == 0 || imag(z) == 0 || math.Abs(logRadius) > math.Sqrt(eps()) {
		return logRadius, dt
	}
	x, y := math.Abs(real(z)), math.Abs(imag(z))
	if x < y {
		x, y = y, x
	}
	if x == 1 && y < 0x1p-510 {
		// log(1+y²) agrees with y² to working precision, but squaring
		// before dividing by dt could underflow.
		return y, 2 * (dt / y)
	}
	d := ddProd(x, x).add(dd{hi: -1}).add(ddProd(y, y))
	return 0.5 * math.Log1p(d.hi+d.lo), dt
}

// Damp returns the natural frequency, damping ratio and time constant of
// every pole of sys, in the order of Poles; see DampInfo. A static gain has no
// poles and returns an empty slice. Where Poles returns its poles with
// ErrAccuracyUnverified, Damp returns their damping data with that error.
// Damp uses the components of each returned pole. A discrete pole whose
// magnitude rounds to one can have a finite time constant even within
// IsStable's boundary band.
// A finite frequency or time constant beyond float64 range returns
// ErrOverflow without damping data.
func Damp(sys *System) ([]DampInfo, error) {
	if err := requireFiniteSystem("Damp", sys); err != nil {
		return nil, err
	}
	poles, err := sys.Poles()
	if err != nil {
		err = fmt.Errorf("Damp: %w", err)
		if poles == nil || !errors.Is(err, ErrAccuracyUnverified) {
			return nil, err
		}
	}

	result := make([]DampInfo, len(poles))
	for i, p := range poles {
		s := p
		var rateNum, rateDen float64
		if sys.IsDiscrete() {
			if p == 0 {
				result[i] = DampInfo{Pole: p, Wn: math.Inf(1), Zeta: 1}
				continue
			}
			s = discretePoleLog(p)
			rateNum, rateDen = dampLogRate(p, real(s), sys.Dt)
			s = complex(rateNum/rateDen, imag(s)/sys.Dt)
			if rateNum != 0 && real(s) == 0 {
				return nil, fmt.Errorf("Damp: pole %d time constant outside float64 range: %w", i, ErrOverflow)
			}
		}
		wn := cmplx.Abs(s)
		var zeta, tau float64
		switch {
		case !isFinite(wn):
			return nil, fmt.Errorf("Damp: pole %d frequency outside float64 range: %w", i, ErrOverflow)
		case wn == 0:
			zeta, tau = -1, math.Inf(1)
		case real(s) == 0:
			zeta, tau = 0, math.Inf(1)
		default:
			zeta = -real(s) / wn
			if rateNum != 0 && math.Abs(real(s)) < 0x1p-1022 {
				// A subnormal decay rate can round to ±2⁻¹⁰²⁴ even when its reciprocal fits.
				tau = -rateDen / rateNum
			} else {
				tau = -1 / real(s)
			}
			if !isFinite(tau) {
				return nil, fmt.Errorf("Damp: pole %d time constant outside float64 range: %w", i, ErrOverflow)
			}
		}
		result[i] = DampInfo{Pole: p, Wn: wn, Zeta: zeta, Tau: tau}
	}
	return result, err
}

// Step returns the step response of each input channel. Descriptor models
// follow MATLAB: an invertible E is folded as E⁻¹A, E⁻¹B, proper singular-E
// models are reduced to an explicit model plus feedthrough, and improper ones
// return ErrImproperModel. A response through an E conditioned worse than
// about 1e10, after scaling its rows and columns, or a reduction that
// TransferFunction does not verify comes with an error wrapping
// ErrAccuracyUnverified.
//
// Continuous models are sampled exactly, with their I/O delays. Those with
// internal delays of one common length are sampled exactly by the method of
// steps while it fits its size and work budget; past it, and for other
// internal delays, they are simulated through the zero-order hold of the
// delay channels, as MATLAB does, with an O(dt) error that feedback can
// amplify.
//
// tFinal = 0 selects the horizon automatically from the poles and delays, as
// MATLAB step(sys): seven time constants of the slowest pole, as many again
// for each pole near it, plus the delays, at most 1e4. An unstable model
// takes seven time constants of its fastest-growing pole instead, which shows
// the divergence. A negative or non-finite tFinal returns ErrInvalidArgument,
// a model without inputs or outputs ErrDimensionMismatch, and a response
// beyond float64 range ErrOverflow.
func Step(sys *System, tFinal float64) (*TimeResponse, error) {
	return StepContext(context.Background(), sys, tFinal)
}

// StepContext is like [Step] with cancellation between sample batches.
// Cancellation returns nil and ctx.Err(). A nil context returns ErrInvalidArgument.
func StepContext(ctx context.Context, sys *System, tFinal float64) (*TimeResponse, error) {
	return runResponse(ctx, "Step", func() (*TimeResponse, error) {
		return inputResponse(ctx, "Step", sys, tFinal, stepResponse)
	})
}

// Impulse returns the impulse response of each input channel. For
// continuous models the Dirac feedthrough D·δ(t) is dropped and y(0) = C·B,
// as in MATLAB; for a proper singular-E descriptor model D includes the
// algebraic part's static gain. A continuous model whose input feeds an internal delay
// directly (LFT.D21 ≠ 0) carries delayed Diracs and returns
// ErrInternalDelayImpulse; MATLAB's impulse rejects every continuous
// internal-delay model, while this library samples the D21 = 0 case as Step
// does. Descriptor models, tFinal and the errors are those of Step.
func Impulse(sys *System, tFinal float64) (*TimeResponse, error) {
	return inputResponse(context.Background(), "Impulse", sys, tFinal, impulseResponse)
}

func inputResponse(ctx context.Context, op string, sys *System, tFinal float64, kind standardInputResponse) (*TimeResponse, error) {
	if err := requireTimeResponse(op, sys, tFinal); err != nil {
		return nil, err
	}
	form, err := sys.timeResponseForm(nil)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", op, err)
	}
	t, dt, err := responseGrid(form.System, tFinal)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", op, err)
	}
	Y, err := sampleInputResponse(ctx, form.System, t, dt, kind)
	return form.response(op, t, Y, err)
}

func sampleInputResponse(ctx context.Context, sys *System, t []float64, dt float64, kind standardInputResponse) (*mat.Dense, error) {
	if sys.IsDiscrete() {
		return inputResponses(ctx, sys, len(t), kind)
	}
	internal := sys.HasInternalDelay()
	if kind == impulseResponse {
		if internal && !allZeroDense(sys.LFT.D21) {
			return nil, ErrInternalDelayImpulse
		}
		if !internal {
			return impulseSamples(ctx, sys, len(t), dt)
		}
	}
	if Y, ok, err := delayChainStandardResponse(ctx, sys, len(t), dt, kind); ok || err != nil {
		return Y, err
	}
	approximate := approximateDelayHold(sys)
	if kind == impulseResponse {
		var err error
		if sys, err = impulseAsStepModel(sys); err != nil {
			return nil, err
		}
	}
	sim, err := sys.c2dUnguarded(dt, C2DOptions{})
	if err != nil {
		return nil, err
	}
	Y, err := inputResponses(ctx, sim, len(t), stepResponse)
	if err != nil {
		return nil, err
	}
	return Y, approximate
}

// impulseSamples is the impulse response of the continuous sys without
// internal delays: the free response from each column of B, delayed.
func impulseSamples(ctx context.Context, sys *System, steps int, dt float64) (*mat.Dense, error) {
	n, m, p := sys.Dims()
	Y := mat.NewDense(p*m, steps, nil)
	if n == 0 {
		return Y, nil
	}
	ad := expm(sys.A, dt)
	x := mat.NewVecDense(n, nil)
	delays := make([]float64, p)
	for j := range m {
		x.CopyVec(sys.B.ColView(j))
		for i := range delays {
			delays[i] = inputShiftAt(sys, i, j)
		}
		if err := freeSamples(ctx, Y.Slice(j*p, (j+1)*p, 0, steps).(*mat.Dense), sys, ad, x, delays, dt); err != nil {
			return nil, err
		}
	}
	return Y, nil
}

// freeSamples sets y to the samples C_i·e^{A(t−τ_i)}·x0 for t ≥ τ_i, zero
// before, at t = k·dt. ad is e^{A·dt}.
func freeSamples(ctx context.Context, y *mat.Dense, sys *System, ad *mat.Dense, x0 *mat.VecDense, delays []float64, dt float64) error {
	n, _, p := sys.Dims()
	_, steps := y.Dims()
	done := make([]bool, p)
	x, next := mat.NewVecDense(n, nil), mat.NewVecDense(n, nil)
	for first, tau := range delays {
		if done[first] {
			continue
		}
		var rows []int
		for i := first; i < p; i++ {
			if delays[i] == tau {
				rows, done[i] = append(rows, i), true
			}
		}
		start := math.Max(math.Ceil(tau/dt-gridTol), 0)
		if start >= float64(steps) {
			continue
		}
		x.CopyVec(x0)
		if lead := math.FMA(start, dt, -tau); lead > gridTol*dt {
			x.MulVec(expm(sys.A, lead), x0)
		}
		for k := int(start); k < steps; k++ {
			if err := sampleContextErr(ctx, k); err != nil {
				return err
			}
			for _, i := range rows {
				y.Set(i, k, mat.Dot(sys.C.RowView(i), x))
			}
			next.MulVec(ad, x)
			x, next = next, x
		}
	}
	return nil
}

// impulseAsStepModel returns a model whose step response equals the
// continuous impulse response C·e^{At}·B sampled exactly: (A, A·B, C, C·B)
// with the same delays. The Dirac part D·δ(t) is dropped, as in MATLAB. It
// requires inputs, outputs and D21 = 0.
func impulseAsStepModel(sys *System) (*System, error) {
	n, m, p := sys.Dims()
	if m == 0 || p == 0 {
		return nil, fmt.Errorf("model has %d inputs and %d outputs: %w", m, p, ErrDimensionMismatch)
	}
	src, err := sys.ToExplicit()
	if err != nil {
		return nil, err
	}
	derived := src.Copy()
	derived.D = mat.NewDense(p, m, nil)
	if n > 0 {
		derived.B.Mul(src.A, src.B)
		derived.D.Mul(src.C, src.B)
		if derived.LFT != nil && derived.LFT.D21 != nil {
			derived.LFT.D21.Mul(src.LFT.C2, src.B)
		}
	}
	return derived, nil
}

// Initial returns the free response from x0 with zero delay-line history.
// Output delays, including the output share of Delay, delay it; see Simulate.
// As in MATLAB, a descriptor model with singular E rejects a nonzero x0 with
// ErrDescriptorInitialState. Continuous models are sampled exactly, or
// through the zero-order hold of their delay channels, as in Step.
//
// tFinal and the errors are those of Step. A model without outputs returns
// ErrDimensionMismatch; one without inputs is valid.
func Initial(sys *System, x0 *mat.VecDense, tFinal float64) (*TimeResponse, error) {
	if err := requireFiniteSystem("Initial", sys); err != nil {
		return nil, err
	}
	if err := requireFiniteSignals("Initial", nil, x0); err != nil {
		return nil, err
	}
	if err := validateTimeHorizon(tFinal); err != nil {
		return nil, fmt.Errorf("Initial: %w", err)
	}
	if _, _, p := sys.Dims(); p == 0 {
		return nil, fmt.Errorf("Initial: model has no outputs: %w", ErrDimensionMismatch)
	}
	if x0 == nil {
		return nil, fmt.Errorf("Initial: x0 must not be nil: %w", ErrInvalidArgument)
	}
	form, err := sys.timeResponseForm(x0)
	if err != nil {
		return nil, fmt.Errorf("Initial: %w", err)
	}
	free := *form.System
	free.InputDelay, free.Delay = nil, nil
	form.System = &free
	t, dt, err := responseGrid(&free, tFinal)
	if err != nil {
		return nil, fmt.Errorf("Initial: %w", err)
	}
	Y, err := sampleFreeResponse(context.Background(), &free, form.x0, len(t), dt)
	return form.response("Initial", t, Y, err)
}

// sampleFreeResponse is the response of sys, without input delays, from x0,
// zero when nil.
func sampleFreeResponse(ctx context.Context, sys *System, x0 *mat.VecDense, steps int, dt float64) (*mat.Dense, error) {
	n, _, p := sys.Dims()
	if x0 == nil || n == 0 {
		return mat.NewDense(p, steps, nil), nil
	}
	approximate := approximateDelayHold(sys)
	if sys.IsContinuous() {
		if !sys.HasInternalDelay() {
			return continuousFreeSamples(ctx, sys, x0, steps, dt)
		}
		if Y, ok, err := delayChainForcedResponse(ctx, sys, x0, nil, dt, steps); ok || err != nil {
			return Y, err
		}
		var err error
		if sys, err = sys.c2dUnguarded(dt, C2DOptions{}); err != nil {
			return nil, err
		}
	}
	if sys.inputs() == 0 {
		sys = zeroInputModel(sys)
	}
	resp, err := sys.simulate(ctx, mat.NewDense(sys.inputs(), steps, nil), x0, nil)
	if err != nil {
		return nil, err
	}
	return resp.Y, approximate
}

// continuousFreeSamples samples the free response of a model without internal
// delays, delayed by its output delays only.
func continuousFreeSamples(ctx context.Context, sys *System, x0 *mat.VecDense, steps int, dt float64) (*mat.Dense, error) {
	_, _, p := sys.Dims()
	Y := mat.NewDense(p, steps, nil)
	delays := make([]float64, p)
	copy(delays, sys.OutputDelay)
	return Y, freeSamples(ctx, Y, sys, expm(sys.A, dt), x0, delays, dt)
}

func (sys *System) inputs() int {
	_, m, _ := sys.Dims()
	return m
}

// zeroInputModel returns sys with one zero input standing in for m = 0, since
// gonum cannot hold the n×0 and p×0 blocks of a model without inputs.
func zeroInputModel(sys *System) *System {
	n, _, p := sys.Dims()
	pad := sys.Copy()
	pad.B = newDense(n, 1)
	pad.D = newDense(p, 1)
	pad.InputDelay = nil
	pad.Delay = nil
	if pad.LFT != nil {
		pad.LFT.D21 = newDense(len(pad.LFT.Tau), 1)
	}
	return pad
}

// zeroOutputModel returns sys with one zero output standing in for p = 0, so
// the simulation kernels still propagate the state.
func zeroOutputModel(sys *System) *System {
	n, m, _ := sys.Dims()
	pad := sys.Copy()
	pad.C = newDense(1, n)
	pad.D = newDense(1, m)
	pad.OutputDelay = nil
	pad.Delay = nil
	if pad.LFT != nil {
		pad.LFT.D12 = newDense(1, len(pad.LFT.Tau))
	}
	return pad
}

// Lsim simulates the response to u held constant between samples (ZOH).
// Descriptor models are handled as in Step; with singular E a nonzero x0
// returns ErrDescriptorInitialState, as in MATLAB. x0 with Delay follows
// Simulate. Continuous models are sampled exactly, or through the zero-order
// hold of their delay channels, as in Step.
//
// t must be a finite, uniform, increasing grid of at least 2 samples (with
// spacing Dt for discrete models) and u is len(t)×m; a model without outputs
// returns ErrDimensionMismatch, and a response beyond float64 range
// ErrOverflow.
func Lsim(sys *System, u *mat.Dense, t []float64, x0 *mat.VecDense) (*TimeResponse, error) {
	return LsimContext(context.Background(), sys, u, t, x0)
}

// LsimContext is like [Lsim] with cancellation between sample batches.
// Cancellation returns nil and ctx.Err(). A nil context returns ErrInvalidArgument.
func LsimContext(ctx context.Context, sys *System, u *mat.Dense, t []float64, x0 *mat.VecDense) (*TimeResponse, error) {
	return runResponse(ctx, "Lsim", func() (*TimeResponse, error) { return lsim(ctx, sys, u, t, x0) })
}

func lsim(ctx context.Context, sys *System, u *mat.Dense, t []float64, x0 *mat.VecDense) (*TimeResponse, error) {
	if err := requireFiniteSystem("Lsim", sys); err != nil {
		return nil, err
	}
	if err := requireFiniteSignals("Lsim", u, x0); err != nil {
		return nil, err
	}
	if _, _, p := sys.Dims(); p == 0 {
		return nil, fmt.Errorf("Lsim: model has no outputs: %w", ErrDimensionMismatch)
	}
	form, err := sys.timeResponseForm(x0)
	if err != nil {
		return nil, fmt.Errorf("Lsim: %w", err)
	}
	if form.inputs() == 0 && (u == nil || u.IsEmpty()) {
		form.System, u = zeroInputModel(form.System), mat.NewDense(max(len(t), 1), 1, nil)
	}
	drive, dt, err := lsimInput(form.System, u, t)
	if err != nil {
		return nil, err
	}
	Y, err := sampleDrivenResponse(ctx, form, drive, dt)
	return form.response("Lsim", t, Y, err)
}

// lsimInput checks u, len(t)×m, against the grid t and returns it with
// one column per sample, and the grid spacing.
func lsimInput(sys *System, u *mat.Dense, t []float64) (*mat.Dense, float64, error) {
	if len(t) < 2 {
		return nil, 0, fmt.Errorf("Lsim: need at least 2 time points: %w", ErrDimensionMismatch)
	}
	if err := requireFinite("Lsim", "t", t...); err != nil {
		return nil, 0, err
	}
	_, m, _ := sys.Dims()
	if u == nil {
		return nil, 0, fmt.Errorf("Lsim: u is nil: %w", ErrInvalidArgument)
	}
	if ur, uc := u.Dims(); ur != len(t) || uc != m {
		return nil, 0, fmt.Errorf("Lsim: u must be %d×%d, got %d×%d: %w", len(t), m, ur, uc, ErrDimensionMismatch)
	}
	sig, err := validateLsimInputSignal("Lsim", u, len(t), m)
	if err != nil {
		return nil, 0, err
	}
	dt, err := validateUniformTimeGrid("Lsim", t)
	if err != nil {
		return nil, 0, err
	}
	if sys.IsDiscrete() && math.Abs(sys.Dt-dt)/sys.Dt > 1e-6 {
		return nil, 0, fmt.Errorf("Lsim: time grid spacing %g does not match system Dt %g: %w", dt, sys.Dt, ErrInvalidArgument)
	}
	return sig.channelsBySamplesDense(), dt, nil
}

func sampleDrivenResponse(ctx context.Context, form timeForm, u *mat.Dense, dt float64) (*mat.Dense, error) {
	sys, x0 := form.System, form.x0
	approximate := approximateDelayHold(sys)
	_, steps := u.Dims()
	var free *mat.Dense
	if sys.IsContinuous() {
		if Y, ok, err := delayChainForcedResponse(ctx, sys, x0, u, dt, steps); ok || err != nil {
			return Y, err
		}
		if x0 != nil && sys.n() > 0 && sys.HasDelay() && !sys.HasInternalDelay() {
			// The hold absorbs fractional delays in states of its own.
			var err error
			if free, err = continuousFreeSamples(ctx, sys, x0, steps, dt); err != nil {
				return nil, err
			}
			x0 = nil
		}
		var err error
		if sys, err = sys.c2dUnguarded(dt, C2DOptions{}); err != nil {
			return nil, err
		}
	}
	resp, err := sys.simulate(ctx, u, x0, nil)
	if err != nil {
		return nil, err
	}
	if free != nil {
		resp.Y.Add(resp.Y, free)
	}
	return resp.Y, approximate
}
