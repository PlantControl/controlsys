package controlsys

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/big"
	"math/cmplx"
	"runtime"
	"slices"

	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/lapack"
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

type timeResponsePlan struct {
	original      *System
	sim           *System
	t             []float64
	dt            float64
	steps         int
	wasContinuous bool
}

type timeResponsePlanner struct {
	sys    *System
	free   bool
	folded bool
	// parts are the certified pencil parts of a continuous descriptor sys
	// (zeroStateRoute), discretized in place of sys.
	parts []*System
	// explicit is the assembled parts model of an ioDelayBand sys
	// (ioDelayBandRoute), discretized in place of sys with sys's I/O delays.
	explicit *System
}

type standardInputResponse uint8

const (
	stepResponse standardInputResponse = iota
	impulseResponse
)

func newTimeResponsePlanner(sys *System) timeResponsePlanner {
	return timeResponsePlanner{sys: sys}
}

func newFreeResponsePlanner(sys *System) timeResponsePlanner {
	return timeResponsePlanner{sys: sys, free: true}
}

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
	autoMaxHorizon           = 1e4
	autoMaxSamples           = 100001
	autoMinDiscreteSamples   = 10
	gridTol                  = 1e-9
)

// A finite pole can have an overflowing modulus even when log |z| fits.
func discretePoleLog(z complex128) complex128 {
	s := cmplx.Log(z)
	if math.IsInf(real(s), 1) {
		return cmplx.Log(z*0.5) + math.Ln2
	}
	return s
}

// autoTimeScales returns the automatic horizon of sys from its poles and
// delays, the largest pole modulus, and unstableTf, the horizon seven time
// constants of the fastest-growing pole (Re s > 1e-10·|s|, s = ln z/Dt for
// a discrete pole) on the same delay span, cap and sample floor, 0 when no
// pole grows.
func autoTimeScales(sys *System) (tFinal, maxWn, unstableTf float64, err error) {
	tFinal, halfWn, unstableTf, err := autoGridScales(sys)
	return tFinal, 2 * halfWn, unstableTf, err
}

// Half the largest continuous frequency always fits, even when both
// components of a complex pole are near the end of the float64 range.
func autoGridScales(sys *System) (tFinal, maxHalfWn, unstableTf float64, err error) {
	return gridPoleScales(sys, sys.IsDescriptor() && !sys.HasDelay())
}

func gridPoleScales(sys *System, balanced bool) (tFinal, maxHalfWn, unstableTf float64, err error) {
	n, _, _ := sys.Dims()
	var poles []complex128
	if n > 0 {
		if balanced {
			poles, err = sys.Poles()
		} else {
			poles, err = sys.timeResponsePoles()
		}
		if err != nil && !(poles != nil && errors.Is(err, ErrAccuracyUnverified)) {
			return 0, 0, 0, err
		}
	}

	discrete := sys.IsDiscrete()
	fastest := math.Inf(1)
	for _, p := range poles {
		s := p
		if discrete {
			if p == 0 {
				continue
			}
			s = discretePoleLog(p) / complex(sys.Dt, 0)
		}
		wn := cmplx.Abs(s)
		if wn <= 1e-10 {
			continue
		}
		// The rate may overflow even though its reciprocal fits.
		// Use s/scale as the physical rate in that case.
		scale := 1.0
		if !isFinite(wn) {
			if discrete {
				s, scale = discretePoleLog(p), sys.Dt
			} else {
				s, scale = p*0.5, 0.5
			}
			wn = cmplx.Abs(s)
			if !isFinite(wn) || wn == 0 {
				continue
			}
		}
		maxHalfWn = math.Max(maxHalfWn, (0.5*wn)/scale)
		horizon := autoHorizonTimeConstants * scale / wn
		if sigma := -real(s); sigma > 1e-10*wn {
			horizon = autoHorizonTimeConstants * scale / sigma
		} else if -sigma > 1e-10*wn {
			fastest = math.Min(fastest, autoHorizonTimeConstants*scale/-sigma)
		}
		tFinal = math.Max(tFinal, horizon)
	}

	if maxHalfWn == 0 {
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
	return bound(tFinal), maxHalfWn, unstableTf, nil
}

// autoHorizon resolves tFinal = 0 of an unstable sys to unstableTf of
// autoTimeScales, so the response shows the divergence without leaving
// float64 range. It applies to explicit models, full-rank descriptors
// with or without external delays, continuous and discrete,
// and to continuous explicit models with internal delays when IsStable
// returns (false, nil), since their Poles are those of the zero-delay
// approximation, which grows on some stable delay models. Any other
// tFinal, a stable sys and every other model are returned as they are.
func autoHorizon(sys *System, tFinal float64) float64 {
	if tFinal != 0 {
		return tFinal
	}
	internal := sys.HasInternalDelay()
	if internal && sys.IsDiscrete() {
		return tFinal
	}
	_, _, unstableTf, err := gridPoleScales(sys, sys.IsDescriptor() && !internal)
	if err != nil || unstableTf == 0 {
		return tFinal
	}
	if sys.IsDescriptor() && descriptorERankDeficient(sys.E) && (!internal && sys.HasDelay() || sys.recoveredPencil() == nil) {
		return tFinal
	}
	if internal {
		if stable, err := sys.isStable(polesStoredPencil); err != nil || stable {
			return tFinal
		}
	}
	return unstableTf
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

func autoContinuousDt(tFinal, maxHalfWn float64) float64 {
	dt := tFinal / 100
	if maxHalfWn > 0 {
		poleDt := 1 / (40 * maxHalfWn)
		if poleDt == 0 {
			poleDt = 0.025 / maxHalfWn
		}
		dt = math.Min(dt, poleDt)
	}
	return max(dt, tFinal/float64(autoMaxSamples-1), math.SmallestNonzeroFloat64)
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

func prepareAutoTimeResponse(sys *System, tFinal, dt float64) (timeResponsePlan, error) {
	return newTimeResponsePlanner(sys).auto(tFinal, dt)
}

// discretize is the ZOH model of the continuous p.sys at dt that the
// response simulates, from p.parts when set.
func (p timeResponsePlanner) discretize(dt float64) (*System, error) {
	if p.explicit != nil {
		return withIODelaysOf(p.explicit, p.sys).c2dUnguarded(dt, C2DOptions{})
	}
	if p.parts == nil {
		return p.sys.timeZOH(dt, p.folded)
	}
	normalized, err := normalizeC2DOptions(dt, C2DOptions{})
	if err != nil {
		return nil, fmt.Errorf("C2D: %w", err)
	}
	return c2dExit(discretizeStiffDescriptor(p.sys, p.parts, dt, normalized))
}

func (p timeResponsePlanner) grid(tFinal, dt float64) (t []float64, actualDt float64, err error) {
	if err := validateTimeHorizon(tFinal); err != nil {
		return nil, 0, err
	}
	continuous := p.sys.IsContinuous()
	autoDt := continuous && dt <= 0
	if tFinal <= 0 || autoDt {
		autoTf, maxHalfWn, _, err := autoGridScales(p.sys)
		if err != nil {
			return nil, 0, err
		}
		if tFinal <= 0 {
			tFinal = autoTf
		}
		if autoDt {
			dt = autoContinuousDt(tFinal, maxHalfWn)
		}
	}
	_, m, outputs := p.sys.Dims()
	if p.free {
		m, outputs = 1, max(m, outputs)
	}
	if !continuous {
		steps, err := gridSampleCount(tFinal, p.sys.Dt, m, outputs)
		if err != nil {
			return nil, 0, err
		}
		return makeTimeVector(steps, p.sys.Dt), p.sys.Dt, nil
	}
	if !isFinite(tFinal) || !(dt > 0) || !isFinite(dt) {
		return nil, 0, fmt.Errorf("time grid has span %g and step %g: %w", tFinal, dt, ErrInvalidArgument)
	}
	intervals := max(math.Ceil(tFinal/dt-gridTol), 1)
	if autoDt {
		intervals = min(intervals, autoMaxSamples-1)
		if dt0 := tFinal / intervals; dt0 < 0x1p-1022 && math.Abs(dt0*intervals-tFinal)/dt0 > gridTol {
			intervals = float64(subnormalIntervals(tFinal, int(intervals)))
		}
	}
	steps, err := checkedGridCount(intervals, m, outputs)
	if err != nil {
		return nil, 0, err
	}
	actualDt = tFinal / float64(steps-1)
	t = makeTimeVector(steps, actualDt)
	t[steps-1] = tFinal
	return t, actualDt, nil
}

// The simulation uses one fixed hold. When rounding its duration
// moves the endpoint beyond the grid tolerance, fit whole intervals.
func subnormalIntervals(end float64, want int) int {
	exact := func(k int) bool {
		c := float64(k)
		return end/c*c == end
	}
	for delta := 1; delta < want; delta++ {
		if k := want + delta; k < autoMaxSamples && exact(k) {
			return k
		}
		if k := want - delta; exact(k) {
			return k
		}
	}
	return 1
}

func (p timeResponsePlanner) auto(tFinal, dt float64) (timeResponsePlan, error) {
	t, dt, err := p.grid(tFinal, dt)
	if err != nil {
		return timeResponsePlan{}, err
	}
	plan := timeResponsePlan{original: p.sys, sim: p.sys, t: t, dt: dt, steps: len(t)}
	if p.sys.IsDiscrete() {
		return plan, nil
	}
	if plan.sim, err = p.discretize(dt); err != nil {
		return timeResponsePlan{}, fmt.Errorf("auto-discretize: %w", err)
	}
	plan.wasContinuous = true
	return plan, nil
}

func makeTimeVector(steps int, dt float64) []float64 {
	t := make([]float64, steps)
	for k := range t {
		t[k] = float64(k) * dt
	}
	return t
}

func (p timeResponsePlan) response(Y *mat.Dense) *TimeResponse {
	return &TimeResponse{T: p.t, Y: Y, OutputName: copyStringSlice(p.original.OutputName)}
}

func (p timeResponsePlan) foldedInputResponse(ctx context.Context, kind standardInputResponse, shift int, fold *foldVerdict) (*TimeResponse, error) {
	resp, err := p.allInputResponse(ctx, kind)
	if err != nil || shift <= 0 || p.wasContinuous || allFiniteDense(resp.Y) {
		return resp, err
	}
	// Keep the selected grid and channels. The growing state can exceed
	// float64 in the boosted coordinates even when each output fits.
	model, k := p.sim.smallerInputShift(shift)
	if model != nil {
		p.sim = model
		retry, err := p.allInputResponse(ctx, kind)
		if err != nil {
			return resp, nil
		}
		resp = retry
	}
	if !allFiniteDense(resp.Y) && !p.replayInputRange(ctx, kind, resp.Y, k) {
		return resp, nil
	}
	if fold.warning == nil {
		fold.warning = fmt.Errorf("replayed after scaled state overflow: %w", ErrAccuracyUnverified)
	}
	return resp, nil
}

// Replay only the failed input blocks. A single input's external delay
// column always splits even when the full delay matrix does not.
func (p timeResponsePlan) replayInputRange(ctx context.Context, kind standardInputResponse, y *mat.Dense, shift int) bool {
	if p.sim.HasInternalDelay() {
		return false
	}
	_, inputs, outputs := p.sim.Dims()
	u := mat.NewDense(1, p.steps, nil)
	kind.fill(u.RawRowView(0))
	rows := rangeInts(outputs)
	for input := range inputs {
		block := y.Slice(input*outputs, (input+1)*outputs, 0, p.steps).(*mat.Dense)
		if allFiniteDense(block) {
			continue
		}
		model := p.sim
		if inputs > 1 {
			var err error
			model, err = p.sim.selectByIndex([]int{input}, rows)
			if err != nil {
				return false
			}
		}
		resp, ok := model.replayStateRange(ctx, u, nil, false, shift)
		if !ok || resp == nil {
			return false
		}
		block.Copy(resp.Y)
	}
	return true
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

func (p timeResponsePlan) allInputResponse(ctx context.Context, kind standardInputResponse) (*TimeResponse, error) {
	_, m, outputs := p.sim.Dims()
	if m <= 1 || outputs == 0 || p.sim.HasDelay() || p.sim.IsDescriptor() {
		return p.simulatedInputResponse(ctx, kind)
	}
	if err := p.sim.validate(); err != nil {
		return nil, fmt.Errorf("input 0: %w", err)
	}
	return p.batchedInputResponse(ctx, kind)
}

func (p timeResponsePlan) simulatedInputResponse(ctx context.Context, kind standardInputResponse) (*TimeResponse, error) {
	_, m, outputs := p.sim.Dims()
	if outputs*m == 0 {
		return nil, fmt.Errorf("model has %d inputs and %d outputs: %w", m, outputs, ErrDimensionMismatch)
	}
	Y := mat.NewDense(outputs*m, p.steps, nil)
	for input := range m {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		u := mat.NewDense(m, p.steps, nil)
		kind.fill(u.RawRowView(input))
		resp, err := p.sim.simulate(ctx, u, nil, nil)
		if err != nil {
			return nil, fmt.Errorf("input %d: %w", input, err)
		}
		if resp.Y == nil {
			continue
		}
		yRaw := Y.RawMatrix()
		responseRaw := resp.Y.RawMatrix()
		for output := range outputs {
			dstBase := (input*outputs + output) * yRaw.Stride
			srcBase := output * responseRaw.Stride
			copy(yRaw.Data[dstBase:dstBase+p.steps], responseRaw.Data[srcBase:srcBase+p.steps])
		}
	}

	return p.response(Y), nil
}

func (p timeResponsePlan) batchedInputResponse(ctx context.Context, kind standardInputResponse) (*TimeResponse, error) {
	states, inputs, outputs := p.sim.Dims()
	Y := mat.NewDense(outputs*inputs, p.steps, nil)
	yRaw := Y.RawMatrix()
	dRaw := p.sim.D.RawMatrix()

	if states == 0 {
		for sample := range p.steps {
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
		return p.response(Y), nil
	}

	x := make([]float64, states*inputs)
	nextX := make([]float64, states*inputs)
	aRaw := p.sim.A.RawMatrix()
	bRaw := p.sim.B.RawMatrix()
	cRaw := p.sim.C.RawMatrix()

	for sample := range p.steps {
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

	return p.response(Y), nil
}

func prepareLsimResponse(sys *System, u *mat.Dense, t []float64) (timeResponsePlan, *mat.Dense, error) {
	return newTimeResponsePlanner(sys).lsim(u, t)
}

func (p timeResponsePlanner) lsim(u *mat.Dense, t []float64) (timeResponsePlan, *mat.Dense, error) {
	if len(t) < 2 {
		return timeResponsePlan{}, nil, fmt.Errorf("Lsim: need at least 2 time points: %w", ErrDimensionMismatch)
	}

	if err := requireFinite("Lsim", "t", t...); err != nil {
		return timeResponsePlan{}, nil, err
	}
	_, m, _ := p.sys.Dims()
	if u == nil {
		return timeResponsePlan{}, nil, fmt.Errorf("Lsim: u is nil: %w", ErrInvalidArgument)
	}
	if ur, uc := u.Dims(); ur != len(t) || uc != m {
		return timeResponsePlan{}, nil, fmt.Errorf("Lsim: u must be %d×%d, got %d×%d: %w", len(t), m, ur, uc, ErrDimensionMismatch)
	}
	sig, err := validateLsimInputSignal("Lsim", u, len(t), m)
	if err != nil {
		return timeResponsePlan{}, nil, err
	}

	dt, err := validateUniformTimeGrid("Lsim", t)
	if err != nil {
		return timeResponsePlan{}, nil, err
	}

	var dsys *System
	if p.sys.IsContinuous() {
		dsys, err = p.discretize(dt)
		if err != nil {
			return timeResponsePlan{}, nil, fmt.Errorf("Lsim: %w", err)
		}
	} else {
		if math.Abs(p.sys.Dt-dt)/p.sys.Dt > 1e-6 {
			return timeResponsePlan{}, nil, fmt.Errorf("Lsim: time grid spacing %g does not match system Dt %g: %w", dt, p.sys.Dt, ErrInvalidArgument)
		}
		dsys = p.sys
	}

	plan := timeResponsePlan{
		original:      p.sys,
		sim:           dsys,
		t:             t,
		dt:            dt,
		steps:         len(t),
		wasContinuous: p.sys.IsContinuous(),
	}
	return plan, sig.channelsBySamplesDense(), nil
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

// DCGain returns the steady-state gain G(0) (G(1) for discrete models). Like
// MATLAB dcgain, entries reached by an integrator (a pole at s = 0 or z = 1)
// are infinite rather than an error, for every realization; internal delays are
// unity at DC. Where the DC solve with I−A (A) succeeds, E−A (A) for a
// descriptor model without internal delays, a nil error means the exact
// gain of the float model to within the rounding of each entry's own terms,
// ε·(|D_ij| + Σ_l |C_il||X_lj|) with X = (I−A)⁻¹B, plus half an ulp; a
// structurally zero gain may be returned as a value within its error bound
// of 0. A rigorous forward-error bound proves the solve, after double-double
// refinement where needed, or the exact solve replaces it. Above order 16
// an explicit model can still use the exact solve within the same work
// budget. For a descriptor model an exact residual can certify the refined
// solution. An unproven solve keeps its value with ErrAccuracyUnverified. A 0 within that bound
// has no correct digit and asserts a zero gain, so it is certified only where the bound is itself 0;
// otherwise the solve refines on, and the exact solve decides a 0 that
// persists. Beyond that check it keeps ErrAccuracyUnverified unless no path
// in the zero pattern of A, B and C joins the entry's input to its output,
// where the gain is D_ij exactly: D cancelling C(I−A)⁻¹B to rounding
// returns the float model's gain, not 0.
// Where I−A (A) is singular to working precision, a nil error
// means the exact limit of the float model at DC, entry by entry (a signed
// Inf at its poles) for models of order up to 16. For larger explicit
// models, DCGain also tries the exact limit near a DC pole if the scaled
// integer entries fit the same work budget. When this extra check cannot
// certify the gain, DCGain keeps the computed value with
// ErrAccuracyUnverified.
// An entry the exact zero pattern decouples from every pole at DC (an exactly
// decoupled integrator mode, or states no path joins to the entry's input
// and output) carries the regular-path promise above, certified by the
// same bound and with the same rule for a 0 (ONYZO7); an Inf is certified
// only by a pole coefficient that no cancellation can zero. Beyond the
// budget, only those certified entries and Infs, or where no computed pole
// is near DC and the regular-path bound proves the solve on the balanced
// realization; with no computed pole near DC an unproven gain is solved in
// double-double as FreqResponse evaluates it, with ErrAccuracyUnverified
// outside the exact budget. Otherwise the error wraps ErrAccuracyUnverified with a
// value: where the float model has an exact pole at DC whose residue lies
// below ε of its own terms, so the given coefficients cannot fix whether it
// cancels, and every float reading is finite, the finite regular part;
// where an infinite exact limit rests on such a residue and a deflated
// expansion reads it otherwise, the exact limit; and where a pole within
// rounding of DC reads as
// an integrator, the Inf MATLAB returns, the float model's exact limit
// being finite. Reduce removes cancelling modes for a certified gain.
// FreqResponse at DC agrees with a certified gain: for an explicit
// delay-free model of order up to 16 whose poles within rounding of DC no
// sample tells from it, it is Inf only where I − A (A) is exactly singular,
// and the exact gain where it is exactly nonsingular.
// A delay-free descriptor model whose pencil x0·E − A is singular to
// working precision takes the exact solve of the pencil for models of
// order up to 16, after the bound on the balanced pencil, merged as above
// with an Inf its evaluation reads at a pole within rounding of DC; an
// exactly singular pencil (a pole at DC) keeps its evaluation, or its
// explicit form's gain where the evaluation fails. Beyond order 16 the
// bound on the balanced pencil proves its gain, or up to order 20 the
// exact solve where the evaluation gives a finite gain, and otherwise the
// evaluated gain has ErrAccuracyUnverified.
// With internal delays, each the identity at DC, the gain is that of the
// closed DC pencil of order n + N: the delayed signals w become states of
// 0 = (x0·E − A)·x − B2·w − B·u and 0 = −C2·x + (I − D22)·w − D21·u, with
// output C·x + D12·w + D·u, x0 = 0 (1 discrete). Its entries are the
// stored ones, and the identity is exact. The descriptor promise above
// then holds for this pencil. A nil error means the exact gain to within
// ε·(|D_ij| + Σ_l |C_il||X_lj| + Σ_k |D12_ik||W_kj|) plus half an ulp. For a
// continuous model that lies within the pencil's descriptor bar taken with
// each delay channel as its own block (the per-channel bar of C2D's DC
// gate). Where neither the certificate, the bound on the balanced pencil
// nor the exact solve proves the gain, it comes with ErrAccuracyUnverified.
// With feedback through D22, DCGain omits delay channels outside
// every input-to-output path before closing the loop. An autonomous
// loop can have singular I − D22 at DC without affecting the transfer.
// With no drive to the delay channels, the gain is the delay-free
// core's. Where the exact solve shows the closed pencil singular (a pole
// at DC, order up to 16, counting only states and delays on input-output
// paths for explicit systems with D22 = 0 where the full solve was
// unverified), a nil error means the exact limit of the stored
// model at DC with its delays the identity, entry by entry (a signed Inf
// at its poles): from the exact expansion of the closed pencil where
// I − D22 is exact in float64, else from the explicit delay-free model
// with the delays closed, E⁻¹(A + B2·K·C2), E⁻¹(B + B2·K·D21),
// C + D12·K·C2, D + D12·K·D21, K = (I − D22)⁻¹, under its own promise
// above, where every entry of that closure is exact in float64; otherwise
// the gain of the rounded closure has ErrAccuracyUnverified.
// When I − D22 is singular and the identity closure has no defined
// gain, a simple zero of the closed determinant can still give a finite
// limit. DCGain accepts it when exact first derivatives of the delays
// suffice to prove a finite limit in every entry.
// A model with no inputs or no outputs has an empty gain, which a
// *mat.Dense cannot hold, so it returns ErrDimensionMismatch; a NaN or Inf
// model entry returns ErrInvalidArgument.
func (sys *System) DCGain() (*mat.Dense, error) {
	return sys.dcGain(true)
}

// integratingDCGain is DCGain with an ill-conditioned DC solve always
// resolved by the transfer limit, whose coefficient tolerance takes a pole
// rounded off DC for the integrator it stands for; Pidtune's integrator
// classification relies on it. An uncertain finite nonzero SISO
// limit on a nonsingular pencil takes the exact gain where available.
func (sys *System) integratingDCGain() (*mat.Dense, error) {
	return sys.dcGain(false)
}

func (sys *System) dcGain(offPole bool) (*mat.Dense, error) {
	if err := requireFiniteSystem("DCGain", sys); err != nil {
		return nil, err
	}
	if err := requireInputsOutputs("DCGain", sys); err != nil {
		return nil, err
	}
	n, _, _ := sys.Dims()
	if n == 0 && !sys.HasInternalDelay() {
		return denseCopy(sys.D), nil
	}
	if sys.IsDescriptor() && !sys.HasInternalDelay() {
		return sys.dcGainDescriptor(offPole)
	}
	if sys.HasInternalDelay() {
		return sys.dcGainInternalDelay(offPole)
	}

	x0 := 0.0
	if sys.IsDiscrete() {
		x0 = 1
	}
	r := solveDCRegular(nil, sys.A, sys.B, sys.C, sys.D, x0, n > exactDetMaxOrder)
	switch {
	case r.solveErr != nil:
		return sys.dcGainOffPole(offPole, r.solveErr)
	case r.overflow:
		return sys.dcGainOverflowed(x0)
	// The termwise DC error can cross zero. PID uses the sign.
	case r.certified && (offPole || len(r.tau) != 1 || dcZeroRule(r.g.At(0, 0), r.tau[0])):
		return r.g, nil
	case n > exactDetMaxOrder:
		return sys.dcGainLargeRegular(r.g, x0)
	}
	strict, overflow, ok := exactDCGainAtNonsingular(nil, sys.A, sys.B, sys.C, sys.D, x0)
	switch {
	case !ok:
		return sys.dcGainOffPole(offPole, mat.Condition(r.cond))
	case overflow:
		return nil, fmt.Errorf("DCGain: gain overflows float64: %w", ErrOverflow)
	}
	return strict, nil
}

// dcGainDescriptor certifies the DC gain of a delay-free descriptor model
// against the model as given, as the explicit path does: P = −A (E drops
// out at s = 0) or E − A at z = 1, solved by solveDCRegular, then the
// exact solve for n ≤ exactDetMaxOrder. Where P is ill-conditioned in
// double, dcGainBalancedCertified proves the gain first, as it does a
// graded model at a quarter of the exact solve's cost. Otherwise, where P
// is ill-conditioned or singular in double, or the gain overflowed, the
// exact solve decides too: an exactly singular P keeps dcGainByRoute, a
// pole at DC or a singular pencil; otherwise the gain is the exact one,
// merged with the route's reading by dcGainOffDC (an Inf there is a pole
// within rounding of DC, kept with ErrAccuracyUnverified). Above
// exactDetMaxOrder a solve the bound cannot prove certifies where its
// refined X is exact (dcGainExactResidual), an ill-conditioned P where
// dcGainBalancedCertified proves it, and up to dcDescriptorExactMaxOrder
// where the route's finite gain gives way to the exact solve's; otherwise
// the refined gain, or else the route's, has ErrAccuracyUnverified
// (KQVXXL). An exactly singular P takes dcGainSingularDescriptor.
func (sys *System) dcGainDescriptor(offPole bool) (*mat.Dense, error) {
	route := func() (*mat.Dense, error) { return sys.dcGainByRoute(offPole) }
	singular := func() (*mat.Dense, error) { return sys.dcGainSingularDescriptor(offPole) }
	return sys.dcGainPencil(offPole, route, singular)
}

// dcGainSingularDescriptor is dcGainByRoute for a delay-free descriptor
// model whose DC pencil x0·E − A the exact solve shows singular. Where the
// evaluation fails as singular, the stored explicit fold rounds E⁻¹A,
// and its x0·I − A may be exactly nonsingular: its regular, all-finite gain
// is then not the stored model's. There, and where the fold fails, the
// stored pencil's exact limit (closedPencilExactLimit) decides; where that
// is not formed, the fold's gain has ErrAccuracyUnverified and a failed
// fold keeps the evaluation's error. A fold singular at DC, or a fold gain
// that is not nil and all finite, stands as dcGainByRoute returns it.
func (sys *System) dcGainSingularDescriptor(offPole bool) (*mat.Dense, error) {
	gain, evalErr := sys.dcGainByEvaluation()
	if evalErr == nil || !errors.Is(evalErr, ErrSingularTransform) {
		return gain, evalErr
	}
	fold, err := sys.storedExplicit()
	if err != nil {
		if g, ok := closedPencilExactLimit(sys); ok {
			return g, nil
		}
		return nil, evalErr
	}
	g, err := fold.dcGain(offPole)
	if err != nil || g == nil || !allFiniteDense(g) || foldSingularAtDC(fold) {
		return g, err
	}
	if lim, ok := closedPencilExactLimit(sys); ok {
		return lim, nil
	}
	return g, fmt.Errorf("DCGain: DC pencil exactly singular where its explicit fold is not, and its exact limit not formed; Reduce the model for a certified gain: %w", ErrAccuracyUnverified)
}

// descriptorDCPencilSingular reports whether the DC pencil of the
// delay-free descriptor sys, −A at s = 0 or E − A at z = 1, of order up to
// exactDetMaxOrder, is exactly singular: DCGain's exact solve.
func descriptorDCPencilSingular(sys *System) bool {
	n, _, _ := sys.Dims()
	if n == 0 || n > exactDetMaxOrder {
		return false
	}
	x0, e := 0.0, (*mat.Dense)(nil)
	if sys.IsDiscrete() {
		x0, e = 1, sys.E
	}
	_, _, ok := exactDCGainAtNonsingular(e, sys.A, sys.B, sys.C, sys.D, x0)
	return !ok
}

// foldSingularAtDC reports whether x0·I − A of the explicit fold, of order
// up to exactDetMaxOrder, is exactly singular at DC.
func foldSingularAtDC(fold *System) bool {
	x0 := 0.0
	if fold.IsDiscrete() {
		x0 = 1
	}
	return pencilHasZeroLine(nil, fold.A, x0) || exactShiftedDetIsZero(fold.A.RawMatrix(), x0)
}

// dcGainInternalDelay is DCGain of a model with internal delays, each the
// identity at DC: dcGainPencil on the DC pencil with the delays closed
// (lftClosedAtDC), whose entries are the stored ones and whose identity
// is exact, so a certified or exact gain is the stored model's; an
// exactly singular closed pencil, or wherever dcGainPencil defers to its
// route, takes sys's dcGainByRoute (AVPMWI). With offPole unset the pencil
// is still certified first, since the route's evaluation of an
// ill-conditioned pencil has no certificate; only where that leaves the
// gain unverified and the route reads an integrator (an Inf entry) does
// the route's gain stand, as integratingDCGain promises.
func (sys *System) dcGainInternalDelay(offPole bool) (*mat.Dense, error) {
	pencil, channels := lftClosedPencil(ioDelayFree(sys))
	if channels == 0 {
		return pencil.dcGain(offPole)
	}
	if !allZeroDense(sys.LFT.D22) {
		if reduced := dcDelayPaths(sys, pencil); reduced != nil {
			return reduced.dcGain(offPole)
		}
	}
	route := func() (*mat.Dense, error) { return sys.dcGainByRoute(offPole) }
	singular := func() (*mat.Dense, error) { return sys.dcGainClosedSingular(offPole) }
	g, err := pencil.dcGainPencil(true, route, singular)
	if errors.Is(err, ErrAccuracyUnverified) && pencil.n() > exactDetMaxOrder && sys.E == nil && allZeroDense(sys.LFT.D22) {
		if gain, ok := activeDelayLimit(sys, pencil); ok {
			return gain, nil
		}
	}
	if offPole || err == nil {
		return g, err
	}
	if gi, erri := route(); erri == nil && !allFiniteDense(gi) {
		return gi, nil
	}
	return g, err
}

// For an explicit plant with D22 = 0, the algebraic delay equations
// have unit diagonal and eliminating them leaves a regular state pencil.
// Its input-output paths are those of the augmented graph. This lets a
// small transfer use the exact expansion even with unrelated states.
func activeDelayLimit(sys, pencil *System) (*mat.Dense, bool) {
	keep := structuralStates(pencil, true, true)
	if len(keep) > exactDetMaxOrder {
		return nil, false
	}
	if len(keep) == 0 {
		return denseCopy(sys.D), true
	}
	core := poleSubsystem(pencil, keep)
	// lftClosedPencil encodes the one point E-A. Restore sI-A (or
	// zI-A) for the states and constant 1 for the delay equations.
	core.Dt = sys.Dt
	n := sys.n()
	for k, i := range keep {
		if i < n {
			core.E.Set(k, k, 1)
		} else {
			core.A.Set(k, k, -1)
			core.E.Set(k, k, 0)
		}
	}
	return closedPencilExactLimit(core)
}

// With zero history only paths from an input to an output matter.
// A directed edge j -> i is possible wherever A[i,j] or E[i,j] is
// nonzero. Closing a delay at DC before checking these paths can make
// an autonomous loop look like a pole of the transfer.
func dcDelayPaths(sys, pencil *System) *System {
	n, m, p := sys.Dims()
	q := pencil.n()
	a, b, c := pencil.A.RawMatrix(), pencil.B.RawMatrix(), pencil.C.RawMatrix()
	e := rawOrEmpty(sys.E)
	reach := func(back bool) []bool {
		seen := make([]bool, q)
		queue := make([]int, 0, q)
		for k := range q {
			if back {
				for i := range p {
					if c.Data[i*c.Stride+k] != 0 {
						seen[k] = true
						break
					}
				}
			} else {
				for j := range m {
					if b.Data[k*b.Stride+j] != 0 {
						seen[k] = true
						break
					}
				}
			}
			if seen[k] {
				queue = append(queue, k)
			}
		}
		for head := 0; head < len(queue); head++ {
			for k := range q {
				if seen[k] {
					continue
				}
				i, j := k, queue[head]
				if back {
					i, j = j, i
				}
				if a.Data[i*a.Stride+j] != 0 || i < e.Rows && j < e.Cols && e.Data[i*e.Stride+j] != 0 {
					seen[k] = true
					queue = append(queue, k)
				}
			}
		}
		return seen
	}
	from, to := reach(false), reach(true)
	var keep []int
	for k := n; k < q; k++ {
		if from[k] && to[k] {
			keep = append(keep, k-n)
		}
	}
	if len(keep) == q-n {
		return nil
	}
	if len(keep) == 0 {
		core := *sys
		core.LFT = nil
		return &core
	}
	return lftSelectChannels(sys, keep, n, m, p)
}

// dcGainClosedSingular is DCGain of a model with internal delays whose
// closed DC pencil the exact solve shows singular (a pole at DC): the
// exact limit of the closed pencil (closedPencilExactLimit) where it can be
// formed, else the gain of the model with its delays closed at DC, an
// explicit delay-free model. Where that closure, with E⁻¹ folded in, is
// exact in float64
// (exactDelayClosed), its gain is the stored model's exact limit, a signed
// Inf at its poles; otherwise the gain of the rounded closure
// (dcGainOfDelayFreeExplicit) has ErrAccuracyUnverified. The model's own
// evaluation at DC is not used: at an exactly singular pencil a float LU
// that misses the singularity returns a finite gain (AVPMWI).
func (sys *System) dcGainClosedSingular(offPole bool) (*mat.Dense, error) {
	if g, ok := closedPencilExactLimit(sys); ok {
		return g, nil
	}
	if x, ok := exactDelayClosed(sys); ok {
		return x.dcGain(offPole)
	}
	if sys.n()+sys.internalDelayCount() <= exactDetMaxOrder && exactShiftedDetIsZero(sys.LFT.D22.RawMatrix(), 1) {
		if g, ok := closedPencilExpansion(sys, true); ok {
			return g, nil
		}
	}
	g, err := sys.dcGainOfDelayFreeExplicit(fmt.Errorf("DCGain: closed DC pencil singular: %w", ErrSingularTransform), offPole)
	if g == nil || (err != nil && !errors.Is(err, ErrAccuracyUnverified)) {
		return nil, err
	}
	if err == nil {
		err = fmt.Errorf("DCGain: pole at DC of a model whose delays close only with rounding; Reduce the model for a certified gain: %w", ErrAccuracyUnverified)
	}
	return g, err
}

// closedPencilExactLimit is the exact limit at DC, entry by entry, of the
// model with its internal delays the identity: the lowest term of the
// exact expansion (matchedExactExpansion) of the pencil
// σ·blkdiag(E, 0) + [x0·E − A, −B2; −C2, I − D22] (E = I where nil), a
// signed Inf at a pole, the rounded finite limit, or 0 where the lowest
// term lies above σ⁰. ok is false where I − D22 is not exact in float64,
// the order exceeds exactDetMaxOrder, or an entry's expansion fails. A
// delay-free sys (LFT nil) is the stored pencil at N = 0.
func closedPencilExactLimit(sys *System) (*mat.Dense, bool) {
	return closedPencilExpansion(sys, false)
}

// The inverse delay at x0+h is exp(hτ) or (1+h)^τ. With slopes,
// replace it by 1+hτ. This preserves terms through first order in
// both determinants, enough when the denominator has a simple zero
// and the numerator vanishes at DC.
func closedPencilExpansion(sys *System, slopes bool) (*mat.Dense, bool) {
	n, m, p := sys.Dims()
	L := sys.LFT
	if L == nil {
		L = &LFTDelay{}
	}
	N := len(L.Tau)
	q := n + N
	if q > exactDetMaxOrder {
		return nil, false
	}
	x0 := 0.0
	if sys.IsDiscrete() {
		x0 = 1
	}
	A, E := newDense(q, q), newDense(q, q)
	if n > 0 {
		setBlock(A, 0, 0, sys.A)
		setBlock(A, 0, n, L.B2)
		setBlock(A, n, 0, L.C2)
		setBlockOrIdentity(E, 0, sys.E, n)
	}
	one := new(big.Float).SetPrec(2200)
	for k := range N {
		for l := range N {
			d := L.D22.At(k, l)
			if k == l {
				v := d - 1
				if one.SetFloat64(v).Add(one, big.NewFloat(1)).Cmp(big.NewFloat(d)) != 0 || one.Acc() != big.Exact {
					return nil, false
				}
				d = v
				if slopes {
					tau := L.Tau[k]
					E.Set(n+k, n+k, tau)
					if x0 != 0 {
						sum, err := twoSum(d, tau)
						if err != 0 || !isFinite(sum) {
							return nil, false
						}
						d = sum
					}
				}
			}
			A.Set(n+k, n+l, d)
		}
	}
	g := mat.NewDense(p, m, nil)
	b, c, d := newDense(q, 1), newDense(1, q), newDense(1, 1)
	for i := range p {
		for j := range m {
			for l := range n {
				b.Set(l, 0, sys.B.At(l, j))
				c.Set(0, l, sys.C.At(i, l))
			}
			for k := range N {
				b.Set(n+k, 0, L.D21.At(k, j))
				c.Set(0, n+k, L.D12.At(i, k))
			}
			d.Set(0, 0, sys.D.At(i, j))
			zeros, poles, lead, ok := matchedExactExpansion(E, A, b, c, d, x0)
			if slopes && (poles != 1 || zeros < 1) {
				return nil, false
			}
			order := zeros - poles
			switch {
			case !ok || math.IsNaN(lead):
				return nil, false
			case order < 0:
				// A nonzero leading term may round to signed zero.
				// Only its sign is needed for a pole.
				g.Set(i, j, math.Inf(int(math.Copysign(1, lead))))
			case order == 0:
				if lead == 0 || math.IsInf(lead, 0) {
					return nil, false
				}
				g.Set(i, j, lead)
			}
		}
	}
	return g, true
}

// exactDelayClosed returns the explicit delay-free model of sys with its
// internal delays closed as the identity, K = (I − D22)⁻¹:
// E⁻¹(A + B2·K·C2), E⁻¹(B + B2·K·D21), C + D12·K·C2, D + D12·K·D21, formed
// in rational arithmetic; ok is false where I − D22 or E is singular or an
// entry is not a finite float64.
func exactDelayClosed(sys *System) (*System, bool) {
	n, m, p := sys.Dims()
	L := sys.LFT
	N := len(L.Tau)
	rat := func(M *mat.Dense, r, c int) [][]*big.Rat {
		out := make([][]*big.Rat, r)
		for i := range r {
			out[i] = make([]*big.Rat, c)
			for j := range c {
				out[i][j] = new(big.Rat)
				if M != nil {
					out[i][j].SetFloat64(M.At(i, j))
				}
			}
		}
		return out
	}
	mul := func(x, y [][]*big.Rat) [][]*big.Rat {
		out := make([][]*big.Rat, len(x))
		t := new(big.Rat)
		for i := range x {
			out[i] = make([]*big.Rat, len(y[0]))
			for j := range out[i] {
				s := new(big.Rat)
				for k := range y {
					s.Add(s, t.Mul(x[i][k], y[k][j]))
				}
				out[i][j] = s
			}
		}
		return out
	}
	add := func(x, y [][]*big.Rat) [][]*big.Rat {
		for i := range x {
			for j := range x[i] {
				x[i][j].Add(x[i][j], y[i][j])
			}
		}
		return x
	}
	imd := rat(L.D22, N, N)
	for i := range N {
		for j := range N {
			imd[i][j].Neg(imd[i][j])
		}
		imd[i][i].Add(imd[i][i], big.NewRat(1, 1))
	}
	K, ok := ratInverse(imd)
	if !ok {
		return nil, false
	}
	b2K, d12K := mul(rat(L.B2, n, N), K), mul(rat(L.D12, p, N), K)
	A := add(rat(sys.A, n, n), mul(b2K, rat(L.C2, N, n)))
	B := add(rat(sys.B, n, m), mul(b2K, rat(L.D21, N, m)))
	C := add(rat(sys.C, p, n), mul(d12K, rat(L.C2, N, n)))
	D := add(rat(sys.D, p, m), mul(d12K, rat(L.D21, N, m)))
	if sys.E != nil {
		Ei, ok := ratInverse(rat(sys.E, n, n))
		if !ok {
			return nil, false
		}
		A, B = mul(Ei, A), mul(Ei, B)
	}
	var out System
	var okA, okB, okC, okD bool
	out.A, okA = exactRatDense(A, n, n)
	out.B, okB = exactRatDense(B, n, m)
	out.C, okC = exactRatDense(C, p, n)
	out.D, okD = exactRatDense(D, p, m)
	out.Dt = sys.Dt
	return &out, okA && okB && okC && okD
}

// dcGainPencil is dcGainDescriptor with route in place of the model's own
// dcGainByRoute, and singular where the exact solve shows the pencil
// singular. With offPole unset, a failed solve of order up to
// exactDetMaxOrder takes that exact check before route.
func (sys *System) dcGainPencil(offPole bool, route, singular func() (*mat.Dense, error)) (*mat.Dense, error) {
	n, _, _ := sys.Dims()
	x0 := 0.0
	var e *mat.Dense
	if sys.IsDiscrete() {
		x0, e = 1, sys.E
	}
	r := solveDCRegular(e, sys.A, sys.B, sys.C, sys.D, x0, n > exactDetMaxOrder)
	solved := r.solveErr == nil && !r.overflow
	switch {
	case solved && r.certified:
		return r.g, nil
	case !offPole && !(solved && n <= exactDetMaxOrder):
		if n <= exactDetMaxOrder {
			if _, _, ok := exactDCGainAtNonsingular(e, sys.A, sys.B, sys.C, sys.D, x0); !ok {
				return singular()
			}
		}
		g, err := route()
		if g == nil && solved {
			return r.g, fmt.Errorf("DCGain: ill-conditioned DC solve beyond the exact check (order %d > %d); Reduce the model for a certified gain: %w", n, exactDetMaxOrder, ErrAccuracyUnverified)
		}
		return g, err
	case n > exactDetMaxOrder:
		return sys.dcGainDescriptorLarge(r, e, x0, route)
	case finiteCondition(r.solveErr):
		if g, ok := sys.dcGainBalancedCertified(x0); ok {
			return g, nil
		}
	}
	strict, overflow, ok := exactDCGainAtNonsingular(e, sys.A, sys.B, sys.C, sys.D, x0)
	switch {
	case !ok:
		return singular()
	case r.solveErr == nil:
		if overflow {
			return nil, fmt.Errorf("DCGain: gain overflows float64: %w", ErrOverflow)
		}
		return strict, nil
	}
	g, err := route()
	if err != nil && !(g != nil && errors.Is(err, ErrAccuracyUnverified)) {
		g = nil
	}
	return dcGainOffDC(g, strict)
}

// dcDescriptorExactMaxOrder caps the exact pencil solve that decides an
// unproven descriptor DC solve above exactDetMaxOrder: the largest order
// whose solve the OECG2I census leaves unproven (KQVXXL).
const dcDescriptorExactMaxOrder = 20

// dcGainDescriptorLarge is dcGainDescriptor above exactDetMaxOrder, r the
// uncertified solve.
func (sys *System) dcGainDescriptorLarge(r dcRegularSolve, e *mat.Dense, x0 float64, route func() (*mat.Dense, error)) (*mat.Dense, error) {
	n, _, _ := sys.Dims()
	solved := r.solveErr == nil && !r.overflow
	switch {
	case solved:
		if g, ok := dcGainExactResidual(e, sys.A, sys.B, sys.C, sys.D, x0, r.x); ok {
			return g, nil
		}
	case r.solveErr != nil:
		if g, ok := sys.dcGainBalancedCertified(x0); ok {
			return g, nil
		}
	}
	g, err := route()
	if err == nil && n <= dcDescriptorExactMaxOrder && allFiniteDense(g) {
		if strict, overflow, ok := exactDCGainAtNonsingular(e, sys.A, sys.B, sys.C, sys.D, x0); ok && !overflow {
			return strict, nil
		}
	}
	unverified := fmt.Errorf("DCGain: ill-conditioned DC solve beyond the exact check (order %d > %d); Reduce the model for a certified gain: %w", n, exactDetMaxOrder, ErrAccuracyUnverified)
	switch {
	case solved:
		return r.g, unverified
	case err == nil:
		return g, unverified
	}
	return g, err
}

// finiteCondition reports a solve that failed on a finite condition
// estimate, not an exactly singular double LU.
func finiteCondition(err error) bool {
	c, ok := err.(mat.Condition)
	return ok && !math.IsInf(float64(c), 0)
}

// dcGainByRoute evaluates the model at DC, closing internal delays and
// honouring E, and resolves a singular pencil by the explicit model.
func (sys *System) dcGainByRoute(offPole bool) (*mat.Dense, error) {
	gain, err := sys.dcGainByEvaluation()
	if err != nil && errors.Is(err, ErrSingularTransform) {
		gain, err = sys.dcGainOfDelayFreeExplicit(err, offPole)
	}
	return gain, err
}

// dcGainLargeRegular keeps the refined value if the exact solve is too
// expensive, the rounded solve missed a singularity, or the exact result
// would overflow.
func (sys *System) dcGainLargeRegular(g *mat.Dense, x0 float64) (*mat.Dense, error) {
	if exactLimitInBudget(sys.A, sys.B, sys.C, x0) {
		if strict, overflow, ok := exactDCGainAtNonsingular(nil, sys.A, sys.B, sys.C, sys.D, x0); ok && !overflow {
			return strict, nil
		}
	}
	return g, fmt.Errorf("DCGain: ill-conditioned DC solve (order %d); Reduce the model for a certified gain: %w", sys.n(), ErrAccuracyUnverified)
}

// dcGainOverflowed recovers a representable limit after overflow in X,
// C·X or the transfer coefficients of an explicit model.
func (sys *System) dcGainOverflowed(x0 float64) (*mat.Dense, error) {
	if sys.n() <= exactDetMaxOrder {
		if gain, overflow := exactDCGainLimitChecked(sys.A, sys.B, sys.C, sys.D, x0); !overflow {
			return gain, nil
		}
	} else if exactLimitInBudget(sys.A, sys.B, sys.C, x0) {
		return sys.certifyDCLimit(dcRoute{deflated: true}, nil, x0)
	}
	return nil, fmt.Errorf("DCGain: gain overflows float64: %w", ErrOverflow)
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

// dcGainOffPole resolves a delay-free explicit model whose DC solve failed.
// With offPole set it does so as FreqResponse does: with no computed pole
// near DC (poleSpacing) the double-double solve decides, so an
// ill-conditioned but nonsingular pencil keeps its finite gain, even at an
// exact zero pivot of the double LU. A zero row or column of A − s0·I is an
// exact pole at DC and skips the pole search. Otherwise, or where the
// double-double solve is singular too, the transfer limit finds the
// integrators. With offPole set the result then passes dcGainCertified;
// above exactDetMaxOrder the certificate of
// solveDCRegular on the balanced realization can prove a regular solve.
// Otherwise dcGainLargeRegular checks the double-double result.
func (sys *System) dcGainOffPole(offPole bool, solveErr error) (*mat.Dense, error) {
	s0 := complex(0, 0)
	if sys.IsDiscrete() {
		s0 = 1
	}
	if _, ok := solveErr.(mat.Condition); offPole && ok && !hasZeroLine(sys.A, real(s0)) {
		n, m, p := sys.Dims()
		dst := make([]complex128, p*m)
		if sp, err := poleSpacing(sys, s0); err == nil && !sp.near {
			if n > exactDetMaxOrder {
				if g, ok := sys.dcGainBalancedCertified(real(s0)); ok {
					return g, nil
				}
			}
			if ddResponseInto(sys, pointAt(s0), dst) {
				data := make([]float64, p*m)
				for k, v := range dst {
					data[k] = real(v)
				}
				g := mat.NewDense(p, m, data)
				if n > exactDetMaxOrder {
					return sys.dcGainLargeRegular(g, real(s0))
				}
				return sys.dcGainCertified(dcRoute{g: g})
			}
		}
	}
	r := sys.dcGainByTransferFunctionLimit(offPole)
	if !offPole {
		// Preserve the transfer limit's Inf and zero readings of displaced
		// integrators. A small discarded term can reverse a finite sign.
		n, m, p := sys.Dims()
		if n <= exactDetMaxOrder && m == 1 && p == 1 && !r.certain && !r.singular && r.err == nil && r.g != nil {
			if v := r.g.At(0, 0); v != 0 && isFinite(v) {
				if g, overflow, ok := exactDCGainAtNonsingular(nil, sys.A, sys.B, sys.C, sys.D, real(s0)); ok {
					if overflow {
						return nil, fmt.Errorf("DCGain: gain overflows float64: %w", ErrOverflow)
					}
					return g, nil
				}
			}
		}
		return r.g, r.err
	}
	return sys.dcGainCertified(r)
}

// dcGainBalancedCertified runs solveDCRegular on the radix-2 balanced
// realization Â = S⁻¹AS, B̂ = S⁻¹B, Ĉ = CS, and Ê = S⁻¹ES for a discrete
// descriptor model. With every nonzero scaled entry finite and normal the
// scaling is exact, so x0·Ê − Â = S⁻¹(x0·E − A)S, D + Ĉ·X̂ = D + C·X, and
// each term |Ĉ_il||X̂_lj| = |C_il||X_lj|: a certificate there is the
// original gain's, to within its own rounding.
func (sys *System) dcGainBalancedCertified(x0 float64) (*mat.Dense, bool) {
	n, m, p := sys.Dims()
	br := newBalancedRealization(sys, n, m, p)
	scaled := [][]float64{br.a, br.b, br.c}
	var e *mat.Dense
	if br.e != nil && x0 != 0 {
		scaled = append(scaled, br.e)
		e = mat.NewDense(n, n, br.e)
	}
	for _, s := range scaled {
		for _, v := range s {
			if v != 0 && !(math.Abs(v) >= 0x1p-1022 && math.Abs(v) <= math.MaxFloat64) {
				return nil, false
			}
		}
	}
	r := solveDCRegular(e, mat.NewDense(n, n, br.a), mat.NewDense(n, m, br.b), mat.NewDense(p, n, br.c), sys.D, x0, true)
	return r.g, r.certified && r.solveErr == nil && !r.overflow
}

// dcGainByEvaluation closes internal delays (unity at DC) and honours E,
// which the explicit fast paths below ignore.
func (sys *System) dcGainByEvaluation() (*mat.Dense, error) {
	s0 := complex(0, 0)
	if !sys.IsContinuous() {
		s0 = 1
	}
	e, err := validFrequencyEvaluator(sys, "DCGain")
	if err != nil {
		return nil, err
	}
	g, err := e.evalPoint(pointAt(s0), false)
	if err != nil {
		return nil, fmt.Errorf("DCGain: %w", err)
	}
	_, m, p := sys.Dims()
	gain := mat.NewDense(p, m, nil)
	for i := range p {
		for j := range m {
			gain.Set(i, j, real(g[i][j]))
		}
	}
	return gain, nil
}

// dcGainOfDelayFreeExplicit handles a pole at DC, where the pencil solve fails:
// internal delays are unity at DC, so closing them (Δ=I) and removing E leaves
// an explicit model whose fast path resolves singular A.
func (sys *System) dcGainOfDelayFreeExplicit(evalErr error, offPole bool) (*mat.Dense, error) {
	reduced, err := sys.storedExplicit()
	if err != nil {
		return nil, evalErr
	}
	if reduced.HasInternalDelay() {
		if reduced, err = reduced.zeroDelayApprox(); reduced == nil {
			return nil, evalErr
		}
	}
	g, gainErr := reduced.dcGain(offPole)
	if gainErr != nil {
		return g, gainErr
	}
	return g, err
}

// dcRoute is a gain from the singular-DC routes. certain reports that its
// value needs no exact check: every pole read at DC is exact and exactly
// decoupled or structurally isolated, no coefficient of nonzero scale was
// read as zero, or each entry already passed dcGainCertified. deflated
// reports a route taken once the block Laurent expansion of the model as
// given declined (a deflated expansion or the transfer limit); singular
// that x0·I − A is exactly singular. lim holds the exact limits where the
// route computed them.
type dcRoute struct {
	g                           *mat.Dense
	err                         error
	certain, deflated, singular bool
	lim                         *dcExactLimits
}

// dcGainByTransferFunctionLimit rescales each input and output to the norm
// of A: the singular-mode and controllability tolerances are relative to
// ‖A‖, so a tiny but nonzero B or C would otherwise be dropped as rounding
// and an integrator's infinite gain reported as 0. Before the transfer
// limit it drops, per entry, states structurally disconnected from that
// input or output: the limit's root tests use an absolute coefficient
// floor, so an exact integrator–zero cancellation would otherwise hinge on
// the scale of B and C.
func (sys *System) dcGainByTransferFunctionLimit(offPole bool) dcRoute {
	if r, ok := sys.dcGainTimeScaled(offPole); ok {
		return r
	}
	scaled, inScale, outScale := sys.dcGainIOScaled()
	if gain, ok, sure, finiteProven := scaled.dcGainByDecoupledSingularModes(); ok {
		gain = sys.dcGainUnscale(gain, scaled, inScale, outScale)
		if offPole && !sure {
			if lg, ok, skipped, _ := sys.blockLaurentGain(sys.A, sys.B, sys.C, nil, laurentAsGiven); ok && !skipped {
				gain = dcGainWithInfSigns(gain, lg)
			}
		}
		return dcRoute{g: gain, certain: sure && finiteProven}
	}
	if gain, ok, unproven, err := sys.dcGainByStructuralEntries(offPole); ok {
		return dcRoute{g: gain, err: err, certain: err == nil && !unproven}
	}
	if l := sys.dcGainByBlockLaurent(offPole); l.ok {
		return dcRoute{g: l.g, certain: l.exact, deflated: l.deflated, singular: true, lim: l.lim}
	}
	var lim *dcExactLimits
	if offPole && sys.IsDiscrete() && sys.n() <= exactDetMaxOrder && hasZeroLine(sys.A, 1) {
		// A zero row or column of I-A proves singularity. Only a residue below
		// rounding can make the exact decision depend on the transfer limit.
		rounded, strict, overflow := exactDCGainLimitRounded(sys.A, sys.B, sys.C, sys.D, 1)
		if !overflow {
			if mat.Equal(rounded, strict) {
				return dcRoute{g: strict, certain: true, singular: true}
			}
			lim = &dcExactLimits{rounded, strict}
		}
	}
	g, err := sys.dcGainPastBlockLaurent(scaled, inScale, outScale)
	return dcRoute{g: g, err: err, deflated: true, singular: lim != nil, lim: lim}
}

// dcZeroRule reports that a certified gain g with certificate term tau
// (dcRegularSolve.tau) is no 0 within its bound: g = 0 with tau = 0, or
// |g| beyond tau and its own half ulp. A value whose bound reaches 0 has
// no correct digit and asserts a zero gain, which only the exact solve
// decides.
func dcZeroRule(g, tau float64) bool {
	if g == 0 {
		return tau == 0
	}
	return math.Abs(g)*(1-0x1p-52) > tau
}

// allInf reports whether every entry of g is infinite.
func allInf(g *mat.Dense) bool {
	r := g.RawMatrix()
	for i := range r.Rows {
		for _, v := range r.Data[i*r.Stride : i*r.Stride+r.Cols] {
			if !math.IsInf(v, 0) {
				return false
			}
		}
	}
	return true
}

// dcGainWithInfSigns returns g with each entry that is the opposite
// infinity of ref's set to ref's.
func dcGainWithInfSigns(g, ref *mat.Dense) *mat.Dense {
	gr, rr := g.RawMatrix(), ref.RawMatrix()
	for i := range gr.Rows {
		for j := range gr.Cols {
			if x := rr.Data[i*rr.Stride+j]; math.IsInf(x, 0) && gr.Data[i*gr.Stride+j] == -x {
				gr.Data[i*gr.Stride+j] = x
			}
		}
	}
	return g
}

// dcExactLimits holds both readings of exactDCGainLimitRounded.
type dcExactLimits struct{ rounded, strict *mat.Dense }

// dcGainCertified makes DCGain's nil error mean the strict exact limit of
// the float model (exactDCGainLimitChecked), for a route not certain of
// it. Above exactDetMaxOrder the extra check may certify a gain, but an
// inconclusive check keeps the route's value. Dropping a small numerator
// coefficient can change the regular part even for a simple pole.
// For orders up to exactDetMaxOrder:
//   - x0·I − A exactly singular: where a pole coefficient lies below ε of
//     its own terms (exactDCGainLimitRounded differs from the strict limit)
//     and the route is finite there too, the given coefficients cannot fix
//     whether the pole cancels: the entry is the finite regular part, with
//     ErrAccuracyUnverified. Every other entry is the strict limit. Where
//     each entry's lowest nonzero pole coefficient exceeds ε of its own
//     terms, or every pole coefficient is exactly 0, the strict limit is
//     certified and the error nil, whatever a float route read: a deflated
//     expansion or the transfer limit moves poles within rounding of DC onto
//     x0, or drops a coefficient as rounding, so it may disagree on which
//     entries are infinite or on an Inf sign. Where an entry's Inf rests on
//     a coefficient below ε of its terms and a deflated route failed or
//     disagrees with it on which entries are infinite or on an Inf sign,
//     the error wraps ErrAccuracyUnverified (ZEYADU).
//   - x0·I − A exactly nonsingular: the strict limit. Where the route read
//     a pole at DC (an infinite entry: a pole within rounding of DC), that
//     entry stays infinite, as in MATLAB, with ErrAccuracyUnverified, or
//     takes the strict limit's sign where that rounds beyond float64 range;
//     any other entry beyond range is ErrOverflow.
//
// Reduce removes the cancelling modes for a certified gain.
func (sys *System) dcGainCertified(r dcRoute) (*mat.Dense, error) {
	if r.certain {
		return r.g, r.err
	}
	g := r.g
	if r.err != nil && !(g != nil && errors.Is(r.err, ErrAccuracyUnverified)) {
		g = nil
	}
	n, _, _ := sys.Dims()
	x0 := 0.0
	if sys.IsDiscrete() {
		x0 = 1
	}
	if n <= exactDetMaxOrder {
		return sys.certifyDCLimit(r, g, x0)
	}
	if exactLimitInBudget(sys.A, sys.B, sys.C, x0) {
		if strict, err := sys.certifyDCLimit(r, g, x0); err == nil || g == nil {
			return strict, err
		}
	}
	if g == nil {
		return nil, r.err
	}
	return g, fmt.Errorf("DCGain: unverified pole at or near DC (order %d); Reduce the model for a certified gain: %w", n, ErrAccuracyUnverified)
}

func (sys *System) certifyDCLimit(r dcRoute, g *mat.Dense, x0 float64) (*mat.Dense, error) {
	if !r.singular {
		if strict, _, ok := exactDCGainAtNonsingular(nil, sys.A, sys.B, sys.C, sys.D, x0); ok {
			return dcGainOffDC(g, strict)
		}
	}
	lim := r.lim
	if lim == nil {
		rounded, strict, overflow := exactDCGainLimitRounded(sys.A, sys.B, sys.C, sys.D, x0)
		if overflow {
			if g == nil {
				return nil, fmt.Errorf("DCGain: gain overflows float64: %w", ErrOverflow)
			}
			return g, fmt.Errorf("DCGain: exact limit at a pole at DC overflows float64: %w", ErrAccuracyUnverified)
		}
		lim = &dcExactLimits{rounded, strict}
	}
	out := mat.DenseCopyOf(lim.strict)
	or, rr := out.RawMatrix(), lim.rounded.RawMatrix()
	ambiguous, unsettled := false, false
	for i := range or.Rows {
		for j := range or.Cols {
			s, v := or.Data[i*or.Stride+j], rr.Data[i*rr.Stride+j]
			if s == v {
				continue
			}
			if !math.IsInf(v, 0) && g != nil {
				if x := g.At(i, j); !math.IsInf(x, 0) && !math.IsNaN(x) {
					or.Data[i*or.Stride+j], ambiguous = v, true
					continue
				}
			}
			unsettled = true
		}
	}
	if ambiguous {
		return out, fmt.Errorf("DCGain: residue of a pole at DC below rounding of its own terms; Reduce the model for a certified gain: %w", ErrAccuracyUnverified)
	}
	if r.deflated && unsettled && (g == nil || !samePoleClasses(out, g)) {
		return out, fmt.Errorf("DCGain: exact limit at a pole at DC rests on a residue below rounding of its own terms, which the deflated expansion reads otherwise; Reduce the model for a certified gain: %w", ErrAccuracyUnverified)
	}
	return out, nil
}

// dcGainOffDC is dcGainCertified where x0·I − A is exactly nonsingular,
// strict its exact gain, overwritten.
func dcGainOffDC(g, strict *mat.Dense) (*mat.Dense, error) {
	sr := strict.RawMatrix()
	mirror, overflow := false, false
	for i := range sr.Rows {
		for j := range sr.Cols {
			k := i*sr.Stride + j
			if g != nil {
				if v := g.At(i, j); math.IsInf(v, 0) {
					if !math.IsInf(sr.Data[k], 0) {
						sr.Data[k], mirror = v, true
					}
					continue
				}
			}
			overflow = overflow || math.IsInf(sr.Data[k], 0)
		}
	}
	switch {
	case overflow:
		return nil, fmt.Errorf("DCGain: gain overflows float64: %w", ErrOverflow)
	case mirror:
		return strict, fmt.Errorf("DCGain: pole within rounding of DC where the model's exact limit is finite; Reduce the model for a certified gain: %w", ErrAccuracyUnverified)
	}
	return strict, nil
}

// samePoleClasses reports whether every entry of a and b is finite in both
// or the same infinity in both.
func samePoleClasses(a, b *mat.Dense) bool {
	ar, br := a.RawMatrix(), b.RawMatrix()
	for i := range ar.Rows {
		for j := range ar.Cols {
			x, y := ar.Data[i*ar.Stride+j], br.Data[i*br.Stride+j]
			if math.IsInf(x, 0) || math.IsInf(y, 0) || math.IsNaN(x) || math.IsNaN(y) {
				if x != y {
					return false
				}
			}
		}
	}
	return true
}

// dcGainPastBlockLaurent is the transfer limit once the block Laurent
// expansion declines. Overflow in its coefficients is handled as for a
// direct solve.
func (sys *System) dcGainPastBlockLaurent(scaled *System, inScale, outScale []float64) (*mat.Dense, error) {
	if gain, ok := sys.dcGainByRoundedIntegrator(); ok {
		return gain, nil
	}
	res, err := scaled.rationalTransferFunction(nil)
	if err != nil {
		if errors.Is(err, ErrOverflow) {
			x0 := 0.0
			if sys.IsDiscrete() {
				x0 = 1
			}
			if gain, limitErr := sys.dcGainOverflowed(x0); gain != nil {
				return gain, limitErr
			}
		}
		return nil, fmt.Errorf("DCGain: %w", err)
	}
	return sys.dcGainUnscale(dcGainFromTransferFunction(res.TF), scaled, inScale, outScale), nil
}

// dcGainUnscale undoes dcGainIOScaled on gain and adds D.
func (sys *System) dcGainUnscale(gain *mat.Dense, scaled *System, inScale, outScale []float64) *mat.Dense {
	if scaled == sys {
		return gain
	}
	raw := gain.RawMatrix()
	for i, so := range outScale {
		row := raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols]
		for j, si := range inScale {
			row[j] /= so
			row[j] /= si
		}
	}
	if sys.D != nil {
		gain.Add(gain, sys.D)
	}
	return gain
}

// dcGainTimeScaled returns, for a continuous sys with ‖A‖ < 1/2, the
// gain of (2ᵏA, B, C, 0), ‖2ᵏA‖ in [1/2, 1), times 2ᵏ plus D: an exact
// rescaling of s that keeps pole orders at 0 and Inf signs, where the
// transfer limit's absolute coefficient floor of 1 would otherwise swamp
// numerators of order ‖A‖ⁿ. B stays as given so roundoff in the transfer
// numerator keeps its scale. A discrete pole at z = 1 forces ‖A‖ ≥ 1.
func (sys *System) dcGainTimeScaled(offPole bool) (dcRoute, bool) {
	if !sys.IsContinuous() {
		return dcRoute{}, false
	}
	na := denseNorm(sys.A)
	if !(na > 0 && na < 0.5) {
		return dcRoute{}, false
	}
	_, m, p := sys.Dims()
	_, e := math.Frexp(na)
	f := math.Ldexp(1, -e)
	a := mat.DenseCopyOf(sys.A)
	a.Scale(f, a)
	ts := &System{A: a, B: sys.B, C: sys.C, D: mat.NewDense(p, m, nil), Dt: sys.Dt}
	r := ts.dcGainByTransferFunctionLimit(offPole)
	if r.err != nil && !(r.g != nil && errors.Is(r.err, ErrAccuracyUnverified)) {
		return dcRoute{}, false
	}
	r.g.Scale(f, r.g)
	if sys.D != nil {
		r.g.Add(r.g, sys.D)
	}
	r.lim = nil
	return r, true
}

// dcGainByStructuralEntries evaluates each entry on the states reachable
// from its input and observable from its output by the exact sparsity of A,
// B and C (MATLAB sminreal per channel). ok is false when no entry loses a
// state, so the reduced channels never recurse back into it. A channel
// nonsingular in double takes solveDCRegular's certified gain; unproven
// reports one the certificate or dcZeroRule did not prove. A singular
// channel takes DCGain's own value for it.
func (sys *System) dcGainByStructuralEntries(offPole bool) (gain *mat.Dense, ok, unproven bool, err error) {
	n, m, p := sys.Dims()
	aRaw, bRaw, cRaw := sys.A.RawMatrix(), sys.B.RawMatrix(), sys.C.RawMatrix()
	reach := make([][]bool, m)
	for j := range m {
		r := make([]bool, n)
		for k := range n {
			r[k] = bRaw.Data[k*bRaw.Stride+j] != 0
		}
		structuralClosure(aRaw, r, false)
		reach[j] = r
	}
	obs := make([][]bool, p)
	for i := range p {
		o := make([]bool, n)
		for k := range n {
			o[k] = cRaw.Data[i*cRaw.Stride+k] != 0
		}
		structuralClosure(aRaw, o, true)
		obs[i] = o
	}
	reduced := false
	for i := range p {
		for j := range m {
			for k := range n {
				reduced = reduced || !reach[j][k] || !obs[i][k]
			}
		}
	}
	if !reduced {
		return nil, false, false, nil
	}
	gain = denseCopySafe(sys.D, p, m)
	x0 := 0.0
	if sys.IsDiscrete() {
		x0 = 1
	}
	var unverified error
	keep := make([]int, 0, n)
	for i := range p {
		for j := range m {
			keep = keep[:0]
			for k := range n {
				if reach[j][k] && obs[i][k] {
					keep = append(keep, k)
				}
			}
			r := len(keep)
			if r == 0 {
				continue
			}
			ar := mat.NewDense(r, r, nil)
			br := mat.NewDense(r, 1, nil)
			cr := mat.NewDense(1, r, nil)
			arRaw, brData, crData := ar.RawMatrix(), br.RawMatrix().Data, cr.RawMatrix().Data
			for ii, k := range keep {
				row := aRaw.Data[k*aRaw.Stride:]
				for jj, l := range keep {
					arRaw.Data[ii*arRaw.Stride+jj] = row[l]
				}
				brData[ii] = bRaw.Data[k*bRaw.Stride+j]
				crData[ii] = cRaw.Data[i*cRaw.Stride+k]
			}
			sub := &System{A: ar, B: br, C: cr, D: mat.NewDense(1, 1, nil), Dt: sys.Dt}
			if rs := solveDCRegular(nil, ar, br, cr, nil, x0, true); rs.solveErr == nil && !rs.overflow {
				v := rs.g.At(0, 0)
				if !rs.certified || !dcZeroRule(v, rs.tau[0]) {
					unproven = true
				}
				gain.Set(i, j, gain.At(i, j)+v)
				continue
			}
			g, err := sub.dcGain(offPole)
			if err != nil {
				if g == nil || !errors.Is(err, ErrAccuracyUnverified) {
					return nil, true, false, err
				}
				unverified = err
			}
			gain.Set(i, j, gain.At(i, j)+g.At(0, 0))
		}
	}
	return gain, true, unproven, unverified
}

// dcGainByBlockLaurent expands G(x0+σ) = D + C(σI + P)⁻¹B, P = x0·I − A,
// in Laurent series by back-substitution over the strongly connected
// components of A's exact sparsity, which put A in block triangular form.
// A 1×1 component with A_kk = x0 exactly is a pole at x0 of the float
// model, counted exactly; exactly zero couplings stay zero, so the sign of
// an entry's leading coefficient does not hinge on roundoff in
// transfer-function coefficients. Given such a pole, a larger block that a
// regular solve would reject has its eigenvalues nearest x0 deflated to x0
// (deflateBlockAt), but only once the expansion on the model as given has
// declined: deflation moves poles by up to √ε·‖A_KK‖, which can raise the
// pole order at x0 and flip an Inf sign the float model fixes. A larger
// block with x0·I − A_KK exactly singular is a pole at x0 whose residue may
// cancel exactly, which no deflation resolves: with n ≤ exactDetMaxOrder
// the gain is then the exact limit (exactDCGainLimit); otherwise such a
// block always goes to deflation. An entry is ±∞ by its most
// negative order coefficient above 100·n·ε of its magnitude scale, else the
// σ⁰ coefficient. The deflated model's magnitudes are first those of the
// sums that formed it (laurentAbs); only if that cannot decide, and no
// block was exactly singular (its exact cancellations would be misjudged),
// are they taken as |entries|: an Inf sign may then rest on transform
// roundoff, but the exact pole still makes the entry infinite. ok is false
// with no exact pole at x0, a block deflation cannot settle, or a finite
// entry without three correct digits, leaving those to the transfer limit.
// With offPole, an exactly singular block takes both exact limits
// (exactDCGainLimitRounded) for dcGainCertified.
func (sys *System) dcGainByBlockLaurent(offPole bool) dcLaurent {
	n, _, _ := sys.Dims()
	x0 := 0.0
	if sys.IsDiscrete() {
		x0 = 1
	}
	if n <= exactDetMaxOrder {
		aRaw := sys.A.RawMatrix()
		if hasExactSingularBlock(aRaw, tarjanBlocks(aRaw, n), x0) {
			if offPole {
				if r, s, overflow := exactDCGainLimitRounded(sys.A, sys.B, sys.C, sys.D, x0); !overflow {
					return dcLaurent{g: s, ok: true, lim: &dcExactLimits{r, s}}
				}
			}
			return dcLaurent{g: exactDCGainLimit(sys.A, sys.B, sys.C, sys.D, x0), ok: true}
		}
	}
	if cg, cok := sys.dcGainOneSidedCertified(x0); cok {
		return dcLaurent{g: cg, ok: true, exact: true}
	}
	g, ok, _, exact := sys.blockLaurentGain(sys.A, sys.B, sys.C, nil, laurentAsGiven)
	if ok {
		return dcLaurent{g: g, ok: true, exact: exact}
	}
	for _, mode := range []laurentMode{laurentDeflate, laurentDeflateLoose} {
		if g, ok, _, _ := sys.blockLaurentGain(sys.A, sys.B, sys.C, nil, mode); ok {
			return dcLaurent{g: g, ok: true, deflated: true}
		}
	}
	return dcLaurent{}
}

// dcLaurent is a dcGainByBlockLaurent result: exact reports the expansion
// as given with every entry infinite by a proven pole coefficient
// (blockLaurentGain's exact), deflated a deflated expansion; lim holds the
// exact limits where an exactly singular block took them. Every ok result
// has an exact pole at x0: a 1×1 block A_kk = x0 or an exactly singular
// block.
type dcLaurent struct {
	g                   *mat.Dense
	ok, exact, deflated bool
	lim                 *dcExactLimits
}

type laurentMode int

const (
	laurentAsGiven laurentMode = iota
	laurentDeflate
	laurentDeflateLoose
)

// laurentAbs holds, per entry of a deflated model, the magnitude of the
// terms summed to form it (|A|·|Z| and so on), so roundoff left by an exact
// cancellation is weighed against what cancelled rather than against itself.
type laurentAbs struct{ a, b, c *mat.Dense }

func absDense(m *mat.Dense) *mat.Dense {
	r := mat.DenseCopyOf(m)
	raw := r.RawMatrix()
	for i := range raw.Rows {
		row := raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols]
		for j, v := range row {
			row[j] = math.Abs(v)
		}
	}
	return r
}

// blockLaurentGain takes abs nil for |A|, |B|, |C|. skipped reports an
// infinite entry whose sign comes after a more singular coefficient of
// nonzero magnitude scale read as rounding; exact reports that no entry
// read such a coefficient as rounding, that every entry is infinite (a
// finite σ⁰ coefficient carries no certificate) and that each infinite
// entry's coefficient is a sum of same-signed exact terms (its magnitude
// scale is its own size), so no cancellation can make it zero. The 100·n·ε gate is
// a reading, not a bound: an exact pole coefficient that cancels leaves
// LU roundoff up to κ·ε of the terms (ONYZO7).
func (sys *System) blockLaurentGain(A, B, C *mat.Dense, abs *laurentAbs, mode laurentMode) (gain *mat.Dense, ok, skipped, exact bool) {
	deflate := mode != laurentAsGiven
	n, m, p := sys.Dims()
	x0 := 0.0
	if sys.IsDiscrete() {
		x0 = 1
	}
	aRaw := A.RawMatrix()
	topo := aRaw
	if abs != nil {
		topo = abs.a.RawMatrix()
	}
	blocks := tarjanBlocks(topo, n)
	blockOf := make([]int, n)
	ns := 0
	for bi, blk := range blocks {
		for _, k := range blk {
			blockOf[k] = bi
		}
		if len(blk) == 1 && aRaw.Data[blk[0]*aRaw.Stride+blk[0]] == x0 {
			ns++
		}
	}
	if ns == 0 {
		return nil, false, false, false
	}
	type regular struct {
		lu     mat.LU
		invNrm float64
	}
	regs := make([]*regular, len(blocks))
	var illCond [][]int
	for bi, blk := range blocks {
		r := len(blk)
		if r == 1 && aRaw.Data[blk[0]*aRaw.Stride+blk[0]] == x0 {
			continue
		}
		pk := mat.NewDense(r, r, nil)
		pkRaw := pk.RawMatrix()
		for ii, k := range blk {
			for jj, l := range blk {
				v := -aRaw.Data[k*aRaw.Stride+l]
				if ii == jj {
					v += x0
				}
				pkRaw.Data[ii*pkRaw.Stride+jj] = v
			}
		}
		reg := &regular{}
		reg.lu.Factorize(pk)
		c := reg.lu.Cond()
		singular := math.IsInf(c, 0) || math.IsNaN(c) ||
			(!(c <= 1e12) && r <= exactDetMaxOrder && exactBlockSingularAt(aRaw, blk, x0))
		if singular && mode != laurentDeflate {
			return nil, false, false, false
		}
		if singular || deflate && r > 1 && !(c <= mat.ConditionTolerance) {
			illCond = append(illCond, blk)
			continue
		}
		reg.invNrm = c / mat.Norm(pk, 1)
		regs[bi] = reg
	}
	if len(illCond) > 0 {
		A, B, C = mat.DenseCopyOf(A), mat.DenseCopyOf(B), mat.DenseCopyOf(C)
		abs = &laurentAbs{absDense(A), absDense(B), absDense(C)}
		for _, blk := range illCond {
			if !deflateBlockAt(A, B, C, abs, blk, x0) {
				return nil, false, false, false
			}
		}
		if mode == laurentDeflateLoose {
			abs = nil
		}
		return sys.blockLaurentGain(A, B, C, abs, laurentAsGiven)
	}
	if deflate {
		return nil, false, false, false
	}

	nord := 2*ns + 1
	w := make([]float64, 2*nord*n*m)
	w, mag := w[:nord*n*m], w[nord*n*m:]
	at := func(s []float64, ord, k int) []float64 {
		o := ((ord+ns)*n + k) * m
		return s[o : o+m]
	}
	bRaw := B.RawMatrix()
	absA, absB := aRaw, bRaw
	if abs != nil {
		absA, absB = abs.a.RawMatrix(), abs.b.RawMatrix()
	}
	var sol, tmp *mat.Dense
	// lossy reports a product of nonzero factors below the normal range: a
	// term rounded to 0 or subnormal, so a coefficient read as exactly 0 or
	// its same-signed bound may have lost it (ONYZO7).
	lossy := false
	for bi, blk := range blocks {
		r := len(blk)
		rd, rm := make([]float64, r*nord*m), make([]float64, r*nord*m)
		for t := range nord {
			ord := t - ns
			for ii, k := range blk {
				row, mrow := rd[(t*r+ii)*m:(t*r+ii+1)*m], rm[(t*r+ii)*m:(t*r+ii+1)*m]
				if ord == 0 {
					for j := range m {
						row[j] = bRaw.Data[k*bRaw.Stride+j]
						mrow[j] = math.Abs(absB.Data[k*absB.Stride+j])
					}
				}
				for l := range n {
					a, am := aRaw.Data[k*aRaw.Stride+l], math.Abs(absA.Data[k*absA.Stride+l])
					if am == 0 || blockOf[l] == bi {
						continue
					}
					wl, ml := at(w, ord, l), at(mag, ord, l)
					for j := range m {
						t := a * wl[j]
						lossy = lossy || wl[j] != 0 && math.Abs(t) < 0x1p-1022
						row[j] += t
						mrow[j] += am * ml[j]
					}
				}
			}
		}
		reg := regs[bi]
		if reg == nil {
			k := blk[0]
			for t := range nord - 1 {
				copy(at(w, t-ns, k), rd[(t+1)*m:(t+2)*m])
				copy(at(mag, t-ns, k), rm[(t+1)*m:(t+2)*m])
			}
			continue
		}
		if sol == nil || sol.RawMatrix().Rows != r {
			sol, tmp = mat.NewDense(r, m, nil), mat.NewDense(r, m, nil)
		}
		td := tmp.RawMatrix().Data
		for t := range nord {
			ord := t - ns
			for ii, k := range blk {
				copy(td[ii*m:(ii+1)*m], rd[(t*r+ii)*m:(t*r+ii+1)*m])
				if t > 0 {
					prev := at(w, ord-1, k)
					for j := range m {
						td[ii*m+j] -= prev[j]
					}
				}
			}
			_ = reg.lu.SolveTo(sol, false, tmp)
			sd := sol.RawMatrix().Data
			for j := range m {
				bound := 0.0
				for ii, k := range blk {
					v := rm[(t*r+ii)*m+j]
					if t > 0 {
						v += at(mag, ord-1, k)[j]
					}
					bound = math.Max(bound, v)
				}
				bound *= reg.invNrm
				for ii, k := range blk {
					at(w, ord, k)[j] = sd[ii*m+j]
					at(mag, ord, k)[j] = math.Abs(sd[ii*m+j]) + bound
				}
			}
		}
	}

	gain = denseCopySafe(sys.D, p, m)
	cRaw := C.RawMatrix()
	absC := cRaw
	if abs != nil {
		absC = abs.c.RawMatrix()
	}
	tol := 100 * float64(n) * eps()
	inexact := false
	for i := range p {
		crow := cRaw.Data[i*cRaw.Stride : i*cRaw.Stride+n]
		cmag := absC.Data[i*absC.Stride : i*absC.Stride+n]
		for j := range m {
			read := false
			for ord := -ns; ord <= 0; ord++ {
				g, bound := 0.0, 0.0
				for k, c := range crow {
					if cm := math.Abs(cmag[k]); cm != 0 {
						t := c * at(w, ord, k)[j]
						lossy = lossy || at(w, ord, k)[j] != 0 && math.Abs(t) < 0x1p-1022
						g += t
						bound += cm * at(mag, ord, k)[j]
					}
				}
				if ord == 0 {
					v := gain.At(i, j) + g
					if tol*bound > 1e-3*math.Abs(v) {
						return nil, false, false, false
					}
					gain.Set(i, j, v)
					inexact = true
					break
				}
				if math.Abs(g) > tol*bound {
					gain.Set(i, j, math.Inf(signInt(g)))
					skipped = skipped || read
					// Only same-signed exact terms (bound = |g|) prove the
					// coefficient nonzero; the tolerance is no certificate.
					inexact = inexact || read || bound > math.Abs(g)
					break
				}
				read = read || bound > 0
			}
		}
	}
	return gain, true, skipped, !inexact && !lossy
}

// hasExactSingularBlock reports whether a block of a, at most
// exactDetMaxOrder states, has x0·I − A_KK exactly singular: a pole at x0
// of the float model that no 1×1 block shows.
func hasExactSingularBlock(a blas64.General, blocks [][]int, x0 float64) bool {
	for _, blk := range blocks {
		r := len(blk)
		if r < 2 || r > exactDetMaxOrder {
			continue
		}
		pk := mat.NewDense(r, r, nil)
		for ii, k := range blk {
			for jj, l := range blk {
				v := -a.Data[k*a.Stride+l]
				if ii == jj {
					v += x0
				}
				pk.Set(ii, jj, v)
			}
		}
		var lu mat.LU
		lu.Factorize(pk)
		if !(lu.Cond() <= 1e12) && exactBlockSingularAt(a, blk, x0) {
			return true
		}
	}
	return false
}

// exactBlockSingularAt reports whether A_KK − x0·I, K = blk, is exactly
// singular.
func exactBlockSingularAt(a blas64.General, blk []int, x0 float64) bool {
	r := len(blk)
	ak := blas64.General{Rows: r, Cols: r, Stride: r, Data: make([]float64, r*r)}
	for ii, k := range blk {
		for jj, l := range blk {
			ak.Data[ii*r+jj] = a.Data[k*a.Stride+l]
		}
	}
	return exactShiftedDetIsZero(ak, x0)
}

// exactScaledBitsMax bounds the bit length of an entry exactScaledModel
// forms from float64 data: a 53-bit significand shifted across the whole
// exponent range, frexp exponents −1073 to 1024, plus a carry from x0.
const exactScaledBitsMax = 53 + 1024 + 1073 + 1

// The dense Faddeev–LeVerrier recurrence accumulates n⁴ products
// into integers of up to order nβ bits for β-bit scaled data. Limit
// the total width to the widest order-16 model's. For larger orders
// budget both the product and the running sum, rounding each input
// up to whole 64-bit words with one extra for carry and growth.
// Counting only multiply work (n⁵β²) undercharges narrow inputs.
func exactLimitInBudget(A, B, C *mat.Dense, x0 float64) bool {
	n, _ := A.Dims()
	r := float64(n) / exactDetMaxOrder
	work := r * r * r * r * r
	if n <= exactDetMaxOrder {
		return true
	}
	const word = 64
	if work*4*word > exactScaledBitsMax {
		return false
	}
	seed := math.MaxInt
	if x0 != 0 {
		_, seed = math.Frexp(x0)
	}
	beta := max(54, exactScaledBits(A.RawMatrix(), seed),
		exactScaledBits(B.RawMatrix(), math.MaxInt), exactScaledBits(C.RawMatrix(), math.MaxInt))
	words := (beta+word-1)/word + 1
	return work*float64(2*word*words) <= exactScaledBitsMax
}

// exactScaledBits is the largest bit length, carry included, of the
// integers exactScaledModel forms from m with seed the exponent of x0
// (math.MaxInt for none).
func exactScaledBits(m blas64.General, seed int) int {
	lo, hi := seed, seed
	if seed == math.MaxInt {
		hi = math.MinInt
	}
	for i := range m.Rows {
		for _, v := range m.Data[i*m.Stride : i*m.Stride+m.Cols] {
			if v != 0 {
				_, e := math.Frexp(v)
				lo, hi = min(lo, e), max(hi, e)
			}
		}
	}
	if hi < lo {
		return 0
	}
	return 53 + hi - lo + 1
}

// exactDetMaxOrder caps the blocks whose determinant exactDetIsZero
// computes; larger ones keep the LU condition estimate alone.
const exactDetMaxOrder = 16

// exactDetIsZero reports whether the square matrix a is exactly singular,
// by fraction-free (Bareiss) elimination over the integers its entries
// become once scaled by a common power of two.
func exactDetIsZero(a blas64.General) bool {
	return exactShiftedDetIsZero(a, 0)
}

// exactShiftedDetIsZero reports whether a − x0·I is exactly singular, with
// the shift applied in exact arithmetic.
func exactShiftedDetIsZero(a blas64.General, x0 float64) bool {
	r := a.Rows
	emin := math.MaxInt
	if x0 != 0 {
		_, emin = math.Frexp(x0)
	}
	for i := range r {
		for _, v := range a.Data[i*a.Stride : i*a.Stride+r] {
			if v != 0 {
				_, e := math.Frexp(v)
				emin = min(emin, e)
			}
		}
	}
	if emin == math.MaxInt {
		return true
	}
	scaled := func(v float64) *big.Int {
		f, e := math.Frexp(v)
		x := big.NewInt(int64(math.Ldexp(f, 53)))
		return x.Lsh(x, uint(e-emin))
	}
	m := make([]*big.Int, r*r)
	for i := range r {
		for j, v := range a.Data[i*a.Stride : i*a.Stride+r] {
			m[i*r+j] = scaled(v)
			if i == j && x0 != 0 {
				m[i*r+j].Sub(m[i*r+j], scaled(x0))
			}
		}
	}
	return bareissDet(m, r).Sign() == 0
}

// bareissDet returns the determinant of the r×r integer matrix m by
// fraction-free (Bareiss) elimination, overwriting m.
func bareissDet(m []*big.Int, r int) *big.Int {
	prev := big.NewInt(1)
	t := new(big.Int)
	neg := false
	for k := range r - 1 {
		if m[k*r+k].Sign() == 0 {
			piv := -1
			for i := k + 1; i < r; i++ {
				if m[i*r+k].Sign() != 0 {
					piv = i
					break
				}
			}
			if piv < 0 {
				return new(big.Int)
			}
			for j := range r {
				m[k*r+j], m[piv*r+j] = m[piv*r+j], m[k*r+j]
			}
			neg = !neg
		}
		for i := k + 1; i < r; i++ {
			for j := k + 1; j < r; j++ {
				x := m[i*r+j]
				x.Mul(x, m[k*r+k])
				x.Sub(x, t.Mul(m[i*r+k], m[k*r+j]))
				x.Quo(x, prev)
			}
		}
		prev = m[k*r+k]
	}
	d := new(big.Int).Set(m[r*r-1])
	if neg {
		d.Neg(d)
	}
	return d
}

// exactDCGainLimit returns, entry by entry, the exact limit σ → 0+ of
// D + C(σI + P)⁻¹B, P = x0·I − A, on the float model: ±Inf by the sign of
// the leading Laurent coefficient at a pole, else the rounded finite value.
// With A, x0 scaled to integers by a common power of two s (σ̂ = s·σ), the
// numerator Ĉ adj(σ̂I + P̂) B̂ and det(σ̂I + P̂) are polynomials of degree
// at most n, interpolated from n+1 integer nodes σ̂ = k where σ̂I + P̂ is
// nonsingular: one fraction-free solve there gives det and adj·B̂ for every
// entry at once.
// Where σ̂ = 0 is such a node the pencil is nonsingular at x0 and that
// solve alone is the limit.
func exactDCGainLimit(A, B, C, D *mat.Dense, x0 float64) *mat.Dense {
	gain, _ := exactDCGainLimitChecked(A, B, C, D, x0)
	return gain
}

// exactDCGainLimitChecked is exactDCGainLimit reporting overflow: a finite
// exact entry that rounds beyond float64 range.
func exactDCGainLimitChecked(A, B, C, D *mat.Dense, x0 float64) (gain *mat.Dense, overflow bool) {
	n, m := B.Dims()
	p, _ := C.Dims()
	pHat, bHat, cHat, shift := exactScaledModel(nil, A, B, C, x0)
	pencil := exactLimitPencil{n, m, p, pHat, bHat, cHat, shift}
	return pencil.limit(D, nil)
}

// exactLimitPencil represents D + 2^shift C(P + xI)⁻¹B with integer P, B and C.
type exactLimitPencil struct {
	n, m, p               int
	matrix, input, output []*big.Int
	shift                 int
}

// limit evaluates each channel at x = 0. An optional mask distinguishes
// a pole from overflow of a finite limit.
func (q exactLimitPencil) limit(D *mat.Dense, poles []bool) (gain *mat.Dense, overflow bool) {
	n, m, p := q.n, q.m, q.p
	pHat, bHat, cHat, shift := q.matrix, q.input, q.output, q.shift
	w := n + m
	work := make([]*big.Int, n*w)
	for i := range work {
		work[i] = new(big.Int)
	}
	y := make([]*big.Int, n*m)
	for i := range y {
		y[i] = new(big.Int)
	}
	t := new(big.Int)
	nodes := make([]int64, 0, n+1)
	dVals := make([]*big.Int, 0, n+1)
	nVals := make([][]*big.Int, p*m)
	for k := int64(0); len(nodes) < n+1; k++ {
		for ii := range n {
			for jj := range n {
				work[ii*w+jj].Set(pHat[ii*n+jj])
			}
			work[ii*w+ii].Add(work[ii*w+ii], big.NewInt(k))
			for j := range m {
				work[ii*w+n+j].Set(bHat[ii*m+j])
			}
		}
		det, ok := bareissSolve(work, y, n, m, t)
		if !ok {
			continue
		}
		nodes = append(nodes, k)
		dVals = append(dVals, det)
		for i := range p {
			for j := range m {
				v := new(big.Int)
				for l, c := range cHat[i*n : i*n+n] {
					if c.Sign() != 0 {
						v.Add(v, t.Mul(c, y[l*m+j]))
					}
				}
				nVals[i*m+j] = append(nVals[i*m+j], v)
			}
		}
		if k == 0 {
			break
		}
	}
	od, dLow := lowestNonzero(newtonAscending(nodes, dVals))

	gain = mat.NewDense(p, m, nil)
	for i := range p {
		for j := range m {
			on, nLow := lowestNonzero(newtonAscending(nodes, nVals[i*m+j]))
			dij := 0.0
			if D != nil {
				dij = D.At(i, j)
			}
			switch {
			case on < 0 || on > od:
				gain.Set(i, j, dij)
			case on < od:
				if poles != nil {
					poles[i*m+j] = true
				}
				gain.Set(i, j, math.Inf(nLow.Sign()*dLow.Sign()))
			default:
				num := new(big.Int).Mul(nLow.Num(), dLow.Denom())
				f := dyadicQuoFloat64(num, new(big.Int).Mul(nLow.Denom(), dLow.Num()), shift, dij)
				overflow = overflow || math.IsInf(f, 0)
				gain.Set(i, j, f)
			}
		}
	}
	return gain, overflow
}

// exactDCGainAtNonsingular is exactDCGainLimitChecked where x0·E − A (E nil
// for the identity) is exactly nonsingular, by one fraction-free solve; ok
// is false where it is exactly singular, at once where a row or column of
// x0·E − A is exactly zero.
func exactDCGainAtNonsingular(E, A, B, C, D *mat.Dense, x0 float64) (gain *mat.Dense, overflow, ok bool) {
	if pencilHasZeroLine(E, A, x0) {
		return nil, false, false
	}
	n, m := B.Dims()
	p, _ := C.Dims()
	pHat, bHat, cHat, shift := exactScaledModel(E, A, B, C, x0)
	w := n + m
	work := make([]*big.Int, n*w)
	y := make([]*big.Int, n*m)
	for i := range n {
		for j := range n {
			work[i*w+j] = pHat[i*n+j]
		}
		for j := range m {
			work[i*w+n+j] = bHat[i*m+j]
		}
	}
	for i := range y {
		y[i] = new(big.Int)
	}
	t := new(big.Int)
	det, ok := bareissSolve(work, y, n, m, t)
	if !ok {
		return nil, false, false
	}
	gain = mat.NewDense(p, m, nil)
	v := new(big.Int)
	for i := range p {
		for j := range m {
			v.SetInt64(0)
			for l, c := range cHat[i*n : i*n+n] {
				if c.Sign() != 0 {
					v.Add(v, t.Mul(c, y[l*m+j]))
				}
			}
			dij := 0.0
			if D != nil {
				dij = D.At(i, j)
			}
			f := dyadicQuoFloat64(v, det, shift, dij)
			overflow = overflow || math.IsInf(f, 0)
			gain.Set(i, j, f)
		}
	}
	return gain, overflow, true
}

// dyadicQuoFloat64 returns the float64 nearest num/den·2^shift + d, den ≠ 0,
// rounding as big.Rat.Float64 without reducing the fraction.
func dyadicQuoFloat64(num, den *big.Int, shift int, d float64) float64 {
	f, _ := dyadicQuo(num, den, shift, d)
	return f
}

// dyadicQuo is dyadicQuoFloat64, zero reporting whether the exact value is
// 0: a nonzero one below half the smallest subnormal rounds to 0 too.
func dyadicQuo(num, den *big.Int, shift int, d float64) (f float64, zero bool) {
	x := new(big.Int).Set(num)
	q := new(big.Int).Set(den)
	if q.Sign() < 0 {
		x.Neg(x)
		q.Neg(q)
	}
	e0 := shift
	if d != 0 {
		f, e := math.Frexp(d)
		de := e - 53
		e0 = min(shift, de)
		x.Lsh(x, uint(shift-e0))
		dm := new(big.Int).Mul(big.NewInt(int64(math.Ldexp(f, 53))), q)
		x.Add(x, dm.Lsh(dm, uint(de-e0)))
	}
	if x.Sign() == 0 {
		return 0, true
	}
	neg := x.Sign() < 0
	x.Abs(x)
	k := max(0, 66+q.BitLen()-x.BitLen())
	r := new(big.Int)
	x.QuoRem(x.Lsh(x, uint(k)), q, r)
	if r.Sign() != 0 {
		x.Lsh(x, 1).SetBit(x, 0, 1)
		k++
	}
	f, _ = new(big.Float).SetMantExp(new(big.Float).SetInt(x), e0-k).Float64()
	if neg {
		return -f, false
	}
	return f, false
}

// exactDCGainLimitRounded is exactDCGainLimitChecked with each pole
// coefficient [σ̂^i] Σ ĉ_l adj(σ̂I + P̂)_lq b̂_q below ε of the largest of its
// own terms read as cancelled: the given coefficients cannot fix its sign.
// strict is exactDCGainLimitChecked itself, from the same coefficients.
// Faddeev–LeVerrier gives det(σ̂I + P̂) and adj(σ̂I + P̂) coefficient by
// coefficient; below the pole order od of det the numerator coefficients are
// these residues alone, so no interpolation is needed.
func exactDCGainLimitRounded(A, B, C, D *mat.Dense, x0 float64) (gain, strict *mat.Dense, overflow bool) {
	n, m := B.Dims()
	p, _ := C.Dims()
	pHat, bHat, cHat, shift := exactScaledModel(nil, A, B, C, x0)
	adj, det := faddeevLeVerrier(pHat, n)
	od := 0
	for det[od].Sign() == 0 {
		od++
	}
	gain, strict = mat.NewDense(p, m, nil), mat.NewDense(p, m, nil)
	var scratch [4]big.Int
	sum := &scratch[0]
	set := func(g *mat.Dense, i, j, on int, sum *big.Int) {
		dij := 0.0
		if D != nil {
			dij = D.At(i, j)
		}
		switch {
		case on < 0:
			g.Set(i, j, dij)
		case on < od:
			g.Set(i, j, math.Inf(sum.Sign()*det[od].Sign()))
		default:
			f := dyadicQuoFloat64(sum, det[od], shift, dij)
			overflow = overflow || math.IsInf(f, 0)
			g.Set(i, j, f)
		}
	}
	for i := range p {
		c := cHat[i*n : i*n+n]
		for j := range m {
			on, sOn := -1, -1
			var sSum *big.Int
			for k := 0; k <= od && k < n; k++ {
				below := residueSum(sum, scratch[1:], adj[k], c, bHat, j, m)
				if sum.Sign() == 0 {
					continue
				}
				if sOn < 0 {
					sOn, sSum = k, new(big.Int).Set(sum)
				}
				if k < od && below {
					continue
				}
				on = k
				break
			}
			set(gain, i, j, on, sum)
			if sOn == on {
				strict.Set(i, j, gain.At(i, j))
			} else {
				set(strict, i, j, sOn, sSum)
			}
		}
	}
	return gain, strict, overflow
}

// exactScaledModel returns P̂ = s·(x0·E − A), E nil for the identity, B̂
// and Ĉ as integers, each scaled by a power of two, and the shift with
// G = D + 2^shift·Ĉ(σ̂I + P̂)⁻¹B̂ (at σ̂ = 0 for E ≠ I, where x0 must be 1).
func exactScaledModel(E, A, B, C *mat.Dense, x0 float64) (pHat, bHat, cHat []*big.Int, shift int) {
	n, m := B.Dims()
	p, _ := C.Dims()
	aRaw, bRaw, cRaw := A.RawMatrix(), B.RawMatrix(), C.RawMatrix()
	minExp := func(r blas64.General, e0 int) int {
		for i := range r.Rows {
			for _, v := range r.Data[i*r.Stride : i*r.Stride+r.Cols] {
				if v != 0 {
					_, e := math.Frexp(v)
					e0 = min(e0, e)
				}
			}
		}
		if e0 == math.MaxInt {
			return 0
		}
		return e0
	}
	seedA := math.MaxInt
	full := E != nil && x0 != 0
	var eRaw blas64.General
	switch {
	case full:
		eRaw = E.RawMatrix()
		seedA = minExp(eRaw, math.MaxInt)
	case x0 != 0:
		_, seedA = math.Frexp(x0)
	}
	ea, eb, ec := minExp(aRaw, seedA), minExp(bRaw, math.MaxInt), minExp(cRaw, math.MaxInt)
	nx := n
	if full {
		nx = n * n
	}
	slab := make([]big.Int, n*n+n*m+p*n+nx)
	scaled := func(v float64, e0 int) *big.Int {
		f, e := math.Frexp(v)
		x := &slab[0]
		slab = slab[1:]
		x.SetInt64(int64(math.Ldexp(f, 53)))
		return x.Lsh(x, uint(e-e0))
	}
	pHat = make([]*big.Int, n*n)
	for i := range n {
		for j := range n {
			v := scaled(aRaw.Data[i*aRaw.Stride+j], ea)
			v.Neg(v)
			switch {
			case full:
				if e := x0 * eRaw.Data[i*eRaw.Stride+j]; e != 0 {
					v.Add(v, scaled(e, ea))
				}
			case i == j && x0 != 0:
				v.Add(v, scaled(x0, ea))
			}
			pHat[i*n+j] = v
		}
	}
	bHat = make([]*big.Int, n*m)
	for i := range n {
		for j := range m {
			bHat[i*m+j] = scaled(bRaw.Data[i*bRaw.Stride+j], eb)
		}
	}
	cHat = make([]*big.Int, p*n)
	for i := range p {
		for j := range n {
			cHat[i*n+j] = scaled(cRaw.Data[i*cRaw.Stride+j], ec)
		}
	}
	return pHat, bHat, cHat, 53 - ea - (53 - eb) - (53 - ec)
}

// faddeevLeVerrier returns adj[i] = [σ^i] adj(σI + P), row-major, i < n, and
// det[i] = [σ^i] det(σI + P), i ≤ n: with M = −P, R_0 = I and
// R_k = M·R_{k−1} − tr(M·R_{k−1})/k·I, adj(σI − M) = Σ σ^(n−1−k) R_k and
// det(σI − M) = σⁿ − Σ σ^(n−k) tr(M·R_{k−1})/k, each division exact.
func faddeevLeVerrier(pHat []*big.Int, n int) (adj [][]*big.Int, det []*big.Int) {
	adj = make([][]*big.Int, n)
	det = make([]*big.Int, n+1)
	det[n] = big.NewInt(1)
	r := make([]*big.Int, n*n)
	id := make([]big.Int, n*n)
	for i := range r {
		r[i] = &id[i]
	}
	for i := range n {
		r[i*n+i].SetInt64(1)
	}
	t := new(big.Int)
	for k := 1; ; k++ {
		adj[n-k] = r
		if k == n {
			// Only the trace of the final product contributes to det.
			tr := new(big.Int)
			for i := range n {
				for l, pv := range pHat[i*n : i*n+n] {
					if pv.Sign() != 0 && r[l*n+i].Sign() != 0 {
						tr.Add(tr, t.Mul(pv, r[l*n+i]))
					}
				}
			}
			det[0] = tr.Quo(tr, t.SetInt64(int64(n)))
			return adj, det
		}
		next := make([]*big.Int, n*n)
		slab := make([]big.Int, n*n)
		tr := new(big.Int)
		for i := range n {
			for j := range n {
				v := &slab[i*n+j]
				for l, pv := range pHat[i*n : i*n+n] {
					if pv.Sign() != 0 && r[l*n+j].Sign() != 0 {
						v.Sub(v, t.Mul(pv, r[l*n+j]))
					}
				}
				next[i*n+j] = v
			}
			tr.Add(tr, next[i*n+i])
		}
		tr.Quo(tr, t.SetInt64(int64(k)))
		det[n-k] = new(big.Int).Neg(tr)
		for i := range n {
			next[i*n+i].Sub(next[i*n+i], tr)
		}
		r = next
	}
}

// residueSum sets sum to Σ c_l·adj_lq·b_qj and reports whether it is below ε
// of its largest term; b holds m columns per row, scratch three integers.
func residueSum(sum *big.Int, scratch []big.Int, adj, c, b []*big.Int, j, m int) bool {
	n := len(c)
	sum.SetInt64(0)
	largest, term, abs := &scratch[0], &scratch[1], &scratch[2]
	largest.SetInt64(0)
	for l, cl := range c {
		if cl.Sign() == 0 {
			continue
		}
		for q := range n {
			bq := b[q*m+j]
			if bq.Sign() == 0 || adj[l*n+q].Sign() == 0 {
				continue
			}
			term.Mul(cl, adj[l*n+q])
			term.Mul(term, bq)
			sum.Add(sum, term)
			if abs.Abs(term).Cmp(largest) > 0 {
				largest.Set(abs)
			}
		}
	}
	return abs.Lsh(abs.Abs(sum), uint(-math.Ilogb(eps()))).Cmp(largest) < 0
}

// bareissSolve takes the n×(n+m) integer matrix a = [M | R], overwriting
// it, and when M is nonsingular returns det M and y = adj(M)·R = det M·M⁻¹R
// (n×m) by fraction-free elimination and back-substitution, every division
// exact; ok is false when M is singular. t is scratch.
func bareissSolve(a, y []*big.Int, n, m int, t *big.Int) (det *big.Int, ok bool) {
	w := n + m
	prev := big.NewInt(1)
	var u, rem big.Int
	neg := false
	for k := range n {
		if a[k*w+k].Sign() == 0 {
			piv := -1
			for i := k + 1; i < n; i++ {
				if a[i*w+k].Sign() != 0 {
					piv = i
					break
				}
			}
			if piv < 0 {
				return nil, false
			}
			for j := range w {
				a[k*w+j], a[piv*w+j] = a[piv*w+j], a[k*w+j]
			}
			neg = !neg
		}
		for i := k + 1; i < n; i++ {
			for j := k + 1; j < w; j++ {
				x := a[i*w+j]
				if x.Sign() == 0 && (a[i*w+k].Sign() == 0 || a[k*w+j].Sign() == 0) {
					continue
				}
				u.Mul(x, a[k*w+k])
				u.Sub(&u, t.Mul(a[i*w+k], a[k*w+j]))
				x.QuoRem(&u, prev, &rem)
			}
		}
		prev = a[k*w+k]
	}
	dn := prev
	for i := n - 1; i >= 0; i-- {
		for j := range m {
			v := y[i*m+j]
			v.Mul(dn, a[i*w+n+j])
			for l := i + 1; l < n; l++ {
				if c := a[i*w+l]; c.Sign() != 0 {
					v.Sub(v, t.Mul(c, y[l*m+j]))
				}
			}
			v.QuoRem(v, a[i*w+i], &rem)
		}
	}
	det = new(big.Int).Set(dn)
	if neg {
		det.Neg(det)
		for _, v := range y {
			v.Neg(v)
		}
	}
	return det, true
}

func stripCommonTwos(p []*big.Int) {
	shift := ^uint(0)
	for _, v := range p {
		if v.Sign() != 0 {
			shift = min(shift, v.TrailingZeroBits())
		}
		if shift == 0 {
			return
		}
	}
	if shift != ^uint(0) {
		for _, v := range p {
			v.Rsh(v, shift)
		}
	}
}

// newtonAscending returns the ascending coefficients of the polynomial of
// degree < len(y) taking the values y at the distinct nodes xs.
func newtonAscending(xs []int64, y []*big.Int) []*big.Rat {
	q := len(y)
	c := make([]*big.Rat, q)
	for k, v := range y {
		c[k] = new(big.Rat).SetInt(v)
	}
	for j := 1; j < q; j++ {
		for k := q - 1; k >= j; k-- {
			c[k].Sub(c[k], c[k-1])
			c[k].Quo(c[k], big.NewRat(xs[k]-xs[k-j], 1))
		}
	}
	poly := make([]*big.Rat, q)
	for k := range poly {
		poly[k] = new(big.Rat)
	}
	poly[0].Set(c[q-1])
	t := new(big.Rat)
	for k := q - 2; k >= 0; k-- {
		xk := big.NewRat(xs[k], 1)
		for d := q - 1; d >= 1; d-- {
			poly[d].Sub(poly[d-1], t.Mul(poly[d], xk))
		}
		poly[0].Sub(c[k], t.Mul(poly[0], xk))
	}
	return poly
}

// lowestNonzero returns the order and value of the lowest nonzero
// coefficient of an ascending polynomial, order −1 when it is identically 0.
func lowestNonzero(c []*big.Rat) (int, *big.Rat) {
	for k, v := range c {
		if v.Sign() != 0 {
			return k, v
		}
	}
	return -1, nil
}

// deflateBlockAt applies x_K = Z·y to the states blk of (A, B, C), with
// Z the real Schur vectors of A_KK ordered so the eigenvalues nearest x0
// lead, and updates abs with the magnitudes of the sums it forms. Every
// eigenvalue within guard = √ε·max(‖A_KK‖, 1) of x0 is set to x0 exactly,
// its strictly lower part zeroed; false when a zeroed or shifted entry
// exceeds guard (a 2×2 bump of a defective pair) or x0·I − T on the rest
// is worse conditioned than a regular solve allows.
func deflateBlockAt(A, B, C *mat.Dense, abs *laurentAbs, blk []int, x0 float64) bool {
	r := len(blk)
	_, m := B.Dims()
	p, _ := C.Dims()
	n, _ := A.Dims()
	aRaw := A.RawMatrix()
	t := make([]float64, r*r)
	for ii, k := range blk {
		for jj, l := range blk {
			t[ii*r+jj] = aRaw.Data[k*aRaw.Stride+l]
		}
	}
	guard := math.Sqrt(eps()) * math.Max(mat.Norm(mat.NewDense(r, r, t), math.Inf(1)), 1)
	z := make([]float64, r*r)
	wr, wi := make([]float64, r), make([]float64, r)
	bwork := make([]bool, r)
	query := make([]float64, 1)
	impl.Dgees(lapack.SchurHess, lapack.SortNone, nil, r, t, r, wr, wi, z, r, query, -1, bwork)
	work := make([]float64, int(query[0]))
	if _, ok := impl.Dgees(lapack.SchurHess, lapack.SortNone, nil, r, t, r, wr, wi, z, r, work, len(work), bwork); !ok {
		return false
	}
	dists := make([]float64, r)
	for i := range r {
		dists[i] = cmplx.Abs(complex(wr[i]-x0, wi[i]))
	}
	lim := -1.0
	for _, v := range dists {
		if v <= guard {
			lim = max(lim, v)
		}
	}
	if lim < 0 {
		return false
	}
	tc, zc := slices.Clone(t), slices.Clone(z)
	d, err := orderSchurGroupFirst(tc, zc, r, func(e complex128) bool { return cmplx.Abs(e-complex(x0, 0)) <= lim })
	if err != nil {
		return false
	}
	if d < r {
		rest := mat.NewDense(r-d, r-d, nil)
		rr := rest.RawMatrix()
		for i := d; i < r; i++ {
			for j := d; j < r; j++ {
				v := -tc[i*r+j]
				if i == j {
					v += x0
				}
				rr.Data[(i-d)*rr.Stride+j-d] = v
			}
		}
		var lu mat.LU
		lu.Factorize(rest)
		if !(lu.Cond() <= mat.ConditionTolerance) {
			return false
		}
	}
	for i := range d {
		for j := range i {
			if math.Abs(tc[i*r+j]) > guard {
				return false
			}
			tc[i*r+j] = 0
		}
		if math.Abs(tc[i*r+i]-x0) > guard {
			return false
		}
		tc[i*r+i] = x0
	}
	absA, absB, absC := abs.a.RawMatrix(), abs.b.RawMatrix(), abs.c.RawMatrix()
	for ii, k := range blk {
		for jj, l := range blk {
			aRaw.Data[k*aRaw.Stride+l] = tc[ii*r+jj]
			absA.Data[k*absA.Stride+l] = math.Abs(tc[ii*r+jj])
		}
	}
	inK := make([]bool, n)
	for _, k := range blk {
		inK[k] = true
	}
	buf, mbuf := make([]float64, r), make([]float64, r)
	rowTimesZ := func(v, mv blas64.General, i int) {
		for jj := range r {
			s, ms := 0.0, 0.0
			for ii, k := range blk {
				s += v.Data[i*v.Stride+k] * zc[ii*r+jj]
				ms += mv.Data[i*mv.Stride+k] * math.Abs(zc[ii*r+jj])
			}
			buf[jj], mbuf[jj] = s, ms
		}
		for jj, k := range blk {
			v.Data[i*v.Stride+k], mv.Data[i*mv.Stride+k] = buf[jj], mbuf[jj]
		}
	}
	ztTimesCol := func(v, mv blas64.General, j int) {
		for ii := range r {
			s, ms := 0.0, 0.0
			for jj, k := range blk {
				s += zc[jj*r+ii] * v.Data[k*v.Stride+j]
				ms += math.Abs(zc[jj*r+ii]) * mv.Data[k*mv.Stride+j]
			}
			buf[ii], mbuf[ii] = s, ms
		}
		for ii, k := range blk {
			v.Data[k*v.Stride+j], mv.Data[k*mv.Stride+j] = buf[ii], mbuf[ii]
		}
	}
	for l := range n {
		if !inK[l] {
			rowTimesZ(aRaw, absA, l)
			ztTimesCol(aRaw, absA, l)
		}
	}
	for j := range m {
		ztTimesCol(B.RawMatrix(), absB, j)
	}
	cRaw := C.RawMatrix()
	for i := range p {
		rowTimesZ(cRaw, absC, i)
	}
	return true
}

// tarjanBlocks returns the strongly connected components of the graph with
// an edge k → l when A[k,l] ≠ 0 (x_l drives x_k), each emitted after every
// component it depends on.
func tarjanBlocks(a blas64.General, n int) [][]int {
	index := make([]int, n)
	low := make([]int, n)
	onStack := make([]bool, n)
	for i := range index {
		index[i] = -1
	}
	var stack []int
	var blocks [][]int
	next := 0
	type frame struct{ v, l int }
	for root := range n {
		if index[root] >= 0 {
			continue
		}
		call := []frame{{root, 0}}
		index[root], low[root] = next, next
		next++
		stack = append(stack, root)
		onStack[root] = true
		for len(call) > 0 {
			f := &call[len(call)-1]
			v := f.v
			if f.l < n {
				l := f.l
				f.l++
				if l == v || a.Data[v*a.Stride+l] == 0 {
					continue
				}
				if index[l] < 0 {
					index[l], low[l] = next, next
					next++
					stack = append(stack, l)
					onStack[l] = true
					call = append(call, frame{l, 0})
				} else if onStack[l] {
					low[v] = min(low[v], index[l])
				}
				continue
			}
			call = call[:len(call)-1]
			if len(call) > 0 {
				u := call[len(call)-1].v
				low[u] = min(low[u], low[v])
			}
			if low[v] == index[v] {
				var blk []int
				for {
					x := stack[len(stack)-1]
					stack = stack[:len(stack)-1]
					onStack[x] = false
					blk = append(blk, x)
					if x == v {
						break
					}
				}
				blocks = append(blocks, blk)
			}
		}
	}
	return blocks
}

// structuralClosure grows set to every state driven by a member through a
// nonzero A entry (A[i,k] ≠ 0: x_k drives x_i), or with reverse to every
// state driving a member.
func structuralClosure(a blas64.General, set []bool, reverse bool) {
	n := len(set)
	for changed := true; changed; {
		changed = false
		for i := range n {
			if set[i] {
				continue
			}
			for k := range n {
				v := a.Data[i*a.Stride+k]
				if reverse {
					v = a.Data[k*a.Stride+i]
				}
				if set[k] && v != 0 {
					set[i] = true
					changed = true
					break
				}
			}
		}
	}
}

// dcGainIOScaled returns sys with B, C scaled by ioPow2Scales and D
// zeroed; any smaller scale lets a small internal coupling push a transfer
// numerator under the limit's absolute coefficient floor. Models already at
// that scale are returned as they are, D included.
func (sys *System) dcGainIOScaled() (*System, []float64, []float64) {
	_, m, p := sys.Dims()
	inScale, outScale, unit := ioPow2Scales(sys.A, sys.B, sys.C)
	if unit {
		return sys, inScale, outScale
	}
	b, c := mat.DenseCopyOf(sys.B), mat.DenseCopyOf(sys.C)
	applyIOScales(b, c, inScale, outScale)
	return &System{A: sys.A, B: b, C: c, D: mat.NewDense(p, m, nil), Dt: sys.Dt}, inScale, outScale
}

// ioPow2Scales returns exact powers of two (capped at 2¹⁰²³) for each
// column j of B and row i of C, bringing each nonzero one whose max-abs
// entry has a smaller binary exponent than max(‖A‖, 1) up to about
// max(‖A‖, 1). unit reports that every scale is 1.
func ioPow2Scales(a, b, c *mat.Dense) (inScale, outScale []float64, unit bool) {
	n, _ := a.Dims()
	_, m := b.Dims()
	p, _ := c.Dims()
	scales := make([]float64, m+p)
	inScale, outScale = scales[:m], scales[m:]
	sbRaw, scRaw := b.RawMatrix(), c.RawMatrix()
	for k := range n {
		for j, v := range sbRaw.Data[k*sbRaw.Stride : k*sbRaw.Stride+m] {
			inScale[j] = math.Max(inScale[j], math.Abs(v))
		}
	}
	for i := range p {
		for _, v := range scRaw.Data[i*scRaw.Stride : i*scRaw.Stride+n] {
			outScale[i] = math.Max(outScale[i], math.Abs(v))
		}
	}
	target := math.Max(denseNorm(a), 1)
	_, targetExp := math.Frexp(target)
	finite := !math.IsInf(target, 0) && !math.IsNaN(target)
	unit = true
	for k, v := range scales {
		scales[k] = 1
		if !finite || v == 0 || !(v < target) {
			continue
		}
		if _, e := math.Frexp(v); e < targetExp {
			scales[k] = math.Ldexp(1, min(targetExp-e, 1023))
			unit = false
		}
	}
	return inScale, outScale, unit
}

// applyIOScales scales column j of b by inScale[j] and row i of c by
// outScale[i] in place.
func applyIOScales(b, c *mat.Dense, inScale, outScale []float64) {
	bRaw, cRaw := b.RawMatrix(), c.RawMatrix()
	for k := range bRaw.Rows {
		row := bRaw.Data[k*bRaw.Stride : k*bRaw.Stride+bRaw.Cols]
		for j, s := range inScale {
			row[j] *= s
		}
	}
	for i, s := range outScale {
		row := cRaw.Data[i*cRaw.Stride : i*cRaw.Stride+cRaw.Cols]
		for k := range row {
			row[k] *= s
		}
	}
}

// dcGainByDecoupledSingularModes takes modes with A_kk within
// dcGainMatrixTol of x0 and row and column below it as decoupled integrators.
// sure reports that every such mode is exactly x0 and exactly decoupled, no
// term was dropped as below the tolerance, and no residue sum mixes signs,
// so its Inf signs are those of the float model. finiteProven reports
// that solveDCRegular certified the regular part and every finite entry
// passes dcZeroRule, so each is the float model's gain to within its own
// terms' rounding.
func (sys *System) dcGainByDecoupledSingularModes() (gain *mat.Dense, ok, sure, finiteProven bool) {
	n, m, p := sys.Dims()
	target := 0.0
	if sys.IsDiscrete() {
		target = 1.0
	}
	tol := dcGainMatrixTol(sys.A)
	singular := make([]bool, n)
	regularCount := 0
	sure = true
	for k := range n {
		if math.Abs(sys.A.At(k, k)-target) <= tol && rowColDecoupledAt(sys.A, k, tol) {
			singular[k] = true
			sure = sure && sys.A.At(k, k) == target && rowColDecoupledAt(sys.A, k, 0)
			continue
		}
		regularCount++
	}
	if regularCount == n {
		return nil, false, false, false
	}

	regular := make([]int, 0, regularCount)
	for k := range n {
		if !singular[k] {
			regular = append(regular, k)
		}
	}

	gain = denseCopySafe(sys.D, p, m)
	var tau []float64
	if regularCount > 0 {
		Areg := mat.NewDense(regularCount, regularCount, nil)
		Breg := mat.NewDense(regularCount, m, nil)
		Creg := mat.NewDense(p, regularCount, nil)
		for ri, srcRow := range regular {
			for ci, srcCol := range regular {
				Areg.Set(ri, ci, sys.A.At(srcRow, srcCol))
			}
			for j := range m {
				Breg.Set(ri, j, sys.B.At(srcRow, j))
			}
			for i := range p {
				Creg.Set(i, ri, sys.C.At(i, srcRow))
			}
		}

		r := solveDCRegular(nil, Areg, Breg, Creg, gain, target, true)
		if r.solveErr != nil || r.overflow || r.g == nil {
			return nil, false, false, false
		}
		gain, tau = r.g, r.tau
		finiteProven = r.certified
	} else {
		finiteProven = true
	}

	residue := mat.NewDense(p, m, nil)
	signs := make([]int, p*m)
	for k := range n {
		if !singular[k] {
			continue
		}
		for i := range p {
			c := sys.C.At(i, k)
			if math.Abs(c) <= tol {
				sure = sure && c == 0
				continue
			}
			for j := range m {
				coeff := c * sys.B.At(k, j)
				if math.Abs(coeff) > tol {
					residue.Set(i, j, residue.At(i, j)+coeff)
					sg := signInt(coeff)
					sure = sure && signs[i*m+j] != -sg
					signs[i*m+j] = sg
				} else {
					sure = sure && coeff == 0
				}
			}
		}
	}
	for i := range p {
		for j := range m {
			coeff := residue.At(i, j)
			if math.Abs(coeff) > tol {
				gain.Set(i, j, math.Inf(signInt(coeff)))
			} else {
				sure = sure && coeff == 0
			}
		}
	}
	if finiteProven && tau != nil {
		raw := gain.RawMatrix()
		for i := range p {
			for j := range m {
				if v := raw.Data[i*raw.Stride+j]; !math.IsInf(v, 0) && !dcZeroRule(v, tau[i*m+j]) {
					finiteProven = false
				}
			}
		}
	}
	return gain, true, sure, finiteProven
}

// hasZeroLine reports whether a − shift·I has an exactly zero row or column.
// pencilHasZeroLine reports a row or column of x0·E − A, E nil for the
// identity, that is exactly zero.
func pencilHasZeroLine(E, A *mat.Dense, x0 float64) bool {
	if E == nil || x0 == 0 {
		return hasZeroLine(A, x0)
	}
	ar, er := A.RawMatrix(), E.RawMatrix()
	n := ar.Rows
	for k := range n {
		row, col := true, true
		for j := 0; j < n && (row || col); j++ {
			row = row && x0*er.Data[k*er.Stride+j] == ar.Data[k*ar.Stride+j]
			col = col && x0*er.Data[j*er.Stride+k] == ar.Data[j*ar.Stride+k]
		}
		if row || col {
			return true
		}
	}
	return false
}

func hasZeroLine(a *mat.Dense, shift float64) bool {
	raw := a.RawMatrix()
	n := raw.Rows
	for k := range n {
		row, col := true, true
		for j := 0; j < n && (row || col); j++ {
			r, c := raw.Data[k*raw.Stride+j], raw.Data[j*raw.Stride+k]
			if j == k {
				r -= shift
				c = r
			}
			row = row && r == 0
			col = col && c == 0
		}
		if row || col {
			return true
		}
	}
	return false
}

func rowColDecoupledAt(a *mat.Dense, k int, tol float64) bool {
	n, _ := a.Dims()
	for i := range n {
		if i == k {
			continue
		}
		if math.Abs(a.At(k, i)) > tol || math.Abs(a.At(i, k)) > tol {
			return false
		}
	}
	return true
}

func dcGainMatrixTol(m *mat.Dense) float64 {
	return 100 * eps() * math.Max(denseNorm(m), 1)
}

func dcGainFromTransferFunction(tf *TransferFunc) *mat.Dense {
	p, m := tf.Dims()
	point := 0.0
	if tf.Dt > 0 {
		point = 1.0
	}
	gain := mat.NewDense(p, m, nil)
	for i := range p {
		for j := range m {
			gain.Set(i, j, rationalLimitAtReal(tf.Num[i][j], tf.Den[i], point))
		}
	}
	return gain
}

func rationalLimitAtReal(num, den []float64, point float64) float64 {
	numMult, numValue, numZero := polynomialRootMultiplicityValue(num, point)
	if numZero {
		return 0
	}
	denMult, denValue, denZero := polynomialRootMultiplicityValue(den, point)
	if denZero {
		return math.NaN()
	}
	if denMult > numMult {
		return math.Inf(signInt(numValue / denValue))
	}
	if denMult < numMult {
		return 0
	}
	return numValue / denValue
}

func polynomialRootMultiplicityValue(poly []float64, root float64) (multiplicity int, value float64, zero bool) {
	p := trimLeadingNearZero(poly, dcGainPolyTol(poly))
	if len(p) == 0 {
		return 0, 0, true
	}
	tol := dcGainPolyTol(p)
	for len(p) > 1 {
		q, rem := deflateRealRoot(p, root)
		if math.Abs(rem) > tol {
			break
		}
		multiplicity++
		p = trimLeadingNearZero(q, tol)
		if len(p) == 0 {
			return multiplicity, 0, true
		}
		tol = dcGainPolyTol(p)
	}
	return multiplicity, real(Poly(p).Eval(complex(root, 0))), false
}

func deflateRealRoot(poly []float64, root float64) ([]float64, float64) {
	q := make([]float64, len(poly)-1)
	q[0] = poly[0]
	for i := 1; i < len(q); i++ {
		q[i] = poly[i] + root*q[i-1]
	}
	rem := poly[len(poly)-1] + root*q[len(q)-1]
	return q, rem
}

func trimLeadingNearZero(poly []float64, tol float64) []float64 {
	start := 0
	for start < len(poly) && math.Abs(poly[start]) <= tol {
		start++
	}
	return poly[start:]
}

func dcGainPolyTol(poly []float64) float64 {
	scale := 1.0
	for _, v := range poly {
		if a := math.Abs(v); a > scale {
			scale = a
		}
	}
	return 100 * eps() * scale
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
// follow MATLAB: proper singular-E models are reduced to an explicit model
// plus feedthrough, improper ones return ErrImproperModel. A delay-free
// descriptor whose stored E fails the rank test but whose balanced pencil
// recovers full rank and n finite poles uses that equivalent realization
// for Step and Impulse, with ErrAccuracyUnverified if the stored pencil
// certifies a polynomial part. If that route fails, a stored-model response
// comes with ErrAccuracyUnverified. An E singular
// within the rank floor counts as singular: where the reduction removes
// the algebraic part, a nil error means the response of that singular-E
// model, the one TransferFunction and IsProper return, whose algebraic
// part acts at once, at t = 0 and at every input jump. A continuous
// delay-free model whose full-rank E is too ill-conditioned for E⁻¹A (as
// in TransferFunction, LU condition estimate 1e4 or more, with I/O delays
// too) is simulated from its generalized Schur parts,
// so the response follows the poles of the pencil (A, E) and a nil error
// means the response of a model within the rounding of the stored data;
// as in MATLAB, its I/O delays shift the delay-free response. The split is
// certified for the input columns of the response returned: B for Step,
// Lsim's forced part and Impulse, [E·x0, A·x0] for Initial and Lsim's free
// part, so Initial can certify where Step refuses, and the reverse. Where
// the stiff and slow modes cannot be separated reliably (the split is not
// certified), Step, Lsim, Impulse and Initial of a delay-free model return
// an error wrapping ErrSchurFailed and no response from a condition
// estimate of 1e6; below it they return the response of the LU fold with
// an error wrapping ErrAccuracyUnverified, or the ErrSchurFailed error and
// no response when a sample of it is not finite (Lsim from a nonzero x0
// does so when either split is refused); with I/O delays the same holds
// for Step, Lsim and Initial, while Impulse returns ErrSchurFailed at any
// condition estimate. With a condition estimate from 1e4 to below 1e6,
// with or without I/O delays, the fold's response is unverified wherever
// the parts do not apply or cannot be put in real Schur form (a diagonal E
// included): there only certified parts return a nil error. A full-rank E
// with a condition estimate of 1e6 or more whose parts do not apply, such
// as a badly scaled diagonal E (E = diag(I, εI) of a singular perturbation
// model) that equilibration makes well conditioned, or one whose
// generalized Schur form zeroes the stiff part's E, is simulated by the LU
// fold and returns its response with an error wrapping
// ErrAccuracyUnverified: no certificate covers that route, and the
// explicit fold holds the slow modes only to cond(E)·ε.
// Continuous models with equal internal delays use the method of
// steps within the chain budget. For delayed state feedback with D22 = 0
// and no external shifts, a short history of earlier samples
// can replace the full chain on long horizons. When neither chain fits,
// a single feedback delay with D22 = 0 can use collocation within the
// work budget. SISO systems without external shifts can use Gauss
// collocation on uniform cells. For an isolated fast decaying mode,
// Radau cells resolve the transient after each delay, including on
// models with multiple inputs, outputs or external shifts. Step keeps
// the requested grid. Orders 16 and 20 must agree within sqrt(ε) of
// each channel's peak. This check gives no bound on the true error.
// Otherwise Step uses a zero-order hold (ZOH) on the delay channels,
// as it does for unequal delays. This hold has O(dt) error for smooth
// signals. Feedback can amplify it far beyond dt·ρ, where ρ is the
// largest slow pole modulus of the pencil. A fast mode feeding the
// delay channel can shift a sample by the size of its jump just after
// a delay event. A nil error on the hold gives no bound on that bias.
// For a continuous descriptor with internal delays and LU condition
// estimate of E at least 1e4, only certified generalized Schur parts
// can return a nil error. With active feedback through a common delay,
// Step uses the method of steps on these parts within the work budget.
// If the parts use a hold, its ZOH model must pass the DC check of C2D.
// A failed DC check or the LU fold of E returns the response with an
// error wrapping ErrAccuracyUnverified. A refused split at a condition
// estimate of at least 1e6 returns ErrSchurFailed.
// Even below a condition estimate of 1e4, folding can lose a slow
// mode when E⁻¹A is large. For up to 24 states, Step, Impulse, Initial
// and Lsim may then separate fast modes of the original pencil before
// sampling. With internal delays the same fallback can apply below 1e6.
// This does not change the rank decision or clear a split warning.
// A continuous explicit model whose A is stiff on the sample grid
// (‖A‖₁·dt ≥ 1e3) and not quasi-triangular is held, for Step, Impulse,
// Initial and Lsim alike, in coordinates that balance A by powers of two
// and, where A is still stiff, in its real Schur form, with B scaled to the
// balanced A, so the stiff modes are split off. Where the Schur form mixes
// slow and stiff modes, it holds the slow ones only to about ε·‖A‖, and the
// response returns with an error wrapping ErrAccuracyUnverified unless
// 4(n+5)ε·‖A‖₂·κ·tFinal ≤ 2.5e-8, κ the largest eigenvalue condition
// number of the balanced A; the same bound applies where the balanced A
// is stiff in norm only and held by one exponential. A forced response of
// such a model with I/O delays returns with that error too, as does the
// response of a model whose quasi-triangular A is stiff in its spectrum
// (ρ(A)·dt ≥ 1e3) but cannot be split, and a response of such a model
// whose output peak is so far below the normal float64 range that (n+5)
// units of 2⁻¹⁰⁷⁴ exceed 2.5e-8 of it (a peak of 0 included, unless C or
// the drive is zero, when the output is exactly zero).
// Step uses power-of-two coordinates for state or output scales outside
// 2^±512. The state scale estimates the largest entry of B relative to
// A (the largest entry of x0 for Initial). The output scale multiplies
// that by the largest entry of C. A continuous hold also rescales when
// B dominates A by at least 16 binary orders, including within a slow
// block of a stiff split. Internal delays and A graded beyond 2^459
// retain their own coordinates.
// If scaling would round a coefficient or x0, or mapping back would
// overflow, a finite result in stored coordinates is returned with
// ErrAccuracyUnverified when available. A peak below the subnormal
// accuracy threshold above also carries that warning unless the driven
// states have no path to any output and there is no direct contribution.
// For a non-mixing stiff Schur form or a badly scaled triangular hold,
// when balancing A, B and C could amplify an ulp beyond 2.5e-8, the
// response must agree within 2.5e-8 of its peak under that change of
// coordinates. An explicit discrete recursion without internal delays
// whose one-norm allows that much growth is checked in slightly rounded
// coordinates. When state or output scaling could underflow a discrete
// product, the result is also checked against a simulation in the
// original coordinates. Scaled descriptor responses use the same check
// because solving with E can erase a scaled input.
// A failed check returns the response with ErrAccuracyUnverified.
//
// tFinal = 0 selects the horizon automatically from the poles and delays, as
// MATLAB step(sys): seven time constants of the slowest pole plus the
// delays, at most 1e4. An unstable explicit model instead takes seven time
// constants of its fastest-growing pole, so the response shows the
// divergence (growth about e⁷) without leaving float64 range. So does a
// descriptor with full-rank E as in ToExplicit, including its I/O delay
// span, and
// a continuous model with internal delays that IsStable finds unstable,
// from the growing poles of its zero-delay approximation; other descriptor
// and internal-delay models keep the slowest-pole horizon. On an
// ill-conditioned E a nil error promises the response of a model within the
// rounding of E (σmin(E) moved by at most n·eps(σmax(E))), not of the
// stored E, whose fast modes that rounding moves. On a delay-free
// descriptor, ErrAccuracyUnverified also accompanies a capped automatic
// grid that misses a fast step transient, or a small SISO reduction
// that disagrees with the rank floor or a direct transfer replay.
// A negative or non-finite tFinal returns ErrInvalidArgument. A model without
// inputs or outputs returns ErrDimensionMismatch. A proper singular-E descriptor whose reduction
// TransferFunction does not verify returns its response with an error
// wrapping ErrAccuracyUnverified. Where TransferFunction certifies the
// exact tier's model instead (see TransferFunction), an improper one
// returns ErrImproperModel and a proper one the float response as before,
// or ErrDescriptorSingular when the float reduction calls it improper.
// A response with a sample beyond float64 range (an unstable model over a
// long horizon, or a kept stiff unstable mode) returns an error wrapping
// ErrOverflow and no response. An unrepresentable grid or response size
// returns ErrDimensionMismatch. A nonfinite automatic horizon returns
// ErrInvalidArgument.
func Step(sys *System, tFinal float64) (*TimeResponse, error) {
	return StepContext(context.Background(), sys, tFinal)
}

// StepContext is like [Step] with cancellation between sample batches.
// Cancellation returns nil and ctx.Err(). A nil context returns ErrInvalidArgument.
func StepContext(ctx context.Context, sys *System, tFinal float64) (*TimeResponse, error) {
	return runResponse(ctx, "Step", func() (*TimeResponse, error) {
		if err := requireTimeResponse("Step", sys, tFinal); err != nil {
			return nil, err
		}
		run := stiffChecked("Step", true, zeroInputDrive, func(sys *System, _ *mat.VecDense, tFinal float64) (*TimeResponse, error) {
			return stepRun(ctx, sys, tFinal)
		})
		return descriptorInputResponse(sys, tFinal, stepResponse, func(sys *System, tFinal float64) (*TimeResponse, error) {
			return scaledTimeRun("Step", sys, nil, tFinal, true, nil, run)
		})
	})
}

func stepRun(ctx context.Context, sys *System, tFinal float64) (*TimeResponse, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	rg := sys.chainRegime()
	if rg.kind == regimeExact && rg.v.polyDeg > 0 {
		return nil, fmt.Errorf("Step: descriptor has a polynomial part of degree %d: %w", rg.v.polyDeg, ErrImproperModel)
	}
	resp, err := step(ctx, sys, autoHorizon(sys, tFinal))
	resp, err = boundedTimeResponse("Step", resp, err)
	if rg.kind == regimeExact && errors.Is(err, ErrImproperModel) {
		return nil, fmt.Errorf("Step: float reduction disagrees with the certified proper model: %w", ErrDescriptorSingular)
	}
	if err == nil && sys.reductionUnverified() {
		err = fmt.Errorf("Step: descriptor reduction: %w", ErrAccuracyUnverified)
	}
	return resp, err
}

func step(ctx context.Context, sys *System, tFinal float64) (*TimeResponse, error) {
	caller := sys
	var zs zeroStateForm
	var zsErr error
	formed := false
	ex, _, parts, fold, err := stiffLFTSampledAuto(sys, nil, func(out *System) float64 {
		_, dt, _ := newTimeResponsePlanner(out).grid(tFinal, 0)
		return dt
	}, func() bool {
		formed = true
		if zs, zsErr = sys.zeroStateResponseForm(); zsErr != nil {
			return true
		}
		t, dt, err := newTimeResponsePlanner(zs.sys).grid(tFinal, 0)
		return err != nil || delayChainWithinBudget(zs.sys, dt, len(t), 1, delayShiftCount(zs.sys))
	})
	if err != nil {
		return nil, fmt.Errorf("Step: %w", err)
	}
	if parts {
		sys, zs = ex, zeroStateForm{sys: ex}
		if stiffLFTChain(caller) {
			if resp, ok, err := delayChainAuto(ctx, sys, tFinal, stepResponse); err != nil {
				return nil, fmt.Errorf("Step: %w", err)
			} else if ok {
				return zs.result("Step", resp)
			}
		}
	} else {
		if !formed {
			zs, zsErr = sys.zeroStateResponseForm()
		}
		if zsErr != nil {
			return nil, fmt.Errorf("Step: %w", zsErr)
		}
		zs.fold = zs.fold.either(fold)
		sys = zs.sys
		if resp, ok, err := delayChainAuto(ctx, sys, tFinal, stepResponse); err != nil {
			return nil, fmt.Errorf("Step: %w", err)
		} else if ok {
			return zs.result("Step", resp)
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	plan, err := timeResponsePlanner{sys: sys, folded: caller.IsDescriptor(), parts: zs.parts, explicit: zs.explicit}.auto(tFinal, 0)
	if err != nil {
		return nil, fmt.Errorf("Step: %w", err)
	}
	resp, err := plan.foldedInputResponse(ctx, stepResponse, zs.shift, &zs.fold)
	if err != nil {
		return nil, fmt.Errorf("Step: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if parts {
		zs.fold = partsHoldVerdict(caller, plan.sim)
	} else if caller.IsDescriptor() {
		zs.fold.checkResponse(ctx, sys, resp, stepResponse)
	}
	return zs.result("Step", resp)
}

// partsHoldVerdict is the verdict on a response simulated from sim, the
// ZOH model of the certified pencil parts of the stiff internal-delay
// descriptor sys (stiffLFTSampledAuto, stiffLFTSampledWithin): unverified
// unless holdGate of sys passes sim. A fast mode feeding the delay channel
// can move the held response by the size of its jump at the sample after
// each delay event, which the parts' certificate does not see.
func partsHoldVerdict(sys, sim *System) foldVerdict {
	if err := newHoldGate(sys).check(sim); err != nil {
		return foldVerdict{uncertified: true, why: fmt.Sprintf("ZOH model of the pencil parts not verified: %v", err)}
	}
	return foldVerdict{}
}

// Impulse returns the impulse response of each input channel. For
// continuous models the Dirac feedthrough D·δ(t) is dropped and y(0) = C·B,
// as in MATLAB; for a proper singular-E descriptor model D includes the
// algebraic part's static gain. A continuous model whose input feeds an internal delay
// directly (LFT.D21 ≠ 0) carries delayed Diracs and returns
// ErrInternalDelayImpulse; MATLAB's impulse rejects every continuous
// internal-delay model, while this library samples the D21 = 0 case (exactly
// for one common delay length within the chain budget, else by the
// approximate ZOH discretization). A continuous descriptor with internal
// delays, D21 = 0 and a full-rank E with an LU condition estimate of 1e4
// or more uses an explicit realization of E⁻¹A. Below 1e6 this can
// separate fast modes as in Step. Off the exact chain, without I/O
// delays, each input's response is the free response from
// x(0⁺) = (E⁻¹B)_j with zero delay history, sampled as Initial; a nil
// error then means that response below 1e6, while from 1e6 the fold is
// outside its certificate and the response comes with an error wrapping
// ErrAccuracyUnverified on either route (with I/O delays, off the chain
// from 1e4). Continuous models without internal
// delays are sampled exactly as C·e^{A·t}·B, shifted by their I/O delays.
// A descriptor whose E is singular within the rank floor follows the
// E-singular model, as in Step: a nil error means the impulse response of
// that model, whose algebraic part responds at once. The routes of an
// ill-conditioned E (the pencil parts, a refused split, the unverified LU
// fold) and tFinal (including the default horizon of unstable descriptor and
// internal-delay models and what a nil promises on an ill-conditioned E),
// models without inputs or outputs, a proper singular-E descriptor whose
// reduction TransferFunction does not verify (its response with an error
// wrapping ErrAccuracyUnverified) and a response beyond float64 range are
// handled as in Step.
func Impulse(sys *System, tFinal float64) (*TimeResponse, error) {
	if err := requireTimeResponse("Impulse", sys, tFinal); err != nil {
		return nil, err
	}
	return descriptorInputResponse(sys, tFinal, impulseResponse, impulseResponseOf)
}

func impulseResponseOf(sys *System, tFinal float64) (*TimeResponse, error) {
	return scaledTimeRun("Impulse", sys, nil, tFinal, true, nil, stiffChecked("Impulse", false, zeroInputDrive, impulseRun))
}

func impulseRun(sys *System, _ *mat.VecDense, tFinal float64) (*TimeResponse, error) {
	resp, err := impulse(sys, tFinal)
	resp, err = boundedTimeResponse("Impulse", resp, err)
	if err == nil && sys.reductionUnverified() {
		err = fmt.Errorf("Impulse: descriptor reduction: %w", ErrAccuracyUnverified)
	}
	return resp, err
}

func impulse(sys *System, tFinal float64) (*TimeResponse, error) {
	tFinal = autoHorizon(sys, tFinal)
	var r pencilRoute
	if sys.IsContinuous() && !sys.HasDelay() {
		r = newPencilRoute(stiffDescriptorParts(sys))
	} else if sp, ok := stiffContinuousDescriptorParts(sys); ok {
		r = newPencilRoute(sp, ok)
	} else if sys.LFT == nil && (sp.foldUncertified || ioDelayBand(sys)) {
		r.fold = foldVerdict{uncertified: true}
	}
	if r.keep {
		if r.err != nil {
			return nil, fmt.Errorf("Impulse: %w", r.err)
		}
		resp, err := stiffDescriptorImpulse(sys, r.parts, tFinal)
		if err != nil {
			return nil, fmt.Errorf("Impulse: %w", err)
		}
		return resp, nil
	}
	resp, v, err := foldImpulse(sys, tFinal)
	if err != nil {
		return nil, err
	}
	return r.fold.either(v).result("Impulse", resp)
}

// foldImpulse is the impulse response of sys on the automatic grid to
// tFinal through timeResponseForm, the explicit form of a full-rank E, with its
// verdict. A continuous descriptor with internal delays and a full-rank E
// whose LU condition estimate is illConditionedECond or more (stiffLFTFold)
// takes the fold's exact delay chain where it fits, else, without I/O
// delays, the free response of the fold from each column of its B
// (foldInitial): the step form of impulseAsStepModel would cancel C·B
// against a state of size cond(E). From foldAccurateECond the fold is
// outside its certificate, and with I/O delays the step form is kept
// unverified off the chain.
func foldImpulse(sys *System, tFinal float64) (*TimeResponse, foldVerdict, error) {
	folded := sys.IsDescriptor()
	stiff, cond := stiffLFTFold(sys)
	var fold foldVerdict
	sys, _, reduced, shift, err := sys.timeResponseFormScaled(nil, false)
	if err = fold.capture(err); err != nil {
		return nil, foldVerdict{}, fmt.Errorf("Impulse: %w", err)
	}
	stiff = stiff && !reduced
	if stiff && cond >= foldAccurateECond {
		fold = fold.either(foldVerdict{uncertified: true, why: "LU fold's impulse response simulated"})
	}
	kind := impulseResponse
	if sys.IsContinuous() {
		if sys.LFT != nil && sys.HasInternalDelay() && !allZeroDense(sys.LFT.D21) {
			return nil, fold, fmt.Errorf("Impulse: %w", ErrInternalDelayImpulse)
		}
		if resp, ok, err := delayChainAuto(context.Background(), sys, tFinal, impulseResponse); err != nil {
			return nil, fold, fmt.Errorf("Impulse: %w", err)
		} else if ok {
			return resp, fold, nil
		}
		if n, _, _ := sys.Dims(); n > 0 && sys.LFT == nil {
			resp, err := explicitImpulse(sys, tFinal, folded)
			if err != nil {
				return nil, fold, fmt.Errorf("Impulse: %w", err)
			}
			if folded {
				fold.checkResponse(context.Background(), sys, resp, impulseResponse)
			}
			return resp, fold, nil
		}
		if stiff && !hasIODelay(sys) {
			resp, err := freeImpulse(sys, tFinal)
			return resp, fold, err
		}
		if stiff {
			fold = fold.either(foldVerdict{uncertified: true, why: "LU fold's impulse response with I/O delays simulated as a step response"})
		}
		derived, err := impulseAsStepModel(sys)
		if err != nil {
			return nil, fold, fmt.Errorf("Impulse: %w", err)
		}
		sys, kind = derived, stepResponse
	}
	plan, err := prepareAutoTimeResponse(sys, tFinal, 0)
	if err != nil {
		return nil, fold, fmt.Errorf("Impulse: %w", err)
	}

	resp, err := plan.foldedInputResponse(context.Background(), kind, shift, &fold)
	if err != nil {
		return nil, fold, fmt.Errorf("Impulse: %w", err)
	}
	if folded && sys.IsDiscrete() {
		fold.checkResponse(context.Background(), sys, resp, kind)
	}
	return resp, fold, nil
}

// stiffLFTFold reports a continuous descriptor sys with internal delays
// whose E has an LU condition estimate cond of illConditionedECond or more.
func stiffLFTFold(sys *System) (bool, float64) {
	if !sys.IsContinuous() || !sys.IsDescriptor() || !sys.HasInternalDelay() {
		return false, 0
	}
	var lu mat.LU
	lu.Factorize(sys.E)
	cond := lu.Cond()
	return cond >= illConditionedECond, cond
}

// hasIODelay reports a nonzero input, output or I/O delay.
func hasIODelay(sys *System) bool {
	return delayMatrixHasNonzero(sys.Delay) || delaySliceHasNonzero(sys.InputDelay) || delaySliceHasNonzero(sys.OutputDelay)
}

// freeImpulse is the impulse response of the continuous explicit sys
// without I/O delays and with LFT.D21 = 0: for each input j the free
// response from x(0⁺) = B_j with zero delay history (foldInitial), stacked
// as allInputResponse.
func freeImpulse(sys *System, tFinal float64) (*TimeResponse, error) {
	n, m, p := sys.Dims()
	var out *TimeResponse
	for j := range m {
		x0 := mat.NewVecDense(n, nil)
		x0.CopyVec(sys.B.ColView(j))
		resp, _, err := foldInitial(sys, x0, tFinal)
		if err != nil {
			return nil, fmt.Errorf("Impulse: input %d: %w", j, err)
		}
		if out == nil {
			if _, err := checkedGridCount(float64(len(resp.T)-1), m, p); err != nil {
				return nil, fmt.Errorf("Impulse: %w", err)
			}
			out = &TimeResponse{T: resp.T, Y: mat.NewDense(p*m, len(resp.T), nil), OutputName: resp.OutputName}
		}
		for i := range p {
			out.Y.SetRow(j*p+i, resp.Y.RawRowView(i))
		}
	}
	return out, nil
}

// pencilRoute is how a time response of a continuous descriptor follows
// the stiff split of the input columns it answers for (newPencilRoute):
// keep reports that it stays on the pencil, from parts when they are
// certified and else returning err; otherwise it is the LU fold's, with
// fold saying why that is unverified, if it is.
type pencilRoute struct {
	keep     bool
	parts    []*System
	explicit *System
	err      error
	fold     foldVerdict
}

// newPencilRoute is the route of the split sp (ok as returned by
// stiffDescriptorParts or foldInaccurateParts): the parts certified within
// ζ″ ≤ 1; a split refused at an LU condition estimate of E of
// foldAccurateECond or more keeps its error; one refused below it, or parts
// that do not apply from illConditionedECond (stiffSplit.foldUncertified),
// leave the fold unverified. The split certifies only its own columns: (A, E, B, C) for
// the zero-state response, (A, E, [E·x0, A·x0], C) for the free one.
func newPencilRoute(sp stiffSplit, ok bool) pencilRoute {
	if !ok {
		return pencilRoute{fold: foldVerdict{uncertified: sp.foldUncertified}}
	}
	err := sp.within(1)
	switch {
	case err == nil:
		return pencilRoute{keep: true, parts: sp.parts}
	case sp.eCond >= foldAccurateECond:
		return pencilRoute{keep: true, err: err}
	}
	return pencilRoute{fold: foldVerdict{refused: err}}
}

// foldVerdict records a scaling warning or a stiff descriptor verdict.
// refused is a split error below foldAccurateECond. uncertified marks a
// response from illConditionedECond outside the certified parts, with why
// describing what was simulated when the parts would otherwise apply.
type foldVerdict struct {
	warning     error
	refused     error
	uncertified bool
	why         string
}

func (v *foldVerdict) capture(err error) error {
	if errors.Is(err, ErrAccuracyUnverified) {
		v.warning = err
		return nil
	}
	return err
}

// A descriptor can yield a well-resolved explicit model whose subsequent
// hold or recursion is ill-conditioned. Check that model on the actual grid.
func (v *foldVerdict) checkResponse(ctx context.Context, sys *System, resp *TimeResponse, kind standardInputResponse) {
	if v.warning != nil || v.refused != nil || v.uncertified || resp == nil || len(resp.T) < 2 || sys.IsDescriptor() {
		return
	}
	dt := resp.T[1] - resp.T[0]
	if sys.IsContinuous() {
		if stiffTimeRouted(sys, dt) {
			if _, err := checkedStiffTimeForm(sys, dt, resp.T[len(resp.T)-1]-resp.T[0]); err != nil {
				v.warning = fmt.Errorf("stiff folded A: %v: %w", err, ErrAccuracyUnverified)
			}
		}
		return
	}
	if !discreteReplayNeeded(sys, len(resp.T)) {
		return
	}
	alt := (gradedForm{sys: sys}).rounded()
	plan := timeResponsePlan{original: sys, sim: alt.sys, t: resp.T, dt: dt, steps: len(resp.T)}
	other, err := plan.allInputResponse(ctx, kind)
	if err != nil {
		v.warning = fmt.Errorf("folded recursion replay: %v: %w", err, ErrAccuracyUnverified)
		return
	}
	// A larger channel or a later growing mode can hide an earlier error.
	a, b := resp.Y.RawMatrix(), other.Y.RawMatrix()
	for i := range a.Rows {
		peak := 0.
		for j, x := range a.Data[i*a.Stride:][:a.Cols] {
			peak = math.Max(peak, math.Abs(x))
			if !(math.Abs(x-b.Data[i*b.Stride+j]) <= 0.25e-7*peak) {
				v.warning = fmt.Errorf("folded recursion changes under rounding at output row %d sample %d: %w", i, j, ErrAccuracyUnverified)
				return
			}
		}
	}
}

// either is the verdict on a response that sums the responses of v and w.
func (v foldVerdict) either(w foldVerdict) foldVerdict {
	if v.warning == nil {
		v.warning = w.warning
	}
	if v.refused == nil {
		v.refused = w.refused
	}
	if !v.uncertified {
		v.why = w.why
	}
	v.uncertified = v.uncertified || w.uncertified
	return v
}

// result is resp of op under v: with a refused split, the fold's response
// with an error wrapping ErrAccuracyUnverified, or the split's error and no
// response when a sample is not finite; with parts that do not apply, the
// same with ErrOverflow for a sample that is not finite.
func (v foldVerdict) result(op string, resp *TimeResponse) (*TimeResponse, error) {
	if resp == nil || (v.warning == nil && v.refused == nil && !v.uncertified) {
		return resp, nil
	}
	finite := resp.Y == nil || allFiniteDense(resp.Y)
	switch {
	case v.refused != nil && !finite:
		return nil, fmt.Errorf("%s: %w", op, v.refused)
	case v.refused != nil:
		return resp, fmt.Errorf("%s: pencil split refused, fallback simulated: %v: %w", op, v.refused, ErrAccuracyUnverified)
	case !finite:
		return nil, fmt.Errorf("%s: response exceeds float64 range: %w", op, ErrOverflow)
	case v.warning != nil:
		return resp, fmt.Errorf("%s: %w", op, v.warning)
	case v.why != "":
		return resp, fmt.Errorf("%s: stiff E: %s: %w", op, v.why, ErrAccuracyUnverified)
	}
	return resp, fmt.Errorf("%s: stiff descriptor response outside the certified pencil split: %w", op, ErrAccuracyUnverified)
}

// zeroStateForm is the model the zero-state Step and Lsim simulate
// (zeroStateRoute): sys, the certified pencil parts of a descriptor sys
// that stays a descriptor, and fold, the verdict on sys when it is the LU
// fold.
type zeroStateForm struct {
	sys      *System
	parts    []*System
	explicit *System
	fold     foldVerdict
	shift    int
}

// zeroStateResponseForm is timeResponseForm without an initial state,
// except that a continuous descriptor that zeroStateRoute keeps stays a
// descriptor: its poles are then those of the pencil and it is discretized
// from its parts instead of the LU fold E⁻¹A.
func (sys *System) zeroStateResponseForm() (zeroStateForm, error) {
	r := sys.zeroStateRoute()
	if r.keep {
		return zeroStateForm{sys: sys, parts: r.parts, explicit: r.explicit}, nil
	}
	out, _, _, shift, err := sys.timeResponseFormScaled(nil, false)
	err = r.fold.capture(err)
	return zeroStateForm{sys: out, fold: r.fold, shift: shift}, err
}

// zeroStateRoute decides how the zero-state Step and Lsim simulate the
// continuous sys. A delay-free descriptor takes the newPencilRoute of
// stiffDescriptorParts, the stiffPencilSplit gate C2D uses (cond(E) 1e4):
// the LU fold there is off by cond(E)·ε, beyond the rounding of the stored
// data. A route kept with err (parts nil) returns it on discretization. With I/O
// delays the split is that of foldInaccurateParts of the delay-free core,
// simulated through stiffDescriptorExplicit (MATLAB simulates a dss with
// I/O delays as the shifted delay-free response): keep is set, or, where
// the parts do not apply (stiffSplit.foldUncertified), the fold is
// unverified, as without delays; in the band (ioDelayBand) the route is
// ioDelayBandRoute.
func (sys *System) zeroStateRoute() pencilRoute {
	if !sys.IsContinuous() {
		return pencilRoute{}
	}
	if ioDelayBand(sys) {
		return ioDelayBandRoute(sys)
	}
	if sys.HasDelay() {
		sp, ok := foldInaccurateParts(ioDelayFreeCore(sys))
		return pencilRoute{keep: ok, fold: foldVerdict{uncertified: sp.foldUncertified}}
	}
	return newPencilRoute(stiffDescriptorParts(sys))
}

// ioDelayBand reports a continuous descriptor sys with I/O delays and no
// internal ones whose E has an LU condition estimate in the band
// [illConditionedECond, foldAccurateECond). The LU fold's error follows
// ε·‖E⁻¹A‖, which cond(E) does not bound, so there its time responses and
// C2D take the stiffDescriptorParts of the delay-free core, as without
// delays, and Step, Lsim and Initial return a nil error only from the
// certified parts.
func ioDelayBand(sys *System) bool {
	if !sys.IsContinuous() || !sys.IsDescriptor() || sys.LFT != nil || !sys.HasDelay() {
		return false
	}
	var lu mat.LU
	lu.Factorize(sys.E)
	cond := lu.Cond()
	return cond >= illConditionedECond && cond < foldAccurateECond
}

// ioDelayBandRoute is the zero-state route of an ioDelayBand sys: kept,
// with the model as explicit, where stiffDescriptorExplicit assembles
// certified parts (ζ″ ≤ 1, the limit of the discretization Step and Lsim
// take), else the LU fold with
// the refused split's error or, where the parts do not apply or cannot be
// put in real Schur form, unverified.
func ioDelayBandRoute(sys *System) pencilRoute {
	px, ok, err := stiffDescriptorExplicit(sys, C2DMethodZOH, 1, nil)
	if refused, isRefused := errors.AsType[bandSplitRefused](err); isRefused {
		return pencilRoute{fold: foldVerdict{refused: refused.err}}
	}
	if ok {
		return pencilRoute{keep: true, explicit: px}
	}
	return pencilRoute{fold: foldVerdict{uncertified: true}}
}

// withIODelaysOf is a shallow copy of ex with copies of the I/O delays of
// sys: Lsim from a nonzero x0 discretizes the route's model with the delays
// of splitIODelayForInitialState.
func withIODelaysOf(ex, sys *System) *System {
	out := *ex
	out.Delay, out.InputDelay, out.OutputDelay = nil, slices.Clone(sys.InputDelay), slices.Clone(sys.OutputDelay)
	if sys.Delay != nil {
		out.Delay = mat.DenseCopyOf(sys.Delay)
	}
	return &out
}

// result is resp of the zero-state form f for op (foldVerdict.result).
func (f zeroStateForm) result(op string, resp *TimeResponse) (*TimeResponse, error) {
	return f.fold.result(op, resp)
}

// boundedTimeResponse is resp and err of op, or an error wrapping ErrOverflow
// and no response when a sample of resp is not finite: the simulated
// response then exceeds float64 range.
func boundedTimeResponse(op string, resp *TimeResponse, err error) (*TimeResponse, error) {
	if resp == nil || resp.Y == nil || allFiniteDense(resp.Y) {
		return resp, err
	}
	return nil, fmt.Errorf("%s: response exceeds float64 range: %w", op, ErrOverflow)
}

// explicitImpulse is the impulse response of the continuous explicit sys
// without internal delays, sampled exactly as C·e^{A·k·dt}·B, shifted by
// the I/O delays. The step form of impulseAsStepModel would instead cancel
// C·B against the state: with ‖A‖ far above the slow poles (a stiff mode,
// or the fold E⁻¹A of a mildly ill-conditioned E) the tail then carries
// rounding of C·B amplified by 1/(|λ_slow|·dt).
func explicitImpulse(sys *System, tFinal float64, folded bool) (*TimeResponse, error) {
	t, dt, err := newTimeResponsePlanner(sys).grid(tFinal, 0)
	if err != nil {
		return nil, err
	}
	if sys.HasDelay() {
		return shiftedPartsImpulse(sys, []*System{sys}, t, dt, holdExp), nil
	}
	return sampledPartsImpulse(sys, []*System{sys}, t, dt, folded)
}

// stiffContinuousDescriptorParts is stiffDescriptorParts of the
// I/O-delay-free core of a continuous model.
func stiffContinuousDescriptorParts(sys *System) (stiffSplit, bool) {
	if !sys.IsContinuous() {
		return stiffSplit{}, false
	}
	return stiffDescriptorParts(ioDelayFreeCore(sys))
}

// stiffDescriptorImpulse is the impulse response of sys on the automatic
// grid from the parts of stiffDescriptorParts (sampledPartsImpulse). Channel (i, j) of a model with
// I/O delays is the delay-free one shifted by its total delay τ_ij.
func stiffDescriptorImpulse(sys *System, parts []*System, tFinal float64) (*TimeResponse, error) {
	t, dt, err := newTimeResponsePlanner(sys).grid(tFinal, 0)
	if err != nil {
		return nil, err
	}
	if sys.HasDelay() {
		return shiftedPartsImpulse(sys, parts, t, dt, partExp), nil
	}
	return sampledPartsImpulse(sys, parts, t, dt, false)
}

// sampledPartsImpulse is the impulse response on the grid t of the sum of
// the delay-free explicit parts, each sampled exactly as the discrete
// impulse response of (A_d, A_d·B, C, C·B), A_d = e^{A·dt}.
func sampledPartsImpulse(sys *System, parts []*System, t []float64, dt float64, folded bool) (*TimeResponse, error) {
	disc := make([]*System, len(parts))
	own := len(parts) == 1 && parts[0] == sys
	for i, part := range parts {
		d, err := part.impulseZOH(dt, own, folded)
		if err != nil {
			return nil, fmt.Errorf("auto-discretize: %w", err)
		}
		d.B.Mul(d.A, part.B)
		d.D.Mul(part.C, part.B)
		disc[i] = d
	}
	sim, err := parallelExplicit(disc)
	if err != nil {
		return nil, err
	}
	propagateIONames(sim, sys)
	plan := timeResponsePlan{original: sys, sim: sim, t: t, dt: dt, steps: len(t), wasContinuous: true}
	return plan.allInputResponse(context.Background(), impulseResponse)
}

// shiftedPartsImpulse is the impulse response of a model with I/O delays
// from its delay-free explicit parts: y_ij(k·dt) = C·e^{A(k·dt − τ_ij)}·B_j
// of each part, zero before τ_ij, with the exponentials of exp.
func shiftedPartsImpulse(sys *System, parts []*System, t []float64, dt float64, exp expFunc) *TimeResponse {
	_, m, p := sys.Dims()
	tau := effectiveIODelayMatrix(sys, p, m, true)
	Y := mat.NewDense(p*m, len(t), nil)
	rows, taus := make([]int, p), make([]float64, p)
	var ad mat.Dense
	for _, part := range parts {
		pn, _, _ := part.Dims()
		if pn == 0 {
			continue
		}
		exp(&ad, part.A, dt)
		for j := range m {
			x := mat.Col(nil, j, part.B)
			for i := range p {
				rows[i], taus[i] = j*p+i, tau.At(i, j)
			}
			addShiftedPartSamples(context.Background(), Y, rows, taus, part, &ad, x, dt, exp)
		}
	}
	return &TimeResponse{T: t, Y: Y, OutputName: copyStringSlice(sys.OutputName)}
}

// expFunc sets ad to e^{A·dt}.
type expFunc func(ad *mat.Dense, a *mat.Dense, dt float64)

// partExp sets ad to e^{A·dt}.
func partExp(ad *mat.Dense, a *mat.Dense, dt float64) {
	var scaled mat.Dense
	scaled.Scale(dt, a)
	ad.Reset()
	expGuarded(ad, &scaled)
}

// holdExp is partExp by stiffExp when A·dt is stiff, as the ZOH
// discretization takes it, or by stiffTimeExp in balanced Schur
// coordinates when stiffExp does not split a stiff A.
func holdExp(ad *mat.Dense, a *mat.Dense, dt float64) {
	if e, ok := stiffExp(a, dt); ok {
		ad.Reset()
		ad.CloneFrom(e)
		return
	}
	if e, ok := stiffTimeExp(a, dt); ok {
		ad.Reset()
		ad.CloneFrom(e)
		return
	}
	partExp(ad, a, dt)
}

// addShiftedPartSamples adds C_i·e^{A(k·dt − τ_i)}·x of the explicit part,
// ad = e^{A·dt}, to Y[rows[i], k] for every sample k·dt ≥ τ_i, i < len(rows),
// exactly; a τ_i within gridTol samples of the grid is on it.
func addShiftedPartSamples(ctx context.Context, Y *mat.Dense, rows []int, taus []float64, part *System, ad *mat.Dense, x []float64, dt float64, exp expFunc) error {
	_, steps := Y.Dims()
	pn, _, _ := part.Dims()
	yRaw, aRaw, cRaw := Y.RawMatrix(), ad.RawMatrix(), part.C.RawMatrix()
	done := make([]bool, len(rows))
	cur, next := make([]float64, pn), make([]float64, pn)
	var group []int
	for g := range rows {
		if done[g] {
			continue
		}
		tau := taus[g]
		group = group[:0]
		for i := g; i < len(rows); i++ {
			if !done[i] && taus[i] == tau {
				group, done[i] = append(group, i), true
			}
		}
		k0 := delaySteps(math.Ceil(tau/dt-gridTol), steps)
		if k0 >= steps {
			continue
		}
		copy(cur, x)
		if lead := float64(k0)*dt - tau; lead > gridTol*dt {
			var lag mat.Dense
			exp(&lag, part.A, lead)
			v := mat.NewVecDense(pn, next)
			v.MulVec(&lag, mat.NewVecDense(pn, x))
			cur, next = next, cur
		}
		for k := k0; k < steps; k++ {
			if err := sampleContextErr(ctx, k-k0); err != nil {
				return err
			}
			live := false
			for _, i := range group {
				row := cRaw.Data[i*cRaw.Stride : i*cRaw.Stride+pn]
				s := 0.0
				for j, v := range row {
					s += v * cur[j]
				}
				yRaw.Data[rows[i]*yRaw.Stride+k] += s
			}
			for i := range pn {
				row := aRaw.Data[i*aRaw.Stride : i*aRaw.Stride+pn]
				s := 0.0
				for j, v := range row {
					s += v * cur[j]
				}
				next[i] = s
				live = live || s != 0
			}
			if !live {
				break
			}
			cur, next = next, cur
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
	src, err := sys.storedExplicit()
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

// delayChainAuto tries the exponential chain or, for a step, collocation.
// When neither applies it leaves the automatic grid to the hold route.
func delayChainAuto(ctx context.Context, sys *System, tFinal float64, kind standardInputResponse) (*TimeResponse, bool, error) {
	if err := ctx.Err(); err != nil {
		return nil, false, err
	}
	if _, _, ok := delayChainModel(sys); !ok {
		return nil, false, nil
	}
	t, dt, err := newTimeResponsePlanner(sys).grid(tFinal, 0)
	if err != nil {
		return nil, false, err
	}
	Y, ok, err := delayChainStandardResponse(ctx, sys, t, dt, kind)
	if err != nil || !ok {
		return nil, false, err
	}
	return &TimeResponse{T: t, Y: Y, OutputName: copyStringSlice(sys.OutputName)}, true, nil
}

// Initial returns the free response from x0 with zero delay-line history.
// Output delays, including the output share of Delay, delay it; see Simulate.
// As in MATLAB, a descriptor model with singular E rejects a nonzero x0 with
// ErrDescriptorInitialState. A continuous descriptor without internal
// delays whose full-rank E is too ill-conditioned for E⁻¹A (as in Step)
// follows the pencil (A, E): the impulse response of the input E·x0,
// delayed by the output delays. Its split is certified for the columns
// [E·x0, A·x0] (see Step), so Initial can certify a model whose Step
// split is refused, and the reverse; a refused split, and parts that do
// not apply at a condition estimate of 1e4 or more (a badly scaled
// diagonal E), return as in Step.
// Delay-free continuous models are sampled exactly. Equal internal delays
// use the method of steps within the chain budget. As in Step, Initial
// can use collocation for a single feedback delay beyond that
// budget. The remaining cases use a zero-order hold on the delay
// channels, with the same feedback and event errors as Step.
// For a stiff descriptor with internal delays, Initial maps x0 to the
// coordinates of the certified parts. As in Step, active feedback uses
// their exact chain when it fits. The same verification rules apply to
// the hold of the parts and the fallback, including the separation of
// fast modes described in Step.
// A continuous explicit model whose A is stiff
// on the grid is held and verified as in Step, including the refusal of an
// output peak far in the subnormal range. A model whose state scale (that
// of x0) or output scale is beyond 2^±512 is simulated in power-of-two
// coordinates as in Step.
//
// tFinal (including the default horizon of unstable descriptor and
// internal-delay models and what a nil promises on an ill-conditioned E)
// and a response beyond float64 range are handled as in Step. A model
// without outputs returns ErrDimensionMismatch; one without inputs is
// valid.
func Initial(sys *System, x0 *mat.VecDense, tFinal float64) (*TimeResponse, error) {
	return scaledTimeRun("Initial", sys, x0, tFinal, false, nil, stiffChecked("Initial", false, freeZeroDrive, func(sys *System, x0 *mat.VecDense, tFinal float64) (*TimeResponse, error) {
		resp, err := initial(sys, x0, tFinal)
		return boundedTimeResponse("Initial", resp, err)
	}))
}

func initial(sys *System, x0 *mat.VecDense, tFinal float64) (*TimeResponse, error) {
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
	if tFinal == 0 && sys.IsDescriptor() && (sys.HasInternalDelay() || !sys.HasDelay() || descriptorERankDeficient(sys.E)) {
		tFinal = autoHorizon(sys, 0)
	} else if n, _, _ := sys.Dims(); tFinal == 0 && x0.Len() == n {
		if split, err := sys.splitIODelayForInitialState(x0); err == nil {
			free := *split
			free.InputDelay, free.Delay = nil, nil
			tFinal = autoHorizon(&free, tFinal)
		}
	}
	var fold foldVerdict
	if n, _, _ := sys.Dims(); x0.Len() == n {
		if split, err := sys.splitIODelayForInitialState(x0); err == nil {
			r := newPencilRoute(stiffFreeParts(split, x0))
			if r.keep {
				if r.err != nil {
					return nil, fmt.Errorf("Initial: %w", r.err)
				}
				resp, err := stiffDescriptorInitial(split, r.parts, x0, tFinal)
				if err != nil {
					return nil, fmt.Errorf("Initial: %w", err)
				}
				return resp, nil
			}
			fold = r.fold
		}
	}
	resp, v, err := foldInitial(sys, x0, tFinal)
	if err != nil {
		return nil, err
	}
	return fold.either(v).result("Initial", resp)
}

// foldInitial is the free response of sys from x0 on the automatic grid to
// tFinal through timeResponseForm, the explicit form of a full-rank E, or the
// stiff internal-delay route, with the verdict of that route
// (stiffLFTSampledAuto, partsHoldVerdict).
func foldInitial(sys *System, x0 *mat.VecDense, tFinal float64) (*TimeResponse, foldVerdict, error) {
	caller := sys
	stiffLFT := false
	var fold foldVerdict
	var sim *System
	var simX0 *mat.VecDense
	var reduced, formRan bool
	var err error
	if n, _, _ := sys.Dims(); x0.Len() == n {
		ex, xt, ok, v, serr := stiffLFTSampledAuto(sys, x0, func(out *System) float64 {
			free := *out
			free.InputDelay, free.Delay = nil, nil
			_, dt, _ := newFreeResponsePlanner(&free).grid(tFinal, 0)
			return dt
		}, func() bool {
			formRan = true
			if sim, simX0, reduced, _, err = sys.timeResponseFormScaled(x0, true); err != nil && !errors.Is(err, ErrAccuracyUnverified) {
				return true
			}
			free := *sim
			free.InputDelay, free.Delay = nil, nil
			t, dt, err := newFreeResponsePlanner(&free).grid(tFinal, 0)
			return err != nil || delayChainWithinBudget(&free, dt, len(t), 0, delayShiftCount(&free))
		})
		if serr != nil {
			return nil, fold, fmt.Errorf("Initial: %w", serr)
		}
		if ok {
			sys, x0, stiffLFT, formRan = ex, xt, true, false
		}
		fold = v
	}
	if !formRan {
		sim, simX0, reduced, _, err = sys.timeResponseFormScaled(x0, true)
	}
	if err = fold.capture(err); err != nil {
		return nil, fold, fmt.Errorf("Initial: %w", err)
	}
	if reduced {
		simX0 = &mat.VecDense{}
		if n, _, _ := sim.Dims(); n > 0 {
			simX0 = mat.NewVecDense(n, nil)
		}
	}
	x0 = simX0
	free := sim.Copy()
	free.InputDelay = nil
	free.Delay = nil

	if free.IsContinuous() && !free.HasInternalDelay() && !free.IsDescriptor() {
		resp, err := free.continuousFreeResponse(x0, tFinal)
		return resp, fold, err
	}
	if _, _, ok := delayChainModel(free); ok && (!stiffLFT || stiffLFTChain(caller)) {
		t, dt, err := newFreeResponsePlanner(free).grid(tFinal, 0)
		if err != nil {
			return nil, fold, fmt.Errorf("Initial: %w", err)
		}
		Y, ok, err := delayChainForcedResponse(context.Background(), free, x0, nil, dt, len(t))
		if err != nil {
			return nil, fold, fmt.Errorf("Initial: %w", err)
		}
		if ok {
			return &TimeResponse{T: t, Y: Y, OutputName: copyStringSlice(free.OutputName)}, fold, nil
		}
	}

	plan, err := newFreeResponsePlanner(free).auto(tFinal, 0)
	if err != nil {
		return nil, fold, fmt.Errorf("Initial: %w", err)
	}

	ds := plan.sim
	if _, m, _ := ds.Dims(); m == 0 {
		ds = zeroInputModel(ds)
	}
	_, m, _ := ds.Dims()
	resp, err := ds.simulate(context.Background(), mat.NewDense(m, plan.steps, nil), x0, nil)
	if err != nil {
		return nil, fold, fmt.Errorf("Initial: %w", err)
	}

	if stiffLFT {
		fold = partsHoldVerdict(caller, plan.sim)
	}
	return plan.response(resp.Y), fold, nil
}

// stiffFreeParts returns the split of (A, E, [E·x0, A·x0], C, 0) for a
// continuous descriptor: stiffDescriptorParts without delays, the
// foldInaccurateParts of its delay-free core with I/O delays, and in the
// band (ioDelayBand) its stiffDescriptorParts, where parts that do not
// apply leave the fold unverified (foldUncertified). Column 0 of a
// part's B is its share s of x0 and column 1 is A_part·s. Sampled from the
// shares, the free response is an impulse response with no constant C·x0
// to cancel in a decaying tail, unlike the step response of the input A·x0.
// Input and output delays are left out of the parts: the free response
// ignores input delays and sampleFreeParts shifts it by the output delays.
// A model with a nonzero Delay matrix (split it first with
// splitIODelayForInitialState) or internal delays does not split.
func stiffFreeParts(sys *System, x0 *mat.VecDense) (stiffSplit, bool) {
	if !sys.IsContinuous() || !sys.IsDescriptor() || delayMatrixHasNonzero(sys.Delay) {
		return stiffSplit{}, false
	}
	n, _, p := sys.Dims()
	fm := ioDelayFreeCore(sys).Copy()
	fm.B, fm.D = newDense(n, 2), newDense(p, 2)
	fm.InputDelay, fm.Delay, fm.InputName = nil, nil, nil
	var ex, ax mat.VecDense
	ex.MulVec(sys.E, x0)
	ax.MulVec(sys.A, x0)
	fm.B.SetCol(0, ex.RawVector().Data)
	fm.B.SetCol(1, ax.RawVector().Data)
	if !sys.HasDelay() {
		return stiffDescriptorParts(fm)
	}
	if ioDelayBand(sys) {
		if sp, ok := stiffDescriptorParts(fm); ok {
			return sp, true
		}
		return stiffSplit{foldUncertified: true}, false
	}
	return foldInaccurateParts(fm)
}

// freePartShare returns the share of x0 of part k of stiffFreeParts. A fast
// part (k ≥ 1 of a split; stiffExplicitParts puts the slow part first)
// takes A_part⁻¹·(A·x0 column): E·x0 projects x0 onto the nearly null
// directions of E, so its column carries cond(E)·ε relative error there,
// while A·x0 has no such cancellation and A_part, all of whose poles are
// large, is well conditioned to solve. The slow part, or a fast part whose
// A_part is singular, keeps the E·x0 column.
func freePartShare(parts []*System, k int) []float64 {
	part := parts[k]
	pn, _, _ := part.Dims()
	share := make([]float64, pn)
	if k > 0 {
		var lu mat.LU
		lu.Factorize(part.A)
		if lu.Cond() < 0x1p52 {
			var s mat.VecDense
			if err := lu.SolveVecTo(&s, false, part.B.ColView(1)); err == nil {
				copy(share, s.RawVector().Data)
				return share
			}
		}
	}
	mat.Col(share, 0, part.B)
	return share
}

// sampleFreeParts sums y(k·dt) of the parts of stiffFreeParts of sys, each
// from its share of x0 (freePartShare), sampled exactly as in
// continuousFreeSamples: output i is delayed by its OutputDelay τ_i, zero
// before τ_i, and y_i(τ_i) is C_i·x0 itself.
func sampleFreeParts(ctx context.Context, sys *System, parts []*System, x0 *mat.VecDense, steps int, dt float64) (*mat.Dense, error) {
	_, _, p := sys.Dims()
	if p == 0 || steps == 0 {
		return nil, fmt.Errorf("free response needs outputs and samples, got p=%d steps=%d: %w", p, steps, ErrDimensionMismatch)
	}
	Y := mat.NewDense(p, steps, nil)
	rows, taus := make([]int, p), make([]float64, p)
	for i := range p {
		rows[i] = i
		if sys.OutputDelay != nil {
			taus[i] = sys.OutputDelay[i]
		}
	}
	var ad mat.Dense
	for pk, part := range parts {
		if pn, _, _ := part.Dims(); pn == 0 {
			continue
		}
		partExp(&ad, part.A, dt)
		if err := addShiftedPartSamples(ctx, Y, rows, taus, part, &ad, freePartShare(parts, pk), dt, partExp); err != nil {
			return nil, err
		}
	}
	var y0 mat.VecDense
	y0.MulVec(sys.C, x0)
	for i, tau := range taus {
		k0 := delaySteps(math.Ceil(tau/dt-gridTol), steps)
		if k0 < steps && float64(k0)*dt-tau <= gridTol*dt {
			Y.Set(i, k0, y0.AtVec(i))
		}
	}
	return Y, nil
}

// stiffDescriptorInitial is Initial from the parts of stiffFreeParts on the
// automatic grid of sys without its input delays, which do not act on the
// free response.
func stiffDescriptorInitial(sys *System, parts []*System, x0 *mat.VecDense, tFinal float64) (*TimeResponse, error) {
	free := *sys
	free.InputDelay, free.Delay = nil, nil
	t, dt, err := newFreeResponsePlanner(&free).grid(tFinal, 0)
	if err != nil {
		return nil, err
	}
	Y, err := sampleFreeParts(context.Background(), sys, parts, x0, len(t), dt)
	if err != nil {
		return nil, err
	}
	return &TimeResponse{T: t, Y: Y, OutputName: copyStringSlice(sys.OutputName)}, nil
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

func (sys *System) continuousFreeResponse(x0 *mat.VecDense, tFinal float64) (*TimeResponse, error) {
	t, dt, err := newFreeResponsePlanner(sys).grid(tFinal, 0)
	if err != nil {
		return nil, fmt.Errorf("Initial: %w", err)
	}
	Y, err := sys.continuousFreeSamples(context.Background(), x0, len(t), dt)
	if err != nil {
		return nil, fmt.Errorf("Initial: %w", err)
	}
	return &TimeResponse{T: t, Y: Y, OutputName: copyStringSlice(sys.OutputName)}, nil
}

// continuousFreeSamples samples y_i(t) = C_i·e^{A(t−τ_i)}·x0 for t ≥ τ_i
// (zero before), τ_i the output delay, exactly at t = k·dt. Input delays do
// not act on the free response; timeResponseForm has already moved the
// output share of Delay into OutputDelay for a nonzero x0. e^{A·dt} is
// holdExp's, as in Lsim's forced hold. As in addShiftedPartSamples,
// a delay within gridTol samples of the grid is on it.
func (sys *System) continuousFreeSamples(ctx context.Context, x0 *mat.VecDense, steps int, dt float64) (*mat.Dense, error) {
	n, _, p := sys.Dims()
	if x0.Len() != n {
		return nil, fmt.Errorf("x0 length %d != state dimension %d: %w", x0.Len(), n, ErrDimensionMismatch)
	}
	if p == 0 || steps == 0 {
		return nil, fmt.Errorf("free response needs outputs and samples, got p=%d steps=%d: %w", p, steps, ErrDimensionMismatch)
	}
	Y := mat.NewDense(p, steps, nil)
	if n == 0 {
		return Y, nil
	}

	var ad mat.Dense
	holdExp(&ad, sys.A, dt)

	byDelay := make(map[float64][]int)
	var delays []float64
	for i := range p {
		tau := 0.0
		if sys.OutputDelay != nil {
			tau = sys.OutputDelay[i]
		}
		if _, ok := byDelay[tau]; !ok {
			delays = append(delays, tau)
		}
		byDelay[tau] = append(byDelay[tau], i)
	}

	x := mat.NewVecDense(n, nil)
	next := mat.NewVecDense(n, nil)
	yRaw := Y.RawMatrix()
	for _, tau := range delays {
		first := math.Ceil(tau/dt - gridTol)
		if first >= float64(steps) {
			continue
		}
		k0 := max(int(first), 0)
		x.CopyVec(x0)
		if lead := math.FMA(float64(k0), dt, -tau); lead > gridTol*dt {
			var lag mat.Dense
			holdExp(&lag, sys.A, lead)
			next.MulVec(&lag, x0)
			x, next = next, x
		}
		outputs := byDelay[tau]
		for k := k0; k < steps; k++ {
			if err := sampleContextErr(ctx, k-k0); err != nil {
				return nil, err
			}
			for _, i := range outputs {
				yRaw.Data[i*yRaw.Stride+k] = mat.Dot(sys.C.RowView(i), x)
			}
			next.MulVec(&ad, x)
			x, next = next, x
		}
	}
	return Y, nil
}

// Lsim simulates the response to u held constant between samples (ZOH).
// Descriptor models are handled as in Step from a zero x0, an E singular
// within the rank floor included: where the reduction removes the
// algebraic part, a nil error means the response of that singular-E model,
// whose algebraic part follows every input jump at once; with a nonzero
// x0 a continuous delay-free descriptor takes its generalized Schur parts
// where both the forced split (of B) and the free split (of [E·x0, A·x0],
// as Initial) are certified, and otherwise the explicit form of the whole
// response under the routes of Step (with I/O delays the parts from an LU
// condition estimate of E of 1e6). With singular E a nonzero x0
// returns ErrDescriptorInitialState, as in MATLAB, and a nonzero x0 of a
// model Step simulates by the pencil adds its free response as Initial
// does. x0 with Delay follows Simulate.
// Continuous models with equal internal delays use the method of steps
// within the chain budget (see Step). Other internal-delay models use a
// zero-order hold on the delay channels. Feedback can amplify the O(dt)
// error far beyond dt·ρ, with ρ the largest slow pole modulus. A nil
// error on the hold gives no bound on that bias.
// For a stiff descriptor with internal delays, Lsim maps x0 to the
// coordinates of the certified parts. Active feedback through a common
// delay uses their exact chain when it fits on t. Outside that budget
// or without active feedback, the condition estimate of E and dt·ρ
// determine whether the parts' hold or the LU fold is used. The same
// verification rules as Step apply with or without x0.
// A continuous explicit model whose A is
// stiff on the grid t is held and verified as in Step, including the
// refusal of an output peak far in the subnormal range. A model whose
// state scale (that of B over A, x0 scaled with it) or output scale is
// beyond 2^±512 is simulated in power-of-two coordinates as in Step.
// In an explicit model a tiny input may be rescaled with B, C and D so
// normalizing B preserves B·u. If that simulation returns no response,
// Lsim retries with the original input and flags the result as unverified.
//
// t must be a finite, uniform, increasing grid of at least 2 samples (with
// spacing Dt for discrete models) and u is len(t)×m; a model without outputs
// returns ErrDimensionMismatch. As in Step, a proper singular-E descriptor
// whose reduction TransferFunction does not verify returns its response
// with an error wrapping ErrAccuracyUnverified, and one beyond float64
// range ErrOverflow and no response.
func Lsim(sys *System, u *mat.Dense, t []float64, x0 *mat.VecDense) (*TimeResponse, error) {
	return LsimContext(context.Background(), sys, u, t, x0)
}

// LsimContext is like [Lsim] with cancellation between sample batches.
// Cancellation returns nil and ctx.Err(). A nil context returns ErrInvalidArgument.
func LsimContext(ctx context.Context, sys *System, u *mat.Dense, t []float64, x0 *mat.VecDense) (*TimeResponse, error) {
	return runResponse(ctx, "Lsim", func() (*TimeResponse, error) {
		model, drive := timeLsimInput(sys, u, x0)
		resp, err := checkedLsim(ctx, model, drive, t, x0)
		if model == sys || resp != nil || ctx.Err() != nil {
			return resp, err
		}
		// Normalizing a tiny signal can overflow an intermediate state even
		// though the original state and output both fit.
		stored, serr := checkedLsim(ctx, sys, u, t, x0)
		if serr == nil && stored != nil {
			serr = fmt.Errorf("Lsim: normalized input simulation unavailable: %w", ErrAccuracyUnverified)
		}
		return stored, serr
	})
}

func checkedLsim(ctx context.Context, sys *System, u *mat.Dense, t []float64, x0 *mat.VecDense) (*TimeResponse, error) {
	zeroDrive := func(sys *System, x0 *mat.VecDense) bool {
		return (x0 == nil || allZeroVec(x0)) && (allZeroDense(sys.B) || allZeroDense(u))
	}
	return scaledTimeRun("Lsim", sys, x0, 0, true, u, stiffChecked("Lsim", true, zeroDrive, func(sys *System, x0 *mat.VecDense, _ float64) (*TimeResponse, error) {
		resp, err := lsim(ctx, sys, u, t, x0)
		resp, err = boundedTimeResponse("Lsim", resp, err)
		if err == nil && sys.reductionUnverified() {
			err = fmt.Errorf("Lsim: descriptor reduction: %w", ErrAccuracyUnverified)
		}
		return resp, err
	}))
}

func lsim(ctx context.Context, sys *System, u *mat.Dense, t []float64, x0 *mat.VecDense) (*TimeResponse, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := requireFiniteSystem("Lsim", sys); err != nil {
		return nil, err
	}
	if err := requireFiniteSignals("Lsim", u, x0); err != nil {
		return nil, err
	}
	if _, _, p := sys.Dims(); p == 0 {
		return nil, fmt.Errorf("Lsim: model has no outputs: %w", ErrDimensionMismatch)
	}
	var err error
	var freeX0 *mat.VecDense
	caller := sys
	stiffLFT := false
	var stiffFold foldVerdict
	if n, _, _ := sys.Dims(); x0 == nil || x0.Len() == n {
		dt := 0.0
		if len(t) >= 2 {
			dt = t[1] - t[0]
		}
		ex, xt, ok, v, serr := stiffLFTSampledWithin(sys, x0, dt, len(t))
		if serr != nil {
			return nil, fmt.Errorf("Lsim: %w", serr)
		}
		if ok {
			sys, x0, stiffLFT = ex, xt, true
		}
		stiffFold = v
	}
	var r pencilRoute
	var free *pencilRoute
	n, _, _ := sys.Dims()
	switch {
	case x0 == nil || allZeroVec(x0):
		r = sys.zeroStateRoute()
	case sys.IsContinuous() && !sys.HasDelay() && x0.Len() == n:
		fr := newPencilRoute(stiffFreeParts(sys, x0))
		r, free = lsimRoute(sys.zeroStateRoute(), fr), &fr
	case ioDelayBand(sys) && x0.Len() == n:
		split, err := sys.splitIODelayForInitialState(x0)
		if err != nil {
			return nil, fmt.Errorf("Lsim: %w", err)
		}
		fr := newPencilRoute(stiffFreeParts(split, x0))
		r, free = lsimRoute(sys.zeroStateRoute(), fr), &fr
	case sys.IsContinuous():
		sp, ok := foldInaccurateParts(ioDelayFreeCore(sys))
		r = pencilRoute{keep: ok, fold: foldVerdict{uncertified: sp.foldUncertified}}
	}
	form := zeroStateForm{fold: r.fold.either(stiffFold)}
	initial := x0
	var shift int
	if r.keep {
		form.parts, form.explicit = r.parts, r.explicit
		if n, _, _ := sys.Dims(); x0 != nil && x0.Len() != n {
			return nil, fmt.Errorf("Lsim: x0 length %d != state dimension %d: %w", x0.Len(), n, ErrDimensionMismatch)
		}
		if x0 != nil && !allZeroVec(x0) {
			freeX0 = x0
			sys, err = sys.splitIODelayForInitialState(x0)
		}
		x0 = nil
	} else {
		sys, x0, _, shift, err = sys.timeResponseFormScaled(x0, sys.IsDescriptor() && allZeroDense(u))
		err = form.fold.capture(err)
	}
	if err != nil {
		return nil, fmt.Errorf("Lsim: %w", err)
	}
	if _, m, _ := sys.Dims(); m == 0 && (u == nil || u.IsEmpty()) {
		sys, u = zeroInputModel(sys), mat.NewDense(max(len(t), 1), 1, nil)
		form.parts, form.explicit = nil, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	plan, uSim, err := timeResponsePlanner{sys: sys, folded: caller.IsDescriptor(), parts: form.parts, explicit: form.explicit}.lsim(u, t)
	if err != nil {
		return nil, err
	}
	if plan.wasContinuous && (!stiffLFT || stiffLFTChain(caller)) {
		Y, ok, err := delayChainForcedResponse(ctx, sys, x0, uSim, plan.dt, plan.steps)
		if err != nil {
			return nil, fmt.Errorf("Lsim: %w", err)
		}
		if ok {
			if err := addStiffFreeSamples(ctx, sys, freeX0, free, plan, Y); err != nil {
				return nil, fmt.Errorf("Lsim: %w", err)
			}
			return form.result("Lsim", plan.response(Y))
		}
	}
	exactFree := x0 != nil && plan.wasContinuous && sys.HasDelay() && !sys.HasInternalDelay() && !sys.IsDescriptor()
	simX0 := x0
	if exactFree {
		simX0 = nil
	}
	resp, err := plan.sim.simulateDriven(ctx, uSim, simX0, nil, !plan.wasContinuous)
	if err = form.fold.capture(err); err != nil {
		return nil, fmt.Errorf("Lsim: %w", err)
	}
	if shift > 0 && !plan.wasContinuous {
		if retry := caller.replayScaledOverflow(ctx, resp, plan.sim, shift, uSim, initial, nil); retry != nil {
			return plan.response(retry.Y), fmt.Errorf("Lsim: scaled state overflowed, replayed at a smaller scale: %w", ErrAccuracyUnverified)
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if exactFree && resp.Y != nil {
		free, err := sys.continuousFreeSamples(ctx, x0, plan.steps, plan.dt)
		if err != nil {
			return nil, fmt.Errorf("Lsim: %w", err)
		}
		resp.Y.Add(resp.Y, free)
	}
	if err := addStiffFreeSamples(ctx, sys, freeX0, free, plan, resp.Y); err != nil {
		return nil, fmt.Errorf("Lsim: %w", err)
	}
	if stiffLFT {
		form.fold = partsHoldVerdict(caller, plan.sim)
	}
	return form.result("Lsim", plan.response(resp.Y))
}

// lsimRoute is the route of Lsim from a nonzero x0 given the routes of its
// forced and free responses: the pencil when both keep it (the forced
// parts; an error of either returns on discretization or from
// addStiffFreeSamples), else the LU fold of the whole response under both
// verdicts.
func lsimRoute(forced, free pencilRoute) pencilRoute {
	if forced.keep && free.keep {
		return forced
	}
	return pencilRoute{fold: forced.fold.either(free.fold)}
}

// addStiffFreeSamples adds to Y the free response from x0 of a continuous
// descriptor on the grid of plan, from the parts of route when set (the
// newPencilRoute of stiffFreeParts, kept), else of stiffFreeParts; a nil x0
// adds nothing. A pencil that does not split (not expected: the split
// depends on (A, E) only) takes the fold E⁻¹A.
func addStiffFreeSamples(ctx context.Context, sys *System, x0 *mat.VecDense, route *pencilRoute, plan timeResponsePlan, Y *mat.Dense) (err error) {
	if x0 == nil {
		return nil
	}
	if route == nil {
		r := newPencilRoute(stiffFreeParts(sys, x0))
		route = &r
	}
	var free *mat.Dense
	if route.keep {
		if route.err != nil {
			return route.err
		}
		free, err = sampleFreeParts(ctx, sys, route.parts, x0, plan.steps, plan.dt)
	} else if fold, k, ferr := sys.explicitForm("explicit form"); ferr != nil {
		err = ferr
	} else if x0, err = scaledInitialState(x0, k); err == nil {
		free, err = fold.continuousFreeSamples(ctx, x0, plan.steps, plan.dt)
	}
	if err != nil {
		return err
	}
	Y.Add(Y, free)
	return nil
}
