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
	resp, err := step(ctx, sys, autoHorizon(sys, tFinal))
	resp, err = boundedTimeResponse("Step", resp, err)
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
