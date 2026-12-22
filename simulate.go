package controlsys

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/big"
	"slices"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/mat"
)

// Response is the result of (*System).Simulate.
type Response struct {
	// Y is the p×steps output, one column per sample. It is nil only for a
	// model without outputs, which Simulate accepts only with
	// SimulateOpts.FinalState.
	Y *mat.Dense
	// XFinal is the state after the last sample, set only when
	// SimulateOpts.FinalState requests it.
	XFinal *mat.VecDense
}

// SimulateOpts holds optional Simulate settings; nil selects the defaults.
type SimulateOpts struct {
	// Workspace is an optional length-n scratch vector reused across calls to
	// avoid an allocation. It is overwritten and never returned as XFinal.
	// If its backing slice overlaps x0 or u, Simulate uses private scratch.
	Workspace *mat.VecDense
	// FinalState requests Response.XFinal, as MATLAB lsim's optional x output
	// requests the state. Simulate returns an error when the final state is
	// not representable rather than leaving XFinal nil.
	FinalState bool
	// Steps is the number of samples, MATLAB's length(t). It is how a model
	// without inputs (whose n×0 input matrix gonum cannot hold) sets the
	// horizon; with u given it must be 0 or equal u's column count.
	Steps int

	yBuf  *mat.Dense
	duBuf *mat.Dense
}

// Simulate propagates a discrete model from x0 under u (one column per
// sample). A nil u means zero samples unless opts.Steps is set; a model
// without inputs takes nil u and opts.Steps, as MATLAB's lsim takes a
// length(t)×0 u. With a nonzero x0, Delay is split into input and output
// delays as PullDelaysToLFT does, so its output share delays the free
// response like OutputDelay; a Delay with no such split returns
// ErrDelayUnsupported. For invertible E, x0 and XFinal use the original state
// coordinates even when the simulation rescales the state internally.
// A tiny product can trigger exact power-of-two scaling of states or
// internal delay signals.
// An unresolved fold, product or partially rounded state conversion returns
// the response with ErrAccuracyUnverified. Singular E is reduced to its
// slow subsystem plus feedthrough, as MATLAB does. Non-causal (improper)
// models return ErrImproperModel, and a nonzero x0 or a FinalState request returns
// ErrDescriptorInitialState because the algebraic states depend on future
// inputs.
//
// XFinal is computed only when opts.FinalState is set. With delays it is the
// state of the delay-free model at the final time, as MATLAB lsim's x: inputs
// reach it delayed by InputDelay plus the input share of Delay (the split
// PullDelaysToLFT uses); output delays do not affect it. Delay-line contents
// are not part of it, so continuing past the horizon needs the input history.
// When Delay has no input+output split no single state sees the delayed
// inputs, and a FinalState request returns ErrDelayUnsupported. A model
// without states has no final state to return, and a FinalState request
// returns ErrDimensionMismatch.
//
// As MATLAB lsim requires a time vector, zero samples return
// ErrInsufficientData. A model without outputs has no representable Y (gonum
// cannot hold a 0×steps matrix), so it is accepted only with FinalState, and
// Y is then nil; otherwise it returns ErrDimensionMismatch.
//
// A sample of Y, or an entry of a requested XFinal, beyond float64 range (an
// unstable model over a long horizon, or a nonzero final state that rounds
// to zero in the original coordinates) returns ErrOverflow and no response.
// Without FinalState only Y is checked: the state one step past the last
// sample may overflow while every sample of Y is finite.
func (sys *System) Simulate(u *mat.Dense, x0 *mat.VecDense, opts *SimulateOpts) (*Response, error) {
	return sys.SimulateContext(context.Background(), u, x0, opts)
}

// SimulateContext is like [System.Simulate] with cancellation between sample batches.
// Cancellation returns nil and ctx.Err(). A nil context returns ErrInvalidArgument.
func (sys *System) SimulateContext(ctx context.Context, u *mat.Dense, x0 *mat.VecDense, opts *SimulateOpts) (*Response, error) {
	return runResponse(ctx, "Simulate", func() (*Response, error) {
		if err := requireFiniteSystem("Simulate", sys); err != nil {
			return nil, err
		}
		if err := requireFiniteSignals("Simulate", u, x0); err != nil {
			return nil, err
		}
		return boundedSimulation(sys.simulateChecked(ctx, u, x0, opts, true, true))
	})
}

// boundedSimulation is resp and err of Simulate, or an error wrapping
// ErrOverflow and no response when a sample of Y or an entry of XFinal is not
// finite: the simulated response then exceeds float64 range.
func boundedSimulation(resp *Response, err error) (*Response, error) {
	if resp == nil {
		return resp, err
	}
	if resp.Y != nil && !allFiniteDense(resp.Y) {
		return nil, fmt.Errorf("Simulate: response exceeds float64 range: %w", ErrOverflow)
	}
	if resp.XFinal != nil {
		for i := range resp.XFinal.Len() {
			if !isFinite(resp.XFinal.AtVec(i)) {
				return nil, fmt.Errorf("Simulate: final state exceeds float64 range: %w", ErrOverflow)
			}
		}
	}
	return resp, err
}

// simulate is Simulate without the finiteness checks of its data and result,
// for the time responses of finite models whose discretization overflowed;
// those responses bound their own samples (boundedTimeResponse).
func (sys *System) simulate(ctx context.Context, u *mat.Dense, x0 *mat.VecDense, opts *SimulateOpts) (*Response, error) {
	return sys.simulateDriven(ctx, u, x0, opts, false)
}

func (sys *System) simulateDriven(ctx context.Context, u *mat.Dense, x0 *mat.VecDense, opts *SimulateOpts, protect bool) (*Response, error) {
	return sys.simulateChecked(ctx, u, x0, opts, protect, false)
}

func (sys *System) simulateChecked(ctx context.Context, u *mat.Dense, x0 *mat.VecDense, opts *SimulateOpts, protect, states bool) (*Response, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := requireSystem("Simulate", sys); err != nil {
		return nil, err
	}
	if sys.IsContinuous() {
		return nil, fmt.Errorf("Simulate: model must be discrete: %w", ErrWrongDomain)
	}
	if err := sys.validateSimulateInputs(u, x0, opts); err != nil {
		return nil, err
	}
	if opts != nil && opts.Workspace != nil {
		// A replay may need x0 again after the first state update.
		work := slices.Clip(opts.Workspace.RawVector().Data)
		if x0 != nil && polyOverlap(work, x0.RawVector().Data) || u != nil && polyOverlap(work, u.RawMatrix().Data) {
			private := *opts
			private.Workspace = nil
			opts = &private
		}
	}
	steps := 0
	if u != nil {
		_, steps = u.Dims()
	}
	if opts != nil {
		steps = max(steps, opts.Steps)
	}
	if steps == 0 {
		return nil, fmt.Errorf("Simulate: no samples: %w", ErrInsufficientData)
	}
	if _, _, p := sys.Dims(); p == 0 && (opts == nil || !opts.FinalState) {
		return nil, fmt.Errorf("Simulate: model has no outputs and FinalState is not requested: %w", ErrDimensionMismatch)
	}
	sim, simX0, reduced, k, err := sys.timeResponseFormScaled(x0, sys.IsDescriptor() && allZeroDense(u))
	var warning error
	if err != nil {
		if sim == nil || !errors.Is(err, ErrAccuracyUnverified) {
			return nil, fmt.Errorf("Simulate: %w", err)
		}
		warning = fmt.Errorf("Simulate: %w", err)
	}
	finalState := opts != nil && opts.FinalState
	if finalState && reduced {
		return nil, fmt.Errorf("Simulate: final state: %w", ErrDescriptorInitialState)
	}
	n, m, p := sim.Dims()
	if finalState && n == 0 {
		return nil, fmt.Errorf("Simulate: final state of a model without states: %w", ErrDimensionMismatch)
	}
	drive, folded := u, sim
	if m == 0 && opts != nil && opts.Steps > 0 {
		sim, u = zeroInputModel(sim), mat.NewDense(1, opts.Steps, nil)
	}
	if !reduced {
		runOpts := opts
		if p == 0 {
			sim = zeroOutputModel(sim)
			runOpts = &SimulateOpts{Workspace: opts.Workspace}
		}
		d := simulationDispatcher{sys: sim, finalState: finalState, states: states}
		resp, shift, err := d.runDriven(ctx, u, simX0, runOpts, protect)
		if err != nil {
			if resp == nil || !errors.Is(err, ErrAccuracyUnverified) {
				return nil, err
			}
			warning = err
		}
		if p == 0 {
			resp.Y = nil
		}
		if k > 0 {
			if retry := sys.replayScaledOverflow(ctx, resp, folded, k, drive, x0, opts); retry != nil {
				return retry, fmt.Errorf("Simulate: scaled state overflowed, replayed at a smaller scale: %w", ErrAccuracyUnverified)
			}
			if err := ctx.Err(); err != nil {
				return nil, err
			}
		}
		return unscaleFinalState(resp, k, shift, warning)
	}
	if opts != nil {
		opts = &SimulateOpts{yBuf: opts.yBuf, duBuf: opts.duBuf}
	}
	return simulationDispatcher{sys: sim}.run(ctx, u, nil, opts)
}

// Undo as much of x̄ = 2ᵏ·x as possible without losing any bit of
// E⁻¹B or E⁻¹B₂. A full reversal can round the entire drive to zero.
func (folded *System) smallerInputShift(k int) (*System, int) {
	var b2 *mat.Dense
	if folded.LFT != nil {
		b2 = folded.LFT.B2
	}
	room, _ := foldHalvings(folded.B, b2)
	drop := min(k, room)
	if drop <= 0 {
		return nil, k
	}
	n, _, _ := folded.Dims()
	l, r := make([]int, n), make([]int, n)
	for i := range n {
		l[i], r[i] = -drop, drop
	}
	out := folded.Copy()
	if !scalePencilIO(out, l, r) {
		return nil, k
	}
	return out, k - drop
}

func (sys *System) replayScaledOverflow(ctx context.Context, resp *Response, folded *System, shift int, u *mat.Dense, x0 *mat.VecDense, opts *SimulateOpts) *Response {
	if _, err := boundedSimulation(resp, nil); err == nil {
		return nil
	}
	model, k := folded.smallerInputShift(shift)
	if model == nil {
		model = folded
	}
	if x, err := scaledInitialState(x0, k); err == nil {
		var retry *Response
		if k < shift {
			retry, err = boundedSimulation(model.simulateDriven(ctx, u, x, opts, true))
		}
		if err := ctx.Err(); err != nil {
			return nil
		}
		if (retry == nil || err != nil) && u != nil && !model.HasInternalDelay() {
			if wide, ok := model.replayStateRange(ctx, u, x, opts != nil && opts.FinalState, k); ok {
				return wide
			}
		}
		if retry != nil && (err == nil || errors.Is(err, ErrAccuracyUnverified)) {
			retry, _ = unscaleFinalState(retry, k, nil, nil)
			return retry
		}
		if k == 0 {
			return nil
		}
	}
	// A growing free state may need all the headroom even at the
	// cost of losing a tiny input. Keep the original estimate.
	if err := ctx.Err(); err != nil {
		return nil
	}
	stored, k, err := sys.explicitForm("simulation replay")
	if err != nil || k != 0 {
		return nil
	}
	retry, err := boundedSimulation(stored.simulate(ctx, u, x0, opts))
	if err != nil {
		return nil
	}
	return retry
}

// An input below 2⁻¹⁰⁷⁴ and a later state near 2¹⁰²⁴ can leave no
// common float64 scale. Replay in the folded coordinates, rounding only
// visible outputs and the requested final state back to float64.
// A nil response with ok signals overflow in caller units.
func (model *System) replayStateRange(ctx context.Context, u *mat.Dense, x0 *mat.VecDense, final bool, k int) (*Response, bool) {
	if systemMatricesFinite(model, ErrOverflow) != nil || requireFiniteSignals("simulation replay", u, x0) != nil {
		return nil, false
	}
	_, m, p := model.Dims()
	_, steps := u.Dims()
	inputLag, ok := model.stateInputLags(steps)
	if ok {
		return model.replayWithInputLags(ctx, u, x0, final, k, inputLag)
	}
	if final || x0 != nil && !allZeroVec(x0) {
		return nil, false
	}

	// Each output row splits on its own. Keep all its inputs together
	// so even contributions outside float64 can cancel before rounding.
	inputs := rangeInts(m)
	y := mat.NewDense(p, steps, nil)
	for i := range p {
		row, err := model.selectByIndex(inputs, []int{i})
		if err != nil {
			return nil, false
		}
		lag, ok := row.stateInputLags(steps)
		if !ok {
			return nil, false
		}
		r, ok := row.replayWithInputLags(ctx, u, nil, false, k, lag)
		if !ok || r == nil {
			return r, ok
		}
		copy(y.RawRowView(i), r.Y.RawRowView(0))
	}
	return &Response{Y: y}, true
}

func (model *System) replayWithInputLags(ctx context.Context, u *mat.Dense, x0 *mat.VecDense, final bool, k int, inputLag []int) (*Response, bool) {
	n, m, p := model.Dims()
	in := u.RawMatrix()
	steps := in.Cols
	outputLag := make([]int, p)
	if model.Delay != nil {
		_, lag, _ := model.decomposeIODelay()
		for i, d := range lag {
			outputLag[i] = delaySteps(d, steps)
		}
	}
	for i, d := range model.OutputDelay {
		outputLag[i] = min(steps, outputLag[i]+delaySteps(d, steps))
	}
	end, updates := steps, steps
	if !final {
		end, updates = 0, 0
		for i, lag := range outputLag {
			end = max(end, steps-lag)
			for _, c := range model.C.RawRowView(i) {
				if c != 0 {
					updates = max(updates, steps-lag-1)
					break
				}
			}
		}
	}

	out := &Response{}
	if p > 0 {
		out.Y = mat.NewDense(p, steps, nil)
	}
	x, next := make([]big.Float, n), make([]big.Float, n)
	v := make([]big.Float, m)
	for i := range n {
		x[i].SetPrec(replayBits)
		next[i].SetPrec(replayBits)
		if x0 != nil {
			x[i].SetFloat64(x0.AtVec(i))
		}
	}
	var dot replayDot
	for t := range end {
		if err := sampleContextErr(ctx, t); err != nil {
			return nil, false
		}
		for j, lag := range inputLag {
			value := 0.0
			if t >= lag {
				value = in.Data[j*in.Stride+t-lag]
			}
			v[j].SetFloat64(value)
		}
		for i, lag := range outputLag {
			if t >= steps-lag {
				continue
			}
			if !dot.row(model.C.RawRowView(i), model.D.RawRowView(i), x, v) {
				return nil, false
			}
			y, _ := dot.sum.Float64()
			if !isFinite(y) {
				return nil, true
			}
			out.Y.Set(i, t+lag, y)
		}
		if t >= updates {
			continue
		}
		for i := range n {
			if !dot.row(model.A.RawRowView(i), model.B.RawRowView(i), x, v) {
				return nil, false
			}
			next[i].Set(&dot.sum)
		}
		x, next = next, x
	}
	if !final {
		return out, true
	}
	out.XFinal = mat.NewVecDense(n, nil)
	for i := range n {
		nonzero := x[i].Sign() != 0
		w, _ := x[i].SetMantExp(&x[i], -k).Float64()
		if !isFinite(w) || w == 0 && nonzero {
			return nil, true
		}
		out.XFinal.SetVec(i, w)
	}
	return out, true
}

// Cover the exponent span of float64 products plus row summation.
// Longer state histories still carry the replay accuracy warning.
const replayBits = 2*(1024+1074) + 64

type replayDot struct {
	sum, term, coef big.Float
}

func (d *replayDot) row(a, b []float64, x, v []big.Float) bool {
	d.sum.SetPrec(replayBits).SetInt64(0)
	d.term.SetPrec(replayBits)
	return d.add(a, x) && d.add(b, v)
}

func (d *replayDot) add(row []float64, x []big.Float) bool {
	for j, c := range row {
		if c == 0 || x[j].Sign() == 0 {
			continue
		}
		d.term.Mul(d.coef.SetFloat64(c), &x[j])
		if d.term.IsInf() || d.term.Sign() == 0 {
			return false
		}
		// big.Float.Add otherwise allocates a shift as wide as the
		// exponent gap, even when the smaller term rounds away.
		gap := int64(d.term.MantExp(nil)) - int64(d.sum.MantExp(nil))
		switch {
		case d.sum.Sign() == 0 || gap > replayBits+1:
			d.sum.Set(&d.term)
		case gap >= -replayBits-1:
			d.sum.Add(&d.sum, &d.term)
			if d.sum.IsInf() {
				return false
			}
		}
	}
	return true
}

// unscaleFinalState undoes both the uniform descriptor scaling and
// per-state input shifts. Rounded subnormals retain a value and a warning.
func unscaleFinalState(resp *Response, k int, shift []int, warning error) (*Response, error) {
	if resp.XFinal == nil || k == 0 && shift == nil {
		return resp, warning
	}
	for i := range resp.XFinal.Len() {
		s := k
		if shift != nil {
			s += shift[i]
		}
		w := resp.XFinal.AtVec(i)
		v := math.Ldexp(w, -s)
		if !isFinite(v) || v == 0 && w != 0 {
			return nil, fmt.Errorf("Simulate: final state x[%d] outside float64 range: %w", i, ErrOverflow)
		}
		if math.Ldexp(v, s) != w && warning == nil {
			warning = fmt.Errorf("Simulate: rounded subnormal final state x[%d]: %w", i, ErrAccuracyUnverified)
		}
		resp.XFinal.SetVec(i, v)
	}
	return resp, warning
}

type simulationDispatcher struct {
	sys        *System
	finalState bool
	states     bool
	watch      *driveScale
	delay      *driveScale
}

func (d simulationDispatcher) run(ctx context.Context, u *mat.Dense, x0 *mat.VecDense, opts *SimulateOpts) (*Response, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	resp, err := d.simulate(ctx, u, x0, opts)
	if err != nil {
		return nil, err
	}
	if !d.finalState {
		resp.XFinal = nil
	}
	return resp, nil
}

func (d simulationDispatcher) simulate(ctx context.Context, u *mat.Dense, x0 *mat.VecDense, opts *SimulateOpts) (*Response, error) {
	internal := d.sys.HasInternalDelay()
	if internal && (d.sys.Delay != nil || d.sys.InputDelay != nil || d.sys.OutputDelay != nil) {
		merged, err := d.sys.pullDelaysToLFT()
		if err != nil {
			return nil, err
		}
		n, _, _ := d.sys.Dims()
		if mn, _, _ := merged.Dims(); d.finalState && mn != n {
			return nil, fmt.Errorf("Simulate: final state with Delay lacking an input+output split: %w", ErrDelayUnsupported)
		}
		d.sys = merged
	}

	var probe stateProbe
	if d.states {
		n, _, _ := d.sys.Dims()
		_, steps := u.Dims()
		probe = stateProbe{low: make([]float64, n), end: steps}
		if !d.finalState {
			probe.end--
		}
		defer probe.record(d.sys.A.RawMatrix(), d.watch)
	}
	if internal {
		return d.sys.simulateWithInternalDelay(ctx, u, x0, opts, d.watch, d.delay, d.finalState, probe)
	}
	if d.sys.HasDelay() {
		return d.sys.simulateWithDelay(ctx, u, x0, opts, d.finalState, probe)
	}

	return d.sys.simulateNoDelay(ctx, u, x0, opts, probe)
}

func (sys *System) validateSimulateInputs(u *mat.Dense, x0 *mat.VecDense, opts *SimulateOpts) error {
	n, m, p := sys.Dims()
	steps := 0
	if u != nil {
		ur, uc := u.Dims()
		if ur != m {
			return fmt.Errorf("Simulate: input rows %d != system inputs %d: %w", ur, m, ErrDimensionMismatch)
		}
		steps = uc
	}
	if opts != nil {
		if err := validateSimulateSteps(opts.Steps, steps, m, u != nil); err != nil {
			return err
		}
		steps = max(steps, opts.Steps)
	}
	if x0 != nil && x0.Len() != n {
		return fmt.Errorf("Simulate: x0 length %d != state dimension %d: %w", x0.Len(), n, ErrDimensionMismatch)
	}
	if opts == nil {
		return nil
	}
	if opts.Workspace != nil && opts.Workspace.Len() != n {
		return fmt.Errorf("Simulate: workspace length %d != state dimension %d: %w", opts.Workspace.Len(), n, ErrDimensionMismatch)
	}
	if opts.yBuf != nil {
		yr, yc := opts.yBuf.Dims()
		if yr != p || yc != steps {
			return fmt.Errorf("Simulate: yBuf %dx%d != %dx%d: %w", yr, yc, p, steps, ErrDimensionMismatch)
		}
	}
	if opts.duBuf != nil {
		dr, dc := opts.duBuf.Dims()
		if dr != p || dc != steps {
			return fmt.Errorf("Simulate: duBuf %dx%d != %dx%d: %w", dr, dc, p, steps, ErrDimensionMismatch)
		}
	}
	return nil
}

func validateSimulateSteps(want, cols, m int, hasU bool) error {
	switch {
	case want < 0:
		return fmt.Errorf("Simulate: Steps %d < 0: %w", want, ErrInvalidArgument)
	case want == 0:
		return nil
	case hasU && want != cols:
		return fmt.Errorf("Simulate: Steps %d != input columns %d: %w", want, cols, ErrDimensionMismatch)
	case !hasU && m > 0:
		return fmt.Errorf("Simulate: Steps without u needs a model with no inputs, have %d: %w", m, ErrDimensionMismatch)
	}
	return nil
}

type simulationProblem struct {
	sys   *System
	u     *mat.Dense
	x0    *mat.VecDense
	opts  *SimulateOpts
	n     int
	m     int
	p     int
	steps int
}

func newSimulationProblem(sys *System, u *mat.Dense, x0 *mat.VecDense, opts *SimulateOpts) simulationProblem {
	n, m, p := sys.Dims()
	problem := simulationProblem{sys: sys, u: u, x0: x0, opts: opts, n: n, m: m, p: p}
	if u != nil {
		_, problem.steps = u.Dims()
	}
	return problem
}

func (p simulationProblem) newXFinal() *mat.VecDense {
	if p.n == 0 {
		return nil
	}
	x := mat.NewVecDense(p.n, nil)
	if p.x0 != nil {
		x.CopyVec(p.x0)
	}
	return x
}

func (p simulationProblem) newY() *mat.Dense {
	if p.p == 0 || p.steps == 0 {
		return nil
	}
	if p.opts != nil && p.opts.yBuf != nil {
		p.opts.yBuf.Zero()
		return p.opts.yBuf
	}
	return mat.NewDense(p.p, p.steps, nil)
}

func (sys *System) simulateNoDelay(ctx context.Context, u *mat.Dense, x0 *mat.VecDense, opts *SimulateOpts, probe stateProbe) (*Response, error) {
	problem := newSimulationProblem(sys, u, x0, opts)
	n, m, p, steps := problem.n, problem.m, problem.p, problem.steps

	if p == 0 || steps == 0 {
		return &Response{Y: nil, XFinal: problem.newXFinal()}, nil
	}

	Y := problem.newY()
	x := problem.newXFinal()

	if n > 0 {
		var tmp *mat.VecDense
		if opts != nil && opts.Workspace != nil {
			tmp = opts.Workspace
		} else {
			tmp = mat.NewVecDense(n, nil)
		}

		yRaw := Y.RawMatrix()
		aGen := sys.A.RawMatrix()
		cGen := sys.C.RawMatrix()
		xVec := x.RawVector()
		tmpVec := tmp.RawVector()
		ykData := make([]float64, p)
		ykVec := blas64.Vector{N: p, Inc: 1, Data: ykData}

		if m > 0 {
			uColData := make([]float64, m)
			uRaw := u.RawMatrix()
			bGen := sys.B.RawMatrix()
			uColVec := blas64.Vector{N: m, Inc: 1, Data: uColData}

			for k := range steps {
				if err := sampleContextErr(ctx, k); err != nil {
					return nil, err
				}
				blas64.Gemv(blas.NoTrans, 1, cGen, xVec, 0, ykVec)
				for i := range p {
					yRaw.Data[i*yRaw.Stride+k] = ykData[i]
				}

				for j := range m {
					uColData[j] = uRaw.Data[j*uRaw.Stride+k]
				}
				if k < probe.end {
					probe.observe(xVec)
				}
				blas64.Gemv(blas.NoTrans, 1, aGen, xVec, 0, tmpVec)
				blas64.Gemv(blas.NoTrans, 1, bGen, uColVec, 1, tmpVec)
				x, tmp = tmp, x
				xVec, tmpVec = tmpVec, xVec
			}
		} else {
			for k := range steps {
				if err := sampleContextErr(ctx, k); err != nil {
					return nil, err
				}
				blas64.Gemv(blas.NoTrans, 1, cGen, xVec, 0, ykVec)
				for i := range p {
					yRaw.Data[i*yRaw.Stride+k] = ykData[i]
				}

				if k < probe.end {
					probe.observe(xVec)
				}
				blas64.Gemv(blas.NoTrans, 1, aGen, xVec, 0, tmpVec)
				x, tmp = tmp, x
				xVec, tmpVec = tmpVec, xVec
			}
		}
	}

	if m > 0 {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		var du *mat.Dense
		if opts != nil && opts.duBuf != nil {
			du = opts.duBuf
		} else {
			du = mat.NewDense(p, steps, nil)
		}
		du.Mul(sys.D, u)
		Y.Add(Y, du)
	}

	if opts != nil && x == opts.Workspace {
		x = mat.VecDenseCopyOf(x)
	}
	return &Response{
		Y:      Y,
		XFinal: x,
	}, nil
}

func (sys *System) simulateWithDelay(ctx context.Context, u *mat.Dense, x0 *mat.VecDense, opts *SimulateOpts, finalState bool, probe stateProbe) (*Response, error) {
	problem := newSimulationProblem(sys, u, x0, opts)
	n, m, p, steps := problem.n, problem.m, problem.p, problem.steps

	totalDelay := newDelayTopology(sys).totalExternal(true)
	if totalDelay == nil {
		totalDelay = mat.NewDense(p, m, nil)
	}

	var xFinal *mat.VecDense
	var stateLag []int
	if finalState {
		var ok bool
		if stateLag, ok = sys.stateInputLags(steps); !ok {
			return nil, fmt.Errorf("Simulate: final state with Delay lacking an input+output split: %w", ErrDelayUnsupported)
		}
		xFinal = problem.newXFinal()
	}

	if p == 0 || steps == 0 {
		return &Response{Y: nil, XFinal: xFinal}, nil
	}

	Y := problem.newY()

	if n > 0 && x0 != nil {
		x := mat.NewVecDense(n, nil)
		x.CopyVec(x0)
		tmp := mat.NewVecDense(n, nil)
		yk := mat.NewVecDense(p, nil)
		yAutoRaw := Y.RawMatrix()
		ykRaw := yk.RawVector()
		outputLag := make([]int, p)
		if sys.OutputDelay != nil {
			for i := range p {
				outputLag[i] = delaySteps(sys.OutputDelay[i], steps)
			}
		}
		if probe.low != nil && !finalState {
			first := steps
			for _, delay := range outputLag {
				first = min(first, delay)
			}
			probe.end -= first
		}
		for k := range steps {
			if err := sampleContextErr(ctx, k); err != nil {
				return nil, err
			}
			yk.MulVec(sys.C, x)
			for i := range p {
				if k+outputLag[i] < steps {
					yAutoRaw.Data[i*yAutoRaw.Stride+k+outputLag[i]] = ykRaw.Data[i*ykRaw.Inc]
				}
			}
			if k < probe.end {
				probe.observe(x.RawVector())
			}
			tmp.MulVec(sys.A, x)
			x, tmp = tmp, x
		}
		if xFinal != nil {
			xFinal.CopyVec(x)
		}
	}

	if m == 0 {
		return &Response{Y: Y, XFinal: xFinal}, nil
	}

	uRaw := u.RawMatrix()
	dRaw := sys.D.RawMatrix()
	delayRaw := totalDelay.RawMatrix()
	yRaw := Y.RawMatrix()

	delayIdx := make([]int, p*m)
	for i := range p {
		for j := range m {
			d := delayRaw.Data[i*delayRaw.Stride+j]
			if d < 0 {
				return nil, fmt.Errorf("%w: delay(%d,%d) = %g", ErrNegativeDelay, i, j, d)
			}
			delayIdx[i*m+j] = delaySteps(d, steps)
		}
	}

	yForced := mat.NewDense(p, m, nil)
	yForcedRaw := yForced.RawMatrix()

	var end []int
	if probe.low != nil {
		end = make([]int, m)
		for j := range m {
			end[j] = driveHorizon(steps, j, finalState, stateLag, delayRaw)
		}
	}

	var xCols, nextX *mat.Dense
	var bRaw blas64.General
	if n > 0 {
		xCols = mat.NewDense(n, m, nil)
		nextX = mat.NewDense(n, m, nil)
		bRaw = sys.B.RawMatrix()
	}

	for k := range steps {
		if err := sampleContextErr(ctx, k); err != nil {
			return nil, err
		}
		if xFinal != nil {
			addLaggedStates(xFinal, xCols, stateLag, steps-k)
		}
		var nextRaw blas64.General
		if n > 0 {
			yForced.Mul(sys.C, xCols)
			if end != nil {
				r := xCols.RawMatrix()
				for j, limit := range end {
					if k < limit {
						probe.observe(blas64.Vector{N: n, Inc: r.Stride, Data: r.Data[j:]})
					}
				}
			}
			nextX.Mul(sys.A, xCols)
			nextRaw = nextX.RawMatrix()
		} else {
			yForced.Zero()
		}

		for j := range m {
			uk := uRaw.Data[j*uRaw.Stride+k]
			if n > 0 && uk != 0 {
				blas64.Axpy(uk,
					blas64.Vector{N: n, Inc: bRaw.Stride, Data: bRaw.Data[j:]},
					blas64.Vector{N: n, Inc: nextRaw.Stride, Data: nextRaw.Data[j:]},
				)
			}
			for i := range p {
				outIdx := k + delayIdx[i*m+j]
				if outIdx >= steps {
					continue
				}
				val := yForcedRaw.Data[i*yForcedRaw.Stride+j] + dRaw.Data[i*dRaw.Stride+j]*uk
				yRaw.Data[i*yRaw.Stride+outIdx] += val
			}
		}

		if n > 0 {
			xCols, nextX = nextX, xCols
		}
	}

	if xFinal != nil {
		addLaggedStates(xFinal, xCols, stateLag, 0)
	}

	return &Response{Y: Y, XFinal: xFinal}, nil
}

// stateInputLags returns the delay each input reaches the states with:
// InputDelay plus the input share of Delay, split as PullDelaysToLFT does.
// ok is false when Delay has no input+output split, so no single state of
// (A, B) sees the delayed inputs. Lags are capped at steps+1, past any
// remaining count addLaggedStates matches.
func (sys *System) stateInputLags(steps int) (lags []int, ok bool) {
	_, m, _ := sys.Dims()
	total := make([]float64, m)
	if sys.Delay != nil {
		in, _, residual := sys.decomposeIODelay()
		if delayMatrixHasNonzero(residual) {
			return nil, false
		}
		for j, d := range in {
			total[j] = math.Round(d)
		}
	}
	for j, d := range sys.InputDelay {
		total[j] += math.Round(d)
	}
	lags = make([]int, m)
	for j, d := range total {
		lags[j] = delaySteps(d, steps+1)
	}
	return lags, true
}

// addLaggedStates adds column j of xCols, the state driven by undelayed u_j,
// to x for each input whose lag equals remaining: x_N driven by u_j delayed
// by lag is the undelayed state at N-lag.
func addLaggedStates(x *mat.VecDense, xCols *mat.Dense, lags []int, remaining int) {
	xRaw := xCols.RawMatrix()
	n := x.Len()
	for j, lag := range lags {
		if lag != remaining {
			continue
		}
		for i := range n {
			x.SetVec(i, x.AtVec(i)+xRaw.Data[i*xRaw.Stride+j])
		}
	}
}

// Each internal-delay equation combines the current state, input and
// delayed signal. A small contribution can disappear between two large
// cancelling blocks, even if every matrix-vector product is exact.
type delayEquation struct {
	block [3]blas64.General
	peak  [3]float64
}

func newDelayEquation(state, input, delayed *mat.Dense) (e delayEquation) {
	for i, a := range [3]*mat.Dense{state, input, delayed} {
		if a != nil {
			e.block[i] = a.RawMatrix()
			e.peak[i] = maxAbsDense(a)
		}
	}
	return e
}

type delaySignals struct {
	vec  [3]blas64.Vector
	peak [3]float64
}

// All destinations here are private, contiguous scratch vectors.
func (e *delayEquation) apply(out blas64.Vector, s *delaySignals) {
	beta, scale := 0.0, 0.0
	finite := true
	for j := range e.block {
		if !isFinite(e.peak[j]) || !isFinite(s.peak[j]) {
			finite = false
		} else if e.peak[j] == 0 || s.peak[j] == 0 {
			continue
		}
		blas64.Gemv(blas.NoTrans, 1, e.block[j], s.vec[j], beta, out)
		scale = max(scale, e.peak[j]*s.peak[j])
		beta = 1
	}
	if beta == 0 {
		clear(out.Data)
		return
	}
	if !finite {
		return
	}
	// Retry rows that may have lost at least half the significand.
	limit := 0x1p-26 * scale
	for i, v := range out.Data {
		if math.Abs(v) <= limit || !isFinite(v) {
			out.Data[i] = e.compensated(i, s)
		}
	}
}

func (e *delayEquation) compensated(row int, s *delaySignals) float64 {
	var hi, lo float64
	for j := range e.block {
		if e.peak[j] == 0 || s.peak[j] == 0 {
			continue
		}
		a, x := e.block[j], s.vec[j]
		for k, c := range a.Data[row*a.Stride : row*a.Stride+a.Cols] {
			v := x.Data[k*x.Inc]
			if c == 0 || v == 0 {
				continue
			}
			p := float64(c * v)
			// Below this range the product's last bit can fall below
			// 2⁻¹⁰⁷⁴. A rounded correction can hide a third term too.
			if math.Abs(p) <= 0x1p-969 || !isFinite(p) {
				return e.exact(row, s)
			}
			var residual, lost float64
			hi, residual = twoSum(hi, p)
			lo, lost = twoSum(lo, residual)
			if lost != 0 {
				return e.exact(row, s)
			}
			lo, lost = twoSum(lo, twoProductLo(c, v, p))
			if lost != 0 {
				return e.exact(row, s)
			}
		}
	}
	return hi + lo
}

func (e *delayEquation) exact(row int, s *delaySignals) float64 {
	var sum, term, a, b big.Float
	sum.SetPrec(replayBits)
	term.SetPrec(2 * 53)
	for j := range e.block {
		if e.peak[j] == 0 || s.peak[j] == 0 {
			continue
		}
		block, x := e.block[j], s.vec[j]
		for k, c := range block.Data[row*block.Stride : row*block.Stride+block.Cols] {
			if v := x.Data[k*x.Inc]; c != 0 && v != 0 {
				term.Mul(a.SetFloat64(c), b.SetFloat64(v))
				sum.Add(&sum, &term)
			}
		}
	}
	v, _ := sum.Float64()
	return v
}

func (sys *System) simulateWithInternalDelay(ctx context.Context, u *mat.Dense, x0 *mat.VecDense, opts *SimulateOpts, watch, delay *driveScale, final bool, probe stateProbe) (*Response, error) {
	problem := newSimulationProblem(sys, u, x0, opts)
	n, m, p, steps := problem.n, problem.m, problem.p, problem.steps
	N := sys.internalDelayCount()

	if p == 0 || steps == 0 {
		return &Response{Y: nil, XFinal: problem.newXFinal()}, nil
	}

	delays := make([]int, N)
	maxDelay := 0
	for j := range N {
		delays[j] = delaySteps(sys.LFT.Tau[j], steps)
		if delays[j] > maxDelay {
			maxDelay = delays[j]
		}
	}

	bufSize := max(min(maxDelay, steps), 1)

	Y := problem.newY()
	x := problem.newXFinal()

	var zBuf []float64
	if N > 0 {
		zBuf = make([]float64, N*(bufSize+1))
	}

	wData := make([]float64, N)
	zData := make([]float64, N)
	var low []float64
	if watch != nil {
		watch.external(sys, u, final)
		low = make([]float64, N)
	}

	var uColData []float64
	var uData []float64
	var uStride int
	if m > 0 {
		uColData = make([]float64, m)
		if u != nil {
			uRaw := u.RawMatrix()
			uData = uRaw.Data
			uStride = uRaw.Stride
		}
	}

	var tmp *mat.VecDense
	if n > 0 {
		tmp = mat.NewVecDense(n, nil)
	}

	yRaw := Y.RawMatrix()
	ykData := make([]float64, p)

	output := newDelayEquation(sys.C, sys.D, sys.LFT.D12)
	feedback := newDelayEquation(sys.LFT.C2, sys.LFT.D21, sys.LFT.D22)
	update := newDelayEquation(sys.A, sys.B, sys.LFT.B2)
	b2Gen, d12Gen := update.block[2], output.block[2]
	c2Gen, d21Gen, d22Gen := feedback.block[0], feedback.block[1], feedback.block[2]
	var xVec, tmpVec blas64.Vector
	if n > 0 {
		xVec = x.RawVector()
		tmpVec = tmp.RawVector()
	}
	ykVec := blas64.Vector{N: p, Inc: 1, Data: ykData}
	wVec := blas64.Vector{N: N, Inc: 1, Data: wData}
	zVec := blas64.Vector{N: N, Inc: 1, Data: zData}
	uColVec := blas64.Vector{N: m, Inc: 1, Data: uColData}

	for k := range steps {
		if err := sampleContextErr(ctx, k); err != nil {
			return nil, err
		}
		for j := range N {
			dj := delays[j]
			if dj == 0 {
				if k == 0 {
					wData[j] = 0
				} else {
					wData[j] = zBuf[j*(bufSize+1)+(k-1)%(bufSize+1)]
				}
			} else if k < dj {
				wData[j] = 0
			} else {
				wData[j] = zBuf[j*(bufSize+1)+(k-dj)%(bufSize+1)]
			}
			if watch != nil && (final || k+1 < steps) {
				if v := math.Abs(wData[j]); v != 0 && (low[j] == 0 || v < low[j]) {
					low[j] = v
				}
			}
		}

		if m > 0 {
			for i := range m {
				uColData[i] = uData[i*uStride+k]
			}
		}

		signals := delaySignals{
			vec:  [3]blas64.Vector{xVec, uColVec, wVec},
			peak: [3]float64{maxAbsSlice(xVec.Data), maxAbsSlice(uColData), maxAbsSlice(wData)},
		}
		output.apply(ykVec, &signals)
		for i := range p {
			yRaw.Data[i*yRaw.Stride+k] = ykData[i]
		}

		if N > 0 {
			feedback.apply(zVec, &signals)

			idx := k % (bufSize + 1)
			for j := range N {
				zBuf[j*(bufSize+1)+idx] = zData[j]
				if delay != nil && math.Abs(zData[j]) < 0x1p-1022 {
					left := steps - k - max(1, delays[j])
					if left > 0 && (delayFeeds(d12Gen, j) || (left > 1 || final) && delayFeeds(b2Gen, j) ||
						left > 1 && delayFeeds(d22Gen, j)) {
						delay.row(c2Gen, j, xVec)
						delay.row(d21Gen, j, uColVec)
						delay.row(d22Gen, j, wVec)
					}
				}
			}
		}

		if n > 0 {
			if k < probe.end {
				probe.observe(xVec)
			}
			update.apply(tmpVec, &signals)
			x, tmp = tmp, x
			xVec, tmpVec = tmpVec, xVec
		}
	}

	for j, v := range low {
		watch.column(b2Gen, j, v)
	}
	return &Response{Y: Y, XFinal: x}, nil
}
