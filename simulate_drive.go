package controlsys

import (
	"context"
	"fmt"
	"math"

	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/mat"
)

// driveScale holds shifts for x̄ᵢ = 2ᵏⁱ·xᵢ. A large initial state on one
// row must not keep a tiny input on a different row from being resolved.
type driveScale []int

func (s *driveScale) product(n, i int, a, v float64) {
	if a == 0 || v == 0 || math.Abs(a*v) >= 0x1p-1022 {
		return
	}
	if *s == nil {
		*s = make(driveScale, n)
	}
	(*s)[i] = max((*s)[i], -1022-math.Ilogb(math.Abs(a))-math.Ilogb(math.Abs(v)))
}

func (s *driveScale) column(b blas64.General, j int, low float64) {
	if low == 0 || !isFinite(low) {
		return
	}
	for i := range b.Rows {
		s.product(b.Rows, i, b.Data[i*b.Stride+j], low)
	}
}

func (s *driveScale) row(b blas64.General, i int, v blas64.Vector) {
	for j := range v.N {
		s.product(b.Rows, i, b.Data[i*b.Stride+j], v.Data[j*v.Inc])
	}
}

func delayFeeds(b blas64.General, j int) bool {
	for i := range b.Rows {
		if b.Data[i*b.Stride+j] != 0 {
			return true
		}
	}
	return false
}

// An input at sample t first affects output t+1+delay. XFinal instead
// includes the last update, with only the delay into the state.
func driveHorizon(steps, j int, final bool, lag []int, delays blas64.General) int {
	if final {
		if lag != nil {
			return steps - lag[j]
		}
		return steps
	}
	first := 0
	if delays.Rows > 0 {
		first = steps
		for i := range delays.Rows {
			first = min(first, delaySteps(delays.Data[i*delays.Stride+j], steps))
		}
	}
	return steps - first - 1
}

func (s *driveScale) external(sys *System, u *mat.Dense, final bool) float64 {
	low := 1.0
	if u == nil || sys.B == nil || sys.B.IsEmpty() {
		return low
	}
	b, in := sys.B.RawMatrix(), u.RawMatrix()
	var lag []int
	var delays blas64.General
	if !sys.HasInternalDelay() && sys.HasDelay() {
		if final {
			lag, _ = sys.stateInputLags(in.Cols)
		} else if d := newDelayTopology(sys).totalExternal(true); d != nil {
			delays = d.RawMatrix()
		}
	}
	for j := range b.Cols {
		end := driveHorizon(in.Cols, j, final, lag, delays)
		if end <= 0 {
			continue
		}
		lo := math.Inf(1)
		for _, v := range in.Data[j*in.Stride : j*in.Stride+end] {
			if v != 0 {
				lo = min(lo, math.Abs(v))
			}
		}
		s.column(b, j, lo)
		low = min(low, lo)
	}
	return low
}

// Probe only when a chain of state updates can reach the subnormal range.
// Include repeated visits if a later gain can amplify them or x is requested.
func (d simulationDispatcher) weakStateRisk(x0 *mat.VecDense, low float64, steps int) bool {
	n, _, _ := d.sys.Dims()
	if !d.finalState {
		steps--
	}
	if n == 0 || steps <= 0 || x0 == nil && steps == 1 {
		return false
	}
	if d.sys.HasInternalDelay() {
		return true
	}
	a, _ := foldExponents(d.sys.A)
	if a == math.MaxInt {
		return false
	}
	b, _ := foldExponents(d.sys.B)
	start := min(0, b) + math.Ilogb(low)
	if x0 != nil {
		x := x0.RawVector()
		for i := range x.N {
			if v := x.Data[i*x.Inc]; v != 0 {
				start = min(start, math.Ilogb(math.Abs(v)))
			}
		}
	}
	a = min(0, a)
	if start+min(n, steps)*a < -1022 {
		return true
	}
	return start+steps*a < -1022 &&
		(d.finalState || d.sys.C.Norm(math.Inf(1)) > 1 || d.sys.A.Norm(math.Inf(1)) > 1)
}

type stateProbe struct {
	low []float64
	end int
}

func (p stateProbe) observe(x blas64.Vector) {
	for j, lo := range p.low {
		if v := math.Abs(x.Data[j*x.Inc]); v != 0 && (lo == 0 || v < lo) {
			p.low[j] = v
		}
	}
}

func (p stateProbe) record(a blas64.General, s *driveScale) {
	for j, lo := range p.low {
		s.column(a, j, lo)
	}
}

// Keep every downstream state at the same scale. Otherwise a recovered
// input could disappear again at the next multiplication by A.
func (s driveScale) spread(sys *System) (target, floor int) {
	reached := make([]bool, len(s))
	for i, k := range s {
		reached[i] = k > 0
		floor = max(floor, k)
	}
	structuralClosure(sys.A.RawMatrix(), reached, false)
	for i, yes := range reached {
		if yes {
			s[i] = floor
		}
	}
	c := maxAbsDense(sys.C)
	if sys.LFT != nil {
		c = max(c, maxAbsDense(sys.LFT.C2))
	}
	if c == 0 {
		return floor, floor
	}
	// The smallest drive has exponent −1022−floor. Center it against C
	// when possible, with the minimum normalizing shift as a fallback.
	return max(floor, (math.Ilogb(c)+1022+floor)/2), floor
}

func (s driveScale) model(sys *System, x0 *mat.VecDense, shift int) (*System, *mat.VecDense, bool) {
	n, _, _ := sys.Dims()
	inv := make([]int, n)
	for i, k := range s {
		if k > 0 {
			s[i], inv[i] = shift, -shift
		}
	}
	out := sys.Copy()
	if !scalePencilBlock(out.A, s, inv) || !scalePencilIO(out, s, inv) {
		return nil, nil, false
	}
	if x0 == nil {
		return out, nil, true
	}
	x := mat.NewVecDense(n, nil)
	for i, k := range s {
		v := math.Ldexp(x0.AtVec(i), k)
		if !isFinite(v) {
			return nil, nil, false
		}
		x.SetVec(i, v)
	}
	return out, x, true
}

// A diagonal scaling S commutes with the delay bank. Scale z and w by S
// together, so D₂₂ becomes S·D₂₂·S⁻¹ and the external response is unchanged.
func (s driveScale) delayModel(sys *System) (*System, bool) {
	out, err := sys.pullDelaysToLFT()
	if err != nil || out.internalDelayCount() != len(s) {
		return nil, false
	}
	inv := make([]int, len(s))
	for i, k := range s {
		inv[i] = -k
	}
	l := out.LFT
	return out, scalePencilBlock(l.C2, s, nil) && scalePencilBlock(l.D21, s, nil) &&
		scalePencilBlock(l.D22, s, inv) && scalePencilBlock(l.B2, nil, inv) && scalePencilBlock(l.D12, nil, inv)
}

func (d simulationDispatcher) runDriven(ctx context.Context, u *mat.Dense, x0 *mat.VecDense, opts *SimulateOpts, protect bool) (*Response, []int, error) {
	if !protect || !d.sys.HasInternalDelay() {
		return d.runStateDriven(ctx, u, x0, opts, protect)
	}
	var delay driveScale
	d.delay = &delay
	resp, shift, err := d.runStateDriven(ctx, u, x0, opts, protect)
	if delay == nil || resp == nil {
		return resp, shift, err
	}
	if sys, ok := delay.delayModel(d.sys); ok {
		d.sys = sys
		delay = nil
		trial, scaled, trialErr := d.runStateDriven(ctx, u, x0, opts, protect)
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		if finite, _ := boundedSimulation(trial, nil); finite != nil {
			if delay == nil {
				return trial, scaled, trialErr
			}
			resp, shift = trial, scaled
		}
	}
	return resp, shift, fmt.Errorf("Simulate: unresolved internal delay product: %w", ErrAccuracyUnverified)
}

// Internal drives and state updates depend on the trajectory. Observe
// actual samples on the first run and check again on the scaled run.
func (d simulationDispatcher) runStateDriven(ctx context.Context, u *mat.Dense, x0 *mat.VecDense, opts *SimulateOpts, protect bool) (*Response, []int, error) {
	var s driveScale
	var stored *Response
	var err error
	internal := d.sys.HasInternalDelay()
	low := 1.0
	if protect && !internal {
		low = s.external(d.sys, u, d.finalState)
	}
	if d.states {
		_, steps := u.Dims()
		d.states = d.weakStateRisk(x0, low, steps)
	}
	if protect && (internal || d.states) {
		d.watch = &s
		stored, err = d.run(ctx, u, x0, opts)
		if err != nil || s == nil {
			return stored, nil, err
		}
	}
	if s == nil {
		resp, err := d.run(ctx, u, x0, opts)
		return resp, nil, err
	}
	if n, _, _ := d.sys.Dims(); len(s) == n {
		target, floor := s.spread(d.sys)
		for k := target; ; k = floor {
			if sys, x, ok := s.model(d.sys, x0, k); ok {
				trial := d
				trial.sys = sys
				var missed driveScale
				if d.watch != nil {
					trial.watch = &missed
				}
				resp, err := boundedSimulation(trial.run(ctx, u, x, opts))
				if canceled := ctx.Err(); canceled != nil {
					return nil, nil, canceled
				}
				if err == nil {
					if missed != nil {
						err = fmt.Errorf("Simulate: scaled state or input product below normal range: %w", ErrAccuracyUnverified)
					}
					return resp, s, err
				}
			}
			if k == floor {
				break
			}
		}
	}
	if stored == nil {
		stored, err = d.run(ctx, u, x0, opts)
		if err != nil {
			return nil, nil, err
		}
	}
	return stored, nil, fmt.Errorf("Simulate: state scaling unavailable, used original coordinates: %w", ErrAccuracyUnverified)
}
