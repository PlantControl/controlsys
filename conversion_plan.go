package controlsys

import (
	"fmt"

	"plantcontrol.org/v1/gonum/mat"
)

// c2dPlan is a validated conversion: the explicit model without its
// input and output delays, and those delays.
type c2dPlan struct {
	sys                     *System // explicit, with all its delays
	work                    *System // without input and output delays
	source                  *System // as given
	dt                      float64
	opts                    C2DOptions
	inputDelay, outputDelay []float64
	pathDelay               *mat.Dense
}

func newC2DPlan(sys *System, dt float64, opts C2DOptions) (*c2dPlan, error) {
	source := sys
	if opts.Method == C2DMethodMatched && !sys.HasInternalDelay() {
		if _, m, p := sys.Dims(); m != 1 || p != 1 {
			return nil, fmt.Errorf("matched: sys is %d×%d, want SISO: %w", p, m, ErrNotSISO)
		}
	}
	sys, _, err := conversionStandardForm(sys, "descriptor reduction")
	if err != nil {
		return nil, err
	}
	plan := &c2dPlan{sys: sys, work: sys.Copy(), source: source, dt: dt, opts: opts, inputDelay: sys.InputDelay, outputDelay: sys.OutputDelay}
	work := plan.work
	work.InputDelay, work.OutputDelay = nil, nil
	hold := opts.Method == C2DMethodZOH || opts.Method == C2DMethodFOH
	if sys.Delay != nil && (opts.ThiranOrder > 0 || hold && conversionHasFractionalPathDelay(sys.Delay, dt)) {
		decomp := decomposedDelayMatrix(sys.Delay)
		work.Delay = nil
		if decomp.hasResidual() {
			work.Delay = decomp.residual
		}
		plan.inputDelay = mergeDelays(sys.InputDelay, decomp.inputDelay)
		plan.outputDelay = mergeDelays(sys.OutputDelay, decomp.outputDelay)
	}
	if opts.Method == C2DMethodTustin || opts.Method == C2DMethodMatched {
		if opts.ThiranOrder == 0 {
			if work.Delay, err = roundConversionPathDelays(work.Delay, dt); err != nil {
				return nil, err
			}
		} else if conversionHasFractionalPathDelay(work.Delay, dt) {
			plan.pathDelay, work.Delay = work.Delay, nil
		}
	}
	return plan, nil
}

func (p *c2dPlan) run() (*System, error) {
	method := p.opts.Method
	fractional := conversionHasFractionalPathDelay(p.work.Delay, p.dt)
	if p.sys.HasInternalDelay() {
		hold := method == C2DMethodZOH || method == C2DMethodFOH
		if hold && conversionHoldFeedbackNeedsAbsorption(p.work, p.inputDelay, p.outputDelay, p.dt) {
			return discretizeHoldFeedback(p.work, p.inputDelay, p.outputDelay, p.dt, p.opts)
		}
		disc, err := discretizeInternalModel(p.work, p.dt, p.opts)
		if err != nil {
			return nil, err
		}
		return p.applyExternalDelays(disc)
	}
	switch method {
	case C2DMethodFOH, C2DMethodImpulse:
		fractional = fractional || conversionHasFractionalExternalDelay(p.sys, p.dt)
	case C2DMethodZOH:
	default:
		fractional = false
	}
	if fractional {
		return discretizeDelayedChannels(p.sys, p.dt, p.opts)
	}
	disc, unverified := p.discretize()
	if disc == nil {
		return nil, unverified
	}
	out, err := p.applyExternalDelays(disc)
	if err != nil {
		return nil, err
	}
	return out, unverified
}

func (p *c2dPlan) discretize() (*System, error) {
	switch p.opts.Method {
	case C2DMethodZOH:
		return p.work.discretizeZOH(p.dt)
	case C2DMethodTustin:
		return p.work.discretizeTustin(p.dt, p.opts.PrewarpFrequency)
	case C2DMethodFOH:
		out, _, _, err := p.work.discretizeFOH(p.dt)
		return out, err
	case C2DMethodLeastSquares:
		out, _, err := p.work.leastSquaresFit(p.dt, p.opts.FitOrder)
		return out, err
	case C2DMethodImpulse:
		return p.work.discretizeImpulse(p.dt)
	case C2DMethodMatched:
		return p.work.discretizeMatched(p.dt, p.source)
	default:
		panic("unvalidated C2D method")
	}
}

func (p *c2dPlan) applyExternalDelays(disc *System) (*System, error) {
	if p.pathDelay != nil {
		var err error
		if disc, err = conversionPathThiran(disc, p.pathDelay, p.dt, p.opts); err != nil {
			return nil, err
		}
	}
	return applyConversionExternalDelays(p.work, disc, p.inputDelay, p.outputDelay, p.dt, p.opts)
}

type d2cPlan struct {
	sys, source *System
	opts        D2COptions
}

func newD2CPlan(sys *System, opts D2COptions) (*d2cPlan, error) {
	if sys.IsContinuous() {
		return nil, fmt.Errorf("system already continuous: %w", ErrWrongDomain)
	}
	if err := validateConversionSampleTime(sys.Dt); err != nil {
		return nil, err
	}
	if opts.Method == "" {
		opts.Method = C2DMethodZOH
	}
	switch opts.Method {
	case C2DMethodZOH, C2DMethodTustin, C2DMethodFOH, C2DMethodMatched:
	default:
		return nil, fmt.Errorf("unsupported method %q: %w", opts.Method, ErrInvalidConversionOptions)
	}
	if err := validatePrewarp(sys.Dt, opts.Method, opts.PrewarpFrequency); err != nil {
		return nil, err
	}
	explicit, _, err := conversionStandardForm(sys, "descriptor reduction")
	if err != nil {
		return nil, err
	}
	return &d2cPlan{sys: explicit, source: sys, opts: opts}, nil
}

func (p *d2cPlan) run() (*System, error) {
	var convert func(*System) (*System, error)
	switch p.opts.Method {
	case C2DMethodZOH:
		convert = (*System).d2cZOH
	case C2DMethodTustin:
		convert = func(sys *System) (*System, error) { return sys.undiscretizeTustin(p.opts.PrewarpFrequency) }
	case C2DMethodFOH:
		convert = (*System).d2cFOH
	case C2DMethodMatched:
		return p.sys.d2cMatched(p.source)
	default:
		panic("unvalidated D2C method")
	}
	if p.sys.HasInternalDelay() {
		return undiscretizeInternal(p.sys, convert)
	}
	return convert(p.sys)
}
