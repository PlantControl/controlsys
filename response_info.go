package controlsys

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

// StepInfoOptions holds the optional arguments of StepInfo, as MATLAB
// stepinfo name-value pairs. Zero values select the defaults:
// RiseTimeLimits [0.1 0.9], SettlingThreshold 0.02, SteadyStateValue the
// last sample of each row and InitialValue 0 for every row (MATLAB yinit).
// Rise levels, overshoot and undershoot normalization and the settling band
// are relative to the step from InitialValue to SteadyStateValue.
type StepInfoOptions struct {
	RiseTimeLimits    [2]float64
	SettlingThreshold float64
	SteadyStateValue  []float64
	InitialValue      []float64
}

// StepInfoResult holds one StepMetric per response row, in the row order of
// TimeResponse.Y (input-major for Step: row input*p+output).
type StepInfoResult struct {
	Metrics    []StepMetric
	OutputName []string
}

// StepMetric holds the step-response characteristics of one row, as MATLAB
// stepinfo. Overshoot and Undershoot are percentages of the step size; rise
// and settling times, which may not exist within the sampled horizon, are
// reported by RiseTime and SettlingTime.
type StepMetric struct {
	Overshoot        float64
	Undershoot       float64
	Peak             float64
	PeakTime         float64
	SteadyStateValue float64

	riseTime     float64
	risen        bool
	settlingTime float64
	settled      bool
}

// RiseTime returns the time to go from the lower to the upper rise-time
// limit. ok is false when the response does not cross both limits within
// the horizon or the step size is zero (MATLAB reports NaN).
func (m StepMetric) RiseTime() (t float64, ok bool) { return m.riseTime, m.risen }

// SettlingTime returns the time after which the response stays within the
// settling band around SteadyStateValue. ok is false when it has not
// settled by the last sample (MATLAB reports NaN); lengthen tFinal.
func (m StepMetric) SettlingTime() (t float64, ok bool) { return m.settlingTime, m.settled }

// StepInfo computes the step-response characteristics of every row of resp,
// as MATLAB stepinfo (https://www.mathworks.com/help/control/ref/dynamicsystem.stepinfo.html).
// resp.T must be finite and strictly increasing with at least 2 samples, and
// resp.Y must be finite. A NaN or Inf sample returns ErrInvalidArgument.
// An unrepresentable percentage or rise time returns ErrOverflow.
func StepInfo(resp *TimeResponse, opts *StepInfoOptions) (*StepInfoResult, error) {
	if resp == nil || resp.Y == nil {
		return nil, fmt.Errorf("StepInfo: response must not be nil: %w", ErrInvalidArgument)
	}
	rows, cols := resp.Y.Dims()
	if cols != len(resp.T) {
		return nil, fmt.Errorf("StepInfo: response has %d samples but time vector has %d: %w", cols, len(resp.T), ErrDimensionMismatch)
	}
	if cols < 2 {
		return nil, fmt.Errorf("StepInfo: need at least 2 response samples: %w", ErrDimensionMismatch)
	}
	if err := requireFinite("StepInfo", "T", resp.T...); err != nil {
		return nil, err
	}
	if err := validateStepInfoTime(resp.T); err != nil {
		return nil, err
	}
	if err := finiteDense("StepInfo", "Y", resp.Y, ErrInvalidArgument); err != nil {
		return nil, err
	}

	cfg := defaultStepInfoOptions(opts)
	if err := cfg.validate(rows); err != nil {
		return nil, err
	}
	metrics := make([]StepMetric, rows)
	for row := range rows {
		m := stepMetricForRow(resp, row, cfg)
		if !isFinite(m.Overshoot) || !isFinite(m.Undershoot) || !isFinite(m.riseTime) {
			return nil, fmt.Errorf("StepInfo: metric for row %d: %w", row, ErrOverflow)
		}
		metrics[row] = m
	}
	return &StepInfoResult{Metrics: metrics, OutputName: copyStringSlice(resp.OutputName)}, nil
}

// StepInfoForSystem simulates the step response of a stable sys and returns
// its step metrics. Unstable models, including continuous models with
// internal delays that IsStable decides are unstable, return ErrUnstable.
// When IsStable cannot decide a delay model (ErrDelayUnsupported), the
// stability gate is skipped and the metrics come from the simulated
// response, as MATLAB recommends assessing such models with step. A DC gain
// that DCGain returns with ErrAccuracyUnverified sets the steady state, and
// the metrics come with the same error, as they do from a step response
// Step returns with ErrAccuracyUnverified. The metrics carry the same
// warning when a delay-free descriptor's zero-state response retains
// an extra mode whose stability the reduced pole count does not establish
// and the simulated model is not known to be stable.
func StepInfoForSystem(sys *System, tFinal float64, opts *StepInfoOptions) (*StepInfoResult, error) {
	if err := requireFiniteSystem("StepInfoForSystem", sys); err != nil {
		return nil, err
	}
	stable, err := sys.isStable(polesStoredPencil)
	switch {
	case errors.Is(err, ErrDelayUnsupported):
	case err != nil:
		return nil, fmt.Errorf("StepInfoForSystem: %w", err)
	case !stable:
		return nil, fmt.Errorf("StepInfoForSystem: model is unstable: %w", ErrUnstable)
	}
	resp, err := Step(sys, tFinal)
	if err != nil && !(resp != nil && errors.Is(err, ErrAccuracyUnverified)) {
		return nil, fmt.Errorf("StepInfoForSystem: %w", err)
	}
	unverified := err
	if opts == nil || opts.SteadyStateValue == nil {
		gain, err := sys.DCGain()
		if err != nil && !(gain != nil && errors.Is(err, ErrAccuracyUnverified)) {
			return nil, fmt.Errorf("StepInfoForSystem: %w", err)
		}
		if unverified == nil {
			unverified = err
		}
		cfg := StepInfoOptions{}
		if opts != nil {
			cfg = *opts
		}
		_, m, p := sys.Dims()
		cfg.SteadyStateValue = make([]float64, m*p)
		for input := range m {
			for output := range p {
				cfg.SteadyStateValue[input*p+output] = gain.At(output, input)
			}
		}
		opts = &cfg
	}
	info, err := StepInfo(resp, opts)
	if err != nil {
		return nil, fmt.Errorf("StepInfoForSystem: %w", err)
	}
	if unverified != nil {
		return info, fmt.Errorf("StepInfoForSystem: %w", unverified)
	}
	if stepRetainsUnstableMode(sys) {
		return info, fmt.Errorf("StepInfoForSystem: stability of retained descriptor modes: %w", ErrAccuracyUnverified)
	}
	return info, nil
}

// Step may retain a growing mode that the stored pencil counts as
// infinite. A stable lower-order pencil then cannot certify the metrics.
func stepRetainsUnstableMode(sys *System) bool {
	if !sys.IsDescriptor() || sys.HasDelay() || !descriptorERankDeficient(sys.E) {
		return false
	}
	p, err := sys.storedPencilPoles()
	if err != nil || len(p) == sys.n() {
		return false
	}
	z, err := sys.zeroStateResponseForm()
	if err != nil || z.sys == nil || z.sys.IsDescriptor() || z.sys.n() <= len(p) {
		return false
	}
	stable, err := z.sys.IsStable()
	return err != nil || !stable
}

func defaultStepInfoOptions(opts *StepInfoOptions) StepInfoOptions {
	cfg := StepInfoOptions{
		RiseTimeLimits:    [2]float64{0.1, 0.9},
		SettlingThreshold: 0.02,
	}
	if opts != nil {
		cfg = *opts
	}
	if cfg.RiseTimeLimits == [2]float64{} {
		cfg.RiseTimeLimits = [2]float64{0.1, 0.9}
	}
	if cfg.SettlingThreshold == 0 {
		cfg.SettlingThreshold = 0.02
	}
	return cfg
}

func (cfg StepInfoOptions) validate(rows int) error {
	lo, hi := cfg.RiseTimeLimits[0], cfg.RiseTimeLimits[1]
	if !(lo >= 0 && lo < hi && hi <= 1) {
		return fmt.Errorf("StepInfo: rise-time limits must satisfy 0 <= lo < hi <= 1, got [%g %g]: %w", lo, hi, ErrInvalidArgument)
	}
	if !(cfg.SettlingThreshold > 0 && cfg.SettlingThreshold < 1) {
		return fmt.Errorf("StepInfo: settling threshold must be in (0, 1), got %g: %w", cfg.SettlingThreshold, ErrInvalidArgument)
	}
	if err := validateStepInfoRowValues("steady-state", cfg.SteadyStateValue, rows); err != nil {
		return err
	}
	return validateStepInfoRowValues("initial", cfg.InitialValue, rows)
}

func validateStepInfoRowValues(name string, v []float64, rows int) error {
	if v == nil {
		return nil
	}
	if len(v) != rows {
		return fmt.Errorf("StepInfo: %s values length %d does not match response rows %d: %w", name, len(v), rows, ErrDimensionMismatch)
	}
	for row, x := range v {
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return fmt.Errorf("StepInfo: %s value %d must be finite, got %g: %w", name, row, x, ErrInvalidArgument)
		}
	}
	return nil
}

func validateStepInfoTime(t []float64) error {
	for k := 1; k < len(t); k++ {
		if t[k] <= t[k-1] {
			return fmt.Errorf("StepInfo: time vector must be strictly increasing at index %d: %w", k, ErrInvalidArgument)
		}
	}
	return nil
}

func stepMetricForRow(resp *TimeResponse, row int, cfg StepInfoOptions) StepMetric {
	y := resp.Y.RawRowView(row)
	initial := 0.0
	if cfg.InitialValue != nil {
		initial = cfg.InitialValue[row]
	}
	final := y[len(y)-1]
	if cfg.SteadyStateValue != nil {
		final = cfg.SteadyStateValue[row]
	}
	delta := final - initial
	scale := math.Abs(delta)
	half := math.IsInf(scale, 1)
	if half {
		scale = math.Abs(final*.5 - initial*.5)
	}
	if scale == 0 {
		scale = math.Max(math.Abs(final), 1)
	}
	direction := 1.0
	if delta < 0 {
		direction = -1
	}

	peak, opposite := 0, 0
	for i, v := range y {
		if direction*v > direction*y[peak] {
			peak = i
		}
		if direction*v < direction*y[opposite] {
			opposite = i
		}
	}
	m := StepMetric{Peak: y[peak], PeakTime: resp.T[peak], SteadyStateValue: final}
	if delta != 0 {
		lo := stepInterpolate(initial, final, cfg.RiseTimeLimits[0])
		hi := stepInterpolate(initial, final, cfg.RiseTimeLimits[1])
		tLo, okLo := crossingTime(resp.T, y, lo, direction)
		tHi, okHi := crossingTime(resp.T, y, hi, direction)
		if okLo && okHi {
			m.riseTime, m.risen = tHi-tLo, true
		}
		if direction*m.Peak > direction*final {
			m.Overshoot = stepPercentage(m.Peak, final, scale, half)
		}
	}
	if direction*y[opposite] < direction*initial {
		m.Undershoot = stepPercentage(initial, y[opposite], scale, half)
	}
	m.settlingTime, m.settled = settlingTime(resp.T, y, final, cfg.SettlingThreshold*scale, half)
	return m
}

func stepPercentage(a, b, scale float64, half bool) float64 {
	d := math.Abs(a - b)
	if half || math.IsInf(d, 1) {
		d = math.Abs(a*.5 - b*.5)
		if !half {
			scale *= .5
		}
	}
	if v := 100 * d; isFinite(v) {
		return v / scale
	}
	return d / scale * 100
}

func stepInterpolate(a, b, t float64) float64 {
	if t == 1 {
		return b
	}
	if math.IsInf(b-a, 0) {
		return (1-t)*a + t*b
	}
	return a + t*(b-a)
}

func crossingTime(t, y []float64, level, direction float64) (float64, bool) {
	for k, curr := range y {
		if direction*curr < direction*level {
			continue
		}
		if k == 0 {
			return t[k], true
		}
		prev := y[k-1]
		span := curr - prev
		alpha := (level - prev) / span
		if math.IsInf(span, 0) {
			alpha = (level*.5 - prev*.5) / (curr*.5 - prev*.5)
		}
		return stepInterpolate(t[k-1], t[k], alpha), true
	}
	return 0, false
}

func settlingTime(t, y []float64, final, band float64, half bool) (float64, bool) {
	for k, v := range slices.Backward(y) {
		diff := v - final
		if half {
			diff = v*.5 - final*.5
		}
		if math.Abs(diff) > band {
			if k == len(y)-1 {
				return 0, false
			}
			return t[k+1], true
		}
	}
	return t[0], true
}
