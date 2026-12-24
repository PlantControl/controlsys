package controlsys

// lsimStep is a step of height amp on input j at time at.
type lsimStep struct {
	j       int
	at, amp float64
}

// lsimStepsOracle is the oracle response to the sum of steps at t plus the
// free response from x0 (nil: none); ok is false when a shifted time lies
// on the internal delay grid.
func lsimStepsOracle(o lftStepOracle, sys *System, steps []lsimStep, x0 []float64, t float64) ([]float64, bool) {
	y := make([]float64, o.p)
	if x0 != nil {
		w, ok := o.delayedResponse(sys, -1, x0, t)
		if !ok {
			return nil, false
		}
		copy(y, w)
	}
	for _, s := range steps {
		if t-s.at <= 0 {
			continue
		}
		w, ok := o.delayedResponse(sys, s.j, nil, t-s.at)
		if !ok {
			return nil, false
		}
		for i := range y {
			y[i] += s.amp * w[i]
		}
	}
	return y, true
}
