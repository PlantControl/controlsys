package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestStepInfoExtremeValues(t *testing.T) {
	grid := []float64{0, 1, 2, 3}
	values := mat.NewDense(2, 5, []float64{
		-1e308, 0, 1.7e308, 1e308, 0,
		1e308, 0, -1.7e308, -1e308, 0,
	})
	resp := &TimeResponse{T: grid, Y: values.Slice(0, 2, 0, 4).(*mat.Dense)}
	for _, tc := range []struct {
		initial           []float64
		over, under, rise float64
	}{
		{nil, 70, 100, 8.0 / 17},
		{[]float64{-1e308, 1e308}, 35, 0, 0.8 + 8.0/17},
	} {
		got, err := StepInfo(resp, &StepInfoOptions{InitialValue: tc.initial})
		if err != nil {
			t.Fatal(err)
		}
		for i, m := range got.Metrics {
			rise, risen := m.RiseTime()
			settle, ok := m.SettlingTime()
			sign := 1 - 2*float64(i)
			if !(math.Abs(m.Overshoot-tc.over) < 1e-12 && math.Abs(m.Undershoot-tc.under) < 1e-12 && m.Peak == sign*1.7e308 && m.PeakTime == 2 && m.SteadyStateValue == sign*1e308 && risen && math.Abs(rise-tc.rise) < 2e-15 && ok && settle == 3) {
				t.Errorf("initial %v row %d: %+v", tc.initial, i, m)
			}
		}
	}
}

func TestStepInfoExtremeInterpolation(t *testing.T) {
	big := math.MaxFloat64
	for _, tc := range []struct {
		y, t                           []float64
		initial                        float64
		limits                         [2]float64
		threshold, rise, settle, under float64
	}{
		{[]float64{-big, big}, []float64{0, 2}, -big, [2]float64{}, 0, 1.6, 2, 0},
		{[]float64{0, 1}, []float64{-big, big}, 0, [2]float64{.375, .625}, 0, .5 * big, big, 0},
		{[]float64{-big, -.95 * big, 0, big}, []float64{0, 1, 2, 3}, -big, [2]float64{0, 1}, .9, 3, 2, 0},
		{[]float64{-1.65e308, 1e308, 1.5e308}, []float64{0, 1, 2}, 1e308, [2]float64{0, 1}, 0, 1, 2, 530},
		{[]float64{-1.5e308, -1e308}, []float64{0, 1}, -1.5e308, [2]float64{0, 1}, 0, 1, 1, 0},
	} {
		got, err := StepInfo(&TimeResponse{T: tc.t, Y: mat.NewDense(1, len(tc.y), tc.y)}, &StepInfoOptions{InitialValue: []float64{tc.initial}, RiseTimeLimits: tc.limits, SettlingThreshold: tc.threshold})
		if err != nil {
			t.Fatal(err)
		}
		m := got.Metrics[0]
		rise, ok := m.RiseTime()
		settle, settled := m.SettlingTime()
		if !(ok && settled && math.Abs(rise/tc.rise-1) < 2e-15 && settle == tc.settle && math.Abs(m.Undershoot-tc.under) < 2e-12 && m.Overshoot == 0) {
			t.Errorf("%v at %v: %+v", tc.y, tc.t, m)
		}
	}
}

func TestStepInfoMetricOverflow(t *testing.T) {
	for _, tc := range []struct{ grid, values []float64 }{
		{[]float64{0, 1}, []float64{1, math.SmallestNonzeroFloat64}},
		{[]float64{0, 1}, []float64{-1, math.SmallestNonzeroFloat64}},
		{[]float64{-math.MaxFloat64, math.MaxFloat64}, []float64{0, 1}},
	} {
		got, err := StepInfo(&TimeResponse{T: tc.grid, Y: mat.NewDense(1, 2, tc.values)}, nil)
		if got != nil || !errors.Is(err, ErrOverflow) {
			t.Errorf("values %g at %g got %+v, %v", tc.values, tc.grid, got, err)
		}
	}
}
