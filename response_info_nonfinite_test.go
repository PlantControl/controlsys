package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// MUMQ3R: non-finite samples of a user TimeResponse must be rejected, not
// reported as Inf metrics or silently skipped.
func TestStepInfoRejectsNonFiniteY(t *testing.T) {
	tt := []float64{0, 1, 2, 3, 4}
	for name, v := range map[string]float64{"+Inf": math.Inf(1), "-Inf": math.Inf(-1), "NaN": math.NaN()} {
		y := mat.NewDense(2, 5, []float64{0, 0.5, 1.2, 0.95, 1, 0, 0.4, 0.8, 0.9, 1})
		y.Set(1, 2, v)
		info, err := StepInfo(&TimeResponse{T: tt, Y: y}, nil)
		if !errors.Is(err, ErrInvalidArgument) || info != nil {
			t.Errorf("Y %s: got %v, %v; want nil, ErrInvalidArgument", name, info, err)
		}
	}
}

func TestStepInfoRejectsNonFiniteTime(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)
	for name, tt := range map[string][]float64{
		"NaN first":  {nan, 1, 2, 3, 4},
		"NaN mid":    {0, 1, nan, 3, 4},
		"+Inf last":  {0, 1, 2, 3, inf},
		"-Inf first": {-inf, 1, 2, 3, 4},
	} {
		y := mat.NewDense(1, 5, []float64{0, 0.5, 1.2, 0.95, 1})
		info, err := StepInfo(&TimeResponse{T: tt, Y: y}, nil)
		if !errors.Is(err, ErrInvalidArgument) || info != nil {
			t.Errorf("T %s: got %v, %v; want nil, ErrInvalidArgument", name, info, err)
		}
	}
}

func TestStepInfoRejectsNonIncreasingTime(t *testing.T) {
	for name, tt := range map[string][]float64{
		"repeated":   {0, 1, 1, 3, 4},
		"decreasing": {0, 1, 2, 1.5, 4},
	} {
		y := mat.NewDense(1, 5, []float64{0, 0.5, 1.2, 0.95, 1})
		info, err := StepInfo(&TimeResponse{T: tt, Y: y}, nil)
		if !errors.Is(err, ErrInvalidArgument) || info != nil {
			t.Errorf("T %s: got %v, %v; want nil, ErrInvalidArgument", name, info, err)
		}
	}
}

func TestStepInfoFiniteResponseLiteral(t *testing.T) {
	y := mat.NewDense(1, 5, []float64{0, 0.5, 1.2, 0.95, 1})
	info, err := StepInfo(&TimeResponse{T: []float64{0, 1, 2, 3, 4}, Y: y}, nil)
	if err != nil {
		t.Fatal(err)
	}
	m := info.Metrics[0]
	if math.Abs(m.Overshoot-20) > 1e-12 || m.Peak != 1.2 || m.PeakTime != 2 || m.SteadyStateValue != 1 || m.Undershoot != 0 {
		t.Errorf("metrics = %+v", m)
	}
	if rise, ok := m.RiseTime(); !ok || math.Abs(rise-9.6/7) > 1e-12 {
		t.Errorf("rise = %g, %v; want 9.6/7", rise, ok)
	}
	if settle, ok := m.SettlingTime(); !ok || settle != 4 {
		t.Errorf("settling = %g, %v; want 4", settle, ok)
	}
}

func TestStepInfoStridedYIgnoresOutsideView(t *testing.T) {
	nan := math.NaN()
	full := mat.NewDense(2, 6, []float64{
		0, 0.5, 1.2, 0.95, 1, nan,
		nan, nan, nan, nan, nan, nan,
	})
	y := full.Slice(0, 1, 0, 5).(*mat.Dense)
	info, err := StepInfo(&TimeResponse{T: []float64{0, 1, 2, 3, 4}, Y: y}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if info.Metrics[0].Peak != 1.2 {
		t.Errorf("peak = %g, want 1.2", info.Metrics[0].Peak)
	}
}
