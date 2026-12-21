package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestGridCountRange(t *testing.T) {
	for _, tc := range []struct {
		intervals float64
		m, p      int
	}{
		{math.Inf(1), 1, 1}, {math.NaN(), 1, 1},
		{0x1p64, 1, 1}, {0x1p53, 1, 1}, {0x1p45, 1, 1},
		{0, math.MaxInt, math.MaxInt}, {0x1p20, 1 << 13, 1 << 13},
	} {
		if steps, err := checkedGridCount(tc.intervals, tc.m, tc.p); steps != 0 || !errors.Is(err, ErrDimensionMismatch) {
			t.Errorf("shape %+v: got %d, %v", tc, steps, err)
		}
	}
	if steps, err := gridSampleCount(1, 1e-6, 2, 3); err != nil || steps != 1000001 {
		t.Errorf("explicit grid: got %d, %v", steps, err)
	}
}

func TestTimeGridRange(t *testing.T) {
	sys := poleRangeSystem(t, 1, []float64{0.5})
	sys.B.Set(0, 0, 1)
	sys.C.Set(0, 0, 1)
	sys.Dt = 1e-310
	x0 := mat.NewVecDense(1, []float64{1})
	for name, run := range map[string]func() (*TimeResponse, error){
		"Step":    func() (*TimeResponse, error) { return Step(sys, 1) },
		"Impulse": func() (*TimeResponse, error) { return Impulse(sys, 1) },
		"Initial": func() (*TimeResponse, error) { return Initial(sys, x0, 1) },
	} {
		if resp, err := run(); resp != nil || !errors.Is(err, ErrDimensionMismatch) {
			t.Errorf("%s: got %v, %v", name, resp, err)
		}
	}
	sys.Dt = 1e308
	if resp, err := Step(sys, 0); resp != nil || !errors.Is(err, ErrInvalidArgument) {
		t.Errorf("automatic horizon: got %v, %v", resp, err)
	}
	sys.Dt = 0
	const tiny = math.SmallestNonzeroFloat64
	grid, dt, err := newTimeResponsePlanner(sys).grid(tiny, 0)
	if err != nil || dt != tiny || len(grid) != 2 || grid[0] != 0 || grid[1] != tiny {
		t.Errorf("tiny horizon: got %v, %g, %v", grid, dt, err)
	}
}

func TestGenSigGridRange(t *testing.T) {
	for _, tc := range []struct {
		tau, tf, ts float64
		want        error
	}{
		{1, 1, 1e-310, ErrDimensionMismatch},
		{math.SmallestNonzeroFloat64, 0, 0, ErrInvalidArgument},
		{1e308, 0, 1e308, ErrInvalidArgument},
	} {
		u, grid, err := GenSig("sine", tc.tau, tc.tf, tc.ts)
		if u != nil || grid != nil || !errors.Is(err, tc.want) {
			t.Errorf("GenSig(%g,%g,%g): got %v, %v, %v", tc.tau, tc.tf, tc.ts, u, grid, err)
		}
	}
	const ts = 0x1p1023
	_, grid, err := GenSig("square", ts, math.MaxFloat64, ts)
	if err != nil || len(grid) != 2 || grid[0] != 0 || grid[1] != ts {
		t.Errorf("rounded endpoint: got %v, %v", grid, err)
	}
}
