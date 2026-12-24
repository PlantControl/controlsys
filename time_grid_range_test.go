package controlsys

import (
	"errors"
	"math"
	"testing"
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
