package controlsys

import (
	"math"
	"testing"
)

// The cut of the stiff splits moves to the widest gap > 10 within 1e±3 of
// the nominal cut, at √lo·√hi (SCPYGG ruling, frozen constants).
func TestStiffSplitGapCut(t *testing.T) {
	inf := math.Inf(1)
	for _, tc := range []struct {
		name string
		mods []float64
		thr  float64
		want float64
	}{
		{"no gap keeps nominal", []float64{1, 2, 4, 8, 16}, 4, 4},
		{"ratio exactly 10 keeps nominal", []float64{1, 10}, 3, 3},
		{"just above 10 moves", []float64{1, 10.5}, 3, math.Sqrt(10.5)},
		{"widest wins", []float64{1, 100, 1e5}, 1e3, math.Sqrt(100) * math.Sqrt(1e5)},
		{"tie takes the lowest", []float64{1, 100, 1e4}, 100, 10},
		{"unsorted input", []float64{1e4, 1, 3}, 30, math.Sqrt(3) * math.Sqrt(1e4)},
		{"hi at the lower window edge qualifies", []float64{0.0001, 0.002}, 2, math.Sqrt(0.0001) * math.Sqrt(0.002)},
		{"hi below the window is skipped", []float64{0.0001, 0.0019}, 2, 2},
		{"lo at the upper window edge qualifies", []float64{2000, 1e5}, 2, math.Sqrt(2000) * math.Sqrt(1e5)},
		{"lo above the window is skipped", []float64{2001, 1e5}, 2, 2},
		{"zero modulus is skipped", []float64{0, 1, 2}, 1, 1},
		{"zero then a gap", []float64{0, 1, 50}, 5, math.Sqrt(50)},
		{"infinite modulus is skipped", []float64{1, 2, inf}, 1.5, 1.5},
		{"NaN modulus is skipped", []float64{1, math.NaN()}, 1, 1},
		{"no moduli", nil, 7, 7},
		{"overflow-safe midpoint", []float64{1e300, 1e305}, 1e302, math.Sqrt(1e300) * math.Sqrt(1e305)},
	} {
		got := stiffCut(tc.mods, tc.thr)
		if got != tc.want || math.IsInf(got, 0) {
			t.Errorf("%s: stiffCut(%v, %g) = %g, want %g", tc.name, tc.mods, tc.thr, got, tc.want)
		}
	}
}
