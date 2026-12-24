package controlsys

import (
	"testing"
)

// A DC gain certified exactly at the level is no crossing by itself: dpar
// a=0.5,b=0.1,k=0.5 has G(1) = 1, and the stored model's |L| stays below
// 1 beside DC (exact count; 640-bit evaluation down to ω = 2e-39, where a
// 320-bit evaluation flips sign on rounding of the double pole at z = 1).
func TestAllMarginAtLevelDCNoCrossing(t *testing.T) {
	sys, err := NewFromSlices(3, 1, 1, []float64{1, 0, 0, 0, 0, -0.5, 0, 1, 1.5}, []float64{0.5, -0.25, 0}, []float64{1, 0, 1}, []float64{0}, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	res, err := AllMargin(sys)
	if err != nil {
		t.Fatalf("AllMargin: %v", err)
	}
	if len(res.GainCrossFreqs) != 0 {
		t.Fatalf("GainCrossFreqs = %.17g, want none", res.GainCrossFreqs)
	}
}
