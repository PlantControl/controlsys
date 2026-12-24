package controlsys

import (
	"math"
	"testing"
)

// Reference for the discrete test: the same DC gain with a resolvable pole.
func TestBandwidthLargeDCGainContinuousReference(t *testing.T) {
	sys, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{1e14}, []float64{1}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	bw, err := Bandwidth(sys, -3)
	if err != nil {
		t.Fatal(err)
	}
	if want := math.Sqrt(math.Pow(10, 0.3) - 1); math.Abs(bw-want) > 1e-12*want {
		t.Errorf("Bandwidth = %.17g, want %.17g", bw, want)
	}
}
