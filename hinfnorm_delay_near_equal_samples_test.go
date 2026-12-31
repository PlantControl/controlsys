package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// TestHinfNormDelayNearlyEqualSamples: a repeated lightly damped pole puts
// two samples a rounding error apart, and either can read higher. The peak
// beside them must be found from both sides.
func TestHinfNormDelayNearlyEqualSamples(t *testing.T) {
	plant, err := New(
		mat.NewDense(4, 4, []float64{
			-0.01, 0.7384316343785196, 0.628625625183703, 0.2438207224816358,
			-0.7384316343785196, -0.01, 0.2438207224816358, -0.628625625183703,
			-0.628625625183703, -0.2438207224816358, -0.01, 0.7384316343785196,
			-0.2438207224816358, 0.628625625183703, -0.7384316343785196, -0.01,
		}),
		mat.NewDense(4, 1, []float64{-0.9667981925794609, -0.01238866346289056, 0.960170286650366, 0.5260775173811045}),
		mat.NewDense(1, 4, []float64{-0.0856888753368947, -0.02107957994307797, 0.09931849187581927, -0.04313768449706192}),
		mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := plant.SetInputDelay([]float64{0.01}); err != nil {
		t.Fatal(err)
	}
	loop, err := Feedback(plant, nil, -1)
	if err != nil {
		t.Fatal(err)
	}
	e, err := newDelayLFT(loop)
	if err != nil {
		t.Fatal(err)
	}
	want, peak, err := e.scan([]float64{0.99, 1, 1.005, 1.01, 1.02, 1.03, 1.05})
	if err != nil {
		t.Fatal(err)
	}
	for i := -20; i <= 20; i++ {
		w := peak + 2.5e-4*float64(i)
		for ulps := 1; ulps <= 8; ulps++ {
			got, at, err := e.scan([]float64{0.95, w, w + float64(ulps)*0x1p-52, 1.07})
			if err != nil {
				t.Fatal(err)
			}
			if !(math.Abs(got-want) <= 1e-9*want) {
				t.Fatalf("samples at %v: peak %v at %v, want %v at %v", w, got, at, want, peak)
			}
		}
	}
}
