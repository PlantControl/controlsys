package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// longDelayLoop is k·PI·plant·e^(−sτ) in unit feedback.
func longDelayLoop(t *testing.T, num, den []float64, tau, kp, ki float64) *System {
	t.Helper()
	g := makePlant(t, num, den)
	if err := g.SetInputDelay([]float64{tau}); err != nil {
		t.Fatal(err)
	}
	c, err := (&PID{Kp: kp, Ki: ki}).System()
	if err != nil {
		t.Fatal(err)
	}
	open, err := Series(c, g)
	if err != nil {
		t.Fatal(err)
	}
	loop, err := Feedback(open, nil, -1)
	if err != nil {
		t.Fatal(err)
	}
	if ok, err := loop.IsStable(); err != nil || !ok {
		t.Fatalf("loop is not stable: %v", err)
	}
	return loop
}

// Rounding grew along the delay chain of these stable loops, up to 1e10 with
// a nil error, on horizons of hundreds of delays.
func TestLsimStableDelayLoopLongHorizon(t *testing.T) {
	for _, l := range []struct {
		name        string
		num, den    []float64
		tau, kp, ki float64
		horizon     float64
	}{
		{"integrator with lag", []float64{0.1}, []float64{5, 1, 0}, 2, 0.6746410916523836, 0.003618546717852743, 1197.0886247893247},
		{"in seconds", []float64{0.1 / 60}, []float64{300, 1, 0}, 120, 0.6746410916523836, 0.003618546717852743 / 60, 71825.317},
		{"lag", []float64{0.65}, []float64{10, 1}, 5, 1.2, 0.12, 1500},
		{"three lags", []float64{1}, []float64{1, 3, 3, 1}, 0.7, 1, 0.4, 700},
		{"resonant", []float64{1}, []float64{1, 0.6, 1}, 0.5, 0.2, 0.2, 700},
	} {
		loop := longDelayLoop(t, l.num, l.den, l.tau, l.kp, l.ki)
		// Steps at j·hold, each from the grid that starts at its own jump.
		at := func(when float64) float64 {
			if when < 0 {
				return 0
			}
			r, err := Lsim(loop, mat.NewDense(2, 1, []float64{1, 1}), []float64{0, max(when, 1e-9)}, nil)
			if err != nil {
				t.Fatal(err)
			}
			return r.Y.At(0, 1)
		}
		for _, n := range []int{101, 512, 601, 1001} {
			times, held, square := make([]float64, n), mat.NewDense(n, 1, nil), mat.NewDense(n, 1, nil)
			for k := range n {
				times[k] = l.horizon * float64(k) / float64(n-1)
				held.Set(k, 0, 1)
				square.Set(k, 0, float64(1-2*(k/(n/3)%2)))
			}
			got, err := Lsim(loop, held, times, nil)
			if err != nil {
				t.Fatalf("%s n=%d: %v", l.name, n, err)
			}
			for _, k := range []int{1, n / 50, n / 10, n - 1} {
				if want := at(times[k]); math.Abs(got.Y.At(0, k)-want) > 1e-7 {
					t.Errorf("%s n=%d: y(%g) = %g, want %g", l.name, n, times[k], got.Y.At(0, k), want)
				}
			}
			if y := got.Y.At(0, n-1); math.Abs(y-1) > 1e-3 {
				t.Errorf("%s n=%d: settles at %g", l.name, n, y)
			}
			got, err = Lsim(loop, square, times, nil)
			if errors.Is(err, ErrAccuracyUnverified) {
				continue
			}
			if err != nil {
				t.Fatalf("%s n=%d: %v", l.name, n, err)
			}
			for _, k := range []int{n / 10, n / 2, n - 1} {
				want := 0.0
				for j := 0; j <= k; j++ {
					jump := square.At(j, 0)
					if j > 0 {
						jump -= square.At(j-1, 0)
					}
					if jump != 0 {
						want += jump * at(times[k]-times[j])
					}
				}
				if math.Abs(got.Y.At(0, k)-want) > 1e-6 {
					t.Errorf("%s n=%d: square wave y(%g) = %g, want %g", l.name, n, times[k], got.Y.At(0, k), want)
				}
			}
		}
	}
}
