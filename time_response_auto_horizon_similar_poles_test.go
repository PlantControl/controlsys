package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// lagsInRow is n lags in series with rates 1, 1+spread, 1+2·spread, …, each
// of unit DC gain.
func lagsInRow(t *testing.T, n int, spread, dt float64) *System {
	t.Helper()
	den, gain := []float64{1}, 1.0
	for k := range n {
		rate := 1 + spread*float64(k)
		pole, g := -rate, rate
		if dt > 0 {
			pole = math.Exp(-rate * dt)
			g = 1 - pole
		}
		next := make([]float64, len(den)+1)
		for i, v := range den {
			next[i] += v
			next[i+1] -= pole * v
		}
		den, gain = next, gain*g
	}
	r, err := (&TransferFunc{Num: [][][]float64{{{gain}}}, Den: [][]float64{den}, Dt: dt}).StateSpace()
	if err != nil {
		t.Fatal(err)
	}
	return r.Sys
}

func autoSettlingTime(t *testing.T, sys *System, tFinal float64) (float64, bool) {
	t.Helper()
	info, err := StepInfoForSystem(sys, tFinal, nil)
	if err != nil {
		t.Fatal(err)
	}
	return info.Metrics[0].SettlingTime()
}

// Equal or similar lags in a row settle later than one alone, and the
// automatic horizon used to end before they did.
func TestStepInfoAutoHorizonLagsInRow(t *testing.T) {
	for _, dt := range []float64{0, 0.1, 0.5} {
		for _, spread := range []float64{0, 0.1, 0.3} {
			for n := 1; n <= 8; n++ {
				sys := lagsInRow(t, n, spread, dt)
				got, ok := autoSettlingTime(t, sys, 0)
				want, long := autoSettlingTime(t, sys, 60)
				if !ok || !long || math.Abs(got-want) > 0.1 {
					t.Errorf("dt=%g spread=%g n=%d: settling time %g, %v; want %g", dt, spread, n, got, ok, want)
				}
			}
		}
	}
}

// 1/(s+1)³ is within 2% once e^−t(1+t+t²/2) = 0.02, at t = 7.5166.
func TestStepInfoAutoHorizonThreeEqualLags(t *testing.T) {
	got, ok := autoSettlingTime(t, lagsInRow(t, 3, 0, 0), 0)
	if !ok || math.Abs(got-7.5166) > 0.1 {
		t.Errorf("settling time = %g, %v; want 7.5166", got, ok)
	}
}

// Every stable discrete model with two states, A of −½, 0, ½ and B, C, D of
// −1, 0, 1, settles within the automatic horizon unless its step ends at 0.
func TestStepInfoAutoHorizonEverySmallDiscreteModel(t *testing.T) {
	checked := 0
	for at := range 19683 {
		var v [9]float64
		for i, k := 0, at; i < len(v); i, k = i+1, k/3 {
			v[i] = float64(k%3 - 1)
		}
		a := []float64{v[0] / 2, v[1] / 2, v[2] / 2, v[3] / 2}
		tr, det := a[0]+a[3], a[0]*a[3]-a[1]*a[2]
		if !(math.Abs(det) < 1 && math.Abs(tr) < 1+det) {
			continue
		}
		end := v[8] + (v[6]*((1-a[3])*v[4]+a[1]*v[5])+v[7]*(a[2]*v[4]+(1-a[0])*v[5]))/(1-tr+det)
		if end == 0 {
			continue
		}
		sys, err := New(mat.NewDense(2, 2, a), mat.NewDense(2, 1, v[4:6]), mat.NewDense(1, 2, v[6:8]), mat.NewDense(1, 1, v[8:]), 0.5)
		if err != nil {
			t.Fatal(err)
		}
		checked++
		if _, ok := autoSettlingTime(t, sys, 0); !ok {
			t.Fatalf("A=%v B=%v C=%v D=%v: no settling time", a, v[4:6], v[6:8], v[8])
		}
	}
	if checked < 5000 {
		t.Fatalf("checked %d models, want at least 5000", checked)
	}
}
