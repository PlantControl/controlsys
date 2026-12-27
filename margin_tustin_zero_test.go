package controlsys

import (
	"math"
	"testing"
)

// Tustin gives a strictly proper plant a zero at z = −1, where rounding of
// the response used to pass for a gain margin above 300 dB.
func TestMarginTustinZeroAtNyquist(t *testing.T) {
	for _, den := range [][]float64{{1, 1}, {1, 1.4, 1}, {1, 0.2, 1}, {10, 7, 1}, {3, 4, 1}, {1, 1, 0}} {
		for _, k := range []float64{0.5, 1, 2, 5, 1e-9} {
			for _, dt := range []float64{0.05, 0.1, 0.2, 0.5, 1} {
				r, err := (&TransferFunc{Num: [][][]float64{{{k}}}, Den: [][]float64{den}}).StateSpace()
				if err != nil {
					t.Fatal(err)
				}
				sys, err := r.Sys.C2D(dt, C2DOptions{Method: C2DMethodTustin})
				if err != nil {
					t.Fatal(err)
				}
				m, err := Margin(sys)
				if err != nil {
					t.Fatal(err)
				}
				// Two poles and Tustin's map keep the phase above −180°.
				if !math.IsInf(m.GainMargin, 1) {
					t.Errorf("k=%g den=%v dt=%g: gain margin %g dB, want +Inf", k, den, dt, m.GainMargin)
				}
			}
		}
	}
}

// A loop with little gain everywhere keeps its margin above 300 dB.
func TestMarginTinyGainKeepsNyquistCrossing(t *testing.T) {
	r, err := (&TransferFunc{Num: [][][]float64{{{1e-20}}}, Den: [][]float64{{1, 0.5}}, Dt: 1}).StateSpace()
	if err != nil {
		t.Fatal(err)
	}
	m, err := Margin(r.Sys)
	if err != nil {
		t.Fatal(err)
	}
	if want := 400 + 20*math.Log10(0.5); math.Abs(m.GainMargin-want) > 1e-6 {
		t.Errorf("gain margin %g dB, want %g", m.GainMargin, want)
	}
}
