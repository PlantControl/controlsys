package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestMarginGridFrequencyRange(t *testing.T) {
	const zeta = 1e-4
	for _, s := range []float64{1, 1e155, 1e-165} {
		a := mat.NewDense(2, 2, []float64{0, s, -s, -2 * zeta * s})
		b := mat.NewDense(2, 1, []float64{0, s})
		c := mat.NewDense(1, 2, []float64{1, 0})
		sys, err := New(a, b, c, mat.NewDense(1, 1, nil), 0)
		if err != nil {
			t.Fatal(err)
		}
		if err := sys.SetInputDelay([]float64{(math.Pi / 2) / s}); err != nil {
			t.Fatal(err)
		}
		e, err := newSISOEval(sys)
		if err != nil {
			t.Fatal(err)
		}
		e.extended = true
		ws, _, err := marginGrid(sys, e)
		if err != nil {
			t.Fatal(err)
		}
		prev := 0.
		for i, w := range ws {
			if !(w > prev && w <= math.MaxFloat64) {
				t.Errorf("scale %g: grid[%d]=%g after %g", s, i, w, prev)
				break
			}
			prev = w
		}
		// At resonance the plant and delay each contribute −90°.
		_, phase, err := gridMarginCrossings(sys, e, false)
		if err != nil || len(phase) == 0 || !(math.Abs(phase[0]/s-1) < 1e-11) {
			t.Errorf("scale %g: first phase crossing %v, err %v", s, phase[:min(1, len(phase))], err)
		}
	}
}

func TestMarginDelayedResonanceScale(t *testing.T) {
	const zeta = 1e-4
	for _, s := range []float64{1, 1e-165, 1e155, 0x1p-550} {
		sys, err := NewFromSlices(2, 1, 1, []float64{0, s, -s, -2 * zeta * s}, []float64{0, zeta * s}, []float64{1, 0}, []float64{0}, 0)
		if err != nil {
			t.Fatal(err)
		}
		if err = sys.SetInputDelay([]float64{(math.Pi / 2) / s}); err != nil {
			t.Fatal(err)
		}
		// At ω=s the plant is −i/2 and the delay is −i, so the loop is −1/2.
		all, err := AllMargin(sys)
		if err != nil {
			t.Errorf("scale %g: AllMargin: %v", s, err)
		} else if len(all.PhaseCrossFreqs) == 0 || !(math.Abs(all.PhaseCrossFreqs[0]/s-1) < 1e-11) {
			t.Errorf("scale %g: phase crossings %v, want first at resonance", s, all.PhaseCrossFreqs[:min(len(all.PhaseCrossFreqs), 3)])
		}
		m, err := Margin(sys)
		if err != nil {
			t.Errorf("scale %g: Margin: %v", s, err)
			continue
		}
		w, ok := m.PhaseCrossover()
		if !ok || !(math.Abs(w/s-1) < 1e-11 && math.Abs(m.GainMargin-20*math.Log10(2)) < 1e-8) {
			t.Errorf("scale %g: got %g dB at %g (ok=%v), want %g dB at resonance", s, m.GainMargin, w, ok, 20*math.Log10(2))
		}
	}
}
