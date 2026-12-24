package controlsys

import (
	"testing"
)

func TestMarginHiddenOverflow(t *testing.T) {
	for _, d := range []float64{0, 0.5, 1, -1} {
		sys, err := NewFromSlices(2, 1, 1, []float64{0.5, 1, 0, 0.25}, []float64{0x1p334, 0}, []float64{0, 0x1p667}, []float64{d}, 0.01)
		if err != nil {
			t.Fatal(err)
		}
		all, err := AllMargin(sys)
		if err != nil || len(all.GainCrossFreqs)+len(all.PhaseCrossFreqs) != 0 {
			t.Errorf("D=%g AllMargin = %+v, %v, want no crossings", d, all, err)
		}
		m, err := Margin(sys)
		if err != nil {
			t.Errorf("D=%g Margin: %v", d, err)
			continue
		}
		_, gain := m.GainCrossover()
		_, phase := m.PhaseCrossover()
		if gain || phase {
			t.Errorf("D=%g Margin = %+v, want no crossings", d, m)
		}
	}
}
