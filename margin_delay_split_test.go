package controlsys

import (
	"errors"
	"math"
	"testing"
)

func TestMarginDelayedPhasePair(t *testing.T) {
	const tau = 3 * math.Pi / 4
	for _, z := range []float64{0x1p-10, 0x1p-14, 0x1p-18} {
		// L(s)=e^(−τs)(s²+32ζs+1)/(2(s²+2ζs+1)). The rational
		// part stays in the right half-plane through both −180° crossings.
		sys, err := NewFromSlices(2, 1, 1, []float64{0, 1, -1, -2 * z}, []float64{0, 1}, []float64{0, 15 * z}, []float64{0.5}, 0)
		if err != nil {
			t.Fatal(err)
		}
		if err = sys.SetInputDelay([]float64{tau}); err != nil {
			t.Fatal(err)
		}
		// x=(ω−1/ω)/(2ζ) avoids cancellation in 1−ω².
		freq := func(x float64) float64 { return math.Hypot(1, z*x) + z*x }
		offset := func(x float64) float64 { return math.Pi - tau*freq(x) - math.Atan2(15*x, 16+x*x) }
		a, err := AllMargin(sys)
		if a == nil || z <= 0x1p-60 && !errors.Is(err, ErrAccuracyUnverified) || z > 0x1p-60 && err != nil {
			t.Errorf("zeta %g: %v", z, err)
			continue
		}
		if len(a.PhaseCrossFreqs) < 3 {
			t.Errorf("zeta %g: missed pair, frequencies %v", z, a.PhaseCrossFreqs)
			continue
		}
		for i, b := range [][2]float64{{0, 4}, {4, 32}} {
			l, h := b[0], b[1]
			if offset(l)*offset(h) >= 0 {
				t.Fatal("analytic bracket")
			}
			for range 64 {
				m := (l + h) / 2
				if math.Signbit(offset(m)) == math.Signbit(offset(l)) {
					l = m
				} else {
					h = m
				}
			}
			w := freq(l)
			gm := -20 * math.Log10(0.5*math.Hypot(l, 16)/math.Hypot(l, 1))
			if !(math.Abs(a.PhaseCrossFreqs[i]-w) <= 1e-15 && math.Abs(a.GainMargins[i]-gm) <= 1e-9) {
				t.Errorf("zeta %g crossing %d: %g dB at %.17g, want %g dB at %.17g", z, i, a.GainMargins[i], a.PhaseCrossFreqs[i], gm, w)
			}
		}
	}
}

func TestMarginDelayedNarrowResonance(t *testing.T) {
	for _, zeta := range []float64{1e-3, 1e-5} {
		for _, s := range []float64{1, 3.3} {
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
}
