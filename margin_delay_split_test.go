package controlsys

import (
	"errors"
	"math"
	"testing"
)

func TestMarginDelayedPhasePair(t *testing.T) {
	const tau = 3 * math.Pi / 4
	for _, z := range []float64{0x1p-18, 0x1p-30, 0x1p-50, 0x1p-60, 0x1p-82} {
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
	for _, zeta := range []float64{1e-12, 1e-16, 0x1p-82} {
		for _, s := range []float64{1, 1e-165, 1e155, 3.3} {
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

func TestMarginDelayedPhaseBelowGrid(t *testing.T) {
	const gain = 2.25
	for _, tau := range []float64{0.5 - 0x1p-16, 0.5 - 0x1p-38, 0.5 - 0x1p-50} {
		for _, s := range []float64{1, 3.3, 1e155, 1e-165} {
			sys, err := NewFromSlices(1, 1, 1, []float64{-2 * s}, []float64{s}, []float64{gain}, []float64{-gain}, 0)
			if err != nil {
				t.Fatal(err)
			}
			if err = sys.SetInputDelay([]float64{tau / s}); err != nil {
				t.Fatal(err)
			}

			// Expand (atan ω−atan(ω/2))/ω for −K(s+1)/(s+2). The next term
			// is bounded by ω⁸/9. FMA keeps the stored delay's distance from 1/2.
			delta := math.FMA(-s, tau/s, 0.5)
			offset := func(w float64) float64 {
				x := w * w
				return delta - x*(7./24-x*(31./160-x*(127./896)))
			}
			lo, hi := 0., .01
			if offset(lo) <= 0 || offset(hi) >= 0 {
				t.Fatal("analytic bracket")
			}
			for range 64 {
				w := (lo + hi) / 2
				if offset(w) > 0 {
					lo = w
				} else {
					hi = w
				}
			}
			gm := -20 * math.Log10(gain*math.Hypot(1, lo)/math.Hypot(2, lo))
			a, err := AllMargin(sys)
			if err != nil {
				t.Errorf("scale %g tau %g: AllMargin: %v", s, tau, err)
				continue
			}
			if len(a.PhaseCrossFreqs) == 0 || !(math.Abs(a.PhaseCrossFreqs[0]/s/lo-1) < 1e-9 && math.Abs(a.GainMargins[0]-gm) < 1e-8) {
				t.Errorf("scale %g tau %g: phase %v, gain %v, want first at %g, %g dB", s, tau, a.PhaseCrossFreqs[:min(len(a.PhaseCrossFreqs), 3)], a.GainMargins[:min(len(a.GainMargins), 3)], lo*s, gm)
			}
		}
	}
}

func TestMarginDelayedPhaseBeyondGridLimit(t *testing.T) {
	const tau = 4096
	sys, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{4}, []float64{1}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err = sys.SetInputDelay([]float64{tau}); err != nil {
		t.Fatal(err)
	}
	a, err := AllMargin(sys)
	if a == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("AllMargin: result=%t err=%v", a != nil, err)
	}
	if len(a.PhaseCrossFreqs) == 0 || !(math.Abs(tau*a.PhaseCrossFreqs[0]+math.Atan(a.PhaseCrossFreqs[0])-math.Pi) < 1e-10) {
		t.Error("lost first crossing")
	}
	m, err := Margin(sys)
	if m == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Margin: result=%t err=%v", m != nil, err)
	}

	// Gain decreases through one at √15. Only the adjacent delay turns
	// can give the smallest absolute gain margin.
	wc := math.Sqrt(15.)
	k := int((tau*wc + math.Atan(wc) - math.Pi) / (2 * math.Pi))
	target, expected := 0., math.Inf(1)
	for i := k; i <= k+1; i++ {
		phase := float64(2*i+1) * math.Pi
		lo, hi := (phase-math.Pi/2)/tau, phase/tau
		for range 64 {
			w := (lo + hi) / 2
			if tau*w+math.Atan(w) < phase {
				lo = w
			} else {
				hi = w
			}
		}
		gm := -20 * math.Log10(4/math.Hypot(1, lo))
		if math.Abs(gm) < math.Abs(expected) {
			expected, target = gm, lo
		}
	}
	if w, ok := m.PhaseCrossover(); !ok || !(math.Abs(w-target) < 1e-10 && math.Abs(m.GainMargin-expected) < 1e-9) {
		t.Errorf("got %g dB at %g, want %g dB at %g", m.GainMargin, w, expected, target)
	}
}

func TestMarginDelayedGainCrossoverPhase(t *testing.T) {
	for _, z := range []float64{0x1p-18, 0x1p-38, 0x1p-50, 0x1p-54, 0x1p-60, 0x1p-82} {
		for _, tau := range []float64{math.Pi / 2, 5 * math.Pi / 8} {
			sys, err := NewFromSlices(2, 1, 1, []float64{0, 1, -1, -2 * z}, []float64{0, 4 * z}, []float64{1, 0}, []float64{0}, 0)
			if err != nil {
				t.Fatal(err)
			}
			if err = sys.SetInputDelay([]float64{tau}); err != nil {
				t.Fatal(err)
			}
			// |4ζ/(1−ω²+2iζω)|=1 has two roots in ω². The ratio
			// (ω²−1)/(2ζ) stays well resolved when both ω round to 1.
			h := math.Sqrt(3 + z*z)
			same := z <= 0x1p-60
			a, err := AllMargin(sys)
			if a == nil || same && !errors.Is(err, ErrAccuracyUnverified) || !same && err != nil {
				t.Errorf("zeta %g tau %g, AllMargin: %v", z, tau, err)
				continue
			}
			if len(a.GainCrossFreqs) != 2 || len(a.PhaseMargins) != 2 {
				t.Errorf("zeta %g, gain crossings %v", z, a.GainCrossFreqs)
				continue
			}
			if (a.GainCrossFreqs[0] == a.GainCrossFreqs[1]) != same {
				t.Errorf("zeta %g: frequencies %v", z, a.GainCrossFreqs)
			}
			best := math.Inf(1)
			for i, x := range []float64{-h - z, h - z} {
				w := math.Sqrt(1 + 2*z*x)
				pm := (math.Pi/2 - math.Atan(x/w) - tau*w) * (180 / math.Pi)
				best = min(best, math.Abs(pm))
				if !(math.Abs(a.GainCrossFreqs[i]-w) < 5e-16 && math.Abs(a.PhaseMargins[i]-pm) < 1e-9) {
					t.Errorf("zeta %g: phase %g at %.17g, want %g at %.17g", z, a.PhaseMargins[i], a.GainCrossFreqs[i], pm, w)
				}
			}
			m, err := Margin(sys)
			if m == nil || same && !errors.Is(err, ErrAccuracyUnverified) || !same && err != nil {
				t.Errorf("zeta %g tau %g, Margin: %v", z, tau, err)
				continue
			}
			if !(math.Abs(math.Abs(m.PhaseMargin)-best) < 1e-9) {
				t.Errorf("zeta %g: got %g°, want absolute margin %g°", z, m.PhaseMargin, best)
			}
		}
	}
}

func TestMarginDelayedPhaseReversal(t *testing.T) {
	// For L=(s²+2rζs+1)/(2(s²+2ζs+1)) exp(−τs), set x=(ω−1/ω)/(2ζ).
	// The minimum of π−τω−atan((r−1)x/(r+x²)) changes sign between
	// adjacent delays. Bracket each side of the minimum at 104 decimal
	// digits and evaluate −20log10(hypot(r,x)/(2hypot(1,x))) there.
	for _, c := range []struct {
		r, z, tau float64
		gm        [2]float64
		same      bool
	}{
		{4, 0x1p-17, 2.4980534257217757, [2]float64{0.0004137400657402052, 0.00041404431280075293}, false},
		{4, 0x1p-220, 2.4980915447965084, [2]float64{-2.2295193893614807e-8, 2.2295193893614807e-8}, true},
		{5, 0x1p-54, 2.4118649973628266, [2]float64{-0.9691003697149231, -0.9690998904461983}, true},
		{6, 0x1p-38, 2.345989700084352, [2]float64{-1.7609127782055607, -1.7609124023891465}, true},
	} {
		for i, tau := range []float64{c.tau, math.Nextafter(c.tau, math.Inf(1))} {
			sys, err := NewFromSlices(2, 1, 1, []float64{0, 1, -1, -2 * c.z}, []float64{0, 1}, []float64{0, (c.r - 1) * c.z}, []float64{0.5}, 0)
			if err != nil {
				t.Fatal(err)
			}
			if err = sys.SetInputDelay([]float64{tau}); err != nil {
				t.Fatal(err)
			}
			a, err := AllMargin(sys)
			// At ζ=2⁻²²⁰ both unity-gain crossings also round to one.
			warn := i == 1 && c.same || c.z == 0x1p-220
			if a == nil || warn && !errors.Is(err, ErrAccuracyUnverified) || !warn && err != nil {
				t.Errorf("r %g delay %.17g AllMargin: %v", c.r, tau, err)
				continue
			}
			n := 0
			for j, w := range a.PhaseCrossFreqs {
				if math.Abs(w-1) > .01 {
					continue
				}
				if n >= 2 || !(math.Abs(a.GainMargins[j]-c.gm[n]) < 1e-9) {
					t.Errorf("r %g delay %.17g, unexpected gain %g at %.17g", c.r, tau, a.GainMargins[j], w)
				}
				n++
			}
			if n != 2*i {
				t.Errorf("r %g delay %.17g: got %d crossings near one, want %d", c.r, tau, n, 2*i)
			}
		}
	}
}
