package controlsys

import (
	"errors"
	"math"
	"testing"
)

func TestMarginOverflowingGainPencil(t *testing.T) {
	// L=2^1200/(s+1)³. The gain pencil contains 2^1200, but both
	// crossover frequencies and their margins fit in float64.
	sys := cubeLoop(t, 600, 600, false)
	res, err := Margin(sys)
	if err != nil {
		t.Fatal(err)
	}
	if w, ok := res.GainCrossover(); !ok || !(math.Abs(w/0x1p400-1) < 1e-9 && math.Abs(res.PhaseMargin+90) < 1e-9) {
		t.Errorf("gain crossover %g,%v PM %g, want 2^400,true and -90", w, ok, res.PhaseMargin)
	}
	if w, ok := res.PhaseCrossover(); !ok || !(math.Abs(w-math.Sqrt(3)) < 1e-10 && math.Abs(res.GainMargin+20*1197*math.Log10(2)) < 1e-8) {
		t.Errorf("phase crossover %g,%v GM %g, want sqrt(3),true and -20*1197*log10(2)", w, ok, res.GainMargin)
	}
}

func TestMarginGainRootBeyondRange(t *testing.T) {
	sys, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{1e200}, []float64{1e200}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if res, err := AllMargin(sys); res != nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("unrepresentable gain crossing gave %v, %v", res, err)
	}
}

// With z=s/a this loop is 2²⁰/(z³+3z²+7z+8). At z=i√x the squared
// denominator is x³−5x²+x+64. QZ fails at this time scale even though
// both the unity crossing and the −3 dB bandwidth are representable.
func TestMarginTinyTimeScale(t *testing.T) {
	const a = 0x1p-850
	sys, err := NewFromSlices(3, 1, 1, []float64{-a, a, 0, -2 * a, -a, a, -3 * a, -2 * a, -a}, []float64{0, 0, 0x1p-425}, []float64{0x1p-405, 0, 0}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	m, err := AllMargin(sys)
	if err != nil {
		t.Errorf("AllMargin: %v", err)
	} else if len(m.GainCrossFreqs) != 1 || !(math.Abs(m.GainCrossFreqs[0]/a-101.60187077049575) < 2e-7) {
		t.Errorf("gain crossings %v, want [%g]", m.GainCrossFreqs, a*101.60187077049575)
	}
	w, err := Bandwidth(sys, 0)
	if err != nil || !(math.Abs(w/a-2.5296662648701185) < 1e-8) {
		t.Errorf("bandwidth %g, %v, want %g", w, err, a*2.5296662648701185)
	}
}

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

// At z = -1 the five taps give 2^1001 (1 + 2^-55 + 2^-110 - 2^-55 - 1).
// The double-double sum loses the middle term. The disconnected sixth
// state makes the gain pencil overflow without changing the response.
func TestMarginOverflowingPencilNyquist(t *testing.T) {
	const n = 6
	a := make([]float64, n*n)
	for i := range 4 {
		a[i*n+i+1] = 1
	}
	a[n*n-1] = 0.5
	sys, err := NewFromSlices(n, 1, 1, a, []float64{0, 0, 0, 0, 0x1p334, 0}, []float64{-0x1p667, 0x1p612, -0x1p557, -0x1p612, 0x1p667, 0x1p667}, []float64{0}, 0.01)
	if err != nil {
		t.Fatal(err)
	}
	if all, err := AllMargin(sys); all != nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("AllMargin = %+v, %v, want unresolved Nyquist crossing", all, err)
	}
	if m, err := Margin(sys); m != nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("Margin = %+v, %v, want unresolved Nyquist crossing", m, err)
	}
}
