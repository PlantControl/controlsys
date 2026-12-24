package controlsys

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestHinfNormMixedClassNearLimit checks mixed-class delay sets whose finite
// peak lies within 1% (case a) and 0.02% (case b) of sup |G∞|, which the
// Lipschitz branch and bound alone could not separate within its sample
// budget: both are now certified, against a dense ω sweep and a random
// high-frequency sweep of the closed-form gain.
func TestHinfNormMixedClassNearLimit(t *testing.T) {
	for _, tc := range []struct {
		name   string
		tau, c []float64
		d      []float64
		kr     float64
	}{
		{"a", []float64{1.3651970106171443, 2.7303940212342885, 1.9306801277259718, 5.792040383177914},
			[]float64{-0.10491059438649941, -0.6435138647708629, 0.8394097515189132, 0.24102980972400334},
			[]float64{0.19016676315365136, 0.37900150540340577, 0.3448308224580521, -0.2765731844900951},
			0.27347162580459977},
		{"b", []float64{1.3363534443650815, 4.009060333095245, 2.31463206250999},
			[]float64{-0.6623250852096314, -0.6259897961718044, 0.035388776813513045},
			[]float64{0.3536518283537796, -0.3158520518498577, 0.20814462646252024},
			0.05284290654396216},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sys, gain := delayResonanceLoop(t, tc.tau, tc.kr, tc.c, tc.d)
			got, w, err := HinfNorm(sys)
			if err != nil {
				t.Fatalf("HinfNorm: %v", err)
			}
			if g := gain(w); math.Abs(g-got) > 1e-9*got {
				t.Errorf("|G(j%g)| = %.12g, HinfNorm %.12g", w, g, got)
			}
			peak, _ := oraclePeak(gain, 100, 2e-3)
			if math.Abs(peak-got) > 1e-6*got {
				t.Errorf("oracle peak %.12g, HinfNorm %.12g", peak, got)
			}
			rng := rand.New(rand.NewPCG(1, 2))
			hfMax := 0.0
			for range 200000 {
				hfMax = max(hfMax, gain(1e4+1e6*rng.Float64()))
			}
			if hfMax > got*(1+1e-6) || hfMax < got*0.98 {
				t.Errorf("high-frequency sweep max %.12g, HinfNorm %.12g", hfMax, got)
			}
		})
	}
}
