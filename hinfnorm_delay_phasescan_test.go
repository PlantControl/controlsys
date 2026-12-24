package controlsys

import (
	"fmt"
	"math"
	"testing"
)

// BenchmarkHinfNorm_DelaySharpLimit times the model of
// TestHinfNormSharpResonanceLimit.
func BenchmarkHinfNorm_DelaySharpLimit(b *testing.B) {
	for _, d22 := range []float64{0.999, 0.9999} {
		H, err := NewFromSlices(1, 3, 2, []float64{-1.8797942063939619},
			[]float64{-0.02704717913348858, -0.1805137473767608, 0.20395346902869235},
			[]float64{0.5803594342648284, -0.5430833291216368},
			[]float64{0.7650979509126943, 0.3709492250386599, 0.6232424759105828,
				0.5963224441233179, -0.7001397032844845, d22}, 0)
		if err != nil {
			b.Fatal(err)
		}
		sys, err := SetDelayModel(H, []float64{0.6705489857287816})
		if err != nil {
			b.Fatal(err)
		}
		b.Run(fmt.Sprint(d22), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, w, err := delayedPeak(sys); err != nil || !math.IsInf(w, 1) {
					b.Fatal(w, err)
				}
			}
		})
	}
}
