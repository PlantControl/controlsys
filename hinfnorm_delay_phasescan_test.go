package controlsys

import (
	"fmt"
	"math"
	"slices"
	"testing"
)

// TestDelayLoopGridMatchesSortedUnion checks the merged grid against the
// sorted, deduplicated union of its log, linear and scale points.
func TestDelayLoopGridMatchesSortedUnion(t *testing.T) {
	for _, tc := range []struct {
		tau, R, w1 float64
		scales     []float64
	}{
		{0, 50, 50, []float64{1, 3}},
		{0.67, 2e3, 2e3, []float64{1.88, 0.2, 40}},
		{2.5, 1e4, 300, []float64{0.01, 1e3, 7e3}},
		{0.1, 1e5, 1e5, nil},
	} {
		l := &delayLoop{tau: tc.tau, scales: tc.scales}
		got := l.grid(tc.R, tc.w1)
		lo := 1.0
		for _, s := range tc.scales {
			lo = min(lo, s)
		}
		lo *= 1e-3
		nlog := int(64*math.Log10(tc.R/lo)) + 2
		var want []float64
		for i := range nlog {
			want = append(want, lo*math.Pow(tc.R/lo, float64(i)/float64(nlog-1)))
		}
		if tc.tau > 0 {
			step := math.Pi / (8 * tc.tau)
			for w, prev := step, 0.0; w < tc.R && prev < tc.w1; prev, w = w, w+step {
				want = append(want, w)
			}
		}
		for _, s := range tc.scales {
			for _, d := range []float64{-0.3, -0.1, -1e-2, -1e-3, 0, 1e-3, 1e-2, 0.1, 0.3} {
				if w := s * (1 + d); w > 0 && w < tc.R {
					want = append(want, w)
				}
			}
		}
		want = append(want, tc.R)
		slices.Sort(want)
		want = slices.Compact(want)
		if !slices.Equal(got, want) {
			t.Fatalf("tau=%g R=%g: grid of %d points differs from sorted union of %d", tc.tau, tc.R, len(got), len(want))
		}
	}
}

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
