package controlsys

import (
	"math"
	"math/rand/v2"
	"testing"
)

// torusRidgeSeed is the 2×2 lftCase of seed i with τ = (h, √2·h) whose D12
// and D22 decouple the phase of the second delay from G∞, so σ_max(G∞)
// peaks on a ridge of the torus. Seeds 115 and 153 have a finite peak just
// above the ridge, past the grid end, where tailGain closes the tail only
// near ω ≈ 10⁶.
func torusRidgeSeed(i int) lftCase {
	rng := rand.New(rand.NewPCG(uint64(i+5000), 11))
	u := func(a float64) float64 { return a * (2*rng.Float64() - 1) }
	v := func(n int, a float64) []float64 {
		s := make([]float64, n)
		for k := range s {
			s[k] = u(a)
		}
		return s
	}
	a := v(4, 1)
	a[0] -= 2
	a[3] -= 2
	h := 0.05 + 0.4*rng.Float64()
	c := lftCase{n: 2, a: a, b1: v(4, 1), b2: v(4, 1), c1: v(4, 1), c2: v(4, 0.3), d11: v(4, 1), d12: v(4, 2), d21: v(4, 2), d22: v(4, 0.6)}
	c.h, c.k = h, math.Sqrt2
	c.d12 = []float64{c.d12[0], 0, c.d12[2], 0}
	c.d22 = []float64{c.d22[0], 0, c.d22[2], c.d22[3]}
	return c
}

// ridgeSup is sup σ_max(G∞) of a torusRidgeSeed by a dense scan of the first
// phase refined by golden section, once G∞ is checked independent of the
// second.
func ridgeSup(t *testing.T, c lftCase) float64 {
	t.Helper()
	g := func(p float64) float64 { return lftGInf2(c, p, 0) }
	const n = 1 << 14
	step := 2 * math.Pi / n
	best := 0.0
	for i := range n {
		p := float64(i) * step
		v := g(p)
		for _, q := range []float64{1, 2.5, 4} {
			if w := lftGInf2(c, p, q); math.Abs(w-v) > 1e-12*v {
				t.Fatalf("G∞(%g, %g) = %g, G∞(%g, 0) = %g: not a ridge", p, q, w, p, v)
			}
		}
		if v >= g(p-step) && v >= g(p+step) {
			_, v = goldenMax(p-step, p+step, p, v, g)
		}
		best = max(best, v)
	}
	return best
}

// TestHinfNormTorusRidgeTail pins the finite peak of the ridge seeds, just
// above the ridge and past the grid end, against a dense scan of the
// closed-form response refined by golden section, within a bounded number
// of samples of G: the tail used to be closed by tailGain only near
// ω ≈ 10⁶, and the certificate over 1.5M grid points gave up.
func TestHinfNormTorusRidgeTail(t *testing.T) {
	for _, i := range []int{115, 153} {
		c := torusRidgeSeed(i)
		got, w, err := delayedPeak(c.system(t))
		if err != nil {
			t.Fatalf("seed %d: %v", i, err)
		}
		want, wWant := oraclePeak(c.sigma, 1500, 1e-2)
		if lim := ridgeSup(t, c); !(want > lim*(1+1e-7)) || !(wWant > 100) {
			t.Fatalf("seed %d: oracle peak %g at %g not past the grid above the torus sup %g", i, want, wWant, lim)
		}
		if math.Abs(got-want) > 2e-6*want {
			t.Errorf("seed %d: peak %.12g at %g, oracle %.12g at %g", i, got, w, want, wWant)
		}
	}
}

// ridgeArgSup is the phase θ0* of the first delay at which a torusRidgeSeed
// attains its ridge sup, by the scan of ridgeSup.
func ridgeArgSup(c lftCase) float64 {
	g := func(p float64) float64 { return lftGInf2(c, p, 0) }
	const n = 1 << 12
	step := 2 * math.Pi / n
	best, arg := 0.0, 0.0
	for i := range n {
		p := float64(i) * step
		v := g(p)
		if v >= g(p-step) && v >= g(p+step) {
			p, v = goldenMax(p-step, p+step, p, v, g)
		}
		if v > best {
			best, arg = v, p
		}
	}
	return arg
}

// ridgeCrossingOracle is the finite peak of a torusRidgeSeed up to wMax: a
// dense scan to ω = 1500 and, past ω = 1000, a golden-section search about
// every crossing ω·h = ±θ0* (mod 2π) of the ridge, the only place where G,
// within O(1/ω) of G∞, can come near its sup once ω is large.
func ridgeCrossingOracle(c lftCase, wMax float64) (float64, float64) {
	th := ridgeArgSup(c)
	best, wb := oraclePeak(c.sigma, 1500, 1e-2)
	for _, t0 := range []float64{th, -th} {
		for n := math.Ceil((1000*c.h - t0) / (2 * math.Pi)); ; n++ {
			wc := (t0 + 2*math.Pi*n) / c.h
			if wc > wMax {
				break
			}
			d := 0.02 / c.h
			if w, v := goldenMax(wc-d, wc+d, wc, c.sigma(wc), c.sigma); v > best {
				best, wb = v, w
			}
		}
	}
	return best, wb
}

// TestHinfNormTorusRidgeCrossing checks torusRidgeSeed 232, which peaks
// 2.6e-8 above its ridge sup S* at ω ≈ 3183, where a crossing of the ridge
// meets a phase of the second delay at which G rises above it. The oracles
// are ridgeSup and ridgeCrossingOracle to 2e5.
func TestHinfNormTorusRidgeCrossing(t *testing.T) {
	c := torusRidgeSeed(232)
	got, w, err := HinfNorm(c.system(t))
	want, wWant := ridgeCrossingOracle(c, 2e5)
	if sup := ridgeSup(t, c); !(want > sup*(1+1e-8)) {
		t.Fatalf("oracle peak %.15g at %g not above the ridge sup %.15g", want, wWant, sup)
	}
	if !farPeakOK(got, w, want, wWant, err) {
		t.Errorf("peak %.15g at %g, %v; oracle %.15g at %g", got, w, err, want, wWant)
	}
}
