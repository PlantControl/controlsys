package controlsys

import (
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// torusClusterModel returns diag(G1, G2) of the torus models of
// TestHinfNormTorusFixedPointLimit, τ = (h, √2·h), G1 = G and G2 = G +
// kr/(s + p)², rotated by U on the left; kr = 0 is U·diag(G, G). The
// strictly proper term leaves G∞ unchanged, so σ_max(G∞) is double on the
// whole torus, and at a fixed point θ*, where G∞ is real, it shifts c of G2
// by −2·kr·G∞(θ*). sigma is max(|G1|, |G2|) in closed form; g1 is G.
func torusClusterModel(t *testing.T, c expansionCase, kr, p float64, u []float64) (sys, g1 *System, sigma func(float64) float64) {
	t.Helper()
	g, resp, _ := feedthroughDifferenceResponse(t, c.d22, c.d12, c.d21, []float64{c.h, math.Sqrt2 * c.h}, [2]float64{1, 1})
	g2 := g
	if kr != 0 {
		r, err := NewFromSlices(2, 1, 1, []float64{-p, 0, 1, -p}, []float64{1, 0}, []float64{0, kr}, []float64{0}, 0)
		if err != nil {
			t.Fatal(err)
		}
		if g2, err = Parallel(g, r); err != nil {
			t.Fatal(err)
		}
	}
	sys, err := Append(g, g2)
	if err != nil {
		t.Fatal(err)
	}
	ug, err := NewGain(mat.NewDense(2, 2, u), 0)
	if err != nil {
		t.Fatal(err)
	}
	if sys, err = Series(sys, ug); err != nil {
		t.Fatal(err)
	}
	return sys, g, func(w float64) float64 {
		z := resp(w)
		q := complex(p, w)
		return math.Max(cmplx.Abs(z), cmplx.Abs(z+complex(kr, 0)/(q*q)))
	}
}

// torusClusterModelSISO is G2 = G + kr/(s + p)² of torusClusterModel.
func torusClusterModelSISO(t *testing.T, c expansionCase, kr, p float64) *System {
	t.Helper()
	g, _, _ := feedthroughDifferenceResponse(t, c.d22, c.d12, c.d21, []float64{c.h, math.Sqrt2 * c.h}, [2]float64{1, 1})
	r, err := NewFromSlices(2, 1, 1, []float64{-p, 0, 1, -p}, []float64{1, 0}, []float64{0, kr}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	g2, err := Parallel(g, r)
	if err != nil {
		t.Fatal(err)
	}
	return g2
}
