package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// clusterGain is a 2×2 gain U·diag(G1, G2)·V with orthogonal U, V and
// σ_max(G1∞) = σ_max(G2∞) at φ*, so σ_max(G∞(φ*)) is double; sigma is
// max(|G1|, |G2|) in closed form.
type clusterGain struct {
	name   string
	build  func(t *testing.T) (sys1, sys2 *System, g1, g2 func(float64) float64, h float64)
	phi    float64
	finite bool
}

// rotations are the orthogonal U, V of the cluster gains.
var rotations = [][2][]float64{
	{{1, 0, 0, 1}, {1, 0, 0, 1}},
	{{0.6, -0.8, 0.8, 0.6}, {math.Cos(1.1), math.Sin(1.1), -math.Sin(1.1), math.Cos(1.1)}},
}

func (c clusterGain) system(t *testing.T, u, v []float64) (*System, func(float64) float64, float64) {
	t.Helper()
	s1, s2, g1, g2, h := c.build(t)
	ap, err := Append(s1, s2)
	if err != nil {
		t.Fatal(err)
	}
	gain := func(x []float64) *System {
		g, err := NewGain(mat.NewDense(2, 2, x), 0)
		if err != nil {
			t.Fatal(err)
		}
		return g
	}
	if ap, err = Series(gain(v), ap); err != nil {
		t.Fatal(err)
	}
	if ap, err = Series(ap, gain(u)); err != nil {
		t.Fatal(err)
	}
	return ap, func(w float64) float64 { return math.Max(g1(w), g2(w)) }, h
}

// resonancePair is G_i = kr_i/(s² + 2ζω0·s + ω0²) + c_i·z/(1 − d_i·z),
// z = e^{−sτ}, c_i/(1 − d_i) = 4/3 at φ* = 0; with d1 ≠ d2 the branches
// cross there only. κ_i = −2·lim·kr_i (a = a′ = 0).
func resonancePair(kr1, kr2, c2, d2 float64) func(t *testing.T) (*System, *System, func(float64) float64, func(float64) float64, float64) {
	return func(t *testing.T) (*System, *System, func(float64) float64, func(float64) float64, float64) {
		const tau = 0.37
		s1, g1 := delayResonanceLoop(t, []float64{tau}, kr1, []float64{0.8}, []float64{0.4})
		s2, g2 := delayResonanceLoop(t, []float64{tau}, kr2, []float64{c2}, []float64{d2})
		return s1, s2, g1, g2, tau
	}
}

// farChannel is G = c·z/(1 − d·z) + kr/(s + p)² + k4/(s + p)⁴, z = e^{−sτ}:
// at φ = 0, |G| − 4/3 ≈ (−kr/ω² + k4/ω⁴)·(4/3)/|G∞| for c/(1 − d) = 4/3, so
// with kr, k4 < 0 the passages through φ = 0 cross lim at ω ≈ √(k4/kr)
// and the excess peaks near √(2·k4/kr).
func farChannel(t *testing.T, tau, c, d, kr, k4, p float64) (*System, func(float64) float64) {
	t.Helper()
	ds, _ := delayResonanceLoop(t, []float64{tau}, 0, []float64{c}, []float64{d})
	a := []float64{-p, 0, 0, 0, 1, -p, 0, 0, 0, 1, -p, 0, 0, 0, 1, -p}
	r, err := NewFromSlices(4, 1, 1, a, []float64{1, 0, 0, 0}, []float64{0, kr, 0, k4}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	sys, err := Parallel(ds, r)
	if err != nil {
		t.Fatal(err)
	}
	return sys, func(w float64) float64 {
		s := complex(0, w)
		z := cmplx.Exp(-s * complex(tau, 0))
		q := s + complex(p, 0)
		q2 := q * q
		return cmplx.Abs(complex(c, 0)*z/(1-complex(d, 0)*z) + complex(kr, 0)/q2 + complex(k4, 0)/(q2*q2))
	}
}

// farPair is diag(G1, G2) of farChannel with kr = −10⁻³, k4 = −10: the
// finite peak, about 6·10⁻⁸ above lim at ω ≈ 102, lies past the grid.
func farPair(d2 float64) func(t *testing.T) (*System, *System, func(float64) float64, func(float64) float64, float64) {
	return func(t *testing.T) (*System, *System, func(float64) float64, func(float64) float64, float64) {
		const tau = 0.37
		s1, g1 := farChannel(t, tau, 0.8, 0.4, -1e-3, -10, 3)
		s2, g2 := farChannel(t, tau, 4.0/3*(1-d2), d2, -1.3e-3, -7, 3)
		return s1, s2, g1, g2, tau
	}
}

// limitPair is diag(G, G) for the expansionLimit model, sup σ_max(G∞) at
// φ* = π with a′ ≠ 0 and κ = c + a′²/α < 0.
func limitPair(t *testing.T) (*System, *System, func(float64) float64, func(float64) float64, float64) {
	c := expansionLimit
	sys, gain, _ := feedthroughDifferenceLoop(t, c.d22, c.d12, c.d21, []float64{c.h, 2 * c.h}, [2]float64{1, 2})
	return sys, sys, gain, gain, c.h
}

// TestHinfNormMatrixClusterLimit checks HinfNorm on 2×2 cluster gains:
// resonances with kr < 0 small enough that σ_max stays below lim = 4/3 up
// to the passages through φ* = 0, which rise above it, so the peak is
// finite; farPair, whose finite peak lies further out; and diag(G, G) of expansionLimit,
// lim at +Inf. Oracle: dense ω scan of the closed-form σ_max with golden
// refinement, and the passage at 1e5 for lim.
func TestHinfNormMatrixClusterLimit(t *testing.T) {
	for _, c := range []clusterGain{
		{"equal/rise", resonancePair(-0.01, -0.02, 0.8, 0.4), 0, true},
		{"cross/rise", resonancePair(-0.02, -0.01, 0.4, 0.7), 0, true},
		{"far/equal", farPair(0.4), 0, true},
		{"far/cross", farPair(0.7), 0, true},
		{"limit", limitPair, math.Pi, false},
	} {
		for ri, rot := range rotations {
			t.Run(c.name+map[int]string{0: "/diag", 1: "/rot"}[ri], func(t *testing.T) {
				sys, sigma, h := c.system(t, rot[0], rot[1])
				lim, _ := passageMax(sigma, h, c.phi, 1e5)
				got, w, err := HinfNorm(sys)
				if err != nil && !errors.Is(err, errDelayPeakAtInfinity) {
					t.Fatalf("HinfNorm: %v", err)
				}
				want, wWant := oraclePeak(sigma, 200, 1e-3)
				if !c.finite {
					if !(want < lim) {
						t.Fatalf("oracle peak %.15g not below lim %.15g", want, lim)
					}
					if !math.IsInf(w, 1) || math.Abs(got-lim) > 1e-6*lim {
						t.Fatalf("HinfNorm = (%.15g, %g), want (%.15g, +Inf)", got, w, lim)
					}
					return
				}
				if !(want > lim) || wWant < 1 {
					t.Fatalf("oracle peak %.15g at %g, want a passage above lim %.15g", want, wWant, lim)
				}
				if !farPeakOK(got, w, want, wWant, err) {
					t.Fatalf("HinfNorm = (%.15g, %.10g), want (%.15g, %.10g)", got, w, want, wWant)
				}
			})
		}
	}
}
