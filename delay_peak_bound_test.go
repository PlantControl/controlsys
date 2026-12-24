package controlsys

import (
	"fmt"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// nonNormalResonance returns ss(T·A0·T⁻¹, T·B0, C0·T⁻¹) for the modal
// realization A0 = [−ζwr wd; −wd −ζwr] of wr²/(s² + 2ζ·wr·s + wr²) and
// T = [1 k; 0 1], k = 5, whose resolvent norm exceeds 1/dist(jω, eig A) by
// about k², while its entries stay O(k·wr) so that its response is
// computable to about 1e-11 at the resonance.
func nonNormalResonance(t testing.TB, wr, zeta float64) (a, b, c []float64) {
	t.Helper()
	const k = 5
	wd := wr * math.Sqrt(1-zeta*zeta)
	A0 := mat.NewDense(2, 2, []float64{-zeta * wr, wd, -wd, -zeta * wr})
	T := mat.NewDense(2, 2, []float64{1, k, 0, 1})
	Ti := mat.NewDense(2, 2, []float64{1, -k, 0, 1})
	var A, tmp mat.Dense
	tmp.Mul(T, A0)
	A.Mul(&tmp, Ti)
	bw := wr * wr / wd
	return A.RawMatrix().Data, []float64{k * bw, bw}, []float64{1, -k}
}

func resonanceResponse(w, wr, zeta float64) complex128 {
	return complex(wr*wr, 0) / complex(wr*wr-w*w, 2*zeta*wr*w)
}

// oracleNarrowPeak returns sup g near a resonance at wr of damping ζ from a
// sweep of ±50 half-widths at 1/400 of a half-width, refined by golden
// section, and the coarse sweep of [0, 4·wr].
func oracleNarrowPeak(g func(float64) float64, wr, zeta float64) (float64, float64) {
	best, bw := 0.0, 0.0
	scan := func(lo, hi float64, n int) {
		for i := range n + 1 {
			w := lo + (hi-lo)*float64(i)/float64(n)
			if v := g(w); v > best {
				best, bw = v, w
			}
		}
	}
	scan(0, 4*wr, 40000)
	hw := zeta * wr
	scan(wr-50*hw, wr+50*hw, 40000)
	step := hw / 400
	a, b := bw-step, bw+step
	const phi = 0.6180339887498949
	for b-a > 1e-15*b {
		x1, x2 := b-phi*(b-a), a+phi*(b-a)
		if g(x1) > g(x2) {
			b = x2
		} else {
			a = x1
		}
	}
	if v := g((a + b) / 2); v > best {
		best, bw = v, (a+b)/2
	}
	return best, bw
}

// mimoResonances is K1·diag(r1, r2)·K2·diag(e^{-0.2s}, e^{-0.5s}) + D with
// two non-normal resonances, ζ = 1e-4 at 23.1 and ζ = 3e-4 at 61.7.
func mimoResonances(t testing.TB) (*System, func(float64) [2][2]complex128) {
	t.Helper()
	const w1, z1, w2, z2 = 23.1, 1e-4, 61.7, 3e-4
	k1 := []float64{1, 0.4, -0.3, 0.8}
	k2 := []float64{0.7, -0.2, 0.5, 1.1}
	d := []float64{0.1, 0, 0.05, -0.2}
	a1, b1, c1 := nonNormalResonance(t, w1, z1)
	a2, b2, c2 := nonNormalResonance(t, w2, z2)
	A := mat.NewDense(4, 4, nil)
	A.Slice(0, 2, 0, 2).(*mat.Dense).Copy(mat.NewDense(2, 2, a1))
	A.Slice(2, 4, 2, 4).(*mat.Dense).Copy(mat.NewDense(2, 2, a2))
	Bd := mat.NewDense(4, 2, []float64{b1[0], 0, b1[1], 0, 0, b2[0], 0, b2[1]})
	Cd := mat.NewDense(2, 4, []float64{c1[0], c1[1], 0, 0, 0, 0, c2[0], c2[1]})
	var B, C mat.Dense
	B.Mul(Bd, mat.NewDense(2, 2, k2))
	C.Mul(mat.NewDense(2, 2, k1), Cd)
	sys, err := New(A, &B, &C, mat.NewDense(2, 2, d), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInputDelay([]float64{0.2, 0.5}); err != nil {
		t.Fatal(err)
	}
	resp := func(w float64) [2][2]complex128 {
		r := [2]complex128{resonanceResponse(w, w1, z1), resonanceResponse(w, w2, z2)}
		e := [2]complex128{cmplx.Exp(complex(0, -0.2*w)), cmplx.Exp(complex(0, -0.5*w))}
		var g [2][2]complex128
		for i := range 2 {
			for j := range 2 {
				for k := range 2 {
					g[i][j] += complex(k1[i*2+k], 0) * r[k] * complex(k2[k*2+j], 0)
				}
				g[i][j] = (g[i][j] + complex(d[i*2+j], 0)) * e[j]
			}
		}
		return g
	}
	return sys, resp
}

// lightResonanceLoop is L = k·e^{-τs}·wr²/(s² + 2ζ·wr·s + wr²) in a
// non-normal realization, as an I/O delay or an internal delay, with
// |L| ≤ 0.6 so that S = 1/(1+L) is stable with a peak of width ζ·wr.
func lightResonanceLoop(t testing.TB, zeta float64, internal bool) (*System, func(float64) complex128) {
	t.Helper()
	const wr, tau = 37.3, 0.21
	k := 1.2 * zeta
	a, b, c := nonNormalResonance(t, wr, zeta)
	for i := range c {
		c[i] *= k
	}
	sys, err := NewFromSlices(2, 1, 1, a, b, c, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if internal {
		c2 := mat.NewDense(1, 2, c)
		sys.C = mat.NewDense(1, 2, nil)
		err = sys.SetInternalDelay([]float64{tau}, mat.NewDense(2, 1, nil), c2,
			mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil))
	} else {
		err = sys.SetOutputDelay([]float64{tau})
	}
	if err != nil {
		t.Fatal(err)
	}
	return sys, func(w float64) complex128 {
		return complex(k, 0) * resonanceResponse(w, wr, zeta) * cmplx.Exp(complex(0, -tau*w))
	}
}

func TestHinfNormInternalDelayNarrowResonanceCertified(t *testing.T) {
	for _, zeta := range []float64{1e-3, 1e-4} {
		L, l := lightResonanceLoop(t, zeta, false)
		one, err := NewGain(mat.NewDense(1, 1, []float64{1}), 0)
		if err != nil {
			t.Fatal(err)
		}
		S, err := Feedback(one, L, -1)
		if err != nil {
			t.Fatal(err)
		}
		want, _ := oracleNarrowPeak(func(w float64) float64 { return cmplx.Abs(1 / (1 + l(w))) }, 37.3, zeta)
		got, w, err := HinfNorm(S)
		if err != nil {
			t.Fatalf("ζ=%g: %v", zeta, err)
		}
		if math.Abs(got-want) > 1e-9*want {
			t.Errorf("ζ=%g: HinfNorm %.15g at %g, oracle %.15g", zeta, got, w, want)
		}
	}
}

func TestDiskMarginDelayedNarrowResonance(t *testing.T) {
	for _, zeta := range []float64{1e-3, 1e-4} {
		for _, internal := range []bool{false, true} {
			t.Run(fmt.Sprintf("zeta=%g/internal=%v", zeta, internal), func(t *testing.T) {
				L, l := lightResonanceLoop(t, zeta, internal)
				for skew, c := range map[float64]float64{1: 0, 0: -0.5} {
					got, err := DiskMarginSkew(L, skew)
					if err != nil {
						t.Fatal(err)
					}
					g := func(w float64) float64 { return cmplx.Abs(1/(1+l(w)) + complex(c, 0)) }
					want, _ := oracleNarrowPeak(g, 37.3, zeta)
					if math.Abs(1/got.Alpha-want) > 1e-9*want {
						t.Errorf("shift %g: peak %.15g, oracle %.15g", c, 1/got.Alpha, want)
					}
				}
			})
		}
	}
}
