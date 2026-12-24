package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// partlyCommensurateLoop returns delayResonanceLoop with τ = (1, 2, 3, √2).
func partlyCommensurateLoop(t *testing.T, kr float64, c, d []float64) (*System, func(float64) float64) {
	t.Helper()
	return delayResonanceLoop(t, []float64{1, 2, 3, math.Sqrt2}, kr, c, d)
}

// delayResonanceLoop returns G(s) = r(s) + Σ c_i·e^{−sτ_i}/(1 − d_i·e^{−sτ_i})
// with r(s) = kr/(s² + 2ζω0·s + ω0²), as a delay LFT with diagonal
// D22 = diag(d), and |G(jω)| in closed form.
func delayResonanceLoop(t *testing.T, tau []float64, kr float64, c, d []float64) (*System, func(float64) float64) {
	t.Helper()
	nd := len(tau)
	n := nd + 1
	const w0, zeta = 1.3, 0.05
	dd := make([]float64, n*n)
	for i := range nd {
		dd[i+1] = c[i]
		dd[n*(i+1)] = 1
		dd[n*(i+1)+i+1] = d[i]
	}
	b := make([]float64, 2*n)
	b[n] = kr
	cm := make([]float64, 2*n)
	cm[0] = 1
	H, err := NewFromSlices(2, n, n,
		[]float64{0, 1, -w0 * w0, -2 * zeta * w0},
		b, cm, dd, 0)
	if err != nil {
		t.Fatal(err)
	}
	sys, err := SetDelayModel(H, tau)
	if err != nil {
		t.Fatal(err)
	}
	gain := func(w float64) float64 {
		s := complex(0, w)
		v := complex(kr, 0) / (s*s + complex(2*zeta*w0, 0)*s + complex(w0*w0, 0))
		for i := range tau {
			z := cmplx.Exp(-s * complex(tau[i], 0))
			v += complex(c[i], 0) * z / (1 - complex(d[i], 0)*z)
		}
		return cmplx.Abs(v)
	}
	return sys, gain
}

// TestDelayModelsRejectZeroInternalDelay pins that a zero internal delay
// never reaches the delay LFT: validate (via requireSystem) rejects it in
// HinfNorm, Norm and IsStable before HasInternalDelay, which counts only
// nonzero delays, routes the model there.
func TestDelayModelsRejectZeroInternalDelay(t *testing.T) {
	for _, tau := range [][]float64{{0, 1}, {math.Copysign(0, -1), 1}, {1, 0}} {
		sys := &System{
			A: mat.NewDense(1, 1, []float64{-1}), B: mat.NewDense(1, 1, []float64{1}),
			C: mat.NewDense(1, 1, []float64{1}), D: mat.NewDense(1, 1, []float64{0.1}),
			LFT: &LFTDelay{
				Tau: tau,
				B2:  mat.NewDense(1, 2, []float64{0.5, 0.2}), C2: mat.NewDense(2, 1, []float64{1, -1}),
				D12: mat.NewDense(1, 2, []float64{1, 0.5}), D21: mat.NewDense(2, 1, []float64{1, 1}),
				D22: mat.NewDense(2, 2, []float64{0.3, 0.1, -0.2, 0.4}),
			},
		}
		if !sys.HasInternalDelay() {
			t.Fatalf("%v: HasInternalDelay = false", tau)
		}
		if _, _, err := delayedPeak(sys); !errors.Is(err, ErrZeroInternalDelay) {
			t.Errorf("%v: HinfNorm err = %v, want ErrZeroInternalDelay", tau, err)
		}
		if _, err := Norm(sys, math.Inf(1)); !errors.Is(err, ErrZeroInternalDelay) {
			t.Errorf("%v: Norm err = %v, want ErrZeroInternalDelay", tau, err)
		}
		if _, err := sys.IsStable(); !errors.Is(err, ErrZeroInternalDelay) {
			t.Errorf("%v: IsStable err = %v, want ErrZeroInternalDelay", tau, err)
		}
	}
}

func TestHinfNormPartlyCommensurateDelays(t *testing.T) {
	skipSlowUnderRace(t)
	for _, tc := range []struct {
		name   string
		kr     float64
		c, d   []float64
		hfWant float64
	}{
		{"no-loop", 0.05, []float64{1, 1, -1, 1}, []float64{0, 0, 0, 0}, 1 + math.Sqrt(5)},
		{"no-loop-k0.1", 0.1, []float64{1, 1, -1, 1}, []float64{0, 0, 0, 0}, 1 + math.Sqrt(5)},
		{"neutral", 0.15, []float64{1, 0.6, -0.8, 0.5}, []float64{0.2, 0, -0.3, 0.4}, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sys, gain := partlyCommensurateLoop(t, tc.kr, tc.c, tc.d)
			gInf := func(p, q float64) float64 {
				var v complex128
				for i, ph := range []float64{p, 2 * p, 3 * p, q} {
					z := cmplx.Exp(complex(0, -ph))
					v += complex(tc.c[i], 0) * z / (1 - complex(tc.d[i], 0)*z)
				}
				return cmplx.Abs(v)
			}
			const k = 1 << 11
			hi := 0.0
			for i := range k {
				for j := range k {
					hi = max(hi, gInf(2*math.Pi*float64(i)/k, 2*math.Pi*float64(j)/k))
				}
			}
			if tc.hfWant > 0 && math.Abs(hi-tc.hfWant) > 1e-5 {
				t.Fatalf("oracle sup |G∞| = %.12g, want %.12g", hi, tc.hfWant)
			}
			want, wWant := oraclePeak(gain, 60, 1e-3)
			if !(want > hi*(1+1e-2)) {
				t.Fatalf("finite peak %.6g must exceed sup |G∞| %.6g", want, hi)
			}
			if sumC := math.Abs(tc.c[0]) + math.Abs(tc.c[1]) + math.Abs(tc.c[2]) + math.Abs(tc.c[3]); tc.hfWant > 0 && !(want < sumC) {
				t.Fatalf("finite peak %.6g must lie below the one-phase-per-delay bound %g", want, sumC)
			}
			got, w, err := delayedPeak(sys)
			if err != nil {
				t.Fatalf("HinfNorm: %v", err)
			}
			if math.Abs(got-want) > 1e-9*want || math.Abs(w-wWant) > 1e-4 {
				t.Fatalf("HinfNorm = (%.15g, %.10g), want (%.15g, %.10g)", got, w, want, wWant)
			}
		})
	}
}

// TestHinfNormOnePhasePeakAtInfinity checks dim = 1 with nd = 2, equal and
// commensurate delays, where the peak is attained only as ω → ∞:
// G(s) = w(s)·G∞(Δ(s)) with w(s) = (s+1)/(s+2), |w(jω)| < 1 → 1, so
// σ_max(G(jω)) < sup_φ σ_max(G∞(φ)) at every finite ω.
func TestHinfNormOnePhasePeakAtInfinity(t *testing.T) {
	d11 := []float64{0.2, -0.1, 0.3, 0.1}
	d12 := []float64{1, -0.5, 0.4, 0.8}
	d21 := []float64{0.7, 0.3, -0.6, 1}
	for _, tc := range []struct {
		name string
		tau  []float64
		k    [2]float64
		d22  []float64
	}{
		{"equal", []float64{0.7, 0.7}, [2]float64{1, 1}, []float64{0.3, 0.2, -0.1, 0.4}},
		{"commensurate", []float64{0.7, 1.4}, [2]float64{1, 2}, []float64{0.3, 0.2, -0.1, 0.4}},
		// Not strongly stable: only the lifted Stein bound certifies it.
		{"commensurate-stein", []float64{0.7, 1.4}, [2]float64{1, 2}, []float64{0.54, 0.6, -0.6, -0.54}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			hd := make([]float64, 16)
			for i := range 2 {
				for j := range 2 {
					hd[i*4+j] = d11[i*2+j]
					hd[i*4+2+j] = d12[i*2+j]
					hd[(i+2)*4+j] = d21[i*2+j]
					hd[(i+2)*4+2+j] = tc.d22[i*2+j]
				}
			}
			H, err := NewGain(mat.NewDense(4, 4, hd), 0)
			if err != nil {
				t.Fatal(err)
			}
			net, err := SetDelayModel(H, tc.tau)
			if err != nil {
				t.Fatal(err)
			}
			W, err := NewFromSlices(2, 2, 2, []float64{-2, 0, 0, -2}, []float64{1, 0, 0, 1}, []float64{-1, 0, 0, -1}, []float64{1, 0, 0, 1}, 0)
			if err != nil {
				t.Fatal(err)
			}
			sys, err := Series(W, net)
			if err != nil {
				t.Fatal(err)
			}
			c := func(x float64) complex128 { return complex(x, 0) }
			gInfAt := func(e1, e2 complex128) [2][2]complex128 {
				m := [4]complex128{1 - c(tc.d22[0])*e1, -c(tc.d22[1]) * e2, -c(tc.d22[2]) * e1, 1 - c(tc.d22[3])*e2}
				det := m[0]*m[3] - m[1]*m[2]
				var g [2][2]complex128
				for j := range 2 {
					v0 := (m[3]*c(d21[j]) - m[1]*c(d21[2+j])) / det
					v1 := (m[0]*c(d21[2+j]) - m[2]*c(d21[j])) / det
					for i := range 2 {
						g[i][j] = c(d11[i*2+j]) + c(d12[i*2])*e1*v0 + c(d12[i*2+1])*e2*v1
					}
				}
				return g
			}
			gInf := func(phi float64) float64 {
				return oracleSigmaMax2(gInfAt(cmplx.Exp(complex(0, -tc.k[0]*phi)), cmplx.Exp(complex(0, -tc.k[1]*phi))))
			}
			gain := func(w float64) float64 {
				s := complex(0, w)
				g := gInfAt(cmplx.Exp(-s*c(tc.tau[0])), cmplx.Exp(-s*c(tc.tau[1])))
				return cmplx.Abs((s+1)/(s+2)) * oracleSigmaMax2(g)
			}
			const k = 1 << 18
			hi, phiStar := 0.0, 0.0
			for i := range k {
				if v := gInf(2 * math.Pi * float64(i) / k); v > hi {
					hi, phiStar = v, 2*math.Pi*float64(i)/k
				}
			}
			const phi = 0.6180339887498949
			a, b := phiStar-2*math.Pi/k, phiStar+2*math.Pi/k
			for b-a > 1e-13 {
				x1, x2 := b-phi*(b-a), a+phi*(b-a)
				if gInf(x1) > gInf(x2) {
					b = x2
				} else {
					a = x1
				}
			}
			hi = max(hi, gInf((a+b)/2))
			phiStar = (a + b) / 2

			fin, _ := oraclePeak(gain, 80, 1e-3)
			if !(fin < hi) {
				t.Fatalf("finite peak %.12g must stay below sup %.12g", fin, hi)
			}
			h := tc.tau[0] / tc.k[0]
			prev := 0.0
			for _, n := range []float64{10, 100, 1000, 10000} {
				v := gain((phiStar + 2*math.Pi*n) / h)
				if !(v < hi) || !(v > prev) {
					t.Fatalf("gain at period %g = %.12g, want increasing below %.12g", n, v, hi)
				}
				prev = v
			}
			if hi-prev > 1e-6*hi {
				t.Fatalf("gain at large ω = %.12g, not approaching %.12g", prev, hi)
			}
			got, w, err := delayedPeak(sys)
			if err != nil {
				t.Fatalf("HinfNorm: %v", err)
			}
			if math.Abs(got-hi) > 1e-9*hi || !math.IsInf(w, 1) {
				t.Fatalf("HinfNorm = (%.15g, %g), want (%.15g, +Inf)", got, w, hi)
			}
		})
	}
}

// TestHinfNormLargeMultipleClass checks τ = (1, K, √2) with K up to 63: the
// class {1, K} moves K times faster along its phase, so cells are scaled by
// K_c rather than the whole torus by k_max, and a coarse first estimate is
// raised by samples that exceed a trial level. sup |G∞| = 2.3/0.7, with
// c = (1, 0.3, 1), d = 0.3, below the finite peak at DC or the resonance.
func TestHinfNormLargeMultipleClass(t *testing.T) {
	c, d := []float64{1, 0.3, 1}, []float64{0.3, 0.3, 0.3}
	const sup = 2.3 / 0.7
	for _, tc := range []struct {
		k, kr, want, wWant float64
	}{
		{20, 0.1, 0.1/1.69 + sup, 0},
		{40, 0.1, 0.1/1.69 + sup, 0},
		{40, 0.2, 0.2/1.69 + sup, 0},
		{63, 0.1, 0.1/1.69 + sup, 0},
		{63, 0.25, 3.604434473, 1.31165},
		{63, 0.3, 3.893320594, 1.31121},
	} {
		sys, gain := delayResonanceLoop(t, []float64{1, tc.k, math.Sqrt2}, tc.kr, c, d)
		got, w, err := delayedPeak(sys)
		if err != nil {
			t.Fatalf("K=%g kr=%g: HinfNorm: %v", tc.k, tc.kr, err)
		}
		if math.Abs(got-tc.want) > 1e-9*tc.want || math.Abs(w-tc.wWant) > 1e-5 {
			t.Errorf("K=%g kr=%g: HinfNorm = (%.12g, %.8g), want (%.12g, %.8g)", tc.k, tc.kr, got, w, tc.want, tc.wWant)
		}
		if g := gain(w); math.Abs(g-got) > 1e-9*got {
			t.Errorf("K=%g kr=%g: |G(j%g)| = %.12g, HinfNorm %.12g", tc.k, tc.kr, w, g, got)
		}
		if peak, _ := oraclePeak(gain, 20, 1e-3); peak > got*(1+1e-9) {
			t.Errorf("K=%g kr=%g: oracle peak %.12g above HinfNorm %.12g", tc.k, tc.kr, peak, got)
		}
	}
}
