package controlsys

import (
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"
)

// torusPeakCases are 2×2 gains with delays τ = (h, √2·h), two classes on a
// 2-torus, whose sup σ_max(G∞) over the torus lies above the Nyquist grid
// peak and is attained off the fixed points {0, π}², where a ≠ 0, so a
// passage of θ = ω·(h, √2·h) near a maximiser rises above it at a finite ω
// past the grid end.
var torusPeakCases = []lftCase{
	{name: "200", n: 2, k: math.Sqrt2, h: 0.18091879264790087,
		a:   []float64{-2.547988322076141, -0.4898449095946593, 0.5763421279314911, -1.7166277951918834},
		b1:  []float64{-0.46427994388238636, -0.6866885295215206, 0.1419841860721045, -0.9697332935996243},
		b2:  []float64{0.10658399043778544, -0.18905916747339324, 0.5199359770456558, -0.2798201294234439},
		c1:  []float64{-0.5500911998027607, 0.6945654476990228, 0.2475940233955265, 0.8437091858784171},
		c2:  []float64{-0.02510755679641208, 0.3135257518291674, 0.2101947443043065, -0.1819385423066361},
		d11: []float64{0.9293629138802137, 0.3831667784108652, -0.7971328967258045, 0.2626104000954108},
		d12: []float64{1.7221623970351856, 0.67224133766363, 0.9123323222143744, 1.216777469420597},
		d21: []float64{-1.3251581467135365, -0.9428011224315824, -1.2265786980721058, -1.5338497282757704},
		d22: []float64{-0.5821509210377749, 0.23611845014763766, -0.46975206550423176, -0.31198187847585396}},
	{name: "252", n: 2, k: math.Sqrt2, h: 0.4216195058674098,
		a:   []float64{-2.058442307229665, -0.7094143417081069, -0.281364420103257, -1.7607298847563198},
		b1:  []float64{0.3908172941138195, 0.11304550907635114, -0.9107620404625512, -0.7023309640014817},
		b2:  []float64{0.8644953330360685, -0.20666019186395945, -0.24152078889190332, -0.8219082637440094},
		c1:  []float64{-0.7595947547614257, 0.8025931733748843, 0.5331245367584572, -0.09699461395883491},
		c2:  []float64{-0.06389493517249678, 0.1739124871389044, -0.08253079480525394, 0.10536537834796211},
		d11: []float64{-0.6541365320179204, -0.8957279947457346, -0.5798404957516128, -0.7974704091670843},
		d12: []float64{1.6487612377319962, 1.3961980208600773, 0.5530341405905443, -0.6065163877507498},
		d21: []float64{-1.2657586161382999, 1.7240916183905566, 1.9769351132802382, -1.610348382969137},
		d22: []float64{-0.17312573115567081, 0.21125826455027705, 0.22386599303355206, -0.2228358788762669}},
}

// torusSup returns sup σ_max(G∞) over the 2-torus of c by a 512² grid with
// each of the largest cells refined by coordinate golden-section search.
func torusSup(c lftCase) float64 {
	return torusSupOf(func(p, q float64) float64 { return lftGInf2(c, p, q) })
}

// torusSupOf is torusSup for the gain g on the 2-torus.
func torusSupOf(g func(p, q float64) float64) float64 {
	const n = 512
	type cell struct{ p, q, v float64 }
	var top []cell
	for i := range n {
		for j := range n {
			p, q := 2*math.Pi*float64(i)/n, 2*math.Pi*float64(j)/n
			v := g(p, q)
			top = append(top, cell{p, q, v})
		}
	}
	best := 0.0
	for _, cl := range top {
		best = max(best, cl.v)
	}
	out := best
	const gr = 0.6180339887498949
	for _, cl := range top {
		if cl.v < best*(1-1e-3) {
			continue
		}
		p, q := cl.p, cl.q
		for range 40 {
			lo, hi := p-0.02, p+0.02
			for hi-lo > 1e-12 {
				x1, x2 := hi-gr*(hi-lo), lo+gr*(hi-lo)
				if g(x1, q) > g(x2, q) {
					hi = x2
				} else {
					lo = x1
				}
			}
			p = (lo + hi) / 2
			lo, hi = q-0.02, q+0.02
			for hi-lo > 1e-12 {
				x1, x2 := hi-gr*(hi-lo), lo+gr*(hi-lo)
				if g(p, x1) > g(p, x2) {
					hi = x2
				} else {
					lo = x1
				}
			}
			q = (lo + hi) / 2
		}
		out = max(out, g(p, q))
	}
	return out
}

// lftGInf2 is lftCase.gInf with independent phases p, q of the two delays.
func lftGInf2(c lftCase, p, q float64) float64 {
	dl := [2]complex128{complex(math.Cos(p), -math.Sin(p)), complex(math.Cos(q), -math.Sin(q))}
	m := [4]complex128{1 - complex(c.d22[0], 0)*dl[0], -complex(c.d22[1], 0) * dl[1], -complex(c.d22[2], 0) * dl[0], 1 - complex(c.d22[3], 0)*dl[1]}
	det := m[0]*m[3] - m[1]*m[2]
	var g [4]complex128
	for j := range 2 {
		d0, d1 := complex(c.d21[j], 0), complex(c.d21[2+j], 0)
		z0 := (m[3]*d0 - m[1]*d1) / det
		z1 := (m[0]*d1 - m[2]*d0) / det
		for i := range 2 {
			g[i*2+j] = complex(c.d11[i*2+j], 0) + complex(c.d12[i*2], 0)*dl[0]*z0 + complex(c.d12[i*2+1], 0)*dl[1]*z1
		}
	}
	return sigma2x2(g)
}

// TestHinfNormTorusFinitePeakPastLimit checks torusPeakCases against a dense
// scan of the closed-form response: the finite peak, past the grid end, lies
// above the torus sup from an independent grid search, where the limit used
// to be left unsupported.
func TestHinfNormTorusFinitePeakPastLimit(t *testing.T) {
	skipSlowUnderRace(t)
	for _, c := range torusPeakCases {
		t.Run(c.name, func(t *testing.T) {
			sys := c.system(t)
			lim := torusSup(c)
			want, wWant := oraclePeak(c.sigma, 1500, 1e-3)
			if !(want > lim*(1+1e-6)) || !(wWant > 100) {
				t.Fatalf("oracle peak %.12g at %g, want above torus sup %.12g past the grid", want, wWant, lim)
			}
			if lo, _ := oraclePeak(c.sigma, 60, 1e-3); !(lo < lim) {
				t.Fatalf("grid-range peak %.12g not below torus sup %.12g", lo, lim)
			}
			got, w, err := delayedPeak(sys)
			if err != nil {
				t.Fatalf("HinfNorm: %v", err)
			}
			if math.Abs(got-want) > 1e-9*want || math.Abs(w-wWant) > 1e-3 {
				t.Fatalf("HinfNorm = (%.15g, %.10g), want (%.15g, %.10g)", got, w, want, wWant)
			}
		})
	}
}

// TestHinfNormRoundedMultipleDelays pins OUWA5P: τ = (h, fl(3h)) with
// fl(3h) ≠ 3h is commensurate up to rounding, as in MATLAB, so HinfNorm
// reports the finite peak or the one-phase limit (dense ω and circle
// oracles), not the sup over the 2-torus of literal floats (dense 2-D
// oracle), which lies above and is approached only once ω·|fl(3h) − 3h| ~ 1.
// The same model with a dyadic h, exactly commensurate, agrees likewise.
func TestHinfNormRoundedMultipleDelays(t *testing.T) {
	rng := rand.New(rand.NewPCG(1008, 7))
	u := func(a float64) float64 { return a * (2*rng.Float64() - 1) }
	d22 := []float64{u(.8), u(.8), u(.8), u(.8)}
	d12 := []float64{u(1), u(1)}
	d21 := []float64{u(1), u(1)}
	h := 0.02 + 0.3*rng.Float64()
	k := [2]float64{1, 3}
	if math.FMA(3, h, -3*h) == 0 {
		t.Fatal("fl(3h) must differ from 3h")
	}
	hd := math.Ldexp(math.Round(math.Ldexp(h, 30)), -30)
	for _, hh := range []float64{h, hd} {
		sys, gain, gInf := feedthroughDifferenceLoop(t, d22, d12, d21, []float64{hh, 3 * hh}, k)
		if st, err := sys.IsStable(); err != nil || !st {
			t.Fatalf("h=%g: IsStable = %v, %v", hh, st, err)
		}
		fin, _ := oraclePeak(gain, 80, 1e-3)
		if hh == h {
			torus := 0.0
			const n = 512
			for a := range n {
				for b := range n {
					torus = max(torus, gInfTorus(d22, d12, d21, 2*math.Pi*float64(a)/n, 2*math.Pi*float64(b)/n))
				}
			}
			if !(torus > 1.5*fin) {
				t.Fatalf("torus sup %g not above finite peak %g", torus, fin)
			}
		}
		got, w, err := delayedPeak(sys)
		if err != nil {
			t.Fatalf("h=%g: HinfNorm: %v", hh, err)
		}
		circle, _ := oraclePeak(gInf, 2*math.Pi, 2*math.Pi/(1<<16))
		want := max(fin, circle)
		if math.Abs(got-want) > 1e-8*want {
			t.Fatalf("h=%g: HinfNorm = %.12g @%g, want %.12g", hh, got, w, want)
		}
	}
}

// gInfTorus is |G∞| of feedthroughDifferenceLoop with independent phases.
func gInfTorus(d22, d12, d21 []float64, t1, t2 float64) float64 {
	c := func(x float64) complex128 { return complex(x, 0) }
	e1, e2 := cmplx.Exp(complex(0, -t1)), cmplx.Exp(complex(0, -t2))
	m := [4]complex128{1 - c(d22[0])*e1, -c(d22[1]) * e2, -c(d22[2]) * e1, 1 - c(d22[3])*e2}
	det := m[0]*m[3] - m[1]*m[2]
	v0 := (m[3]*c(d21[0]) - m[1]*c(d21[1])) / det
	v1 := (m[0]*c(d21[1]) - m[2]*c(d21[0])) / det
	return cmplx.Abs(0.1 + c(d12[0])*e1*v0 + c(d12[1])*e2*v1)
}

// nearThree is a multiple 1e-9 off 3, far past commensurateTol: τ = (h,
// nearThree·h) is two classes whose torus sup G attains only near
// ω ~ 1e9/h, as fl(3h) did before rounded multiples were commensurate.
const nearThree = 3 * (1 + 1e-9)

// TestHinfNormTorusNearThreeAtInf checks the OUWA5P models τ = (k0·h,
// nearThree·h), seeds 15 and 22, which gave up after the passage scan
// (ADKXZX): their torus maximisers have a ≠ 0 and no passage up to the
// horizon of the expansion rises above the torus sup S*, so the norm is S*
// at ω = +Inf, against a 512² torus grid oracle, with no sample of a dense
// scan of the closed-form response to ω = 2·10⁴ above it.
func TestHinfNormTorusNearThreeAtInf(t *testing.T) {
	for _, k := range [][2]float64{{1, nearThree}, {2, nearThree}} {
		for _, i := range []int{15, 22} {
			rng := rand.New(rand.NewPCG(uint64(i+1000), 7))
			u := func(a float64) float64 { return a * (2*rng.Float64() - 1) }
			d22 := []float64{u(.8), u(.8), u(.8), u(.8)}
			d12 := []float64{u(1), u(1)}
			d21 := []float64{u(1), u(1)}
			h := 0.02 + 0.3*rng.Float64()
			sys, sigma, _ := feedthroughDifferenceLoop(t, d22, d12, d21, []float64{k[0] * h, k[1] * h}, [2]float64{k[0], 3})
			got, w, err := delayedPeak(sys)
			if err != nil {
				t.Errorf("k=%v seed %d: %v", k, i, err)
				continue
			}
			sup := torusSupOf(func(p, q float64) float64 { return gInfTorus(d22, d12, d21, p, q) })
			if math.Abs(got-sup) > 1e-9*sup || !math.IsInf(w, 1) {
				t.Errorf("k=%v seed %d: norm %.15g at %g, want torus sup %.15g at +Inf", k, i, got, w, sup)
			}
			if fin, wf := denseScanMax(sigma, 2e4, math.Pi/(16*k[1]*h)); fin > sup*(1+1e-6) {
				t.Errorf("k=%v seed %d: finite sample %.15g at %g above torus sup %.15g", k, i, fin, wf, sup)
			}
		}
	}
}

// torusSeedModel is the feedthroughDifferenceLoop of seed i with delays
// (k0·h, k1·h) and oracle multiples kk.
func torusSeedModel(tb testing.TB, k, kk [2]float64, i int) *System {
	rng := rand.New(rand.NewPCG(uint64(i+1000), 7))
	u := func(a float64) float64 { return a * (2*rng.Float64() - 1) }
	d22 := []float64{u(.8), u(.8), u(.8), u(.8)}
	d12 := []float64{u(1), u(1)}
	d21 := []float64{u(1), u(1)}
	h := 0.02 + 0.3*rng.Float64()
	sys, _, _ := feedthroughDifferenceLoop(tb, d22, d12, d21, []float64{k[0] * h, k[1] * h}, kk)
	return sys
}

// BenchmarkHinfNormTorusFarPassages times HinfNorm on torus models whose
// maximisers have a ≠ 0 and whose passage scan finds no sample above the
// torus sup: the nearThree seeds of
// TestHinfNormTorusNearThreeAtInf and three-class seeds of
// TestHinfNormTorusFarPassages.
func BenchmarkHinfNormTorusFarPassages(b *testing.B) {
	var models []*System
	for _, k := range [][2]float64{{1, nearThree}, {2, nearThree}} {
		for _, i := range []int{15, 22} {
			models = append(models, torusSeedModel(b, k, [2]float64{k[0], 3}, i))
		}
	}
	for _, i := range []int{1, 9} {
		models = append(models, torusRiseSeed("irr3", i).system(b))
	}
	for _, sys := range models {
		if _, _, err := delayedPeak(sys); err != nil {
			b.Fatalf("HinfNorm err = %v", err)
		}
	}
	b.ResetTimer()
	for range b.N {
		for _, sys := range models {
			delayedPeak(sys)
		}
	}
}

// BenchmarkHinfNormTorusFixedPointRise times HinfNorm on the τ = (h, √2·h)
// seeds that used to give up and now end at
// the torus sup at a fixed point, see TestHinfNormTorusFixedPointRise.
func BenchmarkHinfNormTorusFixedPointRise(b *testing.B) {
	var models []*System
	for _, i := range []int{7, 63, 101, 140} {
		models = append(models, torusSeedModel(b, [2]float64{1, math.Sqrt2}, [2]float64{1, 1}, i))
	}
	for _, sys := range models {
		if _, w, err := delayedPeak(sys); err != nil || !math.IsInf(w, 1) {
			b.Fatalf("HinfNorm ω = %g, err = %v, want +Inf, nil", w, err)
		}
	}
	b.ResetTimer()
	for range b.N {
		for _, sys := range models {
			delayedPeak(sys)
		}
	}
}
