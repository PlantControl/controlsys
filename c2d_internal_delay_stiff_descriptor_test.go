package controlsys

import (
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// stiffInternalDelayCase is seed 2210 of stepFoldLossCases (cond(E) ~ 1e16,
// fold slow pole +0.099 for the pencil's stable one) with one internal
// delay τ = 0.3 fed back through (B2, C2, D12, D21), D22 = 0 (RT73OO).
func stiffInternalDelayCase(t *testing.T) *System {
	t.Helper()
	sys := stepFoldLossCases[2].system(t)
	err := sys.SetInternalDelay([]float64{0.3},
		mat.NewDense(4, 1, []float64{0.3, -0.2, 0.5, 0.1}),
		mat.NewDense(1, 4, []float64{0.4, -0.3, 0.2, 0.6}),
		mat.NewDense(1, 1, []float64{0.5}),
		mat.NewDense(1, 2, []float64{0.2, -0.1}),
		mat.NewDense(1, 1, []float64{0}))
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// lftAugmentedDescriptor is G = (A, E, [B B2], [C; C2], [D D12; D21 D22]).
func lftAugmentedDescriptor(sys *System) *System {
	g := conversionAugmentedRational(sys)
	g.E = denseCopy(sys.E)
	return g
}

// stiffInternalDelayCases are the stepFoldLossCases, each with one
// internal delay τ = 0.3 fed back through fixed (B2, C2, D12, D21), D22 =
// 0, and seed 2210 of stiffInternalDelayCase with input and output delays;
// models whose E reads rank deficient on this platform (seed 2210 under
// amd64 gonum) are left out.
func stiffInternalDelayCases(t *testing.T) (names []string, systems []*System) {
	t.Helper()
	add := func(name string, sys *System) {
		if matlabRankFull(t, sys.E) {
			names, systems = append(names, name), append(systems, sys)
		}
	}
	for _, c := range stepFoldLossCases {
		sys := c.system(t)
		b2, c2, d21, d12 := make([]float64, c.n), make([]float64, c.n), make([]float64, c.m), make([]float64, c.p)
		for i := range c.n {
			b2[i] = 0.4 * math.Cos(float64(2*i+1))
			c2[i] = 0.5 * math.Sin(float64(3*i+2))
		}
		for j := range c.m {
			d21[j] = 0.2 - 0.3*float64(j)
		}
		for i := range c.p {
			d12[i] = 0.5
		}
		if err := sys.SetInternalDelay([]float64{0.3}, mat.NewDense(c.n, 1, b2), mat.NewDense(1, c.n, c2),
			mat.NewDense(c.p, 1, d12), mat.NewDense(1, c.m, d21), mat.NewDense(1, 1, nil)); err != nil {
			t.Fatal(err)
		}
		add(c.name, sys)
	}
	sys := stiffInternalDelayCase(t)
	sys.InputDelay = []float64{0.2, 0}
	sys.OutputDelay = []float64{0.1}
	add("seed 2210 with I/O delays", sys)
	if len(systems) < 3 {
		t.Fatalf("only %d models have full-rank E", len(systems))
	}
	return names, systems
}

// pencilDiscreteOracle returns the exact ZOH, FOH or Tustin discretization
// of the descriptor g at z from its 320-bit pencil. Column j of g delayed
// by frac[j] ∈ (0, dt) seconds takes, for ZOH, the modified z-transform
// z⁻¹·(G(∞) + Σ Rᵢ/λᵢ·(e^{λᵢ(dt−frac)}·(z−1)/(z−e^{λᵢdt}) − 1)), and for
// FOH the sampled response to the triangle hold delayed by frac
// (fohFractionalMode).
func pencilDiscreteOracle(t *testing.T, g *System, method C2DMethod, dt float64, frac []float64) func(i, j int, z complex128) complex128 {
	t.Helper()
	if method == C2DMethodTustin {
		o := newStepOraclePencil(g)
		return func(i, j int, z complex128) complex128 {
			s := complex(2/dt, 0) * (z - 1) / (z + 1)
			re, im := o.transfer(stepOracleComplex{stepOracleFloat(real(s)), stepOracleFloat(imag(s))})
			if re == nil {
				t.Fatal("oracle pencil singular at s")
			}
			x, _ := re[i][j].Float64()
			y, _ := im[i][j].Float64()
			return complex(x, y)
		}
	}
	pol, err := g.Poles()
	if err != nil {
		t.Fatal(err)
	}
	modes, ok := newStepOracleModes(g, pol)
	if !ok {
		t.Fatal("oracle does not resolve the pencil")
	}
	ginf := func(i, j int) complex128 {
		v := complex(modes.dc.At(i, j), 0)
		for a, l := range modes.poles {
			v += modes.residues[a][i][j] / l
		}
		return v
	}
	if method == C2DMethodFOH {
		return func(i, j int, z complex128) complex128 {
			v := ginf(i, j)
			if j < len(frac) && frac[j] != 0 {
				th := frac[j]
				v *= complex(1-th/dt, 0) + complex(th/dt, 0)/z
				for a, l := range modes.poles {
					v += modes.residues[a][i][j] * fohFractionalMode(l, dt, th, z)
				}
				return v
			}
			for a, l := range modes.poles {
				e := cmplx.Exp(l * complex(dt, 0))
				v += modes.residues[a][i][j] * ((((z-1)*(z-1))/(z-e)-(z-1))/(l*l*complex(dt, 0)) - 1/l)
			}
			return v
		}
	}
	return func(i, j int, z complex128) complex128 {
		if j >= len(frac) || frac[j] == 0 {
			return modes.zoh(i, j, dt, z)
		}
		v := ginf(i, j)
		for a, l := range modes.poles {
			e := cmplx.Exp(l * complex(dt, 0))
			v += modes.residues[a][i][j] / l * (cmplx.Exp(l*complex(dt-frac[j], 0))*(z-1)/(z-e) - 1)
		}
		return v / z
	}
}

// fohFractionalMode is the z-transform h₀ + h₁/z + h₂/(z(z − e^{λ·dt})) of
// the samples h_k = ∫ w(τ)·e^{λ(k·dt−τ)} dτ (τ ≤ k·dt) of 1/(s − λ) driven
// by the triangle hold w(τ) = max(0, 1 − |τ − θ|/dt) of u[0], θ ∈ (0, dt);
// each linear piece integrates in closed form, anchored at k·dt so a stiff
// λ underflows instead of overflowing.
func fohFractionalMode(l complex128, dt, th float64, z complex128) complex128 {
	seg := func(a, b, p, q, t float64) complex128 {
		P, Q := complex(p+q*t, 0), complex(q, 0)
		F := func(s float64) complex128 {
			S := complex(s, 0)
			return cmplx.Exp(l*S) * ((P-Q*S)/l + Q/(l*l))
		}
		return F(t-a) - F(t-b)
	}
	rise := func(a, b, t float64) complex128 { return seg(a, b, 1-th/dt, 1/dt, t) }
	fall := func(a, b, t float64) complex128 { return seg(a, b, 1+th/dt, -1/dt, t) }
	h0 := rise(th-dt, 0, 0)
	h1 := rise(th-dt, th, dt) + fall(th, dt, dt)
	h2 := rise(th-dt, th, 2*dt) + fall(th, th+dt, 2*dt)
	return h0 + h1/z + h2/(z*(z-cmplx.Exp(l*complex(dt, 0))))
}

// lftOracleGap is the largest relative gap, over four frequencies, between
// the discrete d and the oracle of G of the continuous sys closed by the
// whole-sample parts of its internal delays, both times their I/O delays
// in whole samples.
func lftOracleGap(t *testing.T, sys, d *System, oracle func(i, j int, z complex128) complex128, dt float64) float64 {
	t.Helper()
	_, m, p := sys.Dims()
	k := make([]float64, len(sys.LFT.Tau))
	for b, v := range sys.LFT.Tau {
		k[b] = math.Floor(v/dt + 1e-9)
	}
	worst := 0.0
	for _, th := range []float64{0.05, 0.5, 2, 3} {
		z := cmplx.Exp(complex(0, th))
		want := lftClose(m, p, func(i, j int) complex128 { return oracle(i, j, z) }, k, z)
		got := lftClose(m, p, lftAugmentedAt(t, d, z), d.LFT.Tau, z)
		for i := range p {
			for j := range m {
				shift := 0.0
				if sys.InputDelay != nil {
					shift += sys.InputDelay[j]
				}
				if sys.OutputDelay != nil {
					shift += sys.OutputDelay[i]
				}
				w := want[i][j] * cmplx.Pow(z, complex(-math.Round(shift/dt), 0))
				g := got[i][j] * discreteIODelayAt(d, i, j, z)
				worst = math.Max(worst, cmplx.Abs(g-w)/math.Max(1, cmplx.Abs(w)))
			}
		}
	}
	return worst
}

// discreteIODelayAt is z^-(k_in + k_out + k_ij) of channel (i, j) of the
// discrete sys.
func discreteIODelayAt(sys *System, i, j int, z complex128) complex128 {
	k := 0.0
	if sys.InputDelay != nil {
		k += sys.InputDelay[j]
	}
	if sys.OutputDelay != nil {
		k += sys.OutputDelay[i]
	}
	if sys.Delay != nil {
		k += sys.Delay.At(i, j)
	}
	return cmplx.Pow(z, complex(-k, 0))
}

func lftAugmentedAt(t *testing.T, sys *System, z complex128) func(i, j int) complex128 {
	g := pencilResponse(t, conversionAugmentedRational(sys), z)
	return func(i, j int) complex128 { return g[i][j] }
}

// lftClose returns H = G11 + G12·Δ(I − G22·Δ)⁻¹·G21, Δ = diag(z^-k).
func lftClose(m, p int, g func(i, j int) complex128, k []float64, z complex128) [][]complex128 {
	q := len(k)
	I := make([][]complex128, q)
	G21 := make([][]complex128, q)
	for a := range q {
		I[a] = make([]complex128, q)
		G21[a] = make([]complex128, m)
		for b := range q {
			I[a][b] = -g(p+a, m+b) * cmplx.Pow(z, complex(-k[b], 0))
		}
		I[a][a] += 1
		for j := range m {
			G21[a][j] = g(p+a, j)
		}
	}
	X := csolveNoT(I, G21)
	H := make([][]complex128, p)
	for i := range p {
		H[i] = make([]complex128, m)
		for j := range m {
			H[i][j] = g(i, j)
			for a := range q {
				H[i][j] += g(i, m+a) * cmplx.Pow(z, complex(-k[a], 0)) * X[a][j]
			}
		}
	}
	return H
}

func csolveNoT(a, b [][]complex128) [][]complex128 {
	n := len(a)
	k := len(b[0])
	W := make([][]complex128, n)
	for i := range n {
		W[i] = append(append([]complex128{}, a[i]...), b[i]...)
	}
	for c := range n {
		piv := c
		for r := c + 1; r < n; r++ {
			if cmplx.Abs(W[r][c]) > cmplx.Abs(W[piv][c]) {
				piv = r
			}
		}
		W[c], W[piv] = W[piv], W[c]
		for r := range n {
			if r == c {
				continue
			}
			f := W[r][c] / W[c][c]
			for j := c; j < n+k; j++ {
				W[r][j] -= f * W[c][j]
			}
		}
	}
	out := make([][]complex128, n)
	for i := range n {
		out[i] = make([]complex128, k)
		for j := range k {
			out[i][j] = W[i][n+j] / W[i][i]
		}
	}
	return out
}
