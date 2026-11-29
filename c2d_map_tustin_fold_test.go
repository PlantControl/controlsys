package controlsys

import (
	"math"
	"strconv"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func hexDense(t *testing.T, r, c int, vals ...string) *mat.Dense {
	t.Helper()
	data := make([]float64, len(vals))
	for i, v := range vals {
		f, err := strconv.ParseFloat(v, 64)
		if err != nil {
			t.Fatal(err)
		}
		data[i] = f
	}
	return mat.NewDense(r, c, data)
}

// c2dMapIntegratorFold is census integ/4 (4CL6F3): an exact integrator
// (first column of A zero) and cond(E) 3.6e11, which C2D takes by the E⁻¹A
// fold and returns with nil (its DC gain is all pole, so the hold gate
// judges nothing; the model's own error is ZQKYZF).
func c2dMapIntegratorFold(t *testing.T) *System {
	A := hexDense(t, 3, 3,
		"0x0p+0", "-0x1.13c665e3065e7p-2", "0x1.5aab650e4d762p-1",
		"0x0p+0", "-0x1.47e937dae6a70p-2", "-0x1.c1b7335c18874p-1",
		"0x0p+0", "0x1.35ca6cc5ceba6p-1", "-0x1.64e40d0dcee6cp+0")
	E := hexDense(t, 3, 3,
		"0x1p+0", "-0x1.496e210236cf8p-2", "-0x1.be81b69c69050p-2",
		"0x0p+0", "0x1p+0", "0x1.e4a827c084c4ep-2",
		"0x0p+0", "0x0p+0", "0x1.595c74765d3a4p-38")
	B := hexDense(t, 3, 1, "-0x1.4f28baf3a2ce6p-2", "-0x1.587e927fd82c0p-2", "-0x1.66739adf96700p-8")
	C := hexDense(t, 1, 3, "-0x1.a1693b7fd2e48p+0", "0x1.597feeb7f2aaep-1", "0x1.d7e4f958bf927p+0")
	D := hexDense(t, 1, 1, "0x1.d3c91990f56bap-1")
	sys, err := NewDescriptor(A, B, C, D, E, 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// By Tustin on the fold, C2DMap's G is that of the returned model
// (tustinModelMap): the source's map (βI − E⁻¹A)/β has norm 2e11 here and
// multiplied C_d's rounding into a response 1e5 off at t = 0 with nil. The
// references are the exact Tustin model of the exact pencil (rational
// arithmetic) from x0 = [1 −1 0.5], u = 0 (free) or x0 = 0, u = 1
// (forced); the bars are a few times the model's own error (3e-5 at dt 1,
// 5e-7 at 0.01).
func TestC2DMapTustinFoldExactIntegrator(t *testing.T) {
	sys := c2dMapIntegratorFold(t)
	cases := []struct {
		dt     float64
		forced bool
		bar    float64
		y      []float64
	}{
		{1, false, 2e-4, []float64{-1.3836473336963904, -2.8254444043118165, -1.0694347615749473, -2.6528656142211973}},
		{1, true, 2e-4, []float64{0.91364364523425157, 1.3112185963277896, 1.7913622393275712, 2.295451080893649}},
		{0.01, false, 5e-6, []float64{-1.3836473336963904, -3.0256506784354751, -1.3784411288160905, -3.020474677132972}},
		{0.01, true, 5e-6, []float64{0.91364364523425157, 0.9103421905657807, 0.9208685651548344, 0.91758982761003838}},
	}
	for _, c := range cases {
		opts := C2DOptions{Method: C2DMethodTustin}
		want, werr := sys.C2D(c.dt, opts)
		d, G, err := sys.C2DMap(c.dt, opts)
		if err != nil || werr != nil {
			t.Fatalf("dt %g: C2DMap %v, C2D %v; want nil", c.dt, err, werr)
		}
		if !bitsEqualSystem(want, d) {
			t.Fatalf("dt %g: C2DMap model differs from C2D's", c.dt)
		}
		x0 := []float64{1, -1, 0.5}
		u := mat.NewDense(1, 5, nil)
		if c.forced {
			x0 = make([]float64, 3)
			for k := range 5 {
				u.Set(0, k, 1)
			}
		}
		y := mapResponse(d, G, x0, u, len(c.y))
		if e := responseError(y, mat.NewDense(1, len(c.y), c.y)); !(e <= c.bar) {
			t.Errorf("dt %g forced=%t: response from G %.3g off, bar %.3g", c.dt, c.forced, e, c.bar)
		}
	}
}

// Off the parts, the Tustin G of the returned model equals the source's
// map ((βI − E⁻¹A)/β, −E⁻¹B/β) where the fold is well conditioned,
// prewarped and with two inputs too.
func TestC2DMapTustinFoldMatchesSourceMap(t *testing.T) {
	A := mat.NewDense(3, 3, []float64{-1.2, 0.7, 0.3, -0.4, -0.9, 1.1, 0.25, -0.6, -2.1})
	E := mat.NewDense(3, 3, []float64{1.1, 0.2, -0.3, 0.1, 0.9, 0.4, 0, -0.2, 1.3})
	B := mat.NewDense(3, 2, []float64{1, 0.5, -0.3, 0.8, 0.6, -1.1})
	C := mat.NewDense(2, 3, []float64{0.4, -1, 0.7, 1.2, 0.3, -0.5})
	D := mat.NewDense(2, 2, []float64{0.1, 0, -0.2, 0.3})
	sys, err := NewDescriptor(A, B, C, D, E, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, opts := range []C2DOptions{{Method: C2DMethodTustin}, {Method: C2DMethodTustin, PrewarpFrequency: 2}} {
		for _, dt := range []float64{0.01, 0.5} {
			d, G, err := sys.C2DMap(dt, opts)
			if err != nil {
				t.Fatalf("dt %g %+v: %v", dt, opts, err)
			}
			beta, err := tustinBeta(dt, opts.PrewarpFrequency)
			if err != nil {
				t.Fatal(err)
			}
			var lu mat.LU
			lu.Factorize(E)
			var be mat.Dense
			be.Scale(beta, E)
			be.Sub(&be, A)
			rhs := mat.NewDense(3, 5, nil)
			rhs.Slice(0, 3, 0, 3).(*mat.Dense).Copy(&be)
			rhs.Slice(0, 3, 3, 5).(*mat.Dense).Scale(-1, B)
			var want mat.Dense
			if err := lu.SolveTo(&want, false, rhs); err != nil {
				t.Fatal(err)
			}
			want.Scale(1/beta, &want)
			var diff mat.Dense
			diff.Sub(G, &want)
			if e := mat.Norm(&diff, math.Inf(1)) / mat.Norm(&want, math.Inf(1)); !(e <= 1e-13) {
				t.Errorf("dt %g %+v: G off the source map by %.3g", dt, opts, e)
			}
			if nd, _, _ := d.Dims(); nd != 3 {
				t.Errorf("dt %g: %d states", dt, nd)
			}
		}
	}
}

// tustinModelMap refuses only an exactly singular I + A_d (a pole of A_d
// at −1, no continuous source); an ill-conditioned one beyond the LU
// condition tolerance still maps.
func TestTustinModelMapSingularity(t *testing.T) {
	B := mat.NewDense(2, 1, []float64{1, 1})
	C := mat.NewDense(1, 2, []float64{1, 1})
	D := mat.NewDense(1, 1, nil)
	singular := &System{A: mat.NewDense(2, 2, []float64{1, 0, 0, -1}), B: B, C: C, D: D, Dt: 1}
	if _, ok := tustinModelMap(singular); ok {
		t.Error("exactly singular I + A_d mapped")
	}
	ill := &System{A: mat.NewDense(2, 2, []float64{1, 0, 0, -1 + 0x1p-53}), B: B, C: C, D: D, Dt: 1}
	G, ok := tustinModelMap(ill)
	if !ok {
		t.Fatal("ill-conditioned I + A_d refused")
	}
	if g := G.At(1, 1); g != 0x1p54 {
		t.Errorf("G_x[1][1] = %g, want 2⁵⁴", g)
	}
	if g := G.At(1, 2); g != -0x1p53 {
		t.Errorf("G_u[1] = %g, want −2⁵³", g)
	}
}
