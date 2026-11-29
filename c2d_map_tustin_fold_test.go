package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// By Tustin on the fold, C2DMap's G is that of the returned model
// (tustinModelMap): the source's map (βI − E⁻¹A)/β has norm 2e11 here and
// multiplied C_d's rounding into a response 1e5 off at t = 0 with nil. The
// references are the exact Tustin model of the exact pencil (rational
// arithmetic) from x0 = [1 −1 0.5], u = 0 (free) or x0 = 0, u = 1
// (forced); the bars are 60 times the largest error measured on arm64 and
// amd64 (1.6e-5 at dt 1, 8.4e-8 at 0.01), the model's own error level.
func TestC2DMapTustinFoldExactIntegrator(t *testing.T) {
	sys := c2dMapIntegratorFold(t)
	cases := []struct {
		dt     float64
		forced bool
		bar    float64
		y      []float64
	}{
		{1, false, 1e-3, []float64{-1.3836473336963904, -2.8254444043118165, -1.0694347615749473, -2.6528656142211973}},
		{1, true, 1e-3, []float64{0.91364364523425157, 1.3112185963277896, 1.7913622393275712, 2.295451080893649}},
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

// With an input delay of whole samples, a stiff descriptor takes the real
// Schur forms of its parts (stiffDescriptorExplicit), where Tustin's G
// keeps the source's map: the free response from G·x0 is the delay-free
// one, on the parts, that the input delay does not act on. (The model map
// there is 5.6e-9 off on stfr/399 at 0.01.)
func TestC2DMapTustinInputDelaySchurParts(t *testing.T) {
	for _, name := range []string{"stfr/399", "cluster"} {
		sys := c2dMapRowSystem(t, name)
		n, _, _ := sys.Dims()
		x0 := c2dMapRefX0(n)
		for _, dt := range []float64{1e-2, 1} {
			opts := C2DOptions{Method: C2DMethodTustin}
			delayed := sys.Copy()
			delayed.InputDelay = []float64{3 * dt}
			d, g, err := delayed.C2DMap(dt, opts)
			if d == nil {
				t.Fatalf("%s@%g: %v", name, dt, err)
			}
			d0, g0, err := sys.C2DMap(dt, opts)
			if d0 == nil {
				t.Fatalf("%s@%g core: %v", name, dt, err)
			}
			e := responseError(mapResponse(d, g, x0, nil, 21), mapResponse(d0, g0, x0, nil, 21))
			if !(e <= 1e-12) {
				t.Errorf("%s@%g: free response from G·x0 %.3g off the delay-free one", name, dt, e)
			}
		}
	}
}

// With an internal delay the fold keeps the source's map, whose w0 columns
// are −E⁻¹B2/β; the model's map has none.
func TestC2DMapTustinFoldInternalDelayKeepsSourceMap(t *testing.T) {
	sys := c2dMapIntegratorFold(t)
	B2 := mat.NewDense(3, 1, []float64{0.2, -0.1, 0.05})
	C2 := mat.NewDense(1, 3, []float64{0.3, 0.1, -0.2})
	z := mat.NewDense(1, 1, nil)
	if err := sys.SetInternalDelay([]float64{0.03}, B2, C2, z, z, z); err != nil {
		t.Fatal(err)
	}
	const dt = 0.01
	d, G, _ := sys.C2DMap(dt, C2DOptions{Method: C2DMethodTustin})
	if d == nil || G == nil {
		t.Fatal("no model and map")
	}
	if r, c := G.Dims(); r != 3 || c != 5 {
		t.Fatalf("G is %d×%d, want 3×5", r, c)
	}
	var lu mat.LU
	lu.Factorize(sys.E)
	var want mat.Dense
	if err := lu.SolveTo(&want, false, B2); err != nil {
		t.Fatal(err)
	}
	want.Scale(-dt/2, &want)
	var diff mat.Dense
	diff.Sub(G.Slice(0, 3, 4, 5), &want)
	if e := mat.Norm(&diff, math.Inf(1)) / mat.Norm(&want, math.Inf(1)); !(e <= 1e-12) {
		t.Errorf("w0 column off −E⁻¹B2/β by %.3g", e)
	}
}

// census integ/57: an exact integrator beside a decoupled finite pole (two
// outputs), cond(E) 4e10; C2D returns its fold unverified.
func c2dMapIntegratorBesidePole(t *testing.T) *System {
	sys, err := NewDescriptor(hexDense(t, 3, 3, "0x0p+00", "0x1.31c4b0456342p-02", "-0x1.3c254c12a4f0cp-02", "0x0p+00", "-0x1.d93c8ac30cc24p-01", "-0x1.bbf4bada03c7cp-01", "0x0p+00", "0x0p+00", "-0x1.89b1fc3fa9cd2p+00"),
		hexDense(t, 3, 1, "0x1.3dfc2419a488p-04", "0x1.ec776303053dp-02", "0x1.1ff930e268448p+00"),
		hexDense(t, 2, 3, "0x1.ba419fe85e014p-01", "0x1.5799e13abc825p+00", "-0x1.ade49508a3b18p+00", "0x0p+00", "0x0p+00", "-0x1.42c77b612ffa1p+00"),
		hexDense(t, 2, 1, "-0x1.1c923b0d5494p+01", "-0x1.fb1c5ce31351p-03"),
		hexDense(t, 3, 3, "0x1p+00", "0x1.e901e391b0159p-04", "-0x1.cf09c99ee0b0bp-03", "0x0p+00", "0x1p+00", "0x1.fb939e0fe18e4p-05", "0x0p+00", "0x0p+00", "0x1.e592006308563p-37"), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// Of the two Tustin maps of the fold, C2DMap keeps the one with the smaller
// t = 0 identity residual: the model's on integ/4 (source residual 6e10 at
// dt 1, model's 4e-10), the source's on integ/57 (7e-13 against 1.4e-11;
// its response from G is then 2.9e-7 off the exact one, the model map's
// 1.5e-6). FOH keeps the source map. The map is composed with the identity, which may turn −0 into
// 0, so equality is by value.
func TestC2DMapTustinFoldPicksSmallerIdentityResidual(t *testing.T) {
	for _, c := range []struct {
		name  string
		sys   *System
		model bool
	}{
		{"integ/4", c2dMapIntegratorFold(t), true},
		{"integ/57", c2dMapIntegratorBesidePole(t), false},
	} {
		const dt = 1
		d, G, _ := c.sys.C2DMap(dt, C2DOptions{Method: C2DMethodTustin})
		if d == nil || G == nil {
			t.Fatalf("%s: no model and map", c.name)
		}
		want, ok := tustinModelMap(d)
		if !c.model {
			fold, _, _, err := conversionStandardFormScaled(c.sys, "test")
			if err != nil {
				t.Fatal(err)
			}
			want, err = conversionStateMap(fold, d, C2DMethodTustin, 0, false)
			ok = err == nil
		}
		if !ok || !mat.Equal(G, want) {
			t.Errorf("%s: G is not the %s map", c.name, map[bool]string{true: "model", false: "source"}[c.model])
		}
		fold, _, _, err := conversionStandardFormScaled(c.sys, "test")
		if err != nil {
			t.Fatal(err)
		}
		for _, dtf := range []float64{0.01, 1} {
			df, Gf, _ := c.sys.C2DMap(dtf, C2DOptions{Method: C2DMethodFOH})
			if df == nil || Gf == nil {
				t.Fatalf("%s FOH@%g: no model and map", c.name, dtf)
			}
			wf, err := conversionStateMap(fold, df, C2DMethodFOH, 0, false)
			if err != nil || !mat.Equal(Gf, wf) {
				t.Errorf("%s FOH@%g: G is not the source map [I −Γ1]", c.name, dtf)
			}
		}
	}
}

// tustinIdentityResidual is ‖C_d·G_x − C‖² + ‖C_d·G_u + D_d − D‖²; with no
// outputs it is 0.
func TestTustinIdentityResidual(t *testing.T) {
	src := &System{C: mat.NewDense(1, 2, []float64{1, 2}), D: mat.NewDense(1, 1, []float64{3})}
	out := &System{A: mat.NewDense(2, 2, nil), B: mat.NewDense(2, 1, nil), C: mat.NewDense(1, 2, []float64{2, 1}), D: mat.NewDense(1, 1, []float64{0.5}), Dt: 1}
	G := mat.NewDense(2, 3, []float64{1, 0, 0.25, 0, 1, 0.5})
	if r := tustinIdentityResidual(src, out, G); r != 4.25 {
		t.Errorf("residual %g, want 4.25", r)
	}
	none := &System{C: newDense(0, 2), D: newDense(0, 1)}
	noOut := &System{A: mat.NewDense(2, 2, nil), B: mat.NewDense(2, 1, nil), C: newDense(0, 2), D: newDense(0, 1), Dt: 1}
	if r := tustinIdentityResidual(none, noOut, G); r != 0 {
		t.Errorf("residual without outputs %g, want 0", r)
	}
}

// Only Tustin takes the model's map: FOH keeps [I −Γ1] even where the
// Tustin formula would reproduce y(0) better (here the model is a Tustin
// one, whose C_d is not C).
func TestC2DMapFOHNeverTakesTustinModelMap(t *testing.T) {
	sys := c2dMapIntegratorFold(t)
	fold, _, _, err := conversionStandardFormScaled(sys, "test")
	if err != nil {
		t.Fatal(err)
	}
	out, err := fold.discretizeTustin(1, 0)
	if err != nil {
		t.Fatal(err)
	}
	c := &c2dCoords{cont: fold}
	G, err := c.stateMap(sys, out, C2DMethodFOH, 0)
	if err != nil {
		t.Fatal(err)
	}
	want, err := conversionStateMap(fold, out, C2DMethodFOH, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if !mat.Equal(G, want) {
		t.Error("FOH G is not [I −Γ1]")
	}
}
