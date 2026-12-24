package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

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
