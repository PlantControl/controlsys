package controlsys

import (
	"fmt"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// mechanicalChain is a line of masses joined by springs and dampers and tied
// to the ground at one end: n/2 lightly damped modes, forces on the first and
// last mass in, their positions out, with a small feedthrough.
func mechanicalChain(tb testing.TB, n int) *System {
	tb.Helper()
	k := n / 2
	a := mat.NewDense(n, n, nil)
	for i := range k {
		a.Set(i, k+i, 1)
		mass := 1 + 0.5*float64(i%3)
		add := func(j int, stiffness float64) {
			a.Set(k+i, j, a.At(k+i, j)+stiffness/mass)
			a.Set(k+i, k+j, a.At(k+i, k+j)+0.05*stiffness/mass)
		}
		add(i, -4)
		if i > 0 {
			add(i, -4)
			add(i-1, 4)
		}
		if i < k-1 {
			add(i, -3)
			add(i+1, 3)
		}
	}
	b := mat.NewDense(n, 2, nil)
	b.Set(k, 0, 1)
	b.Set(n-1, 1, 1)
	c := mat.NewDense(2, n, nil)
	c.Set(0, 0, 1)
	c.Set(1, k-1, 1)
	sys, err := New(a, b, c, mat.NewDense(2, 2, []float64{0.1, 0, 0, 0.2}), 0)
	if err != nil {
		tb.Fatal(err)
	}
	return sys
}

func sampledChain(tb testing.TB, n int) *System {
	tb.Helper()
	sys, err := mechanicalChain(tb, n).C2D(0.2, C2DOptions{})
	if err != nil {
		tb.Fatal(err)
	}
	return sys
}

func identity(n int) *mat.Dense {
	eye := mat.NewDense(n, n, nil)
	for i := range n {
		eye.Set(i, i, 1)
	}
	return eye
}

func relDiff(got, want mat.Matrix) float64 {
	var d mat.Dense
	d.Sub(got, want)
	return mat.Norm(&d, 2) / mat.Norm(want, 2)
}

func TestDiscreteGramianOfMechanicalChain(t *testing.T) {
	for _, n := range []int{6, 16, 40, 70} {
		sys := sampledChain(t, n)
		var q mat.Dense
		q.Mul(sys.B, sys.B.T())
		x, err := dlyap(sys.A, &q, nil)
		if err != nil {
			t.Fatal(err)
		}
		var ax, axa mat.Dense
		ax.Mul(sys.A, x)
		axa.Mul(&ax, sys.A.T())
		axa.Add(&axa, &q)
		if r := relDiff(&axa, x); r > 1e-12 {
			t.Errorf("n=%d: unrefined solution misses the equation by %.2g", n, r)
		}
		refined, err := DLyap(sys.A, &q, nil)
		if err != nil {
			t.Fatal(err)
		}
		f, err := Gram(sys, GramControllabilityFactor)
		if err != nil {
			t.Fatal(err)
		}
		var ftf mat.Dense
		ftf.Mul(f.T(), f)
		if r := relDiff(&ftf, refined); r > 1e-10 {
			t.Errorf("n=%d: factor misses the gramian by %.2g", n, r)
		}
	}
}

func TestD2CRecoversMechanicalChain(t *testing.T) {
	for _, n := range []int{6, 40} {
		sys := mechanicalChain(t, n)
		back, err := sampledChain(t, n).D2C(D2COptions{})
		if err != nil {
			t.Fatal(err)
		}
		if r := relDiff(back.A, sys.A); r > 1e-10 {
			t.Errorf("n=%d: A off by %.2g", n, r)
		}
		if r := relDiff(back.B, sys.B); r > 1e-10 {
			t.Errorf("n=%d: B off by %.2g", n, r)
		}
	}
}

func TestHinfNormOfMechanicalChainIsAttained(t *testing.T) {
	for _, n := range []int{20, 40} {
		sys := mechanicalChain(t, n)
		norm, w, err := HinfNorm(sys)
		if err != nil {
			t.Fatal(err)
		}
		grid := []float64{w}
		for i := range 2000 {
			grid = append(grid, 0.005*float64(i))
		}
		resp, err := sys.FreqResponse(grid)
		if err != nil {
			t.Fatal(err)
		}
		sv := newComplexSVDWorkspace(2, 2)
		for i, g := range grid {
			v, err := sv.maximumFromFlat([]complex128{
				resp.At(i, 0, 0), resp.At(i, 0, 1), resp.At(i, 1, 0), resp.At(i, 1, 1)}, 0, 2, 2)
			if err != nil {
				t.Fatal(err)
			}
			if v > norm*(1+1e-9) {
				t.Errorf("n=%d: gain %v at %v exceeds the norm %v", n, v, g, norm)
			}
			if i == 0 && math.Abs(v-norm) > 1e-8*norm {
				t.Errorf("n=%d: gain %v at the peak frequency, norm %v", n, v, norm)
			}
		}
	}
}

// TestPencilProbeBoundsSmallestSingularValue checks both sides of the probe:
// never below the SVD ratio, so it cannot accept what the SVD rejects, and
// within the tolerance at the zeros, so the SVD is not needed there.
func TestPencilProbeBoundsSmallestSingularValue(t *testing.T) {
	for _, n := range []int{6, 40} {
		sys := zerosPrescale(mechanicalChain(t, n))
		zeros, err := sys.Zeros()
		if err != nil {
			t.Fatal(err)
		}
		if len(zeros) != n {
			t.Fatalf("n=%d: %d zeros", n, len(zeros))
		}
		probe := newPencilProbe(sys)
		tol := zeroBackwardTol * float64(n+2) * eps()
		for _, z := range zeros {
			if r := probe.ratioBound(z); !(r <= tol) {
				t.Errorf("n=%d: zero %v has bound %.2g, tolerance %.2g", n, z, r, tol)
			}
			for _, off := range []complex128{1e-6, 1e-3i, complex(0.1, 0.1)} {
				at := z + off*complex(1+cmplx.Abs(z), 0)
				bound, exact := probe.ratioBound(at), zeroBackwardRatio(sys, at, 2)
				if bound < exact*(1-1e-6) {
					t.Errorf("n=%d: bound %v below the ratio %v at %v", n, bound, exact, at)
				}
			}
		}
	}
}

func BenchmarkMechanicalChain(b *testing.B) {
	for _, n := range []int{4, 10, 50, 200} {
		sys, sampled, eye := mechanicalChain(b, n), sampledChain(b, n), identity(n)
		for _, bm := range []struct {
			name string
			run  func() error
		}{
			{"Zeros", func() error { _, err := sys.Zeros(); return err }},
			{"HinfNorm", func() error { _, _, err := HinfNorm(sys); return err }},
			{"DLyap", func() error { _, err := DLyap(sampled.A, eye, nil); return err }},
			{"HSV", func() error { _, err := HSV(sampled); return err }},
			{"D2C", func() error { _, err := sampled.D2C(D2COptions{}); return err }},
		} {
			b.Run(fmt.Sprintf("%s/n=%d", bm.name, n), func(b *testing.B) {
				b.ReportAllocs()
				for range b.N {
					if err := bm.run(); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
