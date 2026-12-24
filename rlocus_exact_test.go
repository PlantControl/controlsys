package controlsys

import (
	"math"
	"math/cmplx"
	"slices"
	"testing"
)

// TestRootLocus_ExactMultiplePoles: an exact m-fold pole of a companion
// realization is one K = 0 break point at its exact value, whatever eig's
// eps^(1/m) split (base gave −0.99999 for 1/(s+1)⁴, PAOH7X w17 #63, and
// nothing for m = 3); −0.5 is the K > 0 stationary point of 1/(s(s+1)).
func TestRootLocus_ExactMultiplePoles(t *testing.T) {
	for m := 2; m <= 7; m++ {
		for _, p := range []float64{-1, -0.375, 0, 3} {
			roots := make([]complex128, m)
			for i := range roots {
				roots[i] = complex(p, 0)
			}
			dr := rlswPolyFromRoots(roots)
			den := make([]float64, len(dr))
			for i, x := range dr {
				den[i] = rlswF(x)
			}
			for _, k := range []float64{1, -2.5} {
				a, b, c := rlpCompanion(den, []float64{k})
				res, err := RootLocus(rlpSys(t, m, a, b, c, 0, 0), []float64{0, 1})
				if err != nil {
					t.Fatal(err)
				}
				if len(res.Breakaway) != 1 || cmplx.Abs(res.Breakaway[0]-complex(p, 0)) > 1e-12 {
					t.Errorf("k/(s−%g)^%d, k=%g: Breakaway = %v, want [%g]", p, m, k, res.Breakaway, p)
				}
			}
		}
	}
	a, b, c := rlpCompanion([]float64{1, 1, 0}, []float64{1})
	res, err := RootLocus(rlpSys(t, 2, a, b, c, 0, 0), nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Breakaway) != 1 || cmplx.Abs(res.Breakaway[0]+0.5) > 1e-12 {
		t.Errorf("1/(s(s+1)): Breakaway = %v, want [-0.5]", res.Breakaway)
	}
}

// TestRootLocus_ExactScalingInvariant: a power-of-two diagonal similarity
// changes no bit of the transfer function, so the exact break set is
// bit-identical; the eig path's depends on the realization's rounding.
func TestRootLocus_ExactScalingInvariant(t *testing.T) {
	cases := rlswGenerate()
	for i := 0; i < len(cases); i += 37 {
		c := cases[i]
		if c.L > 0 || c.n > exactMaxStates {
			continue
		}
		sys, err := c.system()
		if err != nil {
			t.Fatal(err)
		}
		if !ordinaryLocusCase(&c, sys) {
			continue
		}
		want, err := RootLocus(sys, []float64{0, 0.5})
		if err != nil {
			t.Fatal(err)
		}
		a, b, cc := slices.Clone(c.a), slices.Clone(c.b), slices.Clone(c.c)
		for j := range c.n {
			e := (i+3*j)%11 - 5
			for k := range c.n {
				a[j*c.n+k] = math.Ldexp(a[j*c.n+k], e)
				a[k*c.n+j] = math.Ldexp(a[k*c.n+j], -e)
			}
			b[j], cc[j] = math.Ldexp(b[j], e), math.Ldexp(cc[j], -e)
		}
		got, err := RootLocus(rlpSys(t, c.n, a, b, cc, c.d, c.dt), []float64{0, 0.5})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.EqualFunc(got.Breakaway, want.Breakaway, func(x, y complex128) bool { return cmplx.Abs(x-y) <= 1e-6*cmplx.Abs(y) }) {
			t.Errorf("case %d: scaled Breakaway %v, unscaled %v", i, got.Breakaway, want.Breakaway)
		}
	}
}

// TestRootLocus_ExactGateFallback: beyond exactMaxStates the eig path
// decides (here the textbook −0.5 of 1/(s(s+1)) padded with 12 fast
// uncoupled states), sorted like the exact path.
func TestRootLocus_ExactGateFallback(t *testing.T) {
	n := exactMaxStates + 2
	a := make([]float64, n*n)
	a[1], a[n+1] = 1, -1
	for i := 2; i < n; i++ {
		a[i*n+i] = -float64(1000 + i)
	}
	b, c := make([]float64, n), make([]float64, n)
	b[1], c[0] = 1, 1
	sys := rlpSys(t, n, a, b, c, 0, 0)
	res, err := RootLocus(sys, []float64{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	rlpBreak(t, "padded 1/(s(s+1))", res.Breakaway, []float64{-0.5}, 1e-9)
}
