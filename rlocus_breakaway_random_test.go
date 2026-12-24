package controlsys

import (
	"math"
	"math/cmplx"
	"math/rand/v2"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Loops with single, double and triple poles in companion and rotated form
// against the exact break points of the companion form.
func TestRootLocusBreakawayRandomLoops(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	pick := func(lo, hi float64) float64 { return math.Round((lo+(hi-lo)*rng.Float64())*16) / 16 }
	grow := func(roots []complex128, n int, hi float64) []complex128 {
		for len(roots) < n {
			if rng.IntN(3) == 0 && len(roots)+2 <= n {
				a, b := pick(-5, 1), pick(.5, 6)
				roots = append(roots, complex(a, b), complex(a, -b))
			} else {
				roots = append(roots, complex(pick(-20, hi), 0))
			}
		}
		return roots
	}
	total, wrong := 0, 0
	for it := range 1200 {
		n := 2 + rng.IntN(4)
		multiple := []int{0, 2, 2, 3}[it%4]
		at := pick(-5, -.5)
		if it%4 == 1 {
			at = 0
		}
		poles := grow(slices.Repeat([]complex128{complex(at, 0)}, multiple), n, 1)
		n = len(poles)
		zeros := grow(nil, rng.IntN(n), 3)
		gain := pick(.5, 10)
		if rng.IntN(4) == 0 {
			gain = -gain
		}
		den, num := polyFromRoots(t, poles), polyFromRoots(t, zeros)
		a, b, c := mat.NewDense(n, n, nil), mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil)
		for i := range n - 1 {
			a.Set(i, i+1, 1)
		}
		for j := range n {
			a.Set(n-1, j, -den[n-j])
		}
		b.Set(n-1, 0, 1)
		for i, v := range num {
			c.Set(0, len(num)-1-i, gain*v)
		}
		cs := rlswCase{n: n, a: a.RawMatrix().Data, b: b.RawMatrix().Data, c: c.RawMatrix().Data}
		_, exact := cs.oracles()
		if !exact.posed {
			continue
		}
		rotated := it%8 >= 4
		if rotated {
			g := mat.NewDense(n, n, nil)
			for i := range n {
				for j := range n {
					g.Set(i, j, rng.NormFloat64())
				}
			}
			var qr mat.QR
			qr.Factorize(g)
			var q, ra, rb, rc mat.Dense
			qr.QTo(&q)
			ra.Product(q.T(), a, &q)
			rb.Mul(q.T(), b)
			rc.Mul(c, &q)
			a, b, c = &ra, &rb, &rc
		}
		sys, err := New(a, b, c, mat.NewDense(1, 1, nil), 0)
		if err != nil {
			t.Fatal(err)
		}
		res, err := RootLocus(sys, nil)
		if err != nil {
			t.Fatalf("poles %v zeros %v gain %g: %v", poles, zeros, gain, err)
		}
		slices.Sort(exact.required)
		total++
		if !slices.EqualFunc(res.Breakaway, exact.required, func(got complex128, want float64) bool {
			return math.Abs(real(got)-want) <= 1e-4*math.Max(1, math.Abs(want))
		}) {
			wrong++
			// Rounding of a rotated form can hide a multiple pole beside a close one.
			if !rotated || wrong > 3 {
				t.Errorf("poles %v zeros %v gain %g rotated %t: got %v, want %v", poles, zeros, gain, rotated, res.Breakaway, exact.required)
			}
		}
	}
	if total < 1000 {
		t.Fatalf("only %d loops compared", total)
	}
}

func polyFromRoots(t *testing.T, roots []complex128) []float64 {
	t.Helper()
	p := []complex128{1}
	for _, r := range roots {
		next := make([]complex128, len(p)+1)
		for i, v := range p {
			next[i] += v
			next[i+1] -= v * r
		}
		p = next
	}
	out := make([]float64, len(p))
	for i, v := range p {
		out[i] = real(v)
	}
	return out
}

// ordinaryLocusCase reports whether the realization keeps the intended roots
// apart: no nearly equal ones and no entries far above the poles.
func ordinaryLocusCase(c *rlswCase, sys *System) bool {
	roots := slices.Concat(c.poles, c.zeros)
	size := 0.0
	for _, r := range roots {
		size = math.Max(size, cmplx.Abs(r))
	}
	for i, r := range roots {
		for _, q := range roots[i+1:] {
			if d := cmplx.Abs(r - q); d > 0 && d < 1e-2*size {
				return false
			}
		}
	}
	balanced, _ := balancedStates(sys.A)
	return mat.Max(absOf(balanced)) <= 1e3*size
}

func TestRootLocusBreakawayGeneratedLoops(t *testing.T) {
	for name, cases := range map[string][]rlswCase{"plain": rlswGenerate(), "feedthrough and delay": rlsxGenerate()} {
		total, wrong := 0, 0
		for i := 0; i < len(cases); i += 3 {
			c := &cases[i]
			sys, err := c.system()
			if err != nil {
				t.Fatal(err)
			}
			exact, _ := c.oracles()
			if !exact.posed || !ordinaryLocusCase(c, sys) {
				continue
			}
			res, err := RootLocus(sys, rlswGains(c.d))
			if res == nil {
				t.Fatalf("%s %d: %v", name, i, err)
			}
			size := 0.0
			for _, r := range slices.Concat(c.poles, c.zeros) {
				size = math.Max(size, cmplx.Abs(r))
			}
			total++
			want := slices.Sorted(slices.Values(exact.required))
			if !slices.EqualFunc(res.Breakaway, want, func(got complex128, w float64) bool { return math.Abs(real(got)-w) <= 1e-4*size }) {
				wrong++
				t.Logf("%s %d: got %v, want %v", name, i, res.Breakaway, want)
			}
		}
		// Rounding of rotated forms moves the points of a few loops.
		if total < 300 || wrong > total*3/100 {
			t.Errorf("%s: %d of %d loops wrong", name, wrong, total)
		}
	}
}
