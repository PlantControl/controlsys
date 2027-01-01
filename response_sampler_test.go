package controlsys

import (
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// hiddenModeModel is a stable order-n model whose last n−nc states no input
// reaches, in coordinates mixed by a reflector.
func hiddenModeModel(t *testing.T, n, nc int) *System {
	t.Helper()
	rng := rand.New(rand.NewPCG(7, uint64(n)))
	draw := func(r, c int, s float64) *mat.Dense {
		d := mat.NewDense(r, c, nil)
		d.Apply(func(_, _ int, _ float64) float64 { return s * rng.NormFloat64() }, d)
		return d
	}
	a, b := draw(n, n, 0.2), draw(n, 2, 1)
	for i := range n {
		a.Set(i, i, a.At(i, i)-2)
		if i >= nc {
			clear(a.RawRowView(i)[:nc])
			clear(b.RawRowView(i))
		}
	}
	v := draw(n, 1, 1)
	h := eyeDense(n)
	h.RankOne(h, -2/mat.Dot(v.ColView(0), v.ColView(0)), v.ColView(0), v.ColView(0))
	a.Mul(h, a)
	a.Mul(a, h)
	b.Mul(h, b)
	sys, err := New(a, b, draw(2, n, 1), draw(2, 2, 1), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// TestResponseSamplersAgree checks the Hessenberg and the GEPP samples of the
// strictly proper response and its terms against each other.
func TestResponseSamplersAgree(t *testing.T) {
	for _, n := range []int{1, 3, 10, 30, 60} {
		br := newReduceBalancedRealization(hiddenModeModel(t, n, max(1, 3*n/4)), n, 2, 2)
		dense := newDenseSampler(br)
		hb := br
		hb.d = nil
		hess := newHessenbergSweepOf(hb)
		for _, w := range []float64{0, 1e-3, 0.5, 2, 40} {
			s := complex(0, w)
			g, r := make([]complex128, 4), make([]complex128, 4)
			tg, tr := make([]float64, 4), make([]float64, 4)
			if !dense.sampleInto(s, g, tg) || !hess.sampleInto(s, r, tr) {
				t.Fatalf("n %d s %v: a sampler failed", n, s)
			}
			for e := range g {
				if d := cmplx.Abs(g[e] - r[e]); !(d <= 1e-11*tg[e]) || math.Abs(tg[e]-tr[e]) > 1e-11*tg[e] {
					t.Errorf("n %d s %v entry %d: %v terms %g against %v terms %g", n, s, e, g[e], tg[e], r[e], tr[e])
				}
			}
		}
	}
}

// TestCutMatchesResponseLargeModel checks that the sampled comparison, with
// Hessenberg solves first, accepts a right cut and refuses one whose output
// map is off by more than the tolerance.
func TestCutMatchesResponseLargeModel(t *testing.T) {
	const n, nc = 40, 30
	tol := math.Sqrt(eps())
	sys := hiddenModeModel(t, n, nc)
	res, err := sys.MinimalRealization()
	if err != nil {
		t.Fatal(err)
	}
	if res.Order != nc {
		t.Fatalf("order %d, want %d", res.Order, nc)
	}
	if !cutMatchesResponse(sys, res.Sys, nil, tol) {
		t.Error("the right cut was refused")
	}
	wrong := res.Sys.Copy()
	wrong.C.Scale(1+1e-6, wrong.C)
	if cutMatchesResponse(sys, wrong, nil, tol) {
		t.Error("a cut off by 1e-6 was accepted")
	}
}
