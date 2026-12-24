package controlsys

import (
	"math"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

type dcGainLiteral struct {
	name       string
	n, m, p    int
	a, b, c, d []float64
	dt         float64
}

func (r dcGainLiteral) system(t *testing.T) *System {
	t.Helper()
	sys, err := NewFromSlices(r.n, r.m, r.p, r.a, r.b, r.c, r.d, r.dt)
	if err != nil {
		t.Fatalf("%s: %v", r.name, err)
	}
	return sys
}

func (r dcGainLiteral) x0() float64 {
	if r.dt > 0 {
		return 1
	}
	return 0
}

// N4GQHT: where a route reads a pole at DC from rounded data and no
// coefficient fixes it, DCGain's nil error still means the float model's
// exact limit, finite entries included. Rows frozen from the INGGF2 census
// (arm64), each nil and off the exact limit on base: a discrete block with
// a pole 1.4e6 from DC beside an ill-conditioned pair (F5 #1150, MIMO,
// base off by 10x), and a Series row whose exact limit is finite at the
// pole of the second factor rounded off z = 1 (x-dplant-pcg #0.0: the
// intended 0.0924 assumes the pole and zero at z = 1 cancel, the float
// model's limit is −0.0315).
func TestDCGainNilIsExactLimitOffPole(t *testing.T) {
	for _, r := range []dcGainLiteral{
		{"ill-conditioned block beside stiff pole", 3, 2, 2, []float64{0.12493445278191539, -0.47085209210468409, 0.21980275346936351, 0.098685978921089462, 1.0531005931882367, -0.25142711167051041, 0, 0, -1408147.6547531674}, []float64{-0.28785107210982896, -0.046146257240553018, 0.26922911530114912, -1.5711754038701913, 0.68309735721723275, -0.29462280792704121}, []float64{0.10369895868125401, 1.5060534999125765, 0.34459156407271885, -0.42796522491003353, 1.1495849426158391, -0.23137049619064587}, []float64{-0.94816595301829376, -0.028887162890477214, -1.5090577335728821, -0.69967077187488846}, 0.1},
		{"plant pole rounded off z = 1", 3, 1, 1, []float64{0.15989017144703166, 0, 0, 1, 0, -0.40776256620277523, 0, 1, 1.4077625662027753}, []float64{-0.038627919893980144, 0.045979607166974933, 0}, []float64{0, 0, 1}, []float64{0}, 0.1},
	} {
		checkDCGainAgainstRationalLimit(t, r.name, r.n, r.m, r.p, r.a, r.b, r.c, r.d, r.dt)
	}
}

// N4GQHT (ruling C): x-dplant-pcg #0.0, Series(k(z−1)/(z−a), 1/((z−1)(z−b)))
// with the second factor's pole rounded off z = 1, is a nonsingular pencil
// whose exact DC gain is −0.0315, returned with a nil error: an intentional
// change from the intended 0.0924, which assumes the pole and zero at z = 1
// cancel.
func TestDCGainSeriesPoleRoundedOffDCExactValue(t *testing.T) {
	sys, err := NewFromSlices(3, 1, 1, []float64{0.15989017144703166, 0, 0, 1, 0, -0.40776256620277523, 0, 1, 1.4077625662027753}, []float64{-0.038627919893980144, 0.045979607166974933, 0}, []float64{0, 0, 1}, []float64{0}, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	g, err := sys.DCGain()
	if err != nil {
		t.Fatalf("DCGain: %v", err)
	}
	if want := -0.031452715889969438; !(math.Abs(g.At(0, 0)-want) <= 1e-12*math.Abs(want)) {
		t.Errorf("DCGain = %.17g, want %.17g", g.At(0, 0), want)
	}
}

// N4GQHT: an exactly cancelled integrator is the finite exact limit and a
// true integrator the exact signed Inf, both with a nil error, on
// non-symmetric A, continuous and discrete, SISO and MIMO.
func TestDCGainExactPoleCertified(t *testing.T) {
	for _, r := range []dcGainLiteral{
		{"exact cancellation", 2, 1, 1, []float64{-4, 8, 0, 0}, []float64{0.5, 1.5}, []float64{1, -2}, []float64{0.25}, 0},
		{"integrator through a lag, negative residue", 2, 1, 1, []float64{0, 0.75, 0, -2}, []float64{0, 1}, []float64{-1.5, 0.5}, []float64{0}, 0},
		{"discrete integrator beside a coupled pair", 3, 2, 2, []float64{1, 0.25, -0.5, 0, 0.5, 0.75, 0, -0.25, 0.4}, []float64{1, -2, 0, 1, 0.5, 0.3}, []float64{-0.25, 0, 1, 0, 1, -1}, []float64{0, 1, -1, 0.5}, 0.1},
	} {
		checkDCGainAgainstRationalLimit(t, r.name, r.n, r.m, r.p, r.a, r.b, r.c, r.d, r.dt)
		g, err := r.system(t).DCGain()
		if err != nil {
			t.Fatal(err)
		}
		want := dcGainRationalLimit(r.n, r.m, r.p, r.a, r.b, r.c, r.d, r.x0())
		inf := false
		for k, v := range g.RawMatrix().Data {
			inf = inf || math.IsInf(v, 0) && v == want[k]
		}
		if r.name != "exact cancellation" && !inf {
			t.Errorf("%s: DCGain %v has no exact integrator entry", r.name, g.RawMatrix().Data)
		}
	}
}

// N4GQHT: past exactDetMaxOrder an exactly decoupled integrator is Inf with
// a nil error. MNNB2J: an integrator rounded by a dense similarity, within
// exactLimitInBudget, takes the float model's exact limit with a nil error
// (before, its reading with ErrAccuracyUnverified).
func TestDCGainHighOrderPoleAtDC(t *testing.T) {
	const n = exactDetMaxOrder + 2
	rng := rand.New(rand.NewPCG(17, 4))
	diag := mat.NewDense(n, n, nil)
	for k := 1; k < n; k++ {
		diag.Set(k, k, -float64(k))
		if k+1 < n {
			diag.Set(k, k+1, 0.5)
		}
	}
	b, c := mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil)
	for k := range n {
		b.Set(k, 0, rng.NormFloat64())
		c.Set(0, k, rng.NormFloat64())
	}
	exact, err := New(diag, b, c, mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	g, err := exact.DCGain()
	if err != nil {
		t.Fatalf("decoupled integrator: %v", err)
	}
	if want := math.Inf(signInt(b.At(0, 0) * c.At(0, 0))); g.At(0, 0) != want {
		t.Errorf("decoupled integrator: DCGain = %v, want %v", g.At(0, 0), want)
	}

	T := mat.NewDense(n, n, nil)
	for i := range n * n {
		T.RawMatrix().Data[i] = rng.NormFloat64()
	}
	var Ti, tmp, A mat.Dense
	if err := Ti.Inverse(T); err != nil {
		t.Fatal(err)
	}
	tmp.Mul(T, diag)
	A.Mul(&tmp, &Ti)
	rounded, err := New(&A, b, c, mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	g, err = rounded.DCGain()
	strict, _ := exactDCGainLimitChecked(rounded.A, rounded.B, rounded.C, rounded.D, 0)
	if err != nil || math.Abs(g.At(0, 0)/strict.At(0, 0)-1) > 1e-14 {
		t.Errorf("dense similarity: DCGain = %v, %v; want exact limit %v, nil", g, err, strict.At(0, 0))
	}
}
