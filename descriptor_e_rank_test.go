package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// nearSingularEModel returns sys = (U·F·V, U·b, c·V, D, U·W·V) and its
// diagonal-E twin, W diagonal with W[n-1,n-1] = 1.5·k·ε: the stiff pole
// F[n-1,n-1]/W[n-1,n-1] sits beside MATLAB's rank boundary of E. n = 0 or
// k = 0 draws them as the rv30rNSE generator does (4IBC75, VDATJL).
func nearSingularEModel(t *testing.T, seed uint64, nIn int, kIn float64) (sys, twin *System) {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 3030))
	n := 2 + rng.IntN(4)
	if nIn > 0 {
		n = nIn
	}
	m, p := 1, 1
	if rng.IntN(3) == 0 {
		m, p = 1+rng.IntN(2), 1+rng.IntN(2)
	}
	ks := []float64{0.3, 0.8, 1.2, 1.5, 2, 3, 4, 6, 10, 30, 1e3, 1e5}
	k := ks[rng.IntN(len(ks))]
	if kIn > 0 {
		k = kIn
	}
	return nearSingularEDraw(t, rng, n, m, p, k)
}

// nearSingularEContinuousK is nearSingularEModel with n in 2..6 and k
// log-uniform on [0.2, 2.5], so σ_n of E spans MATLAB's rank boundary
// continuously.
func nearSingularEContinuousK(t *testing.T, seed uint64) *System {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 7704))
	n := 2 + rng.IntN(5)
	m, p := 1, 1
	if rng.IntN(3) == 0 {
		m, p = 1+rng.IntN(2), 1+rng.IntN(2)
	}
	k := math.Exp(math.Log(0.2) + rng.Float64()*(math.Log(2.5)-math.Log(0.2)))
	sys, _ := nearSingularEDraw(t, rng, n, m, p, k)
	return sys
}

func nearSingularEDraw(t *testing.T, rng *rand.Rand, n, m, p int, k float64) (sys, twin *System) {
	t.Helper()
	F, W := mat.NewDense(n, n, nil), mat.NewDense(n, n, nil)
	for i := range n {
		F.Set(i, i, rng.NormFloat64()-0.3)
		W.Set(i, i, 0.5+rng.Float64())
		for j := i + 1; j < n; j++ {
			F.Set(i, j, rng.NormFloat64())
		}
	}
	W.Set(n-1, n-1, 1.5*k*eps())
	b, c, D := mat.NewDense(n, m, nil), mat.NewDense(p, n, nil), mat.NewDense(p, m, nil)
	for i := range n {
		for j := range m {
			b.Set(i, j, rng.NormFloat64())
		}
		for j := range p {
			c.Set(j, i, rng.NormFloat64())
		}
	}
	for i := range p {
		for j := range m {
			D.Set(i, j, rng.NormFloat64())
		}
	}
	U, V := randomOrthogonal(rng, n), randomOrthogonal(rng, n)
	var T, A, E, B, C mat.Dense
	T.Mul(U, F)
	A.Mul(&T, V)
	T.Mul(U, W)
	E.Mul(&T, V)
	B.Mul(U, b)
	C.Mul(c, V)
	var err error
	if sys, err = NewDescriptor(&A, &B, &C, D, &E, 0); err != nil {
		t.Fatal(err)
	}
	if twin, err = NewDescriptor(F, b, c, D, W, 0); err != nil {
		t.Fatal(err)
	}
	return sys, twin
}

func matlabRankFull(t *testing.T, E *mat.Dense) bool {
	t.Helper()
	n, _ := E.Dims()
	var svd mat.SVD
	if !svd.Factorize(E, mat.SVDNone) {
		t.Fatal("SVD of E failed")
	}
	sv := svd.Values(nil)
	tol := float64(n) * (math.Nextafter(sv[0], math.Inf(1)) - sv[0])
	return sv[n-1] > tol
}

func maxPencilRel(t *testing.T, oracle *System, pts []complex128, got func(s complex128) [][]complex128) float64 {
	t.Helper()
	worst := 0.0
	for _, s := range pts {
		want := pencilResponse(t, oracle, s)
		g := got(s)
		for i := range want {
			for j := range want[i] {
				worst = math.Max(worst, cmplx.Abs(g[i][j]-want[i][j])/math.Max(1, cmplx.Abs(want[i][j])))
			}
		}
	}
	if math.IsNaN(worst) {
		return math.Inf(1)
	}
	return worst
}

// Compare the stored rank with the balanced rank and certified pole count.
// The transfer function and the Stabsep sum must still match the pencil.
func checkERankAgreement(t *testing.T, label string, sys, oracle *System) {
	t.Helper()
	full := matlabRankFull(t, sys.E)
	n, _, _ := sys.Dims()
	recovered := false
	if !full {
		bp, ok := newBalancedPencil(sys.A, sys.E, n)
		poles, err := sys.Poles()
		recovered = ok && !bp.lossy && matlabRankFull(t, bp.e) && err == nil && len(poles) == n
	}
	ex, xerr := sys.ToExplicit()
	if recovered {
		if !errors.Is(xerr, ErrAccuracyUnverified) || ex == nil || ex.E != nil || finiteSystemMatrices("test", ex, ErrOverflow) != nil {
			t.Errorf("%s: recovered ToExplicit: model %t, err %v, want finite estimate with warning", label, ex != nil, xerr)
		} else if !mat.Equal(ex.C, sys.C) || !mat.Equal(ex.D, sys.D) || !solvesRows(sys.E, ex.A, sys.A) || !solvesRows(sys.E, ex.B, sys.B) {
			t.Errorf("%s: recovered fold changed the output or fails E·[A′ B′] = [A B]", label)
		}
	}
	if full && xerr != nil {
		t.Errorf("%s: ToExplicit of full-rank E: %v", label, xerr)
	}
	if !full && !recovered && !errors.Is(xerr, ErrDescriptorSingular) {
		t.Errorf("%s: ToExplicit of rank-deficient E: err %v, want ErrDescriptorSingular", label, xerr)
	}
	if pr, err := sys.IsProper(); valueErr(err) != nil || !pr {
		t.Errorf("%s: IsProper = %v, %v; want true", label, pr, err)
	}
	if _, err := Step(sys, 5); responseValueErr(err) != nil {
		t.Errorf("%s: Step: %v", label, err)
	}
	pts := []complex128{0.05i, 0.37i, complex(0.5, 3), 10i}
	res, err := sys.TransferFunction(nil)
	if valueErr(err) != nil {
		t.Errorf("%s: TransferFunction: %v", label, err)
	} else if rel := maxPencilRel(t, oracle, pts, func(s complex128) [][]complex128 {
		g, err := res.TF.Eval(s)
		if err != nil {
			t.Fatalf("%s: Eval: %v", label, err)
		}
		return g
	}); rel > 1e-6 {
		t.Errorf("%s: TransferFunction off the pencil by %.3g", label, rel)
	}
	sep, err := Stabsep(sys)
	if errors.Is(err, ErrSchurFailed) {
		return
	}
	if sep == nil || sep.Stable == nil || sep.Unstable == nil || valueErr(err) != nil {
		t.Errorf("%s: Stabsep: %v", label, err)
		return
	}
	if err != nil {
		return
	}
	if rel := maxPencilRel(t, oracle, pts[1:3], func(s complex128) [][]complex128 {
		g, h := pencilResponse(t, sep.Stable, s), pencilResponse(t, sep.Unstable, s)
		for i := range g {
			for j := range g[i] {
				g[i][j] += h[i][j]
			}
		}
		return g
	}); rel > 1e-6 {
		t.Errorf("%s: Stable + Unstable off the pencil by %.3g", label, rel)
	}
}

// E = [[1.4, 3.4], [0, h]] has σ₂ above MATLAB's rank tolerance 2·eps(σ₁)
// for h > 2.33e-15 and a 1-norm condition of 1/ε or more for h < 2.59e-15:
// full rank although the LU condition estimate reads singular. Upper
// triangular E keeps both computed exactly enough on every platform.
func fullRankNearSingularE(t *testing.T, h float64) *System {
	t.Helper()
	A := mat.NewDense(2, 2, []float64{-1, 0.3, 0.2, -2})
	B := mat.NewDense(2, 1, []float64{1, -0.7})
	C := mat.NewDense(1, 2, []float64{0.8, 1.3})
	D := mat.NewDense(1, 1, []float64{0.25})
	E := mat.NewDense(2, 2, []float64{1.4, 3.4, 0, h})
	sys, err := NewDescriptor(A, B, C, D, E, 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// Stabsep of a full-rank E with cond(E) in [1e4, 1/ε) folded E⁻¹A and lost
// the slow modes: G1 + G2 was off the pencil by about 1 on these.
func TestStabsepIllConditionedEMatchesPencil(t *testing.T) {
	for _, c := range []struct {
		n    int
		k    float64
		seed uint64
	}{{2, 2, 28}, {2, 1.5, 38}, {2, 1, 43}, {3, 1.2, 42}} {
		sys, twin := nearSingularEModel(t, c.seed, c.n, c.k)
		sep, err := Stabsep(sys)
		if err != nil {
			t.Fatalf("n=%d k=%v seed=%d: %v", c.n, c.k, c.seed, err)
		}
		if rel := maxPencilRel(t, twin, []complex128{0.37i, complex(0.5, 3)}, func(s complex128) [][]complex128 {
			g, q := pencilResponse(t, sep.Stable, s), pencilResponse(t, sep.Unstable, s)
			for i := range g {
				for j := range g[i] {
					g[i][j] += q[i][j]
				}
			}
			return g
		}); rel > 1e-6 {
			t.Errorf("n=%d k=%v seed=%d: Stable + Unstable off the pencil by %.3g", c.n, c.k, c.seed, rel)
		}
	}
}

func TestDescriptorNearSingularEModelsAgreeAcrossAPIs(t *testing.T) {
	seeds := uint64(6)
	if testing.Short() {
		seeds = 2
	}
	for _, k := range []float64{0.5, 0.7, 0.8, 0.9, 1, 1.1, 1.2, 1.5, 2} {
		for n := 2; n <= 5; n++ {
			for seed := range seeds {
				sys, twin := nearSingularEModel(t, seed+40, n, k)
				checkERankAgreement(t, fmt.Sprintf("k=%v n=%d seed=%d", k, n, seed+40), sys, twin)
			}
		}
	}
}

// solvesRows reports whether E·X = B holds in every entry within rounding of
// the terms summed.
func solvesRows(e, x, b *mat.Dense) bool {
	r, c := b.Dims()
	_, n := e.Dims()
	for i := range r {
		for j := range c {
			sum, scale := -b.At(i, j), math.Abs(b.At(i, j))
			for l := range n {
				sum = math.FMA(e.At(i, l), x.At(l, j), sum)
				scale += math.Abs(e.At(i, l) * x.At(l, j))
			}
			if !(math.Abs(sum) <= float64(n+1)*eps()*scale) {
				return false
			}
		}
	}
	return true
}
