package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/big"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// sepTolUnit is the normwise rounding accuracy of G(s) that Stabsep and
// Modsep's SepTol is relative to: u·(‖C‖‖M‖‖A‖‖M‖‖B‖ + ‖C‖‖M‖‖B‖ + ‖D‖),
// M = (sI − A)⁻¹, u = 4(n+5)ε, Frobenius norms, for the explicit (or
// E⁻¹-folded) model ref.
func sepTolUnit(t *testing.T, ref *System, s complex128) float64 {
	t.Helper()
	v, ok := sepTolUnitOK(ref, s, math.Inf(1))
	if !ok {
		t.Fatalf("sI − A singular at %v", s)
	}
	return v
}

// sepTolUnitOK is sepTolUnit; ok is false when sI − A is singular or its
// condition exceeds maxCond, beyond which the float inverse may misstate
// the bar.
func sepTolUnitOK(ref *System, s complex128, maxCond float64) (float64, bool) {
	n, _, _ := ref.Dims()
	K := mat.NewDense(2*n, 2*n, nil)
	for i := range n {
		for j := range n {
			v := -ref.A.At(i, j)
			if i == j {
				v += real(s)
				K.Set(i, n+j, -imag(s))
				K.Set(n+i, j, imag(s))
			}
			K.Set(i, j, v)
			K.Set(n+i, n+j, v)
		}
	}
	var inv mat.Dense
	if err := inv.Inverse(K); err != nil {
		return 0, false
	}
	mf := mat.Norm(&inv, 2) / math.Sqrt2
	if mf*mat.Norm(K, 2) > maxCond {
		return 0, false
	}
	fro := func(m *mat.Dense) float64 {
		if r, c := m.Dims(); r == 0 || c == 0 {
			return 0
		}
		return mat.Norm(m, 2)
	}
	a, b, c, d := fro(ref.A), fro(ref.B), fro(ref.C), fro(ref.D)
	return 4 * float64(n+5) * 0x1p-52 * (c*mf*a*mf*b + c*mf*b + d), true
}

// sepEval320 returns C(sE − A)⁻¹B + D in 320 bits (E = I when nil).
func sepEval320(t *testing.T, sys *System, s complex128) []complex128 {
	t.Helper()
	n, m, p := sys.Dims()
	out := make([]complex128, p*m)
	if n == 0 {
		for i := range p {
			for j := range m {
				out[i*m+j] = complex(sys.D.At(i, j), 0)
			}
		}
		return out
	}
	e := func(i, j int) float64 {
		if sys.E != nil {
			return sys.E.At(i, j)
		}
		if i == j {
			return 1
		}
		return 0
	}
	K := newHbMat(2*n, 2*n)
	for i := range n {
		for j := range n {
			re := new(big.Float).SetPrec(hbPrec).SetFloat64(real(s))
			re.Mul(re, new(big.Float).SetPrec(hbPrec).SetFloat64(e(i, j)))
			re.Sub(re, new(big.Float).SetPrec(hbPrec).SetFloat64(sys.A.At(i, j)))
			im := new(big.Float).SetPrec(hbPrec).SetFloat64(imag(s))
			im.Mul(im, new(big.Float).SetPrec(hbPrec).SetFloat64(e(i, j)))
			K.at(i, j).Set(re)
			K.at(n+i, n+j).Set(re)
			K.at(i, n+j).Neg(im)
			K.at(n+i, j).Set(im)
		}
	}
	rhs := newHbMat(2*n, m)
	for i := range n {
		for j := range m {
			rhs.at(i, j).SetFloat64(sys.B.At(i, j))
		}
	}
	x := hbSolve(K, rhs)
	pr := new(big.Float).SetPrec(hbPrec)
	for i := range p {
		for j := range m {
			re := new(big.Float).SetPrec(hbPrec).SetFloat64(sys.D.At(i, j))
			im := new(big.Float).SetPrec(hbPrec)
			for k := range n {
				c := new(big.Float).SetPrec(hbPrec).SetFloat64(sys.C.At(i, k))
				re.Add(re, pr.Mul(c, x.at(k, j)))
				im.Add(im, pr.Mul(c, x.at(n+k, j)))
			}
			r, _ := re.Float64()
			q, _ := im.Float64()
			out[i*m+j] = complex(r, q)
		}
	}
	return out
}

// sepTolRatio returns max over pts of ‖G − G1 − G2‖_F / sepTolUnit, G and
// the parts evaluated in 320 bits; ref is the model the bar is taken on.
func sepTolRatio(t *testing.T, sys, ref, g1, g2 *System, pts []complex128) float64 {
	t.Helper()
	worst := 0.0
	for _, s := range pts {
		g, a, b := sepEval320(t, sys, s), sepEval320(t, g1, s), sepEval320(t, g2, s)
		var d l2
		for k := range g {
			d.addC(g[k] - a[k] - b[k])
		}
		worst = math.Max(worst, d.norm()/sepTolUnit(t, ref, s))
	}
	return worst
}

func sepLit(t *testing.T, n, m, p int, a, b, c, d []float64, dt float64) *System {
	t.Helper()
	sys, err := NewFromSlices(n, m, p, a, b, c, d, dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

var sepPointsC = []complex128{0.07i, 0.6i, 3i, complex(0.37, 0.09), complex(0.37, 0.78), complex(0.37, 3.9)}
var sepPointsD = []complex128{complex(0.9553, 0.2955), complex(0.4536, 0.8912), complex(-0.7374, 0.6755), complex(1.3, 0.4)}

// requireSplitAddsUp accepts ErrSchurFailed, parts with ErrAccuracyUnverified,
// or, with a nil error, parts whose sum is within 1e-5 of the largest response.
func requireSplitAddsUp(t *testing.T, name string, sys, g1, g2 *System, err error, pts []complex128) {
	t.Helper()
	if errors.Is(err, ErrSchurFailed) {
		return
	}
	if valueErr(err) != nil || g1 == nil || g2 == nil {
		t.Errorf("%s: parts %v, %v, err %v", name, g1, g2, err)
		return
	}
	if err != nil {
		return
	}
	peak, worst := 0.0, 0.0
	for _, s := range pts {
		g, a, b := sepEval320(t, sys, s), sepEval320(t, g1, s), sepEval320(t, g2, s)
		for k := range g {
			peak, worst = math.Max(peak, cmplx.Abs(g[k])), math.Max(worst, cmplx.Abs(g[k]-a[k]-b[k]))
		}
	}
	if !(worst <= 1e-5*peak) {
		t.Errorf("%s: the parts are off by %.3g of the peak with a nil error", name, worst/peak)
	}
}

// TestStabsepIllConditionedDecouplingErrors: tied/703 (AST4BK, XVYTBG S2;
// arm64 literal, n=7 discrete) split a near-defective cluster at |z| = 1
// with ‖X‖_F ≈ 7e10.
func TestStabsepIllConditionedDecouplingErrors(t *testing.T) {
	sys := sepLit(t, 7, 2, 2, []float64{1.443190524382989, -0.050485035806474447, -0.26634193994854477, 0.85828945017646341, 0.64795477158400283, 0.36033784085867349, -0.15052878825209876, 1.1382397478984099, -0.60247796032727485, 1.0152146153729023, -0.29575290259434656, -0.72607595010588533, 0.3604816147716407, 1.165848964048005, -0.048998573615816991, 0.92762804129425758, 0.27556973726771189, -1.1314809441056688, 0.021955870293289607, -0.50252492920474778, -0.26156874993868223, 0.22260189466842425, -0.13566173328675235, -0.19213295264304947, 0.11927520848274449, -0.39221504165141591, -0.39308105473485122, 0.36197393681440709, 0.27131412148984024, -0.21002539679009077, 0.77167478395293376, -0.81549087903040496, -0.01029169434313223, -0.3175450711766804, -0.29425673968802485, 0.27632811597450202, -0.70522663918508066, 0.35905746739864702, 0.13201226335371194, -0.53919357479420549, 0.78777643320963497, 0.015474066324836657, 0.63985060030405638, -0.22795638728506321, -0.23751839695644258, -0.3014547078037671, -0.1796510261929623, -0.2833632135826985, 0.98695775132460106},
		[]float64{2, 0.5, 1, 0.5, 0.5, -1, 2, -1, 1, -1, -1, 0, 0.5, 1},
		[]float64{1, 0.5, 1, 0.5, -1, 1, 0, 0, -1, 1, 0, 2, 1, 0.5},
		[]float64{0, 0, 0, 0}, 0.5)
	res, err := Stabsep(sys)
	if res == nil {
		res = &StabsepResult{}
	}
	requireSplitAddsUp(t, "tied/703", sys, res.Stable, res.Unstable, err, sepPointsD)
}

// sepTriangularPair is A = Pᵀ·[−1 γ; 0 1]·P (P swaps the states), so the
// Schur form is T = [−1 γ; 0 1] after the swap and the decoupling is X = γ/2
// with weight ‖C̃1‖‖B̃2‖/(‖C‖‖B‖) = 0.8: P2 accepts ‖X‖ up to about 157.
func sepTriangularPair(t *testing.T, gamma float64) *System {
	return sepLit(t, 2, 1, 1, []float64{1, 0, gamma, -1}, []float64{1, 0.5}, []float64{-0.5, 1}, []float64{0}, 0)
}

// A strong coupling of well-separated modes splits accurately.
func TestStabsepStrongCoupling(t *testing.T) {
	sys := sepTriangularPair(t, 200)
	res, err := Stabsep(sys)
	if err != nil {
		t.Fatalf("Stabsep(γ=200) err = %v, want nil", err)
	}
	if r := sepTolRatio(t, sys, sys, res.Stable, res.Unstable, sepPointsC); r > 10.0/8 {
		t.Fatalf("Stabsep(γ=200) sum/SepTol unit = %.3g, want ≤ 1.25", r)
	}
	sys = sepTriangularPair(t, 400)
	if res, err = Stabsep(sys); err != nil {
		t.Fatalf("Stabsep(γ=400) err = %v, want nil", err)
	}
	requireSplitAddsUp(t, "γ=400", sys, res.Stable, res.Unstable, err, sepPointsC)
}

// sepDyadic is A = Pᵀ·T·P for a fixed state permutation P and T upper
// triangular with dyadic data: diagonal alternating ±(1 + k/8), coupling
// 1/8 on the first two superdiagonals. With near set, the last two
// diagonal entries become −2⁻²⁰ and 2⁻²⁰ coupled by 1, so ‖X‖ ≈ 2¹⁹.
func sepDyadic(t *testing.T, n int, near bool) *System {
	T := make([]float64, n*n)
	for i := range n {
		v := 1 + float64(i%8)/8
		if i%2 == 1 {
			v = -v
		}
		T[i*n+i] = v
		for d := 1; d <= 2 && i+d < n; d++ {
			T[i*n+i+d] = 0.125
		}
	}
	if near {
		T[(n-2)*n+n-2], T[(n-1)*n+n-1] = -0x1p-20, 0x1p-20
		T[(n-2)*n+n-1] = 1
	}
	perm := make([]int, n)
	for i := range n {
		perm[i] = (i*7 + 3) % n
	}
	if n%7 == 0 {
		for i := range n {
			perm[i] = (i*5 + 3) % n
		}
	}
	a := make([]float64, n*n)
	for i := range n {
		for j := range n {
			a[perm[i]*n+perm[j]] = T[i*n+j]
		}
	}
	b, c := make([]float64, n), make([]float64, n)
	for i := range n {
		b[i] = float64(i%3) - 0.5
		c[i] = 1 - float64(i%4)/4
	}
	return sepLit(t, n, 1, 1, a, b, c, []float64{0.25}, 0)
}

// TestStabsepLargeDyadicDecoupling: n = 16, 32, 48 well-separated splits stay
// nil with G1 + G2 within SepTol/8; adding a ±2⁻²⁰ pair coupled across the
// boundary (‖X‖ ≈ 2¹⁹) must add up or say so.
func TestStabsepLargeDyadicDecoupling(t *testing.T) {
	for _, n := range []int{16, 32, 48} {
		sys := sepDyadic(t, n, false)
		res, err := Stabsep(sys)
		if err != nil {
			t.Fatalf("n=%d: Stabsep err = %v, want nil", n, err)
		}
		if r := sepTolRatio(t, sys, sys, res.Stable, res.Unstable, sepPointsC[:3]); r > 10.0/8 {
			t.Fatalf("n=%d: sum/SepTol unit = %.3g, want ≤ 1.25", n, r)
		}
		near := sepDyadic(t, n, true)
		if res, err = Stabsep(near); res == nil {
			res = &StabsepResult{}
		}
		requireSplitAddsUp(t, fmt.Sprintf("n=%d near pair", n), near, res.Stable, res.Unstable, err, sepPointsC[:3])
	}
}

// TestStabsepFoldRouteDecoupling: a well-conditioned nonsingular E is folded
// (E⁻¹A) and splits within SepTol of the folded model's bar.
func TestStabsepFoldRouteDecoupling(t *testing.T) {
	for _, near := range []bool{false, true} {
		ex := sepDyadic(t, 6, near)
		n := 6
		E := mat.NewDense(n, n, nil)
		for i := range n {
			E.Set(i, i, 2)
			if i+1 < n {
				E.Set(i, i+1, 0.5)
			}
		}
		var A mat.Dense
		A.Mul(E, ex.A)
		var B mat.Dense
		B.Mul(E, ex.B)
		sys, err := NewDescriptor(&A, &B, ex.C, ex.D, E, 0)
		if err != nil {
			t.Fatal(err)
		}
		res, err := Stabsep(sys)
		if near {
			if res == nil {
				res = &StabsepResult{}
			}
			requireSplitAddsUp(t, "fold near pair", sys, res.Stable, res.Unstable, err, sepPointsC[:3])
			continue
		}
		if err != nil {
			t.Fatalf("fold: Stabsep err = %v, want nil", err)
		}
		ref, err := sys.ToExplicit()
		if err != nil {
			t.Fatal(err)
		}
		if r := sepTolRatio(t, sys, ref, res.Stable, res.Unstable, sepPointsC[:3]); r > 10.0/8 {
			t.Fatalf("fold: sum/SepTol unit = %.3g, want ≤ 1.25", r)
		}
	}
}
