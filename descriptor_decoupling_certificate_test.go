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

// descTolUnitOK is the normwise rounding accuracy of a descriptor's
// response that Stabsep and Modsep's SepTol is relative to on the
// generalized Schur route: u·(‖C‖‖M‖(‖A‖ + |s|‖E‖)‖M‖‖B‖ + ‖C‖‖M‖‖B‖ + ‖D‖),
// M = (sE − A)⁻¹, u = 4(n+5)ε, Frobenius norms of the stored data. ok is
// false where sE − A is singular or the contract does not apply,
// η = u(‖A‖ + |s|‖E‖)‖M(s)‖ > 0.1.
func descTolUnitOK(sys *System, s complex128) (float64, bool) {
	n, _, _ := sys.Dims()
	K := mat.NewDense(2*n, 2*n, nil)
	for i := range n {
		for j := range n {
			e := sys.E.At(i, j)
			re := real(s)*e - sys.A.At(i, j)
			im := imag(s) * e
			K.Set(i, j, re)
			K.Set(n+i, n+j, re)
			K.Set(i, n+j, -im)
			K.Set(n+i, j, im)
		}
	}
	var inv mat.Dense
	if err := inv.Inverse(K); err != nil {
		return 0, false
	}
	mf := mat.Norm(&inv, 2) / math.Sqrt2
	fro := func(m *mat.Dense) float64 {
		if r, c := m.Dims(); r == 0 || c == 0 {
			return 0
		}
		return mat.Norm(m, 2)
	}
	a, e, b, c, d := fro(sys.A), fro(sys.E), fro(sys.B), fro(sys.C), fro(sys.D)
	u := 4 * float64(n+5) * 0x1p-52
	pen := a + cmplx.Abs(s)*e
	if u*pen*mf > 0.1 || math.IsInf(mf, 0) || math.IsNaN(mf) {
		return 0, false
	}
	return u * (c*mf*pen*mf*b + c*mf*b + d), true
}

// descTolRatio is the largest ‖G − G1 − G2‖_F / descTolUnit over pts, the
// responses evaluated in 320 bits, and how many points were scored.
func descTolRatio(t *testing.T, sys, g1, g2 *System, pts []complex128) (float64, int) {
	t.Helper()
	worst, scored := 0.0, 0
	for _, s := range pts {
		unit, ok := descTolUnitOK(sys, s)
		if !ok {
			continue
		}
		g, a, b := sepEval320(t, sys, s), sepEval320(t, g1, s), sepEval320(t, g2, s)
		var d l2
		for k := range g {
			d.addC(g[k] - a[k] - b[k])
		}
		worst = math.Max(worst, d.norm()/unit)
		scored++
	}
	return worst, scored
}

// descRequireNilWithinBar fails unless err is nil and G1 + G2 is within the
// SepTol bar at pts.
func descRequireNilWithinBar(t *testing.T, name string, sys, g1, g2 *System, err error, pts []complex128) {
	t.Helper()
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	r, scored := descTolRatio(t, sys, g1, g2, pts)
	if scored == 0 {
		t.Fatalf("%s: no point scored", name)
	}
	if !(r <= decouplingSepTol) {
		t.Errorf("%s: ‖G − G1 − G2‖ = %.3g SepTol units", name, r)
	}
}

// descAugment is the explicit sys with one more state: E = diag(I, 0),
// A = diag(A, a), and a row and column of ones in B and C (aug0); with
// rotate it is U·(A, E)·V, U·B, C·V for seeded random orthogonal U, V (augQ).
func descAugment(t *testing.T, sys *System, a, e float64, rotate bool, seed uint64) *System {
	t.Helper()
	n, m, p := sys.Dims()
	N := n + 1
	A := mat.NewDense(N, N, nil)
	E := mat.NewDense(N, N, nil)
	B := mat.NewDense(N, m, nil)
	C := mat.NewDense(p, N, nil)
	A.Slice(0, n, 0, n).(*mat.Dense).Copy(sys.A)
	B.Slice(0, n, 0, m).(*mat.Dense).Copy(sys.B)
	C.Slice(0, p, 0, n).(*mat.Dense).Copy(sys.C)
	for i := range n {
		E.Set(i, i, 1)
	}
	A.Set(n, n, a)
	E.Set(n, n, e)
	for j := range m {
		B.Set(n, j, 1)
	}
	for i := range p {
		C.Set(i, n, 1)
	}
	if rotate {
		rng := rand.New(rand.NewPCG(seed, 0xe0a7))
		u := mat.NewDense(N, N, sepRandOrthogonal(rng, N))
		v := mat.NewDense(N, N, sepRandOrthogonal(rng, N))
		var t1, a2, e2, b2, c2 mat.Dense
		t1.Mul(u, A)
		a2.Mul(&t1, v)
		t1.Reset()
		t1.Mul(u, E)
		e2.Mul(&t1, v)
		b2.Mul(u, B)
		c2.Mul(C, v)
		A, E, B, C = &a2, &e2, &b2, &c2
	}
	d, err := NewDescriptor(A, B, C, mat.DenseCopyOf(sys.D), E, sys.Dt)
	if err != nil {
		t.Fatal(err)
	}
	return d
}

// descTied717 is corpus row tied/717 (PZET7B): a 7-state discrete model
// with near-defective clusters; Modsep at cutoff 1.3486991523489157e-12
// had ‖X‖_F ≈ 1.5e36.
func descTied717(t *testing.T) *System {
	return sepLit(t, 7, 1, 1, []float64{0.99999999999909051, 1, 0, 0, 0, -0.5, 0, 0, 0.99999999999909051, 0, 0, 0, 0.5, 1, 0, 0, -1, 0, 0, 0, 0.5, -0.5, 0, 0, 1, 0, 0, 1, 0, 1, -1, 0, 0.99999999999909051, -1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1},
		[]float64{-1, 0.5, -1, 2, 2, -1, 0.5}, []float64{2, 2, 2, -1, 2, 1, 1}, []float64{-1}, 0.5)
}

// descRotZ880 is corpus row rotZ/880 (AST4BK): a near-defective pair at
// ±0.5i split across Modsep's cutoff 0.50000000000000033.
func descRotZ880(t *testing.T) *System {
	return sepLit(t, 6, 1, 1, []float64{-3.637978807091713e-12, 0.5, 0, 1, -1, -0.5, 0, -1.4901161193847656e-08, 0, -0.5, -0.5, 0, 0, 1, -2, 0, -0.5, 0, 0, 0.5, 0, -1.4901161193847656e-08, 0.5, 0, 0, 0, 0, 0, -3.814697265625e-06, 0, 0.5, 0, 0, 1, 0, -3.637978807091713e-12},
		[]float64{0.5, -1, 1, 2, 1, -1}, []float64{1, 0, 0.5, 1, 1, 2}, []float64{0}, 0)
}

// descTied703 is corpus row tied/703 (AST4BK, XVYTBG S2): Stabsep split a
// near-defective cluster at |z| = 1 with ‖X‖_F ≈ 7e10.
func descTied703(t *testing.T) *System {
	return sepLit(t, 7, 2, 2, []float64{1.443190524382989, -0.050485035806474447, -0.26634193994854477, 0.85828945017646341, 0.64795477158400283, 0.36033784085867349, -0.15052878825209876, 1.1382397478984099, -0.60247796032727485, 1.0152146153729023, -0.29575290259434656, -0.72607595010588533, 0.3604816147716407, 1.165848964048005, -0.048998573615816991, 0.92762804129425758, 0.27556973726771189, -1.1314809441056688, 0.021955870293289607, -0.50252492920474778, -0.26156874993868223, 0.22260189466842425, -0.13566173328675235, -0.19213295264304947, 0.11927520848274449, -0.39221504165141591, -0.39308105473485122, 0.36197393681440709, 0.27131412148984024, -0.21002539679009077, 0.77167478395293376, -0.81549087903040496, -0.01029169434313223, -0.3175450711766804, -0.29425673968802485, 0.27632811597450202, -0.70522663918508066, 0.35905746739864702, 0.13201226335371194, -0.53919357479420549, 0.78777643320963497, 0.015474066324836657, 0.63985060030405638, -0.22795638728506321, -0.23751839695644258, -0.3014547078037671, -0.1796510261929623, -0.2833632135826985, 0.98695775132460106},
		[]float64{2, 0.5, 1, 0.5, 0.5, -1, 2, -1, 1, -1, -1, 0, 0.5, 1},
		[]float64{1, 0.5, 1, 0.5, -1, 1, 0, 0, -1, 1, 0, 2, 1, 0.5},
		[]float64{0, 0, 0, 0}, 0.5)
}

func descPoints(sys *System) []complex128 {
	if sys.IsDiscrete() {
		return sepPointsD
	}
	return sepPointsC
}

// TestModsepDescriptorIllConditionedDecouplingErrors: the PZET7B/AST4BK
// corpus rows with one algebraic state appended (E = diag(I, 0), EUNKOP),
// split by the generalized Schur form, returned nil with ‖G − G1 − G2‖ up
// to 6e30 SepTol units of the descriptor bar (tied/717; rotZ/880 1.5e4).
func TestModsepDescriptorIllConditionedDecouplingErrors(t *testing.T) {
	for _, tc := range []struct {
		name string
		sys  *System
		cut  float64
	}{
		{"tied/717 aug0", descAugment(t, descTied717(t), 1, 0, false, 0), 1.3486991523489157e-12},
		{"tied/717 augQ", descAugment(t, descTied717(t), 1, 0, true, 717), 1.3486991523489157e-12},
		{"rotZ/880 aug0", descAugment(t, descRotZ880(t), 1, 0, false, 0), 0.50000000000000033},
		{"rotZ/880 augQ", descAugment(t, descRotZ880(t), 1, 0, true, 880), 0.50000000000000033},
	} {
		res, err := Modsep(tc.sys, tc.cut)
		var g1, g2 *System
		if res != nil {
			g1, g2 = res.Slow, res.Fast
		}
		requireSplitAddsUp(t, tc.name, tc.sys, g1, g2, err, descPoints(tc.sys))
	}
}

// TestStabsepDescriptorIllConditionedDecouplingErrors: tied/703 with an
// appended algebraic state (EUNKOP) returned nil from Stabsep with
// ‖G − G1 − G2‖ ≈ 4e6 descriptor SepTol units; tied/717 rotated (augQ)
// 3.7e5.
func TestStabsepDescriptorIllConditionedDecouplingErrors(t *testing.T) {
	for _, tc := range []struct {
		name string
		sys  *System
	}{
		{"tied/703 aug0", descAugment(t, descTied703(t), 1, 0, false, 0)},
		{"tied/703 augQ", descAugment(t, descTied703(t), 1, 0, true, 703)},
		{"tied/717 augQ", descAugment(t, descTied717(t), 1, 0, true, 717)},
	} {
		res, err := Stabsep(tc.sys)
		var g1, g2 *System
		if res != nil {
			g1, g2 = res.Stable, res.Unstable
		}
		requireSplitAddsUp(t, tc.name, tc.sys, g1, g2, err, descPoints(tc.sys))
	}
}

// TestStabsepDescriptorBadlyScaledPencilStaysNil: the XACVXD pencil
// (TestStabsep_DescriptorRejectedQZReorder) has a genuine coupling
// ‖R‖ ≈ 1.8e4 and blocks of mixed scale; bounding the diagonal blocks of
// (sT − S)⁻¹ by ‖M‖ rejected every seed at ζ ≈ 35 though the split is
// within 1e-5 units. The θ rule and the ridge bounds certify it (EUNKOP
// ruling 2), and the sum is within the bar on a sweep of s.
func TestStabsepDescriptorBadlyScaledPencilStaysNil(t *testing.T) {
	var pts []complex128
	for k := -8; k <= 16; k++ {
		r := math.Pow(10, float64(k)/2)
		for _, th := range []float64{0.3, 1.1, 2.4} {
			pts = append(pts, cmplx.Rect(r, th))
		}
	}
	for seed := range uint64(5) {
		sys := xacvxdDescriptor(t, seed)
		res, err := Stabsep(sys)
		var g1, g2 *System
		if err == nil {
			g1, g2 = res.Stable, res.Unstable
		}
		descRequireNilWithinBar(t, "XACVXD", sys, g1, g2, err, pts)
	}
}

// xacvxdDescriptor is the TestStabsep_DescriptorRejectedQZReorder model for
// seed: A = blkdiag(H, 1), E = blkdiag(J, 0), the ZHGFWA Dare pencil
// perturbed by 1e-12 relative, discrete Ts = 1, B and C ones.
func xacvxdDescriptor(t *testing.T, seed uint64) *System {
	t.Helper()
	h := []float64{
		11.475236504468711, -4.802980538727953, 0, 0,
		-4.804997870973105e-16, 1.883135785961934e-16, 1, 0,
		1.883135785961934e-16, -7.38023300653887e-17, 0, 1,
		0.0004680437192265164, 0.00021592881520019866, 0, 0,
	}
	j := []float64{
		-0.9260172649172378, 0.37748115799546883, 0.00065672900631252, 0.00161105365515163,
		0, 0, -13.418168006075515, -2.5172613588536494,
		0, 0, 0.597370003150422, -11.258325117032756,
		-3.097492448978087e-05, -2.0823017944789118e-05, -31.53860826496756, -77.36888371806144,
	}
	rng := rand.New(rand.NewPCG(seed, 9))
	A, E := mat.NewDense(5, 5, nil), mat.NewDense(5, 5, nil)
	for i := range 4 {
		for k := range 4 {
			A.Set(i, k, h[i*4+k]*(1+1e-12*rng.NormFloat64()))
		}
	}
	for i := range 4 {
		for k := range 4 {
			E.Set(i, k, j[i*4+k]*(1+1e-12*rng.NormFloat64()))
		}
	}
	A.Set(4, 4, 1)
	B, C := mat.NewDense(5, 1, nil), mat.NewDense(1, 5, nil)
	for i := range 5 {
		B.Set(i, 0, 1)
		C.Set(0, i, 1)
	}
	sys, err := NewDescriptor(A, B, C, mat.NewDense(1, 1, nil), E, 1)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// descTruncationModel is a 3-state pencil whose deflated E level has
// singular value sigma: E = [1 0 0; 0 σ 1; 0 0 0], so a finite pole small
// in E sits beside the infinite chain (EUNKOP ruling 4, Fable trunc).
func descTruncationModel(t *testing.T, sigma float64) *System {
	t.Helper()
	A := mat.NewDense(3, 3, []float64{-1, 0.5, 0.2, 0.3, -2, 0.4, 0, 0, 1})
	E := mat.NewDense(3, 3, []float64{1, 0, 0, 0, sigma, 1, 0, 0, 0})
	sys, err := NewDescriptor(A, mat.NewDense(3, 1, []float64{0.8, 1.3, 0.6}), mat.NewDense(1, 3, []float64{1.1, 0.7, 1.2}),
		mat.NewDense(1, 1, nil), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// A finite pole small in E beside an infinite chain: the staircase zeroes an
// E singular value up to 1e3·n·ε·σ₁(E), and the parts must still add up.
func TestStabsepDescriptorStaircaseTruncation(t *testing.T) {
	tol := 1e3 * 3 * eps()
	pts := []complex128{0.07i, 0.6i, 3i, complex(0.37, 0.78), 30i, 300i, 2, 20}
	for _, k := range []float64{0.9, 0.03} {
		sys := descTruncationModel(t, k*tol)
		res, err := Stabsep(sys)
		if res == nil {
			t.Fatalf("σ = %g·tol: %v", k, err)
		}
		requireSplitAddsUp(t, fmt.Sprintf("σ = %g·tol", k), sys, res.Stable, res.Unstable, err, pts)
	}
}

// TestStabsepDescriptorAcceptedSumWithinSepTol: certified splits of
// dyadic block-triangular descriptors with an algebraic state, continuous
// and discrete, n = 16, 32, 48, have Stable + Unstable within SepTol/8 of
// the descriptor bar (320-bit sum).
func TestStabsepDescriptorAcceptedSumWithinSepTol(t *testing.T) {
	for _, disc := range []bool{false, true} {
		for _, n := range []int{16, 32, 48} {
			rng := rand.New(rand.NewPCG(uint64(n), 31))
			A := mat.NewDense(n, n, nil)
			for i := range n {
				d := -0.5 - 0.25*float64(i%4)
				if i%3 == 2 {
					d = 0.75 + 0.25*float64(i%2)
				}
				if disc {
					d = 0.25 + 0.125*float64(i%3)
					if i%3 == 2 {
						d = 1.5 + 0.25*float64(i%2)
					}
				}
				A.Set(i, i, d)
				for j := i + 1; j < n; j++ {
					A.Set(i, j, float64(rng.IntN(5)-2)/16)
				}
			}
			B := mat.NewDense(n, 1, nil)
			C := mat.NewDense(1, n, nil)
			for i := range n {
				B.Set(i, 0, float64(rng.IntN(5)-2)/4)
				C.Set(0, i, float64(rng.IntN(5)-2)/4)
			}
			dt := 0.0
			if disc {
				dt = 0.5
			}
			base, err := New(A, B, C, mat.NewDense(1, 1, nil), dt)
			if err != nil {
				t.Fatal(err)
			}
			sys := descAugment(t, base, 1, 0, true, uint64(n))
			res, err := Stabsep(sys)
			if err != nil {
				t.Fatalf("n=%d disc %v: %v", n, disc, err)
			}
			r, scored := descTolRatio(t, sys, res.Stable, res.Unstable, descPoints(sys))
			if scored == 0 || !(r <= decouplingSepTol/8) {
				t.Errorf("n=%d disc %v: ‖G − G1 − G2‖ = %.3g SepTol units at %d points, want ≤ %g", n, disc, r, scored, float64(decouplingSepTol)/8)
			}
		}
	}
}

// TestStabsepStiffDescriptorCertifiedWithinBar: the full-rank-E stiff
// models of YW5B4U (stiffFullRankECases, stiffFullRankEWithFiniteCases)
// split within the descriptor bar or unverified.
func TestStabsepStiffDescriptorCertifiedWithinBar(t *testing.T) {
	full := 0
	for i, c := range stiffFullRankECases {
		sys := stiffFullRankEModel(t, i)
		if !matlabRankFull(t, sys.E) {
			continue
		}
		full++
		res, err := Stabsep(sys)
		if errors.Is(err, ErrAccuracyUnverified) {
			continue
		}
		var g1, g2 *System
		if err == nil {
			g1, g2 = res.Stable, res.Unstable
		}
		descRequireNilWithinBar(t, c.name, sys, g1, g2, err, descPoints(sys))
	}
	for _, c := range stiffFullRankEWithFiniteCases {
		sys, err := NewDescriptor(mat.NewDense(3, 3, c.a), mat.NewDense(3, 1, c.b), mat.NewDense(1, 3, c.c),
			mat.NewDense(1, 1, []float64{c.d}), mat.NewDense(3, 3, c.e), c.dt)
		if err != nil {
			t.Fatal(err)
		}
		if !matlabRankFull(t, sys.E) {
			continue
		}
		full++
		res, err := Stabsep(sys)
		if errors.Is(err, ErrSchurFailed) {
			continue
		}
		var g1, g2 *System
		if err == nil {
			g1, g2 = res.Stable, res.Unstable
		}
		descRequireNilWithinBar(t, c.name, sys, g1, g2, err, descPoints(sys))
	}
	if full == 0 {
		t.Skip("no model has full MATLAB rank E on this platform")
	}
}
