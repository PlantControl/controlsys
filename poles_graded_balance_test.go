package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Census cell axis-hid/426-unc, grad variant, arm64 draw (IHNWBO, from
// 4DA4FO): A is a power-of-two similarity of a model with a lightly damped
// pair near the unit circle, graded by up to 2^±825.
func polesGradedHiddenPairSystem(t *testing.T) *System {
	t.Helper()
	A := mat.NewDense(4, 4, []float64{
		-0x1.02f7ce1490ca9p-04, -0x1.bbeacd751db6ap-93, 0x1.a95b713abf4ep+360, -0x1.31c93b44b880cp+726,
		0x1.5df35fc908794p+90, 0x1.3bf87cdb87c7bp-02, 0x1.22f94c8ee7efap+457, 0x1.2910b18447085p+819,
		-0x1.5a2014ac9a249p-372, 0x1.0826315b6ffbap-462, 0x1.378a57d32d23ep-04, 0x1.10628322b6741p+357,
		0x1.f5bff2e330151p-729, -0x1.df4ada2864524p-825, 0x1.254abb31954dap-365, 0x1.a5c361267ffffp-01,
	})
	B := mat.NewDense(4, 1, []float64{0x1.1480d1f40fc91p+599, 0x1.131d1a56cd157p+690, -0x1.59fe4f4251a74p+231, -0x1.9f0fbdf8ddcap-130})
	C := mat.NewDense(1, 4, []float64{0x1.4e98b95a0982cp-576, -0x1.53bffb5c13522p-674, -0x1.ecf5559d06968p-211, -0x1.66891c44ec98ep+150})
	sys, err := New(A, B, C, mat.NewDense(1, 1, nil), 0.1)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// Census cell axis-kept/37-unobs, grad variant, arm64 draw (IHNWBO): state
// grading 2^[133 −693 306 −638] of a minimal model with poles −2.36,
// −1.27 and a pair at ±0.0299i. Reduce cut it to order 3 with nil, wrong
// by 2.4e7 at the pair.
func reduceGradedAxisPairSystem(t *testing.T) *System {
	t.Helper()
	A := mat.NewDense(4, 4, []float64{
		-0x1.32e43f05d2b28p-02, 0x1.5696641b6405dp+824, 0x1.439aa4785a00cp-176, -0x1.41e1741271e37p+770,
		0x1.f59dfc24add21p-826, -0x1.21cfd8f7056ccp+00, 0x1.ab2beb5925f12p-1000, 0x1.a92810f51569fp-57,
		-0x1.f191526dbd456p+172, 0x1.e3b58cc763a4fp+997, -0x1.090803641476ap-01, 0x1.2eedeb0844fe5p+940,
		-0x1.1c91d2ebf704dp-773, 0x1.29c18768447b3p+54, 0x1.3a7aed3299702p-945, -0x1.aed1a7c64506ap+00,
	})
	B := mat.NewDense(4, 1, []float64{0x1.042df84832437p+35, -0x1.21bb66fc13331p-793, -0x1.cb61b5f5111d9p+207, -0x1.c54a5e69ed15cp-736})
	C := mat.NewDense(1, 4, []float64{0x1.610f43e61ba8ap-190, -0x1.77bb000cae905p+635, -0x1.84be570a5c37fp-365, 0x1.ab42f52238c31p+580})
	sys, err := New(A, B, C, mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// requirePolesNear fails unless got and want match one to one within tol.
func requirePolesNear(t *testing.T, got, want []complex128, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%d poles %v, want %d %v", len(got), got, len(want), want)
	}
	used := make([]bool, len(got))
	for _, w := range want {
		k, best := -1, math.Inf(1)
		for i, g := range got {
			if d := cmplx.Abs(g - w); !used[i] && d < best {
				k, best = i, d
			}
		}
		if best > tol {
			t.Fatalf("pole %v: nearest of %v is %.3g away, tol %.3g", w, got, best, tol)
		}
		used[k] = true
	}
}

func TestPolesGradedMatrixBalanceFirst(t *testing.T) {
	exact := []complex128{
		complex(0.6337827133302691, 0.7735111326178328), complex(0.6337827133302691, -0.7735111326178328),
		-0.11266943983542803, -0.009739579551324045,
	}
	sys := polesGradedHiddenPairSystem(t)
	p, err := sys.Poles()
	if err != nil {
		t.Fatal(err)
	}
	requirePolesNear(t, p, exact, 1e-14)
	pd, err := sys.PolesDetail()
	if err != nil {
		t.Fatal(err)
	}
	requirePolesNear(t, pd, exact, 1e-14)
}

func TestPolesGradedAxisPairBalanceFirst(t *testing.T) {
	exact := []complex128{-2.3601334637726685, -1.2721689510363468, complex(0, 0.02985965724033206), complex(0, -0.02985965724033206)}
	p, err := reduceGradedAxisPairSystem(t).Poles()
	if err != nil {
		t.Fatal(err)
	}
	requirePolesNear(t, p, exact, 1e-14)
}

func TestReduceGradedAxisPairKeepsResponse(t *testing.T) {
	sys, tol := reduceGradedAxisPairSystem(t), math.Sqrt(eps())
	for _, opts := range []*ReduceOpts{nil, {Equalize: true}, {Mode: ReduceUncontrollable}, {Mode: ReduceUnobservable}} {
		res, err := sys.Reduce(opts)
		if err != nil {
			t.Fatal(err)
		}
		if c, at := contractSweep(sys, res.Sys, tol); c > 1 {
			t.Errorf("opts %+v: order %d off by %.3g·tol at %v", opts, res.Order, c, at)
		}
	}
}

// gradedSimilarity returns D·Â·D⁻¹ with D = diag(2^e).
func gradedSimilarity(ah []float64, e []int) *mat.Dense {
	n := len(e)
	a := make([]float64, n*n)
	for i := range n {
		for j := range n {
			a[i*n+j] = math.Ldexp(ah[i*n+j], e[i]-e[j])
		}
	}
	return mat.NewDense(n, n, a)
}

var gradedEigenCases = []struct {
	name string
	ah   []float64
	e    []int
}{
	{"dense", []float64{
		-1.3, 0.7, 2.1, -0.4,
		0.9, -0.2, 0.5, 1.7,
		-1.1, 0.3, 0.8, -0.6,
		0.4, -1.9, 0.25, -2.2,
	}, []int{0, 250, -250, 500}},
	{"isolated", []float64{
		-1.3, 0.7, 2.1, -0.4, 0.3,
		0, 0.45, 0, 0, 0,
		-1.1, 0.3, 0.8, -0.6, 1.2,
		0.4, -1.9, 0.25, -2.2, -0.5,
		0, 0, 0, 0, -3.5,
	}, []int{-300, 120, 400, 0, -200}},
	{"shared-scale", []float64{
		-1.3, 0.9, 0, -0.4, 0.3,
		0.8, -0.7, 0, 1.1, -0.2,
		-1.1, 0.3, 0.65, -0.6, 1.2,
		0.4, -1.9, 0, -2.2, -0.5,
		0.6, 0.2, 0, 0.7, -0.9,
	}, []int{500, 500, -250, 0, 100}},
}

func TestStoredEigenGradedValuesMatchBalanced(t *testing.T) {
	for _, tc := range gradedEigenCases {
		n := len(tc.e)
		var ref mat.Eigen
		if !ref.Factorize(mat.NewDense(n, n, tc.ah), mat.EigenNone) {
			t.Fatal("reference eigen failed")
		}
		var eig storedEigen
		if !eig.Factorize(gradedSimilarity(tc.ah, tc.e), mat.EigenNone) {
			t.Fatalf("%s: factorize failed", tc.name)
		}
		requirePolesNear(t, eig.Values(nil), ref.Values(nil), 1e-13)
	}
}

func TestStoredEigenGradedVectorsInStoredCoordinates(t *testing.T) {
	for _, tc := range gradedEigenCases {
		n := len(tc.e)
		a := gradedSimilarity(tc.ah, tc.e)
		var eig storedEigen
		if !eig.Factorize(a, mat.EigenBoth) {
			t.Fatalf("%s: factorize failed", tc.name)
		}
		vals := eig.Values(nil)
		var x, y mat.CDense
		eig.VectorsTo(&x)
		eig.LeftVectorsTo(&y)
		for k, lam := range vals {
			var nx, ny float64
			for i := range n {
				nx += cmplx.Abs(x.At(i, k)) * cmplx.Abs(x.At(i, k))
				ny += cmplx.Abs(y.At(i, k)) * cmplx.Abs(y.At(i, k))
			}
			if math.Abs(nx-1) > 1e-12 || math.Abs(ny-1) > 1e-12 {
				t.Errorf("%s λ=%v: ‖x‖²=%v ‖y‖²=%v, want 1", tc.name, lam, nx, ny)
			}
			for i := range n {
				var rx, ry complex128
				var sx, sy float64
				for j := range n {
					rx += complex(a.At(i, j), 0) * x.At(j, k)
					sx += math.Abs(a.At(i, j)) * cmplx.Abs(x.At(j, k))
					ry += cmplx.Conj(y.At(j, k)) * complex(a.At(j, i), 0)
					sy += cmplx.Abs(y.At(j, k)) * math.Abs(a.At(j, i))
				}
				rx -= lam * x.At(i, k)
				ry -= lam * cmplx.Conj(y.At(i, k))
				sx += cmplx.Abs(lam * x.At(i, k))
				sy += cmplx.Abs(lam * y.At(i, k))
				if cmplx.Abs(rx) > 1e-12*sx || cmplx.Abs(ry) > 1e-12*sy {
					t.Errorf("%s λ=%v row %d: |Ax−λx| %.3g of %.3g, |yᴴA−λyᴴ| %.3g of %.3g", tc.name, lam, i, cmplx.Abs(rx), sx, cmplx.Abs(ry), sy)
				}
			}
		}
	}
}

func TestPoleEigenGradedMovementMatchesBalanced(t *testing.T) {
	for _, tc := range gradedEigenCases {
		n := len(tc.e)
		ah := mat.NewDense(n, n, tc.ah)
		a := gradedSimilarity(tc.ah, tc.e)
		ref, ok := newPoleEigen(ah)
		if !ok {
			t.Fatal("reference failed")
		}
		pe, ok := newPoleEigen(a)
		if !ok {
			t.Fatalf("%s: newPoleEigen failed", tc.name)
		}
		for k, lam := range pe.poles {
			j := 0
			for i, r := range ref.poles {
				if cmplx.Abs(r-lam) < cmplx.Abs(ref.poles[j]-lam) {
					j = i
				}
			}
			yax, yx := pe.coupling(a, k, k)
			rax, rx := ref.coupling(ah, j, j)
			got, want := yax/cmplx.Abs(yx), rax/cmplx.Abs(rx)
			if math.Abs(got-want) > 1e-8*want {
				t.Errorf("%s λ=%v: movement %.6g, balanced %.6g", tc.name, lam, got, want)
			}
		}
	}
}

func TestStoredEigenUngradedMatchesEigen(t *testing.T) {
	a := mat.NewDense(4, 4, gradedEigenCases[0].ah)
	var ref mat.Eigen
	var eig storedEigen
	if !ref.Factorize(a, mat.EigenBoth) || !eig.Factorize(a, mat.EigenBoth) {
		t.Fatal("factorize failed")
	}
	if eig.scale != nil {
		t.Fatal("balanced an in-range matrix")
	}
	want, got := ref.Values(nil), eig.Values(nil)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("values %v, mat.Eigen %v", got, want)
		}
	}
}

func TestPolesBalancedBeyondRangeUnverified(t *testing.T) {
	sys, err := New(mat.NewDense(2, 2, []float64{1e300, 0, 0, 1e-300}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(1, 2, []float64{1, 1}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	p := checkGradedPoleEstimates(t, sys, false)
	if !polesBitsEqual(p, []complex128{1e300, 1e-300}) {
		t.Fatalf("isolated poles %v, want [1e300 1e-300]", p)
	}
	if grid, err := sys.DefaultFrequencyGrid(4); grid != nil || !errors.Is(err, ErrSchurFailed) {
		t.Fatalf("uncertified pole set used for grid: %v, %v", grid, err)
	}
}

// plantedGradedBeyondRange is A of census cell planted/10, grad variant,
// arm64 draw (IHNWBO): balancing leaves a 2^1013 entry outside the
// unreduced block, so xGEEV still scales the balanced matrix and flushes
// entries the eigenvectors read but the eigenvalues do not.
func plantedGradedBeyondRange() *mat.Dense {
	return mat.NewDense(6, 6, []float64{
		-0x1.3a99e27597deep-01, 0, 0, 0, 0, 0,
		-0x1.c76fe8fabbe58p+305, -0x1.bd0d55505a836p+47, 0, 0, 0, 0,
		0x1.953b4b4a26dc3p+414, -0x1.3111259d90441p+107, -0x1.2cd8f15c3e91p-01, 0x1.afab7b257f72ap+421, 0x1.9fd7eaf000165p+1013, 0x1.dee34dbbd6482p+394,
		0x1.3ea354f8833bcp-07, 0x1.50339658cec9dp-315, 0, -0x1.e2ddc9111096ep+42, 0, 0,
		-0x1.20b368d686ff2p-600, -0x1.79baeedf655a4p-911, 0, 0x1.04b9ed5051bacp-597, -0x1.03e09eb7ca33dp+00, 0x1.d66ec299d1406p-622,
		0x1.141feb7fa63ecp+19, -0x1.ea6949daa02a4p-290, 0, -0x1.c9aea75c4a8b4p+20, 0, -0x1.9bf2824317919p-02,
	})
}

func TestPolesGradedIsolatedEntriesBeyondRange(t *testing.T) {
	A := plantedGradedBeyondRange()
	ones := mat.NewDense(6, 1, []float64{1, 1, 1, 1, 1, 1})
	sys, err := New(A, ones, mat.DenseCopyOf(ones.T()), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	p, err := sys.Poles()
	if err != nil {
		t.Fatal(err)
	}
	want := []complex128{-0.587592642317107, -1.0151461790757843, -0.4022922852945086, -8.295580714050357e+12, -2.446699701322897e+14, -0.6144552963777963}
	if len(p) != len(want) {
		t.Fatalf("poles %v, want %v", p, want)
	}
	for _, w := range want {
		best := math.Inf(1)
		for _, g := range p {
			best = min(best, cmplx.Abs(g-w)/cmplx.Abs(w))
		}
		if best > 1e-12 {
			t.Errorf("pole %v: nearest of %v off by %.3g relative", w, p, best)
		}
	}
}

func TestStoredEigenVectorsBeyondRangeUnverified(t *testing.T) {
	var eig storedEigen
	if eig.Factorize(plantedGradedBeyondRange(), mat.EigenBoth) || !eig.lossy {
		t.Fatal("eigenvectors of a balanced matrix xGEEV flushes were not refused")
	}
	if !eig.Factorize(plantedGradedBeyondRange(), mat.EigenNone) {
		t.Fatal("eigenvalues refused")
	}
}

// IsStabilizable and IsDetectable keep the eigenvalues of A as stored
// (IHNWBO ruling 2). Census cell axis-kept/422-unobs, time variant, arm64
// draw: A beyond 2^459 whose exact spectrum holds 0; the staircase finds
// no controllable part, so the verdict rests on the rounded sign of that
// eigenvalue. mat.Eigen leaves it at −1.6e185 (stabilizable); the
// balance-first path puts it at +1.0e185.
func TestIsStabilizableBeyondRangeStoredEigenvalues(t *testing.T) {
	A := mat.NewDense(3, 3, []float64{
		-0x1.b9710daa2ea02p+665, 0x1.b47ceaec9804fp+664, -0x1.a6741cdf6d5bfp+664,
		0x1.08941b7129586p+661, -0x1.c5fb0c77e3706p+665, -0x1.8e2f64ca88febp+664,
		-0x1.31d0d7fe1d4a4p+667, 0x1.6c1c5403952c1p+664, -0x1.86cd793a822c6p+666,
	})
	B := mat.NewDense(3, 1, []float64{-0x1.1799adbc5e706p+596, 0x1.f0daf1869c5cbp+594, -0x1.b19d2888c8433p+593})
	var eig mat.Eigen
	if !eig.Factorize(A, mat.EigenNone) {
		t.Fatal("mat.Eigen failed")
	}
	want := true
	for _, v := range eig.Values(nil) {
		if poleOnOrOutsideStabilityBoundary(v, true, poleStabilityTolerance(v)) {
			want = false
		}
	}
	got, err := IsStabilizable(A, B, true)
	if err != nil || got != want {
		t.Errorf("IsStabilizable = %v, %v; want %v from mat.Eigen of A as stored", got, err, want)
	}
	got, err = IsDetectable(mat.DenseCopyOf(A.T()), mat.DenseCopyOf(B.T()), true)
	if err != nil || got != want {
		t.Errorf("IsDetectable = %v, %v; want %v", got, err, want)
	}
}

// A balanced A still beyond xGEEV's range gives a verdict, not an error.
func TestIsStabilizableBalancedBeyondRangeKeepsVerdict(t *testing.T) {
	A := mat.NewDense(2, 2, []float64{-1e300, 0, 0, -1e-300})
	for _, B := range []*mat.Dense{mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(2, 1, []float64{1, 0})} {
		if _, err := IsStabilizable(A, B, true); err != nil {
			t.Errorf("IsStabilizable(B=%v) error %v, want a verdict", B.RawMatrix().Data, err)
		}
	}
}

// Canon modal keeps the eigenvalues of A as stored (IHNWBO ruling 2).
// Census cell kalman-d8/1475/3.0.1, time variant, arm64 draw: A beyond
// 2^459; the balance-first eigenvectors gave a modal A whose spectrum was
// 3.5e9 rounding bounds from exact. The reference is mat.Eigen of the exact
// rescaling A·2⁻⁶⁰⁰, inside xGEEV's range.
func TestCanonModalBeyondRangeSpectrum(t *testing.T) {
	A := mat.NewDense(4, 4, []float64{
		-0x1.d4430a70e09e5p+608, -0x1.ecd9b46517ea3p+637, 0x1.2f6beb8820a8bp+618, 0x1.5a7a0f1c1766fp+600,
		0x1.c8724c34fd7edp+573, -0x1.5c354190abfabp+607, 0x1.6aaca076c7abdp+587, 0x1.2d2b128e88254p+569,
		0x1.7895185de2c66p+595, 0x1.e1b533c129133p+628, -0x1.a1993e4d8a20dp+609, -0x1.32f39ed6b577cp+588,
		0x1.2743b66339c4dp+613, 0x1.32b1526ac0eb1p+647, 0x1.7d0252f24e883p+627, -0x1.07c0be6a05a4p+609,
	})
	B := mat.NewDense(4, 2, []float64{
		0x1.b06ce9dc2ee31p+386, -0x1.9cce16c319281p+384, -0x1.7d770c30bd869p+350, 0x1.3f4e3453e872cp+352,
		0x1.1894de0f2073dp+372, -0x1.cb7f9ca76f528p+372, -0x1.10c9ce40f34fcp+393, -0x1.1c3887463b46p+389,
	})
	C := mat.NewDense(2, 4, []float64{
		-0x1.081d1d288605cp+244, -0x1.1a94e265fabf8p+279, -0x1.a6bea56fa114bp+257, -0x1.9a7fe0910509ap+239,
		0x1.2b6a019bddf31p+244, -0x1.56293812de605p+274, -0x1.d7dea1d5017d6p+258, 0x1.c12305f90a93cp+239,
	})
	sys, err := New(A, B, C, mat.NewDense(2, 2, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := Canon(sys, CanonModal)
	if err != nil {
		t.Fatal(err)
	}
	spectrum := func(M *mat.Dense) []complex128 {
		s := mat.DenseCopyOf(M)
		s.Scale(0x1p-600, s)
		var eig mat.Eigen
		if !eig.Factorize(s, mat.EigenNone) {
			t.Fatal("mat.Eigen failed")
		}
		return eig.Values(nil)
	}
	want, got := spectrum(A), spectrum(res.Sys.A)
	rho := 0.0
	for _, w := range want {
		rho = math.Max(rho, cmplx.Abs(w))
	}
	for _, w := range want {
		best := math.Inf(1)
		for _, g := range got {
			best = math.Min(best, cmplx.Abs(g-w))
		}
		if best > 1e-10*rho {
			t.Errorf("Canon modal eigenvalue %v·2^600: nearest of %v off by %.3g·ρ", w, got, best/rho)
		}
	}
}
