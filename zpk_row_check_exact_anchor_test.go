package controlsys

import (
	"errors"
	"math"
	"math/big"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Census cell axis-hid/426-unc, grad variant (4DA4FO), arm64 draw: A is a
// power-of-two similarity of a model with a lightly damped pair on the unit
// circle, graded by up to 2^±825. LAPACK's dgeev (reference 3.12 and gonum
// alike) scales A to BIGNUM before balancing and flushes its smallest
// entries, returning eigenvalues 0.1 to 0.8 from the exact ones.
func zpkGradedHiddenPairSystem(t *testing.T) *System {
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

func TestZPKRowCheckAnchorsGradedEigenvalues(t *testing.T) {
	ref, err := Sminreal(zpkGradedHiddenPairSystem(t))
	if err != nil {
		t.Fatal(err)
	}
	c, ok := newZPKRowCheck(ref)
	if !ok || !c.ensureBeta() {
		t.Fatal("no row check")
	}
	exact := []complex128{
		complex(0.6337827133302691, 0.7735111326178328), complex(0.6337827133302691, -0.7735111326178328),
		-0.11266943983542803, -0.009739579551324045,
	}
	// β of the pair on the balanced A; the stored-A solve gave 3.28·10⁻¹⁶.
	beta := []float64{3.98774e-16, 3.98774e-16, 7.1752e-16, 4.23482e-16}
	for i, e := range exact {
		k := zpkNearest(c.evals, e)
		if d := cmplx.Abs(c.evals[k] - e); d > c.mp.beta[k]+c.mp.rho[k] {
			t.Errorf("eigenvalue %v: nearest anchor %v is %.3g away, β+ρ %.3g", e, c.evals[k], d, c.mp.beta[k]+c.mp.rho[k])
		}
		if math.Abs(c.mp.beta[k]-beta[i]) > 1e-3*beta[i] {
			t.Errorf("eigenvalue %v: β %.6g, want %.6g", e, c.mp.beta[k], beta[i])
		}
	}
}

func TestZPKModelGradedHiddenPairNotNil(t *testing.T) {
	res, err := zpkGradedHiddenPairSystem(t).ZPKModel(nil)
	if err == nil {
		t.Fatalf("nil with poles %v: the hidden pair 0.634 ± 0.774i was never probed", res.ZPK.Poles)
	}
	if !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("err %v, want ErrAccuracyUnverified", err)
	}
}

// zpkRowCheckOf is the row check of the single-output model with state
// matrix A.
func zpkRowCheckOf(t *testing.T, a []float64, dt float64) *zpkRowCheck {
	t.Helper()
	n := int(math.Sqrt(float64(len(a))))
	b, cc := make([]float64, n), make([]float64, n)
	for i := range b {
		b[i], cc[i] = 1, 1
	}
	ref := &System{A: mat.NewDense(n, n, a), B: mat.NewDense(n, 1, b), C: mat.NewDense(1, n, cc), D: mat.NewDense(1, 1, nil), Dt: dt}
	c, ok := newZPKRowCheck(ref)
	if !ok || !c.ensureBeta() {
		t.Fatal("no row check")
	}
	return c
}

// TestZPKRowCheckWindowSharesExactEigenvalue: a candidate pole shares a
// model pole only within β+ρ of an exact eigenvalue, whatever the computed
// one (4DA4FO, user decision).
func TestZPKRowCheckWindowSharesExactEigenvalue(t *testing.T) {
	// axis-kept/416-unobs grad, arm64 draw: exact eigenvalue
	// 1.00000000000000020060; the stored-A solve returned
	// 0.999999999999986, 1.419e-14 from it, beyond β+ρ = 1.266e-14.
	a416 := []float64{
		0x1.825af90fab862p-02, 0x1.01e44ff72e462p-602, -0x1.fe174f91da7fdp+22, 0x1.24885304cac25p-422,
		0x1.044c6925b851p+595, -0x1.44eff1c6606c1p-01, 0x1.98805c2e776bfp+618, 0x1.9e198b59c4ef1p+177,
		0x1.65c87067c7cb8p-27, 0x1.1ee663e2c9a09p-627, 0x1.fa4e2b24ff0b9p-03, -0x1.b67c914b71e4dp-447,
		-0x1.3e527299f6748p+419, -0x1.312f6812d1558p-179, -0x1.08bfbb4047353p+444, 0x1.92f172127497ap+00,
	}
	// axis-kept/83-unobs, amd64 draw: exact eigenvalue 0.9999999999999998;
	// the head's candidate pole 0.9999999999999973 lies 1.9·10⁻¹⁵ from the
	// computed 0.9999999999999992, inside β+ρ = 2.046·10⁻¹⁵, and 2.4·10⁻¹⁵
	// from the exact one, outside it.
	a83 := []float64{
		-0x1.32835edf962ep-08, -0x1.1ac2137d1d2afp-03, 0x1.1e71a0e646724p-04, -0x1.53f91301d751ap-01,
		-0x1.fd27b9d851f43p-01, 0x1.d69e51906cc5ap-01, -0x1.d7f077e7fe5cp-07, -0x1.0b03b229a880bp-01,
		-0x1.3f258093087ecp-01, 0x1.1c644fc93f085p-01, 0x1.5f2492ebcf5bdp-02, -0x1.3a44dc04a1acp-07,
		-0x1.c947ebc9180bp-02, -0x1.ced7b15f474e4p-05, 0x1.0d269c44bfdbcp-03, 0x1.e67856b378763p-03,
	}
	d416 := 1.00000000000000020060 - (1 - 0x1p-46)
	ref416 := &System{A: mat.NewDense(4, 4, a416), Dt: 0.1,
		B: mat.NewDense(4, 1, []float64{0x1.fc387c8cfa841p-148, -0x1.3c7e0b8938e6p+448, -0x1.3b7ec605cf32ap-177, -0x1.ca32884505bafp+269}),
		C: mat.NewDense(1, 4, []float64{-0x1.d0b3647512c1ep+213, -0x1.7ec6fb93e281p-386, 0x1.e579a17d008b9p+239, 0x1.3cc0b4bb83cp-206}),
		D: mat.NewDense(1, 1, nil)}
	c416, ok := newZPKRowCheck(ref416)
	if !ok || !c416.ensureBeta() {
		t.Fatal("no row check")
	}
	if k := zpkNearest(c416.evals, 1); math.Abs(c416.mp.beta[k]+c416.mp.rho[k]-1.266e-14) > 1e-17 {
		t.Fatalf("β+ρ %.4g, want 1.266e-14", c416.mp.beta[k]+c416.mp.rho[k])
	}
	for _, tc := range []struct {
		pole complex128
		want bool
	}{{0.999999999999986, false}, {0.9999999999999988, true}} {
		cand := &zpkCandidate{poles: [][]complex128{{tc.pole}}, zeros: [][]complex128{nil}, gains: []float64{1}}
		if got := c416.inWindow(cand, tc.pole); got != tc.want {
			t.Errorf("416 pole %v: in its own window %v, want %v", tc.pole, got, tc.want)
		}
	}
	for _, tc := range []struct {
		name   string
		a      []float64
		pole   complex128
		radius float64
		want   bool
	}{
		{"416 stored-A eigenvalue", a416, 0.999999999999986, 1.266e-14, false},
		{"416 main's pole", a416, 0.9999999999999988, 1.266e-14, true},
		{"416 just inside", a416, 1 - 0x1p-46, d416 * (1 + 1e-4), true},
		{"416 just outside", a416, 1 - 0x1p-46, d416 * (1 - 1e-4), false},
		{"83 head's pole", a83, 0.9999999999999973, 2.046e-15, false},
		{"83 computed eigenvalue", a83, 0.9999999999999992, 2.046e-15, true},
	} {
		c := zpkRowCheckOf(t, tc.a, 0.1)
		k := zpkNearest(c.evals, 1)
		if got := c.exact.shares(c.ref.A, c.scale, c.evals, k, tc.pole, tc.radius); got != tc.want {
			t.Errorf("%s: shares(%v, %.4g) = %v, want %v", tc.name, tc.pole, tc.radius, got, tc.want)
		}
	}
}

func TestZPKRowCheckWindowSharesZeroEigenvalue(t *testing.T) {
	c := zpkRowCheckOf(t, []float64{0}, 0)
	if !c.exact.shares(c.ref.A, c.scale, c.evals, 0, 0, 0x1p-1000) {
		t.Fatal("exact zero eigenvalue not shared")
	}
}

func TestZPKModelWindowAtExactEigenvalue(t *testing.T) {
	// axis-kept/83-unobs, amd64 draw (4DA4FO): exact eigenvalue
	// 0.9999999999999998, β+ρ = 2.046·10⁻¹⁵; a934647c returned the pole
	// 0.9999999999999973, 2.4·10⁻¹⁵ from it, inside a window anchored on
	// the computed eigenvalue 0.9999999999999992, and 7× over the bar
	// outside it. It bites on amd64 builds (that solve); on arm64 the
	// computed eigenvalue is 0.9999999999999999 and the release's nil was
	// right. TestZPKRowCheckWindowSharesExactEigenvalue holds the mechanism
	// on every arch.
	A := mat.NewDense(4, 4, []float64{
		-0x1.32835edf962ep-08, -0x1.1ac2137d1d2afp-03, 0x1.1e71a0e646724p-04, -0x1.53f91301d751ap-01,
		-0x1.fd27b9d851f43p-01, 0x1.d69e51906cc5ap-01, -0x1.d7f077e7fe5cp-07, -0x1.0b03b229a880bp-01,
		-0x1.3f258093087ecp-01, 0x1.1c644fc93f085p-01, 0x1.5f2492ebcf5bdp-02, -0x1.3a44dc04a1acp-07,
		-0x1.c947ebc9180bp-02, -0x1.ced7b15f474e4p-05, 0x1.0d269c44bfdbcp-03, 0x1.e67856b378763p-03,
	})
	B := mat.NewDense(4, 1, []float64{-0x1.7ed1b7f5df4aep-03, 0x1.604d3118cce84p-01, 0x1.d4d0d0172ddep-01, 0x1.4f9820780f1ebp+00})
	C := mat.NewDense(1, 4, []float64{0x1.f85af7c6520cbp-01, -0x1.7b2494b460e04p+00, 0x1.a389c4f6e57fp-01, 0x1.6c7c98148fe85p+01})
	sys, err := New(A, B, C, mat.NewDense(1, 1, nil), 0.1)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.ZPKModel(nil)
	if err != nil {
		if !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("err %v, want nil or ErrAccuracyUnverified", err)
		}
		return
	}
	for _, p := range res.ZPK.Poles[0][0] {
		if d := cmplx.Abs(p - 1); d < 1e-8 && cmplx.Abs(p-0.9999999999999998) > 2.046e-15 {
			t.Fatalf("nil with pole %.17g, %.3g from the exact eigenvalue", real(p), cmplx.Abs(p-0.9999999999999998))
		}
	}
}

func TestZPKRowCheckWindowSharesRepeatedEigenvalue(t *testing.T) {
	c := zpkRowCheckOf(t, []float64{0, 1, 0, 0}, 0)
	for _, tc := range []struct {
		pole   complex128
		radius float64
		want   bool
	}{
		{0, 0x1p-1000, true},
		{1e-10, 1e-10 * (1 + 1e-9), true},
		{1e-10, 1e-10 * (1 - 1e-9), false},
		{complex(0, 3e-9), 3e-9 * (1 + 1e-9), true},
	} {
		for k := range c.evals {
			c.exact.disk = nil
			if got := c.exact.shares(c.ref.A, c.scale, c.evals, k, tc.pole, tc.radius); got != tc.want {
				t.Errorf("anchor %d: shares(%v, %.17g) = %v, want %v", k, tc.pole, tc.radius, got, tc.want)
			}
		}
	}
}

// TestZPKRowCheckWindowSharesRefusedPastCap: a characteristic polynomial
// whose entries can exceed zpkExactCapBits, or whose work exceeds
// zerosWorkCap, is refused before any exact work and certifies nothing.
func TestZPKRowCheckWindowSharesRefusedPastCap(t *testing.T) {
	graded := func(n int) []float64 {
		a := make([]float64, n*n)
		for i := range n {
			a[i*n+i] = float64(i + 1)
			if i+1 < n {
				a[i*n+i+1] = 0x1p+1000
				a[(i+1)*n+i] = 0x1p-1070
			}
		}
		return a
	}
	dense := func(n int) []float64 {
		a := make([]float64, n*n)
		for k := range a {
			a[k] = 1 + float64(k%7)/8 + 0x1p-52*float64(k%3)
		}
		return a
	}
	for _, tc := range []struct {
		name string
		n    int
		a    []float64
		want zpkExactDenial
	}{
		{"bit cap", 20, graded(20), zpkExactBitCap},
		{"work cap", 48, dense(48), zpkExactWorkCap},
		{"admitted", 8, dense(8), zpkExactAdmitted},
	} {
		var x zpkExactRoots
		var seen []zpkExactDenial
		zpkExactPolyHook = func(_ int, d zpkExactDenial) { seen = append(seen, d) }
		got := x.shares(mat.NewDense(tc.n, tc.n, tc.a), nil, []complex128{1}, 0, 1, math.Inf(1))
		zpkExactPolyHook = nil
		if x.denied != tc.want || len(seen) != 1 || seen[0] != tc.want {
			t.Errorf("%s: denied %v (hook %v), want %v", tc.name, x.denied, seen, tc.want)
		}
		if (tc.want != zpkExactAdmitted) == (got || x.ok) {
			t.Errorf("%s: shared %v, formed %v", tc.name, got, x.ok)
		}
	}
}

// zpkExactCoeffs is cp as exact rationals of A's characteristic polynomial.
func zpkExactCoeffs(x *zpkExactRoots) []*big.Rat {
	out := make([]*big.Rat, len(x.cp))
	for k, c := range x.cp {
		r := new(big.Rat).SetInt(c)
		sh := new(big.Int).Lsh(big.NewInt(1), uint(abs(k*x.e)))
		if k*x.e >= 0 {
			r.Mul(r, new(big.Rat).SetInt(sh))
		} else {
			r.Quo(r, new(big.Rat).SetInt(sh))
		}
		out[k] = r
	}
	return out
}

func abs(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

// TestZPKRowCheckExactPolynomialOfStoredA: balance flushes a02 to zero
// here; the polynomial is still the stored A's, shifted exactly.
func TestZPKRowCheckExactPolynomialOfStoredA(t *testing.T) {
	a := []float64{
		1, 0x1p200, 0x1.0000000000001p-990,
		0x1.0000000000001p-1000, 2, 1,
		0x1p-3, 1, 3,
	}
	c := zpkRowCheckOf(t, a, 0)
	if ab := c.ab.RawMatrix().Data; ab[2] != 0 {
		t.Fatalf("balance kept a02 (%x): the test needs a lossy balance", ab[2])
	}
	zpkDDShareOff = true
	defer func() { zpkDDShareOff = false }()
	c.windows(&zpkCandidate{poles: [][]complex128{{complex(0, 1)}}, zeros: [][]complex128{nil}, gains: []float64{1}})
	if !c.exact.done {
		t.Fatal("windows formed no polynomial")
	}
	var stored zpkExactRoots
	stored.poly(mat.NewDense(3, 3, a), nil)
	got, want := zpkExactCoeffs(&c.exact), zpkExactCoeffs(&stored)
	for k := range want {
		if got[k].Cmp(want[k]) != 0 {
			t.Fatalf("coefficient %d: %v, want the stored A's %v", k, got[k].FloatString(5), want[k].FloatString(5))
		}
	}
}

// TestZPKRowCheckWindowSharesNearestAnchor: a certified root is shared
// through the computed eigenvalue nearest it, with that eigenvalue's β and
// ρ, not through the one its Newton run started from.
func TestZPKRowCheckWindowSharesNearestAnchor(t *testing.T) {
	A := mat.NewDense(2, 2, []float64{0, 0, 0, 1})
	evals := []complex128{0.6, 1}
	var x zpkExactRoots
	if x.shares(A, nil, evals, 0, 1, 1) {
		t.Error("root 1, reached from 0.6, shared through anchor 0.6")
	}
	if !x.shares(A, nil, evals, 1, 1, 0x1p-1000) {
		t.Error("root 1 not shared through anchor 1")
	}
	var far zpkExactRoots
	if !far.shares(A, nil, []complex128{0.6}, 0, 1, 1e-60) {
		t.Error("root 1, refined from 0.6, not certified to 1e-60")
	}
}

// TestZPKSharedPoleWindowsAxisReach: a pole within max β/tol of the axis
// keeps its window; one beyond is skipped before shares, owning no window
// that holds an axis point.
func TestZPKSharedPoleWindowsAxisReach(t *testing.T) {
	tol := math.Sqrt(eps())
	reach := 1e-10 / tol
	for _, tc := range []struct {
		name     string
		discrete bool
		lr, s    complex128
		inside   bool
	}{
		{"continuous within", false, complex(-0.9*reach, 0.5), complex(0, 0.5), true},
		{"continuous beyond", false, complex(-1.1*reach, 0.5), complex(0, 0.5), false},
		{"discrete within", true, cmplx.Rect(1-0.9*reach, 0.5), cmplx.Rect(1, 0.5), true},
		{"discrete beyond", true, cmplx.Rect(1-1.1*reach, 0.5), cmplx.Rect(1, 0.5), false},
	} {
		mp := modelPoles{evals: []complex128{tc.lr}, beta: []float64{1e-10}, rho: []float64{1e-10}}
		calls := 0
		w := zpkSharedPoleWindows(mp, [][]complex128{{tc.lr}}, tol, tc.discrete, func(complex128, int, float64) bool {
			calls++
			return true
		})
		if got := w.contain(tc.s); got != tc.inside {
			t.Errorf("%s: axis point in window %v, want %v", tc.name, got, tc.inside)
		}
		if !tc.inside && calls != 0 {
			t.Errorf("%s: shares asked %d times beyond the reach", tc.name, calls)
		}
	}
}

// TestZPKRowCheckWindowPointsOnAxis: every point a row check asks the
// windows about is an axis point, which makes the reach skip of
// zpkSharedPoleWindows verdict-neutral.
func TestZPKRowCheckWindowPointsOnAxis(t *testing.T) {
	defer func() { zpkWindowPointHook = nil }()
	zpkWindowPointHook = func(discrete bool, s complex128) {
		if discrete && math.Abs(cmplx.Abs(s)-1) > 4*eps() || !discrete && real(s) != 0 {
			t.Errorf("window asked about %v (discrete %v)", s, discrete)
		}
	}
	cont := benchSys(t, 6, 2, 2)
	disc, err := cont.C2D(0.1, C2DOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, sys := range []*System{cont, disc, zpkGradedHiddenPairSystem(t)} {
		sys.ZPKModel(nil)
	}
}

// TestZPKExactRootsBoundAndSlack: the radius of a certified root is
// n·|p/p′| at it, exact, and a share needs the distance plus that radius,
// with the rounding slack, within the radius asked.
func TestZPKExactRootsBoundAndSlack(t *testing.T) {
	var x zpkExactRoots
	if !x.poly(mat.NewDense(2, 2, []float64{0, 0, 0, 1}), nil) {
		t.Fatal("no polynomial")
	}
	// p = w(w − 1) at 0.125: p/p′ = 0.109375/0.75, times n = 2.
	if got, want := x.bound(x.scaled(0.125)), 2*0.109375/0.75; math.Abs(got-want) > 8*eps()*want {
		t.Fatalf("bound %.17g, want %.17g", got, want)
	}
	evals := []complex128{0.5}
	x.disk = []zpkRootDisk{{w: x.scaled(0.5), r: 0.25, z: 0.5}}
	for _, tc := range []struct {
		s      complex128
		radius float64
		want   bool
	}{
		{0.5, 0.25 * (1 + 16*eps()), true},
		{0.5, 0.25, false},
		{0.5, 0.2, false},
		{0.625, 0.375 * (1 + 16*eps()), true},
		{0.625, 0.375, false},
	} {
		if got := x.shares(nil, nil, evals, 0, tc.s, tc.radius); got != tc.want {
			t.Errorf("shares(%v, %.17g) = %v, want %v", tc.s, tc.radius, got, tc.want)
		}
	}
}
