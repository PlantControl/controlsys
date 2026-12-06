package controlsys

import (
	"errors"
	"math"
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
	for _, e := range exact {
		k := zpkNearest(c.evals, e)
		if d := cmplx.Abs(c.evals[k] - e); d > c.mp.beta[k]+c.mp.rho[k] {
			t.Errorf("eigenvalue %v: nearest anchor %v is %.3g away, β+ρ %.3g", e, c.evals[k], d, c.mp.beta[k]+c.mp.rho[k])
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
		if got := c.exact.shares(c.ab, c.evals, k, tc.pole, tc.radius); got != tc.want {
			t.Errorf("%s: shares(%v, %.4g) = %v, want %v", tc.name, tc.pole, tc.radius, got, tc.want)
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
			if got := c.exact.shares(c.ab, c.evals, k, tc.pole, tc.radius); got != tc.want {
				t.Errorf("anchor %d: shares(%v, %.17g) = %v, want %v", k, tc.pole, tc.radius, got, tc.want)
			}
		}
	}
}

// TestZPKRowCheckWindowSharesRefusedPastCap: a characteristic polynomial
// beyond zpkExactCapBits certifies nothing, so no pole is shared.
func TestZPKRowCheckWindowSharesRefusedPastCap(t *testing.T) {
	const n = 20
	a := make([]float64, n*n)
	for i := range n {
		a[i*n+i] = float64(i + 1)
		if i+1 < n {
			a[i*n+i+1] = 0x1p+1000
			a[(i+1)*n+i] = 0x1p-1070
		}
	}
	var x zpkExactRoots
	A := mat.NewDense(n, n, a)
	if x.shares(A, []complex128{1}, 0, 1, 1) {
		t.Fatal("shared past the cap")
	}
	if x.ok {
		t.Fatal("polynomial formed past the cap")
	}
}
