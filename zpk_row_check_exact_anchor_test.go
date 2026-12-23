package controlsys

import (
	"errors"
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

func TestZPKModelGradedHiddenPairNotNil(t *testing.T) {
	res, err := zpkGradedHiddenPairSystem(t).ZPKModel(nil)
	if err == nil {
		t.Fatalf("nil with poles %v: the hidden pair 0.634 ± 0.774i was never probed", res.ZPK.Poles)
	}
	if !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("err %v, want ErrAccuracyUnverified", err)
	}
}
