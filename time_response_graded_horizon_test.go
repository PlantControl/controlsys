package controlsys

import (
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// legacyAutoHorizon is autoTimeScales' stable continuous horizon from the
// stored-A eigenvalues of mat.Eigen.
func legacyAutoHorizon(t *testing.T, A *mat.Dense) float64 {
	t.Helper()
	var eig mat.Eigen
	if !eig.Factorize(A, mat.EigenNone) {
		t.Fatal("mat.Eigen failed")
	}
	tf := 0.0
	for _, p := range eig.Values(nil) {
		wn := cmplx.Abs(p)
		if wn <= 1e-10 {
			continue
		}
		h := autoHorizonTimeConstants / wn
		if sigma := -real(p); sigma > 1e-10*wn {
			h = autoHorizonTimeConstants / sigma
		}
		tf = math.Max(tf, h)
	}
	return math.Min(tf, autoMaxHorizon)
}

// Ruling 2 on IHNWBO: autoTimeScales reads mat.Eigen of the A it is given,
// not the balance-first eigenvalues of Poles. Since RS2HVH a graded model's
// time response gives it the power-of-two balanced A (gradedTimeResponse).
func TestStepGradedHorizonFromStoredEigenvalues(t *testing.T) {
	sys := reduceGradedAxisPairSystem(t)
	want := legacyAutoHorizon(t, sys.A)
	p, err := sys.Poles()
	if err != nil {
		t.Fatal(err)
	}
	balanced := 0.0
	for _, z := range p {
		balanced = math.Max(balanced, autoHorizonTimeConstants/cmplx.Abs(z))
	}
	if math.Abs(balanced-want) <= 1e-6*want {
		t.Fatalf("fixture no longer separates the horizons: %g", want)
	}
	got, _, _, err := autoTimeScales(sys)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(got-want) > 1e-12*want {
		t.Errorf("autoTimeScales horizon = %g, want stored-A eigen horizon %g (balanced %g)", got, want, balanced)
	}
}

func TestTimeResponsePolesGradedMatchEigen(t *testing.T) {
	sys := reduceGradedAxisPairSystem(t)
	var eig mat.Eigen
	eig.Factorize(sys.A, mat.EigenNone)
	want := eig.Values(nil)
	got, err := sys.timeResponsePoles()
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("timeResponsePoles[%d] = %v, want mat.Eigen %v", i, got[i], want[i])
		}
	}
}

// Ruling 2 on IHNWBO: the frequency pole-limit evaluator keeps mat.Eigen of
// the stored A, so Margin and the frequency responses do not move with the
// eigenvalue fix.
func TestFrequencyPoleLimitGradedStoredEigenvalues(t *testing.T) {
	sys := reduceGradedAxisPairSystem(t)
	var eig mat.Eigen
	eig.Factorize(sys.A, mat.EigenNone)
	want := eig.Values(nil)
	pe, ok := newLegacyPoleEigen(sys.A)
	if !ok {
		t.Fatal("newLegacyPoleEigen failed")
	}
	scale := 0.0
	for i := range want {
		if pe.poles[i] != want[i] {
			t.Fatalf("newLegacyPoleEigen pole %d = %v, want mat.Eigen %v", i, pe.poles[i], want[i])
		}
		scale = math.Max(scale, cmplx.Abs(want[i]))
	}
	g, err := poleSpacing(sys, 0)
	if err != nil {
		t.Fatal(err)
	}
	if g.scale != scale {
		t.Errorf("poleSpacing scale = %g, want stored-A eigen scale %g", g.scale, scale)
	}
}
