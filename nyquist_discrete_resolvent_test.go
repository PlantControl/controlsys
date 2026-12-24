package controlsys

import (
	"errors"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func nyquistJordanLoop(t *testing.T, r float64) *System {
	t.Helper()
	const n = 6
	a := make([]float64, n*n)
	for i := range n {
		a[i*n+i] = r
		if i > 0 {
			a[i*n+i-1] = 1
		}
	}
	return mustNew(t, mat.NewDense(n, n, a), mat.NewDense(n, 1, []float64{1, 0, 0, 0, 0, 0}),
		mat.NewDense(1, n, []float64{0, 0, 0, 0, 0, 1}), mat.NewDense(1, 1, nil), 1)
}

func TestNyquistDiscreteNearUnitCluster(t *testing.T) {
	// At z = 1 the last pivot is 2⁻⁶⁰. Four roots of (z−r)⁶+1
	// are outside the unit circle, at angles ±π/6 and ±π/2 about r.
	sys := nyquistJordanLoop(t, 1-0x1p-10)
	r, err := sys.Nyquist([]float64{.25}, 0)
	if err != nil && !errors.Is(err, ErrAccuracyUnverified) || r == nil || r.RHPPoles != 0 || r.RHPZerosCL != 4 || r.Encirclements != 4 {
		t.Fatalf("Nyquist: %+v, %v", r, err)
	}

}

func TestNyquistDiscreteMatchedHiddenMode(t *testing.T) {
	sys := matchedHiddenUncontrollable(t)
	r, err := sys.Nyquist([]float64{.25}, 0)
	if r == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Nyquist: %v", err)
	}
	if err == nil && (r.RHPZerosCL != 3 || r.RHPPoles != 3 || r.Encirclements != 0) {
		t.Errorf("Nyquist: %+v, want P=Z=3 or ErrAccuracyUnverified", r)
	}
}
