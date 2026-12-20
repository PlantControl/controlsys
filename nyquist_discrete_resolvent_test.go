package controlsys

import (
	"errors"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestNyquistDiscreteOverflowingPivot(t *testing.T) {
	const h = 1.5e308
	sys := mustNew(t, mat.NewDense(2, 2, []float64{h, -h, h, h}),
		mat.NewDense(2, 1, []float64{h, 0}), mat.NewDense(1, 2, []float64{.25, 0}), mat.NewDense(1, 1, nil), 1)
	// G(z) = .25(z/h−1)/((z/h−1)²+1). The second pivot approaches −2h.
	r, err := sys.Nyquist([]float64{.25}, 0)
	if err != nil || r == nil {
		t.Fatalf("Nyquist: %v", err)
	}
	if r.RHPPoles != 2 || r.RHPZerosCL != 2 || r.Encirclements != 0 || !(cmplx.Abs(r.Contour[0]+.125) < 1e-15) {
		t.Fatalf("Nyquist: %+v", r)
	}
}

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
	if err != nil || r == nil || r.RHPPoles != 0 || r.RHPZerosCL != 4 || r.Encirclements != 4 {
		t.Fatalf("Nyquist: %+v, %v", r, err)
	}

	sys = nyquistJordanLoop(t, 1)
	var path nyquistPath
	eval := path.pointEval(newFrequencyEvaluator(sys))
	buf := make([]complex128, 1)
	if err := eval(pointAt(1+0x1p-18), buf); err != nil || path.unverified != nil || buf[0] != 0x1p108 {
		t.Fatalf("indentation: %v, %v, %v", buf[0], err, path.unverified)
	}
	for _, z := range []complex128{1, complex(1, 0x1p-180)} {
		if err := eval(pointAt(z), buf); !errors.Is(err, ErrSingularTransform) {
			t.Fatalf("pole or overflow at %v: %v, %v", z, buf[0], err)
		}
	}
}

func TestNyquistDiscreteExactPoint(t *testing.T) {
	one := mat.NewDense(1, 1, []float64{1})
	sys := mustNew(t, one, one, one, mat.NewDense(1, 1, nil), 1)
	// z = (1+it)/(1−it) gives 1/(z−1) = −1/2−i/(2t).
	// Rounding z to complex128 first loses the real part.
	pt := newTimeDomain(1).frequencyPoint(0x1p-53)
	var path nyquistPath
	buf := make([]complex128, 1)
	err := path.pointEval(newFrequencyEvaluator(sys))(pt, buf)
	if err != nil || path.unverified != nil || buf[0] != complex(-.5, -0x1p53) {
		t.Fatalf("unit circle: %v, %v, %v", buf[0], err, path.unverified)
	}
}

func TestNyquistDiscreteMatchedHiddenMode(t *testing.T) {
	sys := matchedHiddenUncontrollable(t)
	want, _ := zpkOracleResponseTerms(newStepOraclePencil(sys), 1)
	var path nyquistPath
	buf := make([]complex128, 1)
	err := path.pointEval(newFrequencyEvaluator(sys))(pointAt(1), buf)
	if err != nil || path.unverified != nil || !(cmplx.Abs(buf[0]-want) <= 1e-13*cmplx.Abs(want)) {
		t.Fatalf("at z=1: %v, %v, %v, want %v", buf[0], err, path.unverified, want)
	}
	r, err := sys.Nyquist([]float64{.25}, 0)
	if r == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Nyquist: %v", err)
	}
	if r.RHPZerosCL != 3 || r.RHPPoles != 3 || r.Encirclements != 0 {
		t.Errorf("Nyquist: %+v, %v, want P=Z=3", r, err)
	}
}

func TestNyquistExactPointPolynomials(t *testing.T) {
	for _, d := range []float64{0, -0.5, 0x1p-1074} {
		sys := nyquistLoop(t, []float64{0.25, -2, 0x1p-24, -0.125}, []float64{-3, 0x1p-640}, []float64{2, 3}, d, .125)
		lp := loopPolysOf(sys)
		for _, pt := range []frequencyPoint{pointAt(-1), pointAt(-.5 + 2i), pointAt(0x1p-1074i), pointAt(0x1p+512), newTimeDomain(.125).frequencyPoint(1.5), newTimeDomain(.125).frequencyPoint(0x1p-80)} {
			g, ok := nyquistExactPoint(lp, pt)
			want, overflow, solved := exactResponseOf(sys, pt)
			if !solved || overflow || !ok || g != want[0] {
				t.Errorf("d=%g pt=%+v: %v %t vs pencil %v %t %t", d, pt, g, ok, want, overflow, solved)
			}
		}
	}
}
