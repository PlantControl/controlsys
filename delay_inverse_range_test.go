package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestZeroDelayLargeInverse(t *testing.T) {
	const k = exactDetMaxOrder + 1
	for _, coupled := range []bool{false, true} {
		for _, dynamic := range []bool{false, true} {
			tau := make([]float64, k)
			for i := range tau {
				tau[i] = 1
			}
			left, right, d22 := mat.NewDense(1, k, nil), mat.NewDense(k, 1, nil), mat.NewDense(k, k, nil)
			left.Set(0, 0, 0x1p1000)
			right.Set(2, 0, 1)
			d22.Set(0, 1, 0x1p-600)
			d22.Set(1, 2, 0x1p-600)
			d22.Set(k-1, k-1, math.SmallestNonzeroFloat64)
			for i := 3; i < k; i++ {
				left.Set(0, i, 1)
				right.Set(i, 0, 0x1p-900)
			}
			if coupled {
				for i := 2; i < k; i++ {
					d22.Set(i, (i+1)%k, 0.5)
				}
			}
			zero := mat.NewDense(1, 1, nil)
			var a, b, c, b2, c2 *mat.Dense
			if dynamic {
				a, b, c, b2, c2 = zero, zero, zero, left, right
			}
			sys, err := New(a, b, c, zero, 0)
			if err != nil {
				t.Fatal(err)
			}
			if err := sys.SetInternalDelay(tau, b2, c2, left, right, d22); err != nil {
				t.Fatal(err)
			}
			// The 2⁻¹²⁰⁰ path contributes 2⁻²⁰⁰. Every other term
			// together, even around the cycle, is below half an ulp.
			const want = 0x1p-200
			z, err := sys.ZeroDelayApprox()
			if err != nil || z == nil || z.D.At(0, 0) != want || dynamic &&
				(z.A.At(0, 0) != want || z.B.At(0, 0) != want || z.C.At(0, 0) != want) {
				t.Fatalf("coupled=%t dynamic=%t: got %+v, %v, want %g", coupled, dynamic, z, err, want)
			}
			if dynamic {
				if poles, err := sys.Poles(); err != nil || len(poles) != 1 || poles[0] != want {
					t.Fatalf("coupled=%t: poles = %v, %v", coupled, poles, err)
				}
			}
		}
	}
}

func TestZeroDelayLargeInverseUnverified(t *testing.T) {
	// Leave a second path long enough to exceed the exact solve's bit cap.
	const k = 4 + zpkExactCapBits/1000 + 1
	tau := make([]float64, k)
	left, right, d22 := mat.NewDense(1, k, nil), mat.NewDense(k, 1, nil), mat.NewDense(k, k, nil)
	for i := range tau {
		tau[i] = 1
		if i >= 3 && i+1 < k {
			d22.Set(i, i+1, 0x1p-1000)
		}
	}
	left.Set(0, 0, 0x1p1000)
	left.Set(0, 3, 1)
	right.Set(2, 0, 1)
	right.Set(k-1, 0, 1)
	d22.Set(0, 1, 0x1p-600)
	d22.Set(1, 2, 0x1p-600)
	d22.Set(k-1, k-1, math.SmallestNonzeroFloat64)
	sys, err := NewFromSlices(1, 1, 1, []float64{0x1p-300}, []float64{0}, []float64{0}, []float64{1}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay(tau, left, right, left, right, d22); err != nil {
		t.Fatal(err)
	}
	z, err := sys.ZeroDelayApprox()
	if z == nil || !allFiniteDense(z.A) || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("closed estimate = %+v, %v", z, err)
	}
	for _, query := range []func() ([]complex128, error){sys.Poles, sys.PolesDetail} {
		if p, err := query(); len(p) != 1 || !allFiniteComplex(p) || !errors.Is(err, ErrAccuracyUnverified) {
			t.Errorf("poles = %v, %v", p, err)
		}
	}
	if d, err := Damp(sys); len(d) != 1 || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("damping = %v, %v", d, err)
	}
	if r, err := sys.ZerosDetail(); r == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("zeros = %v, %v", r, err)
	}
	if g, err := sys.dcGainOfDelayFreeExplicit(ErrSingularTransform, true); g == nil || g.At(0, 0) != 1 || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("DC estimate = %v, %v", g, err)
	}
	if r, err := Pzmap(sys); r == nil || len(r.Poles) != 1 || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("map = %v, %v", r, err)
	}
	if w, err := sys.DefaultFrequencyGrid(8); len(w) != 8 || err != nil {
		t.Errorf("grid = %v, %v", w, err)
	}
}
