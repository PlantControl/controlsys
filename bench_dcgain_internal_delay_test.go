package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func benchDCGain(b *testing.B, sys *System) {
	b.ReportAllocs()
	for b.Loop() {
		if _, err := sys.DCGain(); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkDCGain_InternalDelayMIMO_N3_TwoDelays(b *testing.B) {
	benchDCGain(b, internalDelayGateSystem(b, mat.NewDense(2, 3, []float64{0.4, -0.1, 0.2, 0, 0.3, -0.5}),
		mat.NewDense(2, 2, []float64{0.2, -0.3, 0.1, 0.4}), mat.NewDense(2, 2, []float64{0.1, 0.05, -0.2, 0.3})))
}

func BenchmarkDCGain_InternalDelayDescriptor_NearSingular(b *testing.B) {
	sys, err := NewDescriptor(mat.NewDense(2, 2, []float64{-1, 1, 1, -(1 + 0x1p-52)}), mat.NewDense(2, 1, []float64{1, 0.5}),
		mat.NewDense(1, 2, []float64{1, 2}), mat.NewDense(1, 1, nil), mat.NewDense(2, 2, []float64{1, 0, 0, 2}), 0)
	if err != nil {
		b.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{0.05}, mat.NewDense(2, 1, []float64{0.3, -0.7}), mat.NewDense(1, 2, []float64{0x1p-50, 0}),
		mat.NewDense(1, 1, []float64{0.3}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil)); err != nil {
		b.Fatal(err)
	}
	benchDCGain(b, sys)
}

func BenchmarkDCGain_InternalDelayStable_N12(b *testing.B) {
	const n = 12
	A, B, C := mat.NewDense(n, n, nil), mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil)
	for i := range n {
		A.Set(i, i, -1-float64(i)/3)
		if i+1 < n {
			A.Set(i, i+1, 0.4)
		}
		B.Set(i, 0, 1/float64(i+1))
		C.Set(0, i, 0.5-float64(i%3)*0.25)
	}
	sys, err := New(A, B, C, mat.NewDense(1, 1, []float64{0.1}), 0)
	if err != nil {
		b.Fatal(err)
	}
	b2, c2 := mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil)
	b2.Set(0, 0, 0.5)
	c2.Set(0, n-1, 0.3)
	if err := sys.SetInternalDelay([]float64{0.2}, b2, c2, mat.NewDense(1, 1, []float64{0.2}), mat.NewDense(1, 1, []float64{0.1}), mat.NewDense(1, 1, []float64{0.25})); err != nil {
		b.Fatal(err)
	}
	benchDCGain(b, sys)
}
