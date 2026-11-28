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

// benchClosedPencil is the continuous LFT sys closed at DC as a plain
// delay-free discrete descriptor E′ − A′ at z = 1 of order n + N, A′ =
// [A B2; C2 D22], E′ = blkdiag(0, I): the reference the internal-delay
// DCGain is timed against.
func benchClosedPencil(sys *System) *System {
	n, m, p := sys.Dims()
	L := sys.LFT
	N := len(L.Tau)
	q := n + N
	A, B, C, E := mat.NewDense(q, q, nil), mat.NewDense(q, m, nil), mat.NewDense(p, q, nil), mat.NewDense(q, q, nil)
	for i := range q {
		for j := range q {
			switch {
			case i < n && j < n:
				A.Set(i, j, sys.A.At(i, j))
			case i < n:
				A.Set(i, j, L.B2.At(i, j-n))
			case j < n:
				A.Set(i, j, L.C2.At(i-n, j))
			default:
				A.Set(i, j, L.D22.At(i-n, j-n))
			}
		}
		for j := range m {
			if i < n {
				B.Set(i, j, sys.B.At(i, j))
			} else {
				B.Set(i, j, L.D21.At(i-n, j))
			}
		}
		for k := range p {
			if i < n {
				C.Set(k, i, sys.C.At(k, i))
			} else {
				C.Set(k, i, L.D12.At(k, i-n))
			}
		}
		if i >= n {
			E.Set(i, i, 1)
		}
	}
	out, err := NewDescriptor(A, B, C, mat.DenseCopyOf(sys.D), E, 1)
	if err != nil {
		panic(err)
	}
	return out
}

func benchLFTMIMO(b *testing.B) *System {
	return internalDelayGateSystem(b, mat.NewDense(2, 3, []float64{0.4, -0.1, 0.2, 0, 0.3, -0.5}),
		mat.NewDense(2, 2, []float64{0.2, -0.3, 0.1, 0.4}), mat.NewDense(2, 2, []float64{0.1, 0.05, -0.2, 0.3}))
}

func BenchmarkDCGain_InternalDelayMIMO_N3_TwoDelays(b *testing.B) {
	benchDCGain(b, benchLFTMIMO(b))
}

func BenchmarkDCGain_ClosedPencilDescriptorMIMO_N5(b *testing.B) {
	benchDCGain(b, benchClosedPencil(benchLFTMIMO(b)))
}

func benchLFTNearSingular(b *testing.B) *System {
	sys, err := NewDescriptor(mat.NewDense(2, 2, []float64{-1, 1, 1, -(1 + 0x1p-52)}), mat.NewDense(2, 1, []float64{1, 0.5}),
		mat.NewDense(1, 2, []float64{1, 2}), mat.NewDense(1, 1, nil), mat.NewDense(2, 2, []float64{1, 0, 0, 2}), 0)
	if err != nil {
		b.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{0.05}, mat.NewDense(2, 1, []float64{0.3, -0.7}), mat.NewDense(1, 2, []float64{0x1p-50, 0}),
		mat.NewDense(1, 1, []float64{0.3}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil)); err != nil {
		b.Fatal(err)
	}
	return sys
}

func BenchmarkDCGain_InternalDelayDescriptor_NearSingular(b *testing.B) {
	benchDCGain(b, benchLFTNearSingular(b))
}

func BenchmarkDCGain_ClosedPencilDescriptor_NearSingular(b *testing.B) {
	benchDCGain(b, benchClosedPencil(benchLFTNearSingular(b)))
}

func benchLFTStable(b *testing.B) *System {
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
	return sys
}

func BenchmarkDCGain_InternalDelayStable_N12(b *testing.B) {
	benchDCGain(b, benchLFTStable(b))
}

func BenchmarkDCGain_ClosedPencilDescriptorStable_N13(b *testing.B) {
	benchDCGain(b, benchClosedPencil(benchLFTStable(b)))
}

func BenchmarkBandwidth_InternalDelayStable_N12(b *testing.B) {
	sys := benchLFTStable(b)
	b.ReportAllocs()
	for b.Loop() {
		if _, err := Bandwidth(sys, -3); err != nil {
			b.Fatal(err)
		}
	}
}
