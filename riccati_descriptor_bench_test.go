package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func benchDescriptorE(n int) *mat.Dense {
	E := mat.NewDense(n, n, nil)
	for i := range n {
		E.Set(i, i, 1)
		for j := range n {
			E.Set(i, j, E.At(i, j)+0.05*float64((i*7+j*3)%5-2))
		}
	}
	return E
}

func benchRiccatiDescriptor(b *testing.B, continuous bool, n, m int) {
	A := benchStableA(n)
	if !continuous {
		A = benchDiscreteA(n)
	}
	B := benchB(n, m)
	Q := benchSymPD(n)
	R := eyeDense(m)
	opts := &RiccatiOpts{E: benchDescriptorE(n), Workspace: NewRiccatiWorkspace(n, m)}
	solve := Dare
	if continuous {
		solve = Care
	}
	b.ResetTimer()
	for range b.N {
		if _, err := solve(A, B, Q, R, opts); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkCareDescriptor_N10_M2(b *testing.B) { benchRiccatiDescriptor(b, true, 10, 2) }
func BenchmarkCareDescriptor_N50_M5(b *testing.B) { benchRiccatiDescriptor(b, true, 50, 5) }
func BenchmarkDareDescriptor_N10_M2(b *testing.B) { benchRiccatiDescriptor(b, false, 10, 2) }
func BenchmarkDareDescriptor_N50_M5(b *testing.B) { benchRiccatiDescriptor(b, false, 50, 5) }
