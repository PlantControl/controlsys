package controlsys

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// benchFRPair is a random stable non-symmetric n-state model as a
// descriptor (E = I + 0.3·R, R random) and as the explicit model with the
// same A, B, C, D.
func benchFRPair(b *testing.B, n int) (desc, expl *System) {
	b.Helper()
	rng := rand.New(rand.NewPCG(uint64(n), 0x7a1))
	a, e := mat.NewDense(n, n, nil), mat.NewDense(n, n, nil)
	for i := range n {
		for j := range n {
			a.Set(i, j, rng.NormFloat64())
			e.Set(i, j, 0.3*rng.NormFloat64())
		}
		a.Set(i, i, a.At(i, i)-float64(n))
		e.Set(i, i, e.At(i, i)+1)
	}
	bm, c := mat.NewDense(n, 2, nil), mat.NewDense(2, n, nil)
	for i := range n {
		for j := range 2 {
			bm.Set(i, j, rng.NormFloat64())
			c.Set(j, i, rng.NormFloat64())
		}
	}
	d := mat.NewDense(2, 2, []float64{0.1, 0, 0, -0.2})
	desc = benchDescriptor(b, a, e, bm, c, d, 0)
	expl, err := New(a, bm, c, d, 0)
	if err != nil {
		b.Fatal(err)
	}
	return desc, expl
}

func benchFRSweep(b *testing.B, sys *System, omega []float64) {
	b.Helper()
	if _, err := sys.FreqResponse(omega); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		_, _ = sys.FreqResponse(omega)
	}
}

// BenchmarkFreqResponse_DescriptorSweep sweeps a delay-free descriptor
// model over 50 points without DC; BenchmarkFreqResponse_ExplicitSweep the
// explicit model of the same A, B, C, D at matched n.
func BenchmarkFreqResponse_DescriptorSweep(b *testing.B) {
	omega := logspace(-2, 3, 50)
	for _, n := range []int{3, 7, 15} {
		desc, _ := benchFRPair(b, n)
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) { benchFRSweep(b, desc, omega) })
	}
}

func BenchmarkFreqResponse_ExplicitSweep(b *testing.B) {
	omega := logspace(-2, 3, 50)
	for _, n := range []int{3, 7, 15} {
		_, expl := benchFRPair(b, n)
		b.Run(fmt.Sprintf("n=%d", n), func(b *testing.B) { benchFRSweep(b, expl, omega) })
	}
}

// BenchmarkEvalFr_Descriptor evaluates one point of a descriptor model.
func BenchmarkEvalFr_Descriptor(b *testing.B) {
	desc, _ := benchFRPair(b, 7)
	b.ReportAllocs()
	for b.Loop() {
		_, _ = desc.EvalFr(complex(0, 2))
	}
}

// BenchmarkFreqResponse_DescriptorStiff sweeps a stiff 2-state descriptor
// (E singular within about 1e-5) up to ω = 1e16, where the double
// certificate leaves points to the double-double retry.
func BenchmarkFreqResponse_DescriptorStiff(b *testing.B) {
	sys := benchDescriptor(b,
		mat.NewDense(2, 2, []float64{-0.6348346852582218, -1.2016668466127454, -0.7183844723455061, -0.9334027232281815}),
		mat.NewDense(2, 2, []float64{1.023407239122519, -0.9804978682116244, 0.34853316582744165, -0.33391988353322816}),
		mat.NewDense(2, 1, []float64{-1.1147267297405639, 0.4338350831786389}),
		mat.NewDense(1, 2, []float64{1.2573603394775006, 0.04459897175143493}),
		mat.NewDense(1, 1, []float64{-1.5935168955088113}), 0)
	benchFRSweep(b, sys, logspace(10, 16, 25))
}
