package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func benchDescriptor(b *testing.B, a, e, bm, c, d *mat.Dense, dt float64) *System {
	b.Helper()
	sys, err := NewDescriptor(a, bm, c, d, e, dt)
	if err != nil {
		b.Fatal(err)
	}
	return sys
}

func benchDescriptorDCGain(b *testing.B, sys *System) {
	b.Helper()
	if _, err := sys.DCGain(); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		_, _ = sys.DCGain()
	}
}

// BenchmarkDCGain_DescriptorIntegrating is an integrating descriptor: a
// zero column of A, the stored pencil and its explicit fold singular at DC.
func BenchmarkDCGain_DescriptorIntegrating(b *testing.B) {
	sys := benchDescriptor(b,
		mat.NewDense(4, 4, []float64{0, 1.25, -0.5, 0.75, 0, -2.5, 0.375, -1, 0, 0.625, -3.25, 0.5, 0, -0.25, 1.125, -1.75}),
		mat.NewDense(4, 4, []float64{1.5, 0.25, -0.125, 0, -0.5, 2, 0.375, 0.25, 0.125, -0.75, 1.25, 0.5, 0, 0.5, -0.25, 1.75}),
		mat.NewDense(4, 1, []float64{1, -0.5, 0.25, 0.75}),
		mat.NewDense(2, 4, []float64{0.5, 1, -0.25, 0.125, -1, 0.25, 0.75, 0.5}),
		mat.NewDense(2, 1, []float64{0, 0.125}), 0)
	benchDescriptorDCGain(b, sys)
}

// BenchmarkDCGain_DescriptorSingularFold is a dense descriptor whose stored
// pencil and explicit fold are both exactly singular at DC with no zero
// line (xs/1 of the 2WUKGC census).
func BenchmarkDCGain_DescriptorSingularFold(b *testing.B) {
	sys := benchDescriptor(b,
		mat.NewDense(2, 2, []float64{-3.36328125, -1.681640625, -2.337890625, -1.1689453125}),
		mat.NewDense(2, 2, []float64{1.0146484375, 0.6259765625, -1.125, 0.3671875}),
		mat.NewDense(2, 1, []float64{-2.57421875, -3.82421875}),
		mat.NewDense(2, 2, []float64{-2.9482421875, -2.869140625, 0.9912109375, -0.4970703125}),
		mat.NewDense(2, 1, []float64{1.1474609375, 2.4296875}), 0)
	benchDescriptorDCGain(b, sys)
}

// BenchmarkDCGain_DescriptorSingularFoldRegular is xsd/170: the stored
// pencil is exactly singular at z = 1 and the explicit fold is not.
func BenchmarkDCGain_DescriptorSingularFoldRegular(b *testing.B) {
	sys := benchDescriptor(b,
		mat.NewDense(2, 2, []float64{0.60546875, -4.6630859375, 1.8828125, -8.1875}),
		mat.NewDense(2, 2, []float64{1.6396484375, -2.45703125, 3.951171875, -3.775390625}),
		mat.NewDense(2, 1, []float64{-2.521484375, 1.3857421875}),
		mat.NewDense(1, 2, []float64{2.009765625, 3.4150390625}),
		mat.NewDense(1, 1, []float64{2.93359375}), 1)
	benchDescriptorDCGain(b, sys)
}

// BenchmarkFreqResponse_DescriptorWithDC sweeps a regular descriptor on a
// grid that holds DC.
func BenchmarkFreqResponse_DescriptorWithDC(b *testing.B) {
	sys := benchDescriptor(b,
		mat.NewDense(3, 3, []float64{0.0625, 3.5625, -1.375, -1, -2.40625, -3.5625, -2.34375, 1.5625, -2.0625}),
		mat.NewDense(3, 3, []float64{2.03125, 0.03125, -2.8125, 1.53125, -1.0625, 1.15625, 0.09375, -1.15625, -3.8125}),
		mat.NewDense(3, 1, []float64{-0.28125, 0.8125, -1.28125}),
		mat.NewDense(1, 3, []float64{1.4375, -2.875, -0.34375}),
		mat.NewDense(1, 1, []float64{-1.6875}), 0)
	omega := append([]float64{0}, logspace(-2, 2, 49)...)
	b.ReportAllocs()
	for b.Loop() {
		if _, err := sys.FreqResponse(omega); err != nil {
			b.Fatal(err)
		}
	}
}
