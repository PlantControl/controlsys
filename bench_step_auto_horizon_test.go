package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// benchAutoHorizonExidel110 is census row exidel/110: IsStable true while
// the zero-delay approximation grows, so the default horizon pays one
// IsStable and keeps the slowest-pole horizon.
func benchAutoHorizonExidel110(b *testing.B) *System {
	b.Helper()
	sys, err := New(
		mat.NewDense(2, 2, []float64{-0.62693460362223286, 2.6302545316929882, -1.0872940460014888, 0.65697572371037261}),
		mat.NewDense(2, 1, []float64{-0.24301215824403471, 1.0092594083583706}),
		mat.NewDense(1, 2, []float64{-0.19462373663045185, 0.71225909826146716}),
		mat.NewDense(1, 1, []float64{-1.251220421741881}), 0)
	if err != nil {
		b.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{1.3398131751811928},
		mat.NewDense(2, 1, []float64{-0.045738458508430599, -0.26900079654528319}),
		mat.NewDense(1, 2, []float64{-0.8044494332962443, -0.025966637135286283}),
		mat.NewDense(1, 1, []float64{-0.05027136723782355}),
		mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil)); err != nil {
		b.Fatal(err)
	}
	return sys
}

func BenchmarkStepAutoHorizonInternalDelayStable(b *testing.B) {
	sys := benchAutoHorizonExidel110(b)
	b.ReportAllocs()
	for b.Loop() {
		if _, err := Step(sys, 0); err != nil {
			b.Fatal(err)
		}
	}
}

// A stable full-rank-E descriptor: the default horizon pays Poles and the
// rank test of E and keeps the slowest-pole horizon.
func BenchmarkStepAutoHorizonDescriptorStable(b *testing.B) {
	sys, err := NewDescriptor(
		mat.NewDense(3, 3, []float64{-1, 0.5, 0, 0, -2, 1, 0, 0, -0.5}),
		mat.NewDense(3, 1, []float64{1, 0, 1}),
		mat.NewDense(1, 3, []float64{1, 1, 0}),
		mat.NewDense(1, 1, nil),
		mat.NewDense(3, 3, []float64{2, 1, 0, 0, 1, 0.5, 0.3, 0, 1}), 0)
	if err != nil {
		b.Fatal(err)
	}
	if stable, err := sys.IsStable(); err != nil || !stable {
		b.Fatalf("IsStable = %v, %v", stable, err)
	}
	x0 := mat.NewVecDense(3, []float64{1, -1, 0.5})
	b.Run("Step", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := Step(sys, 0); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Impulse", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := Impulse(sys, 0); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Initial", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := Initial(sys, x0, 0); err != nil {
				b.Fatal(err)
			}
		}
	})
}
