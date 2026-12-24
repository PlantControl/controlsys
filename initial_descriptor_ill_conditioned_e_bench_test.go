package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// illConditionedEBenchModel is largeX0StiffDescriptor (cond(E) 7.7e7):
// routed at foldAccurateECond, and its σ_min(E) is far above the MATLAB
// rank tolerance. The stepFoldLossCases fixtures sit within 1.5x of that
// tolerance, so their rank decision flips with the BLAS backend.
func illConditionedEBenchModel(tb testing.TB) (*System, *mat.VecDense) {
	return largeX0StiffDescriptor(tb)
}

func BenchmarkInitialIllConditionedE(b *testing.B) {
	sys, x0 := illConditionedEBenchModel(b)
	b.ReportAllocs()
	for b.Loop() {
		if _, err := Initial(sys, x0, 5); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkLsimInitialStateIllConditionedE(b *testing.B) {
	sys, x0 := illConditionedEBenchModel(b)
	t := makeTimeVector(501, 0.01)
	u := mat.NewDense(len(t), 1, nil)
	for k := range t {
		u.Set(k, 0, 1)
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := Lsim(sys, u, t, x0); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkC2DInputDelayIllConditionedE(b *testing.B) {
	sys, _ := illConditionedEBenchModel(b)
	sys.InputDelay = []float64{0.2}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := sys.C2D(0.1, C2DOptions{}); err != nil {
			b.Fatal(err)
		}
	}
}
