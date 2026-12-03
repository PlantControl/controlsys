package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func BenchmarkZZExplicitQ7(b *testing.B) {
	for _, dt := range []float64{1, 0} {
		sys := benchSys(b, 7, 2, 2)
		sys.Dt = dt
		// dense non-Hessenberg A so the explicit path solves a full pencil like the closed one
		sys.A.Set(6, 0, 0.2)
		sys.A.Set(5, 1, -0.1)
		omega := logspace(-2, 2, 100)
		name := "disc"
		if dt == 0 {
			name = "cont"
		}
		b.Run(name, func(b *testing.B) {
			for b.Loop() {
				if _, err := sys.FreqResponse(omega); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkZZLFTCont(b *testing.B) {
	sys := benchSys(b, 5, 2, 2)
	B2 := mat.NewDense(5, 2, []float64{0.5, 0, 0, 0.3, 0.1, 0, 0, 0.2, 0, 0.1})
	C2 := mat.NewDense(2, 5, []float64{0.2, 0.4, 0, 0, 0, 0, 0, 0.3, 0.1, 0})
	if err := sys.SetInternalDelay([]float64{3, 5}, B2, C2, mat.NewDense(2, 2, nil), mat.NewDense(2, 2, nil), mat.NewDense(2, 2, nil)); err != nil {
		b.Fatal(err)
	}
	omega := logspace(-2, 2, 100)
	for b.Loop() {
		if _, err := sys.FreqResponse(omega); err != nil {
			b.Fatal(err)
		}
	}
}
