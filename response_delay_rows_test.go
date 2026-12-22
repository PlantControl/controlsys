package controlsys

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestDelayRowsPreserveOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(123, 732))
	for _, rows := range []int{1, 2, 3, 4, 5, 6, 7, 9, 19, 21, 26} {
		for _, n := range []int{1, 5, 6, 8, 11, 19, 22, 26, 31} {
			for _, extra := range []int{0, 3} {
				stride := n + extra
				a := make([]float64, (rows-1)*stride+n)
				v := make([]float64, n)
				for i := range v {
					v[i] = rng.NormFloat64()
				}
				for i := range a {
					a[i] = math.NaN()
					if i%stride < n {
						a[i] = rng.NormFloat64()
					}
				}
				y := make([]float64, rows)
				delayRows(y, a, stride, v)
				for i, q := range y {
					want := 0.
					for k, z := range v {
						want += a[i*stride+k] * z
					}
					if math.Float64bits(q) != math.Float64bits(want) {
						t.Fatalf("%dx%d stride %d row %d: got %g want %g", rows, n, stride, i, q, want)
					}
				}
			}
		}
	}
}
