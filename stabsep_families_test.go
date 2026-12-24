package controlsys

import (
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Ordinary random models of each kind split into parts whose responses add up
// to the model's: any refusal or wrong sum is an error.
func TestStabsepRandomFamilies(t *testing.T) {
	for _, n := range []int{2, 4, 8, 16} {
		for _, kind := range []string{"dense", "discrete", "descriptor", "singularE", "stiffE", "graded"} {
			rng := rand.New(rand.NewPCG(uint64(n), 7))
			for k := range 40 {
				m, p := 1+rng.IntN(2), 1+rng.IntN(2)
				rd := func(r, c int) *mat.Dense {
					d := make([]float64, r*c)
					for i := range d {
						d[i] = rng.NormFloat64()
					}
					return mat.NewDense(r, c, d)
				}
				A, dt := rd(n, n), 0.0
				A.Scale(1/math.Sqrt(float64(n)), A)
				B, C := rd(n, m), rd(p, n)
				if kind == "graded" {
					for i := range n {
						f := math.Pow(10, 6*rng.Float64()-3)
						for j := range n {
							A.Set(i, j, A.At(i, j)*f)
						}
					}
				}
				var E *mat.Dense
				switch kind {
				case "discrete":
					dt = 0.1
				case "descriptor":
					E = rd(n, n)
				case "singularE", "stiffE":
					E = rd(n, n)
					var svd mat.SVD
					svd.Factorize(E, mat.SVDFull)
					var u, v mat.Dense
					svd.UTo(&u)
					svd.VTo(&v)
					s := svd.Values(nil)
					s[n-1] = 0
					if kind == "stiffE" {
						s[n-1] = 1e-8
					}
					u.Mul(&u, mat.NewDiagDense(n, s))
					E.Mul(&u, v.T())
				}
				var sys *System
				var err error
				if E == nil {
					sys, err = New(A, B, C, rd(p, m), dt)
				} else {
					sys, err = NewDescriptor(A, B, C, rd(p, m), E, dt)
				}
				if err != nil {
					t.Fatal(err)
				}
				res, err := Stabsep(sys)
				if err != nil {
					t.Fatalf("%s n=%d model %d: %v", kind, n, k, err)
				}
				worst := 0.0
				for _, w := range []float64{1e-3, 0.03, 0.3, 1, 3} {
					s := complex(0, w)
					if dt > 0 {
						s = cmplx.Rect(1, w)
					}
					g, _ := sys.EvalFr(s)
					a, e1 := res.Stable.EvalFr(s)
					b, e2 := res.Unstable.EvalFr(s)
					if e1 != nil || e2 != nil {
						t.Fatalf("%s n=%d model %d: EvalFr: %v, %v", kind, n, k, e1, e2)
					}
					for i := range g {
						for j := range g[i] {
							worst = math.Max(worst, cmplx.Abs(g[i][j]-a[i][j]-b[i][j])/(1+cmplx.Abs(g[i][j])))
						}
					}
				}
				if !(worst <= 1e-6) {
					t.Errorf("%s n=%d model %d: parts off by %g", kind, n, k, worst)
				}
			}
		}
	}
}
