package controlsys

import (
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Chains of integrators in mixed state coordinates: eig(A) leaves every pole
// at the rounding level of the origin.
func TestTransferFunctionAllPolesRoundedFromOrigin(t *testing.T) {
	cases := []struct {
		name    string
		a, b, c []float64
	}{
		{"double", []float64{1, 1, -1, -1}, []float64{1, 0}, []float64{1, 0}},
		{"double without zero", []float64{1, 1, -1, -1}, []float64{0, 1}, []float64{1, 0}},
		{"triple", []float64{1, -1, 0, 1, -1, 0, -1, -1, 0}, []float64{-1, 0, 1}, []float64{-1, 0, -1}},
		{"triple, second form", []float64{0, 1, -1, -1, 0, 0, -1, 0, 0}, []float64{-1, 0, 1}, []float64{-1, 0, -1}},
		{"triple with zeros", []float64{1, -1, 0, 1, -1, 0, 0, -1, 0}, []float64{-1, 0, 1}, []float64{1, -1, 1}},
	}
	for _, tc := range cases {
		n := len(tc.b)
		for _, dt := range []float64{0, 1} {
			for _, scale := range []float64{1, 1e-3, 1e3} {
				if dt > 0 && (scale != 1 || n > 2) {
					continue
				}
				chain, b := mat.NewDense(n, n, tc.a), mat.NewDense(n, 1, tc.b)
				c := mat.NewDense(1, n, tc.c)
				var markov []float64 // C·Aᵏ·B, so G = Σ markov[k]/s^(k+1).
				v := mat.DenseCopyOf(b)
				for range n {
					var h, next mat.Dense
					h.Mul(c, v)
					markov = append(markov, h.At(0, 0))
					next.Mul(chain, v)
					v = &next
				}
				a := mat.NewDense(n, n, nil)
				a.Scale(scale, chain)
				if dt > 0 {
					for i := range n {
						a.Set(i, i, a.At(i, i)+1)
					}
				}
				sys, err := New(a, b, c, mat.NewDense(1, 1, nil), dt)
				if err != nil {
					t.Fatal(err)
				}
				tf, err := sys.TransferFunction(nil)
				if err != nil {
					t.Errorf("%s dt=%g scale=%g: TransferFunction: %v", tc.name, dt, scale, err)
					continue
				}
				zpk, err := sys.ZPKModel(nil)
				if err != nil {
					t.Errorf("%s dt=%g scale=%g: ZPKModel: %v", tc.name, dt, scale, err)
					continue
				}
				for _, x := range []complex128{0.7 + 0.4i, 2i, -5 + 1i} {
					var want complex128
					for k := n - 1; k >= 0; k-- {
						want = (want + complex(markov[k], 0)) / x
					}
					want /= complex(scale, 0)
					s := x * complex(scale, 0)
					if dt > 0 {
						s++
					}
					g, err := tf.TF.Eval(s)
					if err != nil {
						t.Fatal(err)
					}
					z, err := zpk.ZPK.Eval(s)
					if err != nil {
						t.Fatal(err)
					}
					for _, got := range []complex128{g[0][0], z[0][0]} {
						if cmplx.Abs(got-want) > 1e-7*cmplx.Abs(want) {
							t.Errorf("%s dt=%g scale=%g: G(%v) = %v, want %v", tc.name, dt, scale, s, got, want)
						}
					}
				}
			}
		}
	}
}

// The output sees only an undriven state, so the channel is exactly D while
// its sampled response carries rounding from the driven one.
func TestTransferFunctionChannelWithoutPathIsFeedthrough(t *testing.T) {
	for _, dt := range []float64{0, 1} {
		for _, d := range []float64{0, 3} {
			sys, err := New(mat.NewDense(2, 2, []float64{dt, 0, -1, -1}), mat.NewDense(2, 1, []float64{0, -1}),
				mat.NewDense(2, 2, []float64{-1, 0, 0, 1}), mat.NewDense(2, 1, []float64{d, 0}), dt)
			if err != nil {
				t.Fatal(err)
			}
			tf, err := sys.TransferFunction(nil)
			if err != nil {
				t.Errorf("dt=%g D=%g: TransferFunction: %v", dt, d, err)
				continue
			}
			if _, err := sys.ZPKModel(nil); err != nil {
				t.Errorf("dt=%g D=%g: ZPKModel: %v", dt, d, err)
			}
			g, err := tf.TF.Eval(0.5 + 2i)
			if err != nil {
				t.Fatal(err)
			}
			if want := -1 / (1.5 + 2i); g[0][0] != complex(d, 0) || cmplx.Abs(g[1][0]-want) > 1e-12 {
				t.Errorf("dt=%g D=%g: G = %v, want %v and %v", dt, d, g, d, want)
			}
		}
	}
}
