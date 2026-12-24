package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// pidtuneHiddenModesPlant returns the discrete plant num/den with the
// uncontrollable modes appended to its realization, so the loop
// characteristic is that of num/den times ∏(z−mode); a mode with positive
// imaginary part adds its conjugate pair.
func pidtuneHiddenModesPlant(t *testing.T, num, den Poly, dt float64, modes []complex128) *System {
	t.Helper()
	g := pidtuneBackoffPlant(t, num, den, dt, 0)
	n0, _, _ := g.Dims()
	n := n0
	for _, m := range modes {
		n++
		if imag(m) > 0 {
			n++
		}
	}
	a, b, c := mat.NewDense(n, n, nil), mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil)
	for i := range n0 {
		for j := range n0 {
			a.Set(i, j, g.A.At(i, j))
		}
		b.Set(i, 0, g.B.At(i, 0))
		c.Set(0, i, g.C.At(0, i))
	}
	i := n0
	for _, m := range modes {
		a.Set(i, i, real(m))
		c.Set(0, i, 0.3)
		if imag(m) > 0 {
			a.Set(i, i+1, imag(m))
			a.Set(i+1, i, -imag(m))
			a.Set(i+1, i+1, real(m))
			c.Set(0, i+1, 0.3)
			i++
		}
		i++
	}
	p, err := New(a, b, c, mat.NewDense(1, 1, []float64{g.D.At(0, 0)}), dt)
	if err != nil {
		t.Fatal(err)
	}
	return p
}
