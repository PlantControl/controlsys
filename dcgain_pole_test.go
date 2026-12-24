package controlsys

import (
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Integer similarities of integrators, chained or not, beside stable modes:
// the first output reads every mode, with a positive residue, the second only
// the stable ones, whose gain is known.
func TestDCGainAtIntegrators(t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 12))
	for trial := range 2000 {
		dt := float64(trial % 2)
		q, r := 1+rng.IntN(3), rng.IntN(4)
		n := q + r
		A, b, c := mat.NewDense(n, n, nil), mat.NewDense(n, 1, nil), mat.NewDense(2, n, nil)
		want := 0.0
		for i := range n {
			b.Set(i, 0, float64(1+rng.IntN(5)))
			c.Set(0, i, float64(1+rng.IntN(5)))
			if i < q {
				if trial%4 < 2 && i+1 < q {
					A.Set(i, i+1, 1)
				}
				continue
			}
			pole := []float64{0.25, 0.5, 1, 2}[rng.IntN(4)]
			A.Set(i, i, -pole)
			c.Set(1, i, float64(1+rng.IntN(5)))
			want += b.At(i, 0) * c.At(1, i) / pole
		}
		T, Ti := eyeDense(n), eyeDense(n)
		for range 2 * n {
			i, j := rng.IntN(n), rng.IntN(n)
			if i == j {
				continue
			}
			f := float64(rng.IntN(3) - 1)
			for l := range n {
				T.Set(l, j, T.At(l, j)+f*T.At(l, i))
				Ti.Set(i, l, Ti.At(i, l)-f*Ti.At(j, l))
			}
		}
		var a, bt, ct mat.Dense
		a.Product(T, A, Ti)
		bt.Mul(T, b)
		ct.Mul(c, Ti)
		for i := range n {
			a.Set(i, i, a.At(i, i)+dt)
		}
		sys := mustNew(t, &a, &bt, &ct, mat.NewDense(2, 1, nil), dt)
		for name, s := range map[string]*System{"explicit": sys, "descriptor": poleDescriptorTwin(t, sys)} {
			g, err := s.DCGain()
			if err != nil {
				t.Fatalf("trial %d %s: %v", trial, name, err)
			}
			if !math.IsInf(g.At(0, 0), 1) || math.Abs(g.At(1, 0)-want) > 1e-9*(1+want) {
				t.Errorf("trial %d %s: gain [%g; %g], want [+Inf; %g]", trial, name, g.At(0, 0), g.At(1, 0), want)
			}
		}
	}
}

// A loop closed through a delay can have its pole at DC. The limits then
// depend on the slope of the delay there, not only on its DC value.
func TestDCGainDelayLoopPoleAtDC(t *testing.T) {
	for _, dt := range []float64{0, 1} {
		a := []float64{-1.25, 0.5, 0.75, -2}
		if dt > 0 {
			a = []float64{-0.25, 0.5, 0.75, -1}
		}
		sys := mustNew(t, mat.NewDense(2, 2, a), mat.NewDense(2, 1, []float64{1, 0.5}), mat.NewDense(2, 2, []float64{1, 2, 0, 1}), mat.NewDense(2, 1, []float64{0.5, 0}), dt)
		if err := sys.SetInternalDelay([]float64{1}, mat.NewDense(2, 1, []float64{-1.25, 0.75}), mat.NewDense(1, 2, []float64{0.5, 0}),
			mat.NewDense(2, 1, []float64{0.25, 0}), mat.NewDense(1, 1, []float64{0.25}), mat.NewDense(1, 1, []float64{1.5})); err != nil {
			t.Fatal(err)
		}
		g, err := sys.DCGain()
		if err != nil {
			t.Fatal(err)
		}
		// x = (sI − A − B₂·e·K·C₂)⁻¹(B + B₂·e·K·D₂₁) with K = (1 − 1.5e)⁻¹.
		at := func(h float64) (y1, y2 float64) {
			e := math.Exp(-h)
			if dt > 0 {
				e = 1 / (1 + h)
			}
			k := e / (1 - 1.5*e)
			m11, m12, m21, m22 := h+1.25+1.25*k*0.5, -0.5, -0.75-0.75*k*0.5, h+2.0
			b1, b2 := 1-1.25*k*0.25, 0.5+0.75*k*0.25
			det := m11*m22 - m12*m21
			x1, x2 := (m22*b1-m12*b2)/det, (m11*b2-m21*b1)/det
			w := k * (0.5*x1 + 0.25)
			return x1 + 2*x2 + 0.25*w + 0.5, x2
		}
		y1, y2 := at(1e-7)
		if y1 > -1e6 {
			t.Fatalf("reference has no pole at DC: %g", y1)
		}
		if !math.IsInf(g.At(0, 0), -1) {
			t.Errorf("dt %g: gain %g, response near DC %g", dt, g.At(0, 0), y1)
		}
		if math.Abs(g.At(1, 0)-y2) > 1e-5 {
			t.Errorf("dt %g: gain %g, response near DC %g", dt, g.At(1, 0), y2)
		}
		if ev, err := sys.EvalFr(complex(dt, 0)); err != nil || !cmplx.IsInf(ev[0][0]) {
			t.Errorf("dt %g: EvalFr %v, %v", dt, ev, err)
		}
	}
}
