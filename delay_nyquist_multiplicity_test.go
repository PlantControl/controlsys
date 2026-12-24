package controlsys

import (
	"math"
	"math/cmplx"
	"testing"
)

func TestDelayNyquistReplicatedAxisRoot(t *testing.T) {
	for _, c := range []struct {
		p sisoDelayLoop
		w float64
	}{
		{sisoDelayLoop{a: -1, b1: 0.2, b2: -math.Sqrt(5), c1: 0.7, c2: 1, d11: 0.3, d12: 1, d21: 1, h: (math.Pi - math.Atan(2)) / 2}, 2},
		{sisoDelayLoop{a: -1.3, b1: 0.2, b2: 1.3 * 0.6, c1: 0.7, c2: 1, d11: 0.3, d12: 1, d21: 1, d22: 0.4, h: 0.7}, 0},
	} {
		p := c.p
		e := cmplx.Exp(complex(0, -c.w*p.h))
		if chi := (complex(-p.a, c.w))*(1-complex(p.d22, 0)*e) - complex(p.b2*p.c2, 0)*e; cmplx.Abs(chi) > 1e-14 {
			t.Fatalf("ω=%g: χ(jω) = %v", c.w, chi)
		}
		for _, r := range []int{1, 2, 6} {
			ks := make([]float64, r)
			for i := range ks {
				ks[i] = 1
			}
			sys := p.replicate(t, ks...)
			if got, err := sys.IsStable(); err != nil || got {
				t.Errorf("ω=%g r=%d: IsStable = %v, %v", c.w, r, got, err)
			}
			if got, _, err := HinfNorm(sys); err != nil || !math.IsInf(got, 1) {
				t.Errorf("ω=%g r=%d: HinfNorm = %g, %v", c.w, r, got, err)
			}
		}
	}
}

func TestDelayNyquistSixfoldNearAxisPerturbed(t *testing.T) {
	p0 := sisoDelayLoop{a: -0.4434243465876844, b1: 0.18119827899774696, b2: 0.7413873232125012,
		c1: -1.2555390938558657, c2: -1.4544758552057484, d11: 0.24405386530661488, d12: -0.7104932753569169,
		d21: 0.49674482991137303, d22: -0.30658129709177573, h: 1.865063162626451}
	unstable := 0
	for _, f := range []float64{1 - 1e-2, 1 + 1e-2} {
		p := p0
		p.b2 *= f
		oracle := p.rectRoots()
		if oracle > 0 {
			unstable++
		}
		sys := p.replicate(t, 1, 1, 1, 1, 1, 1)
		if got, err := delayRoots(sys); err != nil || got != 6*oracle {
			t.Errorf("b2·%g: %d RHP roots, %v; oracle 6·%d", f, got, err, oracle)
		}
		got, _, err := HinfNorm(sys)
		if err != nil || math.IsInf(got, 1) != (oracle > 0) {
			t.Errorf("b2·%g: HinfNorm = %g, %v; oracle %d RHP roots", f, got, err, oracle)
		}
	}
	if unstable != 1 {
		t.Fatalf("%d of 2 perturbations unstable; want one on each side", unstable)
	}
}

// rectRoots counts the roots of χ(s) = (s−a)(1−d22·e^{−sh}) − b2c2·e^{−sh}
// in Re s > 0 by the argument principle on the rectangle [0, R]×[−R, R],
// R past |s−a| <= |b2c2|/(1−|d22|) that holds them all, bisecting each
// boundary piece until arg χ moves by less than π/16 and log|χ| by less than
// 0.2.
func (p sisoDelayLoop) rectRoots() int {
	bc := complex(p.b2*p.c2, 0)
	h := complex(p.h, 0)
	chi := func(s complex128) complex128 {
		e := cmplx.Exp(-s * h)
		return (s-complex(p.a, 0))*(1-complex(p.d22, 0)*e) - bc*e
	}
	R := math.Abs(p.b2*p.c2)/(1-math.Abs(p.d22)) + math.Abs(p.a) + 1
	corners := []complex128{complex(0, -R), complex(R, -R), complex(R, R), complex(0, R), complex(0, -R)}
	turn := 0.0
	var walk func(a, b, fa, fb complex128, depth int)
	walk = func(a, b, fa, fb complex128, depth int) {
		d := math.Remainder(cmplx.Phase(fb)-cmplx.Phase(fa), 2*math.Pi)
		if math.Abs(d) < math.Pi/16 && math.Abs(math.Log(cmplx.Abs(fb)/cmplx.Abs(fa))) < 0.2 || depth > 60 {
			turn += d
			return
		}
		m := (a + b) / 2
		fm := chi(m)
		walk(a, m, fa, fm, depth+1)
		walk(m, b, fm, fb, depth+1)
	}
	for i := range len(corners) - 1 {
		a, b := corners[i], corners[i+1]
		n := int(cmplx.Abs(b-a)*p.h*16) + 16
		for k := range n {
			s0 := a + (b-a)*complex(float64(k)/float64(n), 0)
			s1 := a + (b-a)*complex(float64(k+1)/float64(n), 0)
			walk(s0, s1, chi(s0), chi(s1), 0)
		}
	}
	return int(math.Round(turn / (2 * math.Pi)))
}
