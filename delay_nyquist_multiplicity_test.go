package controlsys

import (
	"math"
	"math/cmplx"
	"testing"
)

// TestDelayNyquistReplicatedAxisRoot: χ = (s−a)(1−d22·e^{−sh}) − b2c2·e^{−sh}
// vanishes at s = 2j (a = −1, d22 = 0, b2c2 = −√5, h = (π − atan 2)/2) and
// at s = 0 (b2c2 = −a(1−d22)); every replica keeps that axis root and must
// be reported unstable, not resolved by the direct determinant.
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
			lft, err := newDelayLFT(sys)
			if err != nil {
				t.Fatal(err)
			}
			_, res, err := lft.stability()
			if err != nil || res.stable || !res.axisRoot || math.Abs(res.axisW-c.w) > 1e-2 {
				t.Errorf("ω=%g r=%d: stable %v, axis root %v at %g, %v", c.w, r, res.stable, res.axisRoot, res.axisW, err)
			}
			if got, _, err := HinfNorm(sys); err != nil || !math.IsInf(got, 1) {
				t.Errorf("ω=%g r=%d: HinfNorm = %g, %v", c.w, r, got, err)
			}
		}
	}
}

// TestDelayNyquistSixfoldNearAxisPerturbed: scaling b2 of the pcg3-1530
// loop by 1 ± 1e-2 moves its root pair at −7.4e-4 ± 1.19j to either side of
// the axis; the 6-fold replica must count six times the RHP roots of
// rectRoots, the unstable side included.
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
		e, err := newDelayLFT(sys)
		if err != nil {
			t.Fatal(err)
		}
		_, res, err := e.stability()
		if err != nil || res.axisRoot || res.roots != 6*oracle {
			t.Errorf("b2·%g: %d RHP roots, axis root %v, %v; oracle 6·%d", f, res.roots, res.axisRoot, err, oracle)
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
