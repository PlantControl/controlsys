package controlsys

import (
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// TestDelayNyquistDetMultipleAxisPole: with two or more delay channels the
// det(I − H22Δ) certifier had only the Taylor model of H22, whose reach next
// to a double or triple pole of H22 at the origin falls below the bisection
// tolerance, so IsStable and HinfNorm returned ErrDelayUnsupported at the
// indentation ω ≈ 1e-7. Verdicts are pinned against the rectangle
// argument-principle oracle on χ, the H∞ norm against the SISO parts.
func TestDelayNyquistDetMultipleAxisPole(t *testing.T) {
	s2 := quasiLoop{num: []float64{1, 0.5}, den: []float64{1, 0, 0}, tau: 0.1}
	s3 := quasiLoop{num: []float64{0.2, 0.3, 0.05}, den: []float64{1, 0, 0, 0}, tau: 0.05}
	fast := quasiLoop{num: []float64{0.99517, 1.45104}, den: []float64{1, 0, 0}, tau: 0.0047}
	hot := quasiLoop{num: []float64{30, 15}, den: []float64{1, 0, 0}, tau: 0.1}
	for _, c := range []struct {
		name string
		a, b quasiLoop
	}{
		{"s2+s3", s2, s3},
		{"s2+fast", s2, fast},
		{"s3+s3", s3, s3},
		{"s2+hot", s2, hot},
	} {
		t.Run(c.name, func(t *testing.T) {
			want := oracleRHPRoots(t, func(s complex128) complex128 { return c.a.chi(s) * c.b.chi(s) }, 200, c.a.den, c.a.num, c.b.den, c.b.num)
			ca, err := Feedback(c.a.system(t), nil, -1)
			if err != nil {
				t.Fatal(err)
			}
			cb, err := Feedback(c.b.system(t), nil, -1)
			if err != nil {
				t.Fatal(err)
			}
			sys, err := Append(ca, cb)
			if err != nil {
				t.Fatal(err)
			}
			if len(sys.LFT.Tau) != 2 {
				t.Fatalf("%d delay channels, want 2", len(sys.LFT.Tau))
			}
			stable, err := sys.IsStable()
			if err != nil || stable != (want == 0) {
				t.Fatalf("IsStable = %v, %v; oracle %d RHP roots", stable, err, want)
			}
			got, _, err := HinfNorm(sys)
			if want != 0 {
				if err != nil || !math.IsInf(got, 1) {
					t.Fatalf("HinfNorm = %g, %v; unstable", got, err)
				}
				return
			}
			na, _, errA := HinfNorm(ca)
			nb, _, errB := HinfNorm(cb)
			if errA != nil || errB != nil {
				t.Fatalf("SISO HinfNorm: %v, %v", errA, errB)
			}
			if ref := max(na, nb); err != nil || math.Abs(got-ref) > 1e-6*ref {
				t.Fatalf("HinfNorm = %g, %v; SISO parts %g, %g", got, err, na, nb)
			}
		})
	}
}

// TestDelayNyquistDetCoupledDoubleIntegrator: P = (s+0.5)/s² under
// K = k1·e^{−sτ1} + k2·e^{−sτ2} couples both delay channels through the
// double integrator, χ = s² + (s+0.5)(k1·e^{−sτ1} + k2·e^{−sτ2}). The H∞
// norm is checked against a dense sweep of the exact response.
func TestDelayNyquistDetCoupledDoubleIntegrator(t *testing.T) {
	const tau1, tau2 = 0.1, 0.25
	for _, c := range []struct{ k1, k2 float64 }{{0.6, 0.4}, {0.3, 0.9}, {8, 6}, {-0.2, 0.7}} {
		kAt := func(s complex128) complex128 {
			return complex(c.k1, 0)*cmplx.Exp(-s*tau1) + complex(c.k2, 0)*cmplx.Exp(-s*tau2)
		}
		want := oracleRHPRoots(t, func(s complex128) complex128 { return s*s + (s+0.5)*kAt(s) }, 200, []float64{1, 0, 0}, []float64{1, 0.5})
		gain := func(k, tau float64) *System {
			g, err := NewGain(mat.NewDense(1, 1, []float64{k}), 0)
			if err != nil {
				t.Fatal(err)
			}
			if err := g.SetInputDelay([]float64{tau}); err != nil {
				t.Fatal(err)
			}
			return g
		}
		k, err := Parallel(gain(c.k1, tau1), gain(c.k2, tau2))
		if err != nil {
			t.Fatal(err)
		}
		cl, err := Feedback(makePlant(t, []float64{1, 0.5}, []float64{1, 0, 0}), k, -1)
		if err != nil {
			t.Fatal(err)
		}
		if cl.LFT == nil || len(cl.LFT.Tau) < 2 {
			t.Fatalf("k=%g,%g: want ≥2 delay channels", c.k1, c.k2)
		}
		stable, err := cl.IsStable()
		if err != nil || stable != (want == 0) {
			t.Fatalf("k=%g,%g: IsStable = %v, %v; oracle %d RHP roots", c.k1, c.k2, stable, err, want)
		}
		got, _, err := HinfNorm(cl)
		if want != 0 {
			if err != nil || !math.IsInf(got, 1) {
				t.Fatalf("k=%g,%g: HinfNorm = %g, %v; unstable", c.k1, c.k2, got, err)
			}
			continue
		}
		ref := 0.0
		for i := range 200001 {
			s := complex(0, 1e-3*math.Pow(1e7, float64(i)/200000))
			pv := (s + 0.5) / (s * s)
			ref = max(ref, cmplx.Abs(pv/(1+pv*kAt(s))))
		}
		if err != nil || got < ref*(1-1e-9) || got > ref*(1+1e-4) {
			t.Fatalf("k=%g,%g: HinfNorm = %g, %v; sweep %g", c.k1, c.k2, got, err, ref)
		}
	}
}

// TestDelayNyquistDetSplitDelayDoubleIntegrator: a double-integrator loop
// with its delay split between input and output closes into two delay
// channels; IsStable and HinfNorm errored at the indentation ω ≈ 1e-7
// (BRT7G3). Verdicts are pinned against the argument-principle oracle on χ,
// the H∞ norm of L/(1+L) against a dense sweep.
func TestDelayNyquistDetSplitDelayDoubleIntegrator(t *testing.T) {
	for _, c := range []struct {
		num, den []float64
		in, out  float64
	}{
		{[]float64{1, 0.5}, []float64{1, 0, 0}, 0.05, 0.05},
		{[]float64{1, 0.5}, []float64{1, 0, 0}, 0.02, 0.13},
		{[]float64{0.3, 0.1}, []float64{1, 0, 0}, 0.4, 0.3},
		{[]float64{4, 2}, []float64{1, 0, 0}, 0.1, 0.2},
		{[]float64{2.19702}, []float64{1, 0.39245, 0, 0}, 0.00813, 0.00813},
		{[]float64{0.05}, []float64{1, 0.39245, 0, 0}, 0.3, 0.1},
	} {
		q := quasiLoop{num: c.num, den: c.den}
		sys := q.system(t)
		if err := sys.SetInputDelay([]float64{c.in}); err != nil {
			t.Fatal(err)
		}
		if err := sys.SetOutputDelay([]float64{c.out}); err != nil {
			t.Fatal(err)
		}
		cl, err := Feedback(sys, nil, -1)
		if err != nil {
			t.Fatal(err)
		}
		if cl.LFT == nil || len(cl.LFT.Tau) != 2 {
			t.Fatalf("%v/%v: want 2 delay channels", c.num, c.den)
		}
		q.tau = c.in + c.out
		want := oracleRHPRoots(t, q.chi, 200, q.den, q.num)
		stable, err := cl.IsStable()
		if err != nil || stable != (want == 0) {
			t.Fatalf("%v/%v τ=%g+%g: IsStable = %v, %v; oracle %d RHP roots", c.num, c.den, c.in, c.out, stable, err, want)
		}
		got, _, err := HinfNorm(cl)
		if want != 0 {
			if err != nil || !math.IsInf(got, 1) {
				t.Fatalf("%v/%v: HinfNorm = %g, %v; unstable", c.num, c.den, got, err)
			}
			continue
		}
		ref := 0.0
		for i := range 200001 {
			l := q.L(1e-3 * math.Pow(1e7, float64(i)/200000))
			ref = max(ref, cmplx.Abs(l/(1+l)))
		}
		if err != nil || got < ref*(1-1e-9) || got > ref*(1+1e-4) {
			t.Fatalf("%v/%v τ=%g+%g: HinfNorm = %g, %v; sweep %g", c.num, c.den, c.in, c.out, got, err, ref)
		}
	}
}
