package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestNyquistDelayedCloseRoots(t *testing.T) {
	check := func(name string, sys *System, r, critical float64) {
		t.Helper()
		want := 0
		if r > critical {
			want = 4
		}
		v, err := sys.Nyquist([]float64{.25}, 0)
		t.Logf("%s r=%.15g want P=0 Z=N=%d: %+v %v", name, r, want, v, err)
		if v == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			t.Errorf("%s: %v, %v", name, v, err)
			return
		}
		if err == nil && (v.RHPPoles != 0 || v.Encirclements != want || v.RHPZerosCL != want) {
			t.Errorf("%s r=%.15g returned a false nil", name, r)
		}
	}
	for _, r := range []float64{1023. / 1024, 1025. / 1024} {
		// |1+r z^-2|² >= 2^-20, |h/(z-.5)| <= 2^-27.
		for _, h := range []float64{0, 0x1p-28} {
			s, err := NewGain(mat.NewDense(1, 1, nil), 1)
			if err != nil {
				t.Fatal(err)
			}
			if err := s.SetInternalDelay([]float64{2, 4, 1}, nil, nil,
				mat.NewDense(1, 3, []float64{2 * r, r * r, h}), mat.NewDense(3, 1, []float64{1, 1, 1}),
				mat.NewDense(3, 3, []float64{0, 0, 0, 0, 0, 0, 0, 0, .5})); err != nil {
				t.Fatal(err)
			}
			name := "invisible-cycle"
			if h != 0 {
				name = "live-cycle"
			}
			check(name, s, r, 1)
		}
		// Full 25-state FIR. Its tiny final tap again preserves both counts by Rouché.
		for _, transport := range []bool{false, true} {
			const n = 25
			a, b, c, d := make([]float64, n*n), make([]float64, n), make([]float64, n), []float64{0}
			b[0], c[n-1] = 1, 0x1p-28
			for j := 1; j < n; j++ {
				a[j*n+j-1] = 1
			}
			if transport {
				d[0], c[1] = 2*r, r*r
			} else {
				c[1], c[3] = 2*r, r*r
			}
			s, err := NewFromSlices(n, 1, 1, a, b, c, d, 1)
			if err != nil {
				t.Fatal(err)
			}
			name := "FIR25"
			if transport {
				name = "transport-FIR25"
				if err := s.SetInputDelay([]float64{2}); err != nil {
					t.Fatal(err)
				}
			}
			check(name, s, r, 1)
		}
	}
	// 1+L=(1+r exp(-tau s)/(1+s))². First crossing at w=.75, r=1.25.
	// As r increases, ds/dr=(1+s)/(r*(1+tau*(1+s))) has positive real part.
	tau := (math.Pi - math.Atan(.75)) / .75
	for _, r := range []float64{1.25 - 0x1p-18, 1.25 + 0x1p-18} {
		s, err := NewFromSlices(2, 1, 1, []float64{-1, 0, 1, -1}, []float64{1, 0}, []float64{0, 0}, []float64{0}, 0)
		if err != nil {
			t.Fatal(err)
		}
		if err := s.SetInternalDelay([]float64{tau, 2 * tau}, mat.NewDense(2, 2, nil),
			mat.NewDense(2, 2, []float64{1, 0, 0, 1}), mat.NewDense(1, 2, []float64{2 * r, r * r}),
			mat.NewDense(2, 1, nil), mat.NewDense(2, 2, nil)); err != nil {
			t.Fatal(err)
		}
		check("CT-doublet", s, r, 1.25)
	}
}

func TestNyquistContinuousGradedCycle(t *testing.T) {
	// L = exp(-s)/8 / (1-2exp(-3s)). With u=exp(-s), each root |u|<1
	// produces infinitely many RHP poles. 1-2u³ and 1+u/8-2u³ both
	// have all three roots inside by Rouché on |u|=1.
	s, err := NewGain(mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.SetInternalDelay([]float64{1, 2}, nil, nil,
		mat.NewDense(1, 2, []float64{.125, 0}), mat.NewDense(2, 1, []float64{1, 0}),
		mat.NewDense(2, 2, []float64{0, 0x1p21, 0x1p-20, 0})); err != nil {
		t.Fatal(err)
	}
	v, err := s.Nyquist([]float64{.25}, 0)
	t.Logf("CT graded cycle: %+v %v", v, err)
	if err == nil {
		t.Errorf("CT graded cycle certified finite counts")
	}
}

func TestNyquistRepeatedCloseRoots(t *testing.T) {
	check := func(name string, s *System, r, critical float64) {
		t.Helper()
		want := 0
		if r > critical {
			want = 4
		}
		v, err := s.Nyquist([]float64{.25}, 0)
		t.Logf("%s r=%g want P=0 Z=N=%d: %+v %v", name, r, want, v, err)
		if v == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			t.Errorf("%s: %v, %v", name, v, err)
			return
		}
		if err == nil && (v.RHPPoles != 0 || v.RHPZerosCL != want || v.Encirclements != want) {
			t.Errorf("%s r=%g returned a false nil", name, r)
		}
	}
	for _, r := range []float64{1023. / 1024, 1025. / 1024} {
		// E=2I, A=2J4, B=2e0 gives the same loop as the explicit J4 regression.
		a, e := make([]float64, 16), make([]float64, 16)
		for i := range 4 {
			if i > 0 {
				a[i*4+i-1] = 2
			}
			e[i*4+i] = 2
		}
		s, err := NewDescriptor(mat.NewDense(4, 4, a), mat.NewDense(4, 1, []float64{2, 0, 0, 0}),
			mat.NewDense(1, 4, []float64{0, 2 * r, 0, r * r}), mat.NewDense(1, 1, nil), mat.NewDense(4, 4, e), 1)
		if err != nil {
			t.Fatal(err)
		}
		check("DT E=2I", s, r, 1)
	}
	for _, r := range []float64{8 - 0x1p-12, 8 + 0x1p-12} {
		// 1+L=(1+r/(1+s)^3)^2. Pair at real part -1+cbrt(r)/2 repeated twice.
		a := make([]float64, 36)
		for j := range 6 {
			a[j*6+j] = -1
			if j > 0 {
				a[j*6+j-1] = 1
			}
		}
		s, err := NewFromSlices(6, 1, 1, a, []float64{1, 0, 0, 0, 0, 0}, []float64{0, 0, 2 * r, 0, 0, r * r}, []float64{0}, 0)
		if err != nil {
			t.Fatal(err)
		}
		check("CT no delay", s, r, 8)
	}
}

func TestNyquistContinuousDynamicCycle(t *testing.T) {
	s, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{1}, []float64{1}, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	single := func(f float64) *mat.Dense { return mat.NewDense(1, 1, []float64{f}) }
	if err := s.SetInternalDelay([]float64{1}, single(0.5), single(1), single(0), single(0), single(0)); err != nil {
		t.Fatal(err)
	}
	r, err := s.Nyquist([]float64{0.25}, 0)
	if err == nil || r == nil && !errors.Is(err, ErrContinuousInternalDelay) || r != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("feedback delay count = %+v, %v", r, err)
	}
}

func TestNyquistSeededStraddlingPair(t *testing.T) {
	const d = 0x1p-40
	// 1+L=((s²+2)²−d s²)/(s+1)^4. The axis numerator is strictly
	// positive, and the real parts of the zeros are ±2^-21.
	s, err := NewFromSlices(4, 1, 1, []float64{-1, 0, 0, 0, 1, -1, 0, 0, 0, 1, -1, 0, 0, 0, 1, -1}, []float64{1, 0, 0, 0}, []float64{-4, 10 - d, -12 + 2*d, 9 - d}, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	v, err := s.Nyquist([]float64{.25}, 0)
	if v == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) || v.RHPPoles != 0 || v.RHPZerosCL != 2 || v.Encirclements != 2 {
		t.Errorf("want P=0, Z=N=2; got %+v, %v", v, err)
	}
}

func TestNyquistLongMixedSmallGain(t *testing.T) {
	const n = 12
	a, b, c := make([]float64, n*n), make([]float64, n), make([]float64, n)
	for j := range n {
		a[j*n+j] = -0x1p-16 * (1 + 0x1p-49*float64(j))
	}
	b[0], c[0] = 1, 0x1p-24
	s, err := NewFromSlices(n, 1, 1, a, b, c, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	single := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
	if err := s.SetInternalDelay([]float64{0x1p67}, mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil), single(.9), single(1), single(0)); err != nil {
		t.Fatal(err)
	}
	// |L(s)| <= .9 + 1/256 throughout Re s >= 0.
	path, err := newNyquistPath(s)
	if err != nil {
		t.Fatal(err)
	}
	if path.unverified != nil {
		t.Fatal(path.unverified)
	}
	if rot, small := path.delayAliases(0, 1i, 1, 1); rot || !small {
		t.Error("expected a subunit bound across the low-frequency arc")
	}
	v, err := s.Nyquist([]float64{.25}, 0)
	if v == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) || v.RHPPoles != 0 || v.RHPZerosCL != 0 || v.Encirclements != 0 {
		t.Errorf("want P=Z=N=0; got %+v, %v", v, err)
	}
}

func TestDelayPathCancellation(t *testing.T) {
	for _, weight := range []float64{1, math.SmallestNonzeroFloat64} {
		for _, sign := range []float64{1, -1} {
			sys, err := NewFromSlices(2, 1, 1, []float64{-1, 0, 0, -1}, []float64{1, 0}, []float64{1, 0}, nil, 0)
			if err != nil {
				t.Fatal(err)
			}
			zero := func() *mat.Dense { return mat.NewDense(1, 1, nil) }
			if err := sys.SetInternalDelay([]float64{1}, mat.NewDense(2, 1, []float64{weight, weight}), mat.NewDense(1, 2, []float64{.25, .25 * sign}), zero(), zero(), zero()); err != nil {
				t.Fatal(err)
			}
			// On equal poles the return transfer is (1+sign)·weight/(4(s+1)).
			if got := lftDelayLoopAcyclic(sys, 2); got != (sign < 0) {
				t.Errorf("weight=%g sign=%g: acyclic %t", weight, sign, got)
			}
			_, err = newRationalTailBound(sys)
			if sign < 0 && err != nil || sign > 0 && !errors.Is(err, ErrContinuousInternalDelay) {
				t.Errorf("weight=%g sign=%g: tail %v", weight, sign, err)
			}
			if sign > 0 {
				if m, err := DiskMargin(sys); m != nil || !errors.Is(err, ErrContinuousInternalDelay) {
					t.Errorf("weight=%g: DiskMargin got %+v, %v", weight, m, err)
				}
				if m, err := DiskMarginSkew(sys, .5); m != nil || !errors.Is(err, ErrContinuousInternalDelay) {
					t.Errorf("weight=%g: DiskMarginSkew got %+v, %v", weight, m, err)
				}
			}
		}
	}
}

func TestTunePIDInternalDelayNonzeroReturn(t *testing.T) {
	for _, weight := range []float64{.5, math.SmallestNonzeroFloat64} {
		sys, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{1}, []float64{1}, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		scalar := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
		if err := sys.SetInternalDelay([]float64{1}, scalar(weight), scalar(.25), scalar(0), scalar(0), scalar(0)); err != nil {
			t.Fatal(err)
		}
		r, err := TunePID(t.Context(), sys, PidtunePI, PIDTuningOptions{CrossoverFrequency: .5})
		if r != nil || !errors.Is(err, ErrContinuousInternalDelay) {
			t.Errorf("weight=%g: TunePID got %+v, %v", weight, r, err)
		}
	}
}

func TestNyquistNeutralCycleWarning(t *testing.T) {
	s, err := NewGain(mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	gain := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
	if err := s.SetInternalDelay([]float64{1}, nil, nil, gain(2), gain(1), gain(2)); err != nil {
		t.Fatal(err)
	}
	// 1+L=1/(1−2 exp(−s)). A zero closed-loop count coexists with infinitely many unstable open poles.
	v, err := s.Nyquist([]float64{.25}, 0)
	if v == nil || !errors.Is(err, ErrAccuracyUnverified) || v.RHPZerosCL != 0 {
		t.Errorf("got %+v, %v; want Z=0 with warning", v, err)
	}
}

func TestDelayPathPaddedCancellation(t *testing.T) {
	const n = exactZeroMaxN + 1
	a, b, c := make([]float64, n*n), make([]float64, n), make([]float64, n)
	for i := range n {
		a[i*n+i] = -1
	}
	b[0], c[0] = 1, 1
	s, err := NewFromSlices(n, 1, 1, a, b, c, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	b2, c2 := mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil)
	b2.Set(0, 0, 1)
	b2.Set(1, 0, 1)
	c2.Set(0, 0, .25)
	c2.Set(0, 1, -.25)
	zero := func() *mat.Dense { return mat.NewDense(1, 1, nil) }
	if err := s.SetInternalDelay([]float64{1}, b2, c2, zero(), zero(), zero()); err != nil {
		t.Fatal(err)
	}
	if !lftDelayLoopAcyclic(s, n) {
		t.Error("cancelled path marked as a cycle")
	}
	if _, err := newRationalTailBound(s); err != nil {
		t.Fatal(err)
	}
}

func TestNyquistSubnormalPathBound(t *testing.T) {
	const tiny = math.SmallestNonzeroFloat64
	for _, dt := range []float64{1, 0} {
		pole, tau := 0., 1e7
		if dt == 0 {
			pole, tau = -1, 1e4
		}
		s, err := NewFromSlices(2, 1, 1, []float64{pole, 0, 0, pole}, []float64{0, 0}, []float64{1.25 * 0x1p50, 1.25 * 0x1p50}, []float64{1. / 16}, dt)
		if err != nil {
			t.Fatal(err)
		}
		gain := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
		if err := s.SetInternalDelay([]float64{tau}, mat.NewDense(2, 1, []float64{tiny, tiny}), mat.NewDense(1, 2, nil), gain(0), gain(0x1p1023), gain(0)); err != nil {
			t.Fatal(err)
		}
		bound, err := newRationalTailBound(s)
		if err != nil {
			t.Fatal(err)
		}
		// Two products of size .625 are amplified after the norm of [η,η] is formed.
		if dt > 0 {
			if b := bound.at(1); !(b >= 1.3125) {
				t.Errorf("unit circle bound %g < |L(1)|=1.3125", b)
			}
		} else if d := newNyquistDynamicChord(s, bound); d == nil || !(d.twiceError(0, 1, tau) > 1) {
			t.Errorf("failed to cover an excursion through negative real values: %+v", d)
		}
	}
}

func TestNyquistNearRealCluster(t *testing.T) {
	for _, side := range []float64{-1, 1} {
		for _, sign := range []float64{-1, 1} {
			// 1+L=∏(1−rⱼ/z). At the nearest endpoint the modulus is 24·2⁻⁴⁰.
			var coeff [5]float64
			coeff[0] = 1
			for j := 1; j <= 4; j++ {
				r := side * (1 + sign*float64(j)*0x1p-10)
				for i := j; i > 0; i-- {
					coeff[i] -= r * coeff[i-1]
				}
			}
			s, err := NewFromSlices(4, 1, 1, []float64{0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}, []float64{1, 0, 0, 0}, coeff[1:], nil, 1)
			if err != nil {
				t.Fatal(err)
			}
			want := 0
			if sign > 0 {
				want = 4
			}
			v, err := s.Nyquist([]float64{.25}, 0)
			if v == nil || err != nil || v.RHPPoles != 0 || v.RHPZerosCL != want || v.Encirclements != want {
				t.Errorf("side=%g sign=%g want P=0, Z=N=%d, got %+v, %v", side, sign, want, v, err)
			}
		}
	}
}
