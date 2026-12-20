package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestNyquistLongDiscreteDelay(t *testing.T) {
	// z^d + g has d roots of modulus |g|^(1/d). At d=398 the base grid sees whole turns.
	for _, tc := range []struct {
		g, dt, d float64
		want     int
	}{
		{2, 1, 398, 398},
		{-2, .1, 397, 397},
		{.9, .05, 1e7, 0},
	} {
		sys, err := NewGain(mat.NewDense(1, 1, []float64{tc.g}), tc.dt)
		if err != nil {
			t.Fatal(err)
		}
		if err := sys.SetInputDelay([]float64{tc.d}); err != nil {
			t.Fatal(err)
		}
		for _, s := range nyquistDelayForms(t, sys) {
			r, err := s.Nyquist([]float64{.25}, 0)
			if err != nil || r.RHPPoles != 0 || r.Encirclements != tc.want || r.RHPZerosCL != tc.want {
				t.Fatalf("%+v internal=%v: got %+v, %v", tc, s.HasInternalDelay(), r, err)
			}
		}
	}
}

func TestNyquistLongDiscreteDelayCancellation(t *testing.T) {
	// 2 z^-398 − 2 z^-796 vanishes at every base sample. z^398 = −1 ± √3 leaves 398 exterior roots.
	sys, err := NewGain(mat.NewDense(1, 1, nil), 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{398, 796}, nil, nil, mat.NewDense(1, 2, []float64{2, -2}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(2, 2, nil)); err != nil {
		t.Fatal(err)
	}
	assertNyquistClosedLoop(t, sys, 398)
}

func TestNyquistDiscreteDelayRepeatedRoots(t *testing.T) {
	loop := func(d float64, tau, gains []float64) *System {
		t.Helper()
		sys, err := NewGain(mat.NewDense(1, 1, []float64{d}), 1)
		if err != nil {
			t.Fatal(err)
		}
		n := len(tau)
		in := make([]float64, n)
		for i := range in {
			in[i] = 1
		}
		if err := sys.SetInternalDelay(tau, nil, nil, mat.NewDense(1, n, gains), mat.NewDense(n, 1, in), mat.NewDense(n, n, nil)); err != nil {
			t.Fatal(err)
		}
		return sys
	}
	for _, r := range []float64{1023.0 / 1024, 1025.0 / 1024} {
		check := func(s *System, degree int) {
			t.Helper()
			want := 0
			if r > 1 {
				want = degree
			}
			v, err := s.Nyquist([]float64{.25}, 0)
			if err != nil || v.RHPPoles != 0 || v.Encirclements != want || v.RHPZerosCL != want {
				t.Fatalf("r=%g tau=%v: got %+v, %v, want Z=%d", r, s.LFT.Tau, v, err, want)
			}
		}
		// 1+L=(1−r u+r²u²)², u=z⁻³⁹⁸. The roots have modulus r^(1/398).
		check(loop(0, []float64{398, 796, 1194, 1592}, []float64{-2 * r, 3 * r * r, -2 * r * r * r, r * r * r * r}), 1592)

		// 1+L=(1+r z⁻²)² in parallel, with an external shift, or in series.
		check(loop(0, []float64{2, 4}, []float64{2 * r, r * r}), 4)
		mixed := loop(2*r, []float64{2}, []float64{r * r})
		if err := mixed.SetInputDelay([]float64{2}); err != nil {
			t.Fatal(err)
		}
		for _, s := range nyquistDelayForms(t, mixed) {
			check(s, 4)
		}
	}
	boundary := loop(0, []float64{2, 4}, []float64{2, 1})
	if _, err := boundary.Nyquist([]float64{.25}, 0); !errors.Is(err, ErrSingularTransform) {
		t.Fatalf("repeated unit-circle roots: got %v, want ErrSingularTransform", err)
	}
	p, err := newNyquistPath(boundary)
	if err != nil {
		t.Fatal(err)
	}
	p.unitCircle, p.samples = true, delayNyquistMaxPoints-2
	circle := func(theta float64) complex128 { return cmplx.Rect(1, theta) }
	if err := p.piece(circle, []float64{math.Pi/2 - .01, math.Pi/2 + .01}); !errors.Is(err, ErrDelayUnsupported) {
		t.Fatalf("unresolved chord at sample limit: got %v, want ErrDelayUnsupported", err)
	}
}

// On |z|=1, |(1+r z⁻²)²| ≥ 2⁻²⁰. Each extra path has gain below
// that margin, so Rouché keeps the counts of the unperturbed doublet
// plus any exterior state pole. The base grid misses θ=π/2.
func TestNyquistDiscreteDelayParallelState(t *testing.T) {
	for _, r := range []float64{1023. / 1024, 1025. / 1024} {
		for _, tc := range []struct {
			a, b, c []float64
			p       int
		}{
			{[]float64{0}, []float64{0}, []float64{0}, 0},
			{[]float64{0}, []float64{0x1p-12}, []float64{0x1p-12}, 0},
			{[]float64{2}, []float64{0}, []float64{1}, 1},
			{[]float64{1 - 0x1p-20}, []float64{0x1p-22}, []float64{0x1p-22}, 0},
			{[]float64{-1 + 0x1p-20}, []float64{0x1p-22}, []float64{0x1p-22}, 0},
			{[]float64{.25, .25, 0, .5}, []float64{0, 0x1p-12}, []float64{0x1p-12, 0}, 0},
			{[]float64{2, 1, 0, .5}, []float64{1, 0}, []float64{0, 1}, 1},
			{[]float64{2, 1, 0, .5}, []float64{0, 0x1p-12}, []float64{0, 0x1p-12}, 1},
		} {
			n := len(tc.b)
			s, err := NewFromSlices(n, 1, 1, tc.a, tc.b, tc.c, []float64{0}, 1)
			if err != nil {
				t.Fatal(err)
			}
			if err := s.SetInternalDelay([]float64{2, 4}, mat.NewDense(n, 2, nil), mat.NewDense(2, n, nil),
				mat.NewDense(1, 2, []float64{2 * r, r * r}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(2, 2, nil)); err != nil {
				t.Fatal(err)
			}
			want := 0
			if r > 1 {
				want = 4
			}
			v, err := s.Nyquist([]float64{.25}, 0)
			if err != nil || v == nil || v.RHPPoles != tc.p || v.Encirclements != want || v.RHPZerosCL != tc.p+want {
				t.Errorf("r=%g, A=%v: got %+v, %v, want P=%d Z=%d", r, tc.a, v, err, tc.p, tc.p+want)
			}
		}
	}
}

// Each delayed path includes one state step: (2r z⁻¹+r² z⁻³)/z.
func TestNyquistDiscreteDelayStatePaths(t *testing.T) {
	for _, r := range []float64{1023. / 1024, 1025. / 1024} {
		for _, input := range []bool{true, false} {
			b, c := 1., 0.
			b2, c2 := []float64{0, 0}, []float64{1, 1}
			d12, d21 := []float64{2 * r, r * r}, []float64{0, 0}
			if input {
				b, c = c, b
				b2, c2 = c2, b2
				d12, d21 = d21, d12
			}
			s, err := NewFromSlices(1, 1, 1, []float64{0}, []float64{b}, []float64{c}, []float64{0}, 1)
			if err != nil {
				t.Fatal(err)
			}
			if err := s.SetInternalDelay([]float64{1, 3}, mat.NewDense(1, 2, b2), mat.NewDense(2, 1, c2), mat.NewDense(1, 2, d12), mat.NewDense(2, 1, d21), mat.NewDense(2, 2, nil)); err != nil {
				t.Fatal(err)
			}
			want := 0
			if r > 1 {
				want = 4
			}
			assertNyquistClosedLoop(t, s, want)
		}
	}
}

func TestNyquistDiscreteDelayChordUnresolved(t *testing.T) {
	// Neither realization is contractive. Keep the pole count and contour.
	const u = 0x1p-13
	const r = 1023. / 1024
	s, err := NewFromSlices(2, 1, 1, []float64{2, 1, 0, 0}, []float64{u, u}, []float64{u, u}, []float64{0}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.SetInternalDelay([]float64{2, 4}, mat.NewDense(2, 2, nil), mat.NewDense(2, 2, nil),
		mat.NewDense(1, 2, []float64{2 * r, r * r}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(2, 2, nil)); err != nil {
		t.Fatal(err)
	}
	v, err := s.Nyquist([]float64{.25}, 0)
	if !errors.Is(err, ErrAccuracyUnverified) || v == nil || v.RHPPoles != 1 || v.RHPZerosCL != v.Encirclements+1 || len(v.Contour) != 1 {
		t.Fatalf("unresolved chord: got %+v, %v", v, err)
	}
}

func TestNyquistDiscreteDelayChordBudget(t *testing.T) {
	sys, err := NewFromSlices(1, 1, 1, []float64{0}, []float64{1}, []float64{0x1p-24}, []float64{0}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{2, 4}, mat.NewDense(1, 2, nil), mat.NewDense(2, 1, nil),
		mat.NewDense(1, 2, []float64{2, 1}), mat.NewDense(2, 1, []float64{1, 1}), mat.NewDense(2, 2, nil)); err != nil {
		t.Fatal(err)
	}
	p, err := newNyquistPath(sys)
	if err != nil || p.dynamicChord == nil {
		t.Fatalf("missing dynamic bound: %v", err)
	}
	p.unitCircle, p.dynamicChord.splits = true, nyquistChordBudget
	circle := func(theta float64) complex128 { return cmplx.Rect(1, theta) }
	if err := p.piece(circle, []float64{math.Pi/2 - .01, math.Pi/2 + .01}); err != nil || !errors.Is(p.unverified, ErrAccuracyUnverified) || len(p.vals) != 2 {
		t.Fatalf("unresolved: samples=%d, warning=%v, error=%v", len(p.vals), p.unverified, err)
	}
}

func TestNyquistDiscreteDelayInteriorPeak(t *testing.T) {
	// L=g(1−z⁻²)z⁻³⁹⁸. The two samples bracketing π/2 both have
	// magnitude 2g cos(π/398)<1. Only the negative-real crossings
	// at ±π/2 reach magnitude 2g. Each adds a clockwise turn if 2g>1.
	for _, tc := range []struct {
		g    float64
		want int
	}{{.500005, 2}, {.499995, 0}} {
		sys, err := NewFromSlices(2, 1, 1, []float64{0, 0, 1, 0}, []float64{1, 0}, []float64{0, -tc.g}, []float64{tc.g}, 1)
		if err != nil {
			t.Fatal(err)
		}
		if err := sys.SetInputDelay([]float64{398}); err != nil {
			t.Fatal(err)
		}
		for _, s := range nyquistDelayForms(t, sys) {
			r, err := s.Nyquist([]float64{.25}, 0)
			if err != nil || r.RHPPoles != 0 || r.Encirclements != tc.want || r.RHPZerosCL != tc.want {
				t.Fatalf("g=%g internal=%v: got %+v, %v, want Z=%d", tc.g, s.HasInternalDelay(), r, err, tc.want)
			}
		}
	}
}

func TestNyquistLongDiscreteDelaySmallGain(t *testing.T) {
	// |.4/(z−.5)| ≤ .8 on the unit circle.
	sys, err := NewFromSlices(1, 1, 1, []float64{.5}, []float64{1}, []float64{.4}, []float64{0}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInputDelay([]float64{1e7}); err != nil {
		t.Fatal(err)
	}
	for _, s := range nyquistDelayForms(t, sys) {
		assertNyquistClosedLoop(t, s, 0)
	}
}

func TestNyquistDiscreteDelayFeedback(t *testing.T) {
	// L=b/(z^d−a). The open and closed poles satisfy z^d=a and z^d=a−b.
	for _, tc := range []struct {
		a, b, d float64
		p, z    int
	}{
		{2, .1, 398, 398, 398},
		{2, 1.5, 398, 398, 0},
		{-.5, 1, 397, 0, 397},
		{-2, -1.5, 397, 397, 0},
	} {
		sys, err := NewGain(mat.NewDense(1, 1, nil), 1)
		if err != nil {
			t.Fatal(err)
		}
		if err := sys.SetInternalDelay([]float64{tc.d}, nil, nil, mat.NewDense(1, 1, []float64{tc.b}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{tc.a})); err != nil {
			t.Fatal(err)
		}
		r, err := sys.Nyquist([]float64{.25}, 0)
		if err != nil || r.RHPPoles != tc.p || r.RHPZerosCL != tc.z || r.Encirclements != tc.z-tc.p {
			t.Fatalf("%+v: got %+v, %v", tc, r, err)
		}
		want := complex(tc.b, 0) / (cmplx.Rect(1, tc.d*.25) - complex(tc.a, 0))
		if !(cmplx.Abs(r.Contour[0]-want) < 1e-12) {
			t.Fatalf("%+v: got %v, want %v", tc, r.Contour[0], want)
		}
	}
}

func TestNyquistDiscreteDelayFeedbackState(t *testing.T) {
	// L=.1z/(z^(d+1)−2). The feedback term is smaller than one
	// on |z|=1, so all d+1 poles stay outside under feedback.
	for _, e := range []float64{1, 2} {
		sys := descriptorFromSlices(t, 1, 1, 1, []float64{0}, []float64{0}, []float64{0}, []float64{0}, []float64{e}, 1)
		if err := sys.SetInternalDelay([]float64{2}, mat.NewDense(1, 1, []float64{2 * e}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{.1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil)); err != nil {
			t.Fatal(err)
		}
		r, err := sys.Nyquist([]float64{.25}, 0)
		if err != nil || r.RHPPoles != 3 || r.RHPZerosCL != 3 || r.Encirclements != 0 {
			t.Fatalf("E=%g: got %+v, %v, want P=Z=3", e, r, err)
		}
		sys.LFT.Tau[0] = 398
		r, err = sys.Nyquist([]float64{.25}, 0)
		if r == nil || !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("E=%g: unresolved feedback got %+v, %v", e, r, err)
		}
	}
}

func TestNyquistDiscreteDelayFeedbackGraded(t *testing.T) {
	// The small return edge completes a loop of gain two.
	sys, err := NewGain(mat.NewDense(1, 1, nil), 1)
	if err != nil {
		t.Fatal(err)
	}
	d22 := mat.NewDense(2, 2, []float64{0, 0x1p21, 0x1p-20, 0})
	if err := sys.SetInternalDelay([]float64{1, 2}, nil, nil, mat.NewDense(1, 2, []float64{.1, 0}), mat.NewDense(2, 1, []float64{1, 0}), d22); err != nil {
		t.Fatal(err)
	}
	r, err := sys.Nyquist([]float64{.25}, 0)
	if err != nil || r.RHPPoles != 3 || r.RHPZerosCL != 3 || r.Encirclements != 0 {
		t.Fatalf("L=.1z²/(z³−2): got %+v, %v, want P=Z=3", r, err)
	}
}

func TestNyquistDiscreteDelayEnvelopeUnderflow(t *testing.T) {
	// D22² underflows, but the endpoint gains give L=2z⁻³⁹⁸.
	sys, err := NewGain(mat.NewDense(1, 1, nil), 1)
	if err != nil {
		t.Fatal(err)
	}
	d12 := mat.NewDense(1, 3, []float64{0x1p550, 0, 0})
	d21 := mat.NewDense(3, 1, []float64{0, 0, 0x1p531})
	d22 := mat.NewDense(3, 3, []float64{0, 0x1p-540, 0, 0, 0, 0x1p-540, 0, 0, 0})
	if err := sys.SetInternalDelay([]float64{100, 100, 198}, nil, nil, d12, d21, d22); err != nil {
		t.Fatal(err)
	}
	r, err := sys.Nyquist([]float64{.25}, 0)
	if err != nil || r.RHPPoles != 0 || r.Encirclements != 398 || r.RHPZerosCL != 398 {
		t.Fatalf("2z⁻³⁹⁸: got %+v, %v", r, err)
	}
	bound, err := newRationalTailBound(sys)
	if err != nil {
		t.Fatal(err)
	}
	for _, w := range []float64{1, math.Inf(1)} {
		if v := bound.at(w); !(v >= 2 && v <= 2+1e-14) {
			t.Errorf("tail(%g) = %g, want a bound near 2", w, v)
		}
	}
}

func TestNyquistLongDiscreteDelayBudget(t *testing.T) {
	sys, err := NewGain(mat.NewDense(1, 1, []float64{2}), 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInputDelay([]float64{398}); err != nil {
		t.Fatal(err)
	}
	p, err := newNyquistPath(sys)
	if err != nil {
		t.Fatal(err)
	}
	p.samples = delayNyquistMaxPoints - 512
	if err := p.discreteHalf(nil, nyquistBoundary{}); !errors.Is(err, ErrDelayUnsupported) {
		t.Fatalf("exhausted budget: got %v, want ErrDelayUnsupported", err)
	}
}

func TestNyquistLongDiscreteDelayOnContour(t *testing.T) {
	sys, err := NewGain(mat.NewDense(1, 1, []float64{1}), 1)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInputDelay([]float64{398}); err != nil {
		t.Fatal(err)
	}
	for _, s := range nyquistDelayForms(t, sys) {
		if _, err := s.Nyquist([]float64{.25}, 0); !errors.Is(err, ErrSingularTransform) {
			t.Fatalf("internal=%v: got %v for z^398+1", s.HasInternalDelay(), err)
		}
	}
}
