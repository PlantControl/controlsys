package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestStaticDelayModularRank(t *testing.T) {
	const k = 18
	tau := make([]float64, k)
	d22 := mat.NewDense(k, k, nil)
	for i := range k {
		tau[i] = 1
		if i < k-1 {
			d22.Set(i, (i+1)%(k-1), 1)
		}
	}
	d22.Set(0, k-1, modPPrime*0x1p-80)
	d22.Set(k-1, 2, float64(krylovPrime(0))*0x1p-80)
	sys, err := NewGain(mat.NewDense(1, 1, []float64{1}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay(tau, nil, nil, mat.NewDense(1, k, nil), mat.NewDense(k, 1, nil), d22); err != nil {
		t.Fatal(err)
	}
	if p, err := sys.Poles(); err != nil || len(p) != 0 {
		t.Errorf("Poles = %v, %v", p, err)
	}
	if z, err := sys.ZeroDelayApprox(); err != nil || z == nil || z.D.At(0, 0) != 1 {
		t.Errorf("ZeroDelayApprox = %v, %v", z, err)
	}
	left, right := mat.NewDense(1, k, nil), mat.NewDense(k, 1, nil)
	left.Set(0, 0, 1)
	right.Set(0, 0, 1)
	if err := sys.SetInternalDelay(tau, nil, nil, left, right, d22); err != nil {
		t.Fatal(err)
	}
	want := 1 - 0x1p160/float64(modPPrime)/float64(krylovPrime(0))
	if z, err := sys.ZeroDelayApprox(); err != nil || z == nil || !(math.Abs(z.D.At(0, 0)/want-1) < 1e-14) {
		t.Errorf("driven closure = %v, %v, want %g", z, err, want)
	}
	if ps, err := sys.PolesDetail(); err != nil || len(ps) != 0 {
		t.Errorf("pole details = %v, %v", ps, err)
	}
	if damp, err := Damp(sys); err != nil || len(damp) != 0 {
		t.Errorf("damping = %v, %v", damp, err)
	}
	// [1,...,1,0] now lies in the null space of the same loop.
	d22.Set(k-1, 3, -d22.At(k-1, 2))
	if err := sys.SetInternalDelay(tau, nil, nil, left, right, d22); err != nil {
		t.Fatal(err)
	}
	if z, err := sys.ZeroDelayApprox(); z != nil || !errors.Is(err, ErrAlgebraicLoop) {
		t.Errorf("singular closure = %v, %v", z, err)
	}
	if p, err := sys.Poles(); p != nil || !errors.Is(err, ErrAlgebraicLoop) {
		t.Errorf("singular poles = %v, %v", p, err)
	}
	if p, err := sys.PolesDetail(); p != nil || !errors.Is(err, ErrAlgebraicLoop) {
		t.Errorf("singular pole details = %v, %v", p, err)
	}
	if damp, err := Damp(sys); damp != nil || !errors.Is(err, ErrAlgebraicLoop) {
		t.Errorf("singular damping = %v, %v", damp, err)
	}

}

func TestStaticDelayZeroSetWarning(t *testing.T) {
	const k = 4 + zpkExactCapBits/1000 + 1
	tau := make([]float64, k)
	left, right, d22 := mat.NewDense(1, k, nil), mat.NewDense(k, 1, nil), mat.NewDense(k, k, nil)
	for i := range tau {
		tau[i] = 1
		if i >= 3 && i+1 < k {
			d22.Set(i, i+1, 0x1p-1000)
		}
	}
	left.Set(0, 0, 0x1p1000)
	left.Set(0, 3, 1)
	right.Set(2, 0, 1)
	right.Set(k-1, 0, 1)
	d22.Set(0, 1, 0x1p-600)
	d22.Set(1, 2, 0x1p-600)
	d22.Set(k-1, k-1, math.SmallestNonzeroFloat64)
	sys, err := NewGain(mat.NewDense(1, 1, []float64{1}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay(tau, nil, nil, left, right, d22); err != nil {
		t.Fatal(err)
	}
	if z, err := sys.ZeroDelayApprox(); z == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("ZeroDelayApprox = %v, %v", z, err)
	}
	if z, err := sys.Zeros(); z == nil || len(z) != 0 || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Zeros = %#v, %v", z, err)
	}
}

func TestClosedPoleCancellation(t *testing.T) {
	s, err := NewFromSlices(1, 1, 1, []float64{-0x1p60}, []float64{0}, []float64{0}, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	single := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
	if err := s.SetInternalDelay([]float64{1}, single(0x1p60), single(1), single(0), single(math.SmallestNonzeroFloat64), single(0x1p-60)); err != nil {
		t.Fatal(err)
	}
	if z, err := s.ZeroDelayApprox(); z == nil || z.A.At(0, 0) != 1 || err != nil {
		t.Errorf("ZeroDelayApprox = %v, %v", z, err)
	}
	for _, query := range []func() ([]complex128, error){s.Poles, s.PolesDetail} {
		if p, err := query(); err != nil || len(p) != 1 || p[0] != 1 {
			t.Errorf("closed poles = %v, %v", p, err)
		}
	}
	if d, err := Damp(s); err != nil || len(d) != 1 || d[0].Pole != 1 || d[0].Tau != -1 {
		t.Errorf("Damp = %+v, %v", d, err)
	}
}

func TestSubnormalGridEndpoint(t *testing.T) {
	sys, err := NewFromSlices(1, 1, 1, []float64{-0x1p100}, []float64{0x1p100}, []float64{1}, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	const tf = 151 * math.SmallestNonzeroFloat64
	r, err := Step(sys, tf)
	if err != nil || r == nil {
		t.Fatalf("Step = %v, %v", r, err)
	}
	k := len(r.T) - 1
	got, want := r.Y.At(0, k), 0x1p100*tf
	if r.T[k] != tf || !(math.Abs(got/want-1) <= 1e-7) {
		t.Errorf("Step at %g, k=%d, dt=%g: got %g, want %g", r.T[k], k, r.T[1], got, want)
	}
}

func TestSubnormalGridHold(t *testing.T) {
	sys, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{.5}, []float64{0x1p400}, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	const tf = 2 * math.SmallestNonzeroFloat64
	r, err := Step(sys, tf)
	if err != nil && errors.Is(err, ErrAccuracyUnverified) && r != nil {
		return
	}
	if err != nil || r == nil {
		t.Fatalf("Step = %v, %v", r, err)
	}
	k := len(r.T) - 1
	got, want := r.Y.At(0, k), 0x1p-674
	if r.T[k] != tf || !(math.Abs(got/want-1) <= 1e-7) {
		t.Errorf("Step at %g, k=%d, dt=%g: got %g, want %g", r.T[k], k, r.T[1], got, want)
	}
}

func TestClosedPoleAdditionOverflow(t *testing.T) {
	sys, err := NewFromSlices(1, 1, 1, []float64{math.MaxFloat64}, []float64{0}, []float64{0}, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	scalar := func(v float64) *mat.Dense { return mat.NewDense(1, 1, []float64{v}) }
	if err := sys.SetInternalDelay([]float64{1}, scalar(0x1p1000), scalar(1), scalar(0), scalar(0), scalar(0)); err != nil {
		t.Fatal(err)
	}
	if z, err := sys.ZeroDelayApprox(); z != nil || !errors.Is(err, ErrOverflow) {
		t.Errorf("closure %v %v", z, err)
	}
	for _, query := range []func() ([]complex128, error){sys.Poles, sys.PolesDetail} {
		if p, err := query(); p != nil || !errors.Is(err, ErrOverflow) {
			t.Errorf("poles %v %v", p, err)
		}
	}
	if f, err := Damp(sys); f != nil || !errors.Is(err, ErrOverflow) {
		t.Errorf("damping %v %v", f, err)
	}
}
func TestClosedPoleProductCancellation(t *testing.T) {
	for _, sign := range []float64{1, -1} {
		for _, via := range []string{"base", "output", "input"} {
			s, err := NewFromSlices(2, 1, 1, []float64{0, 3, 0, -2}, []float64{1, 0}, []float64{1, 0}, nil, 0)
			if err != nil {
				t.Fatal(err)
			}
			const big = 0x1p60
			b, c, d := mat.NewDense(2, 2, []float64{big, -big, 0, 0}), mat.NewDense(2, 2, []float64{1, 0, 1, 0}), mat.NewDense(2, 2, []float64{sign / big, 0, 0, 0})
			want := sign
			switch via {
			case "base":
				s.A.Set(0, 0, -big)
				b.Set(0, 1, 0)
			case "input":
				// (I−D22)⁻¹ C2 has first entry 1−1/(1−δ).
				b.Set(0, 1, 0)
				d.Set(0, 0, 0)
				d.Set(0, 1, -1)
				d.Set(1, 1, sign/big)
				want = -sign
			}
			if err := s.SetInternalDelay([]float64{1, 2}, b, c, mat.NewDense(1, 2, nil), mat.NewDense(2, 1, nil), d); err != nil {
				t.Fatal(err)
			}
			if z, err := s.ZeroDelayApprox(); err != nil || z == nil || z.A.At(0, 0) != want || z.A.At(0, 1) != 3 || z.A.At(1, 1) != -2 {
				t.Errorf("%s %g closure %v, %v", via, sign, z, err)
			}
			check := func(p []complex128, err error) {
				t.Helper()
				w := complex(want, 0)
				if err != nil || len(p) != 2 || !(p[0] == w && p[1] == -2 || p[0] == -2 && p[1] == w) {
					t.Errorf("%s %g got %v, %v; want %g,−2", via, sign, p, err, want)
				}
			}
			check(s.Poles())
			check(s.PolesDetail())
			damp, err := Damp(s)
			var poles []complex128
			for _, z := range damp {
				poles = append(poles, z.Pole)
			}
			check(poles, err)
		}
	}
}

func TestZeroDelayInverseCancellation(t *testing.T) {
	t.Parallel()
	const eps = 0x1p-52
	for _, tc := range []struct {
		count       int
		a           []float64
		scale, want float64
	}{
		{3, []float64{0, 1, -1, 0, 0x1p-60, 1, 0, 0, 0}, 0x1p60, 1},
		{4, []float64{0, 1, 0, -1, 0, 0, 1 + eps, 0, 0, 0, 0, 1 - eps, 0, 0, 0, 0}, 0x1p104, -1},
	} {
		n := tc.count
		tau := make([]float64, n)
		for k := range tau {
			tau[k] = 1
		}
		left, right := mat.NewDense(1, n, nil), mat.NewDense(n, 1, nil)
		left.Set(0, 0, tc.scale)
		right.Set(n-1, 0, 1)
		loop := mat.NewDense(n, n, tc.a)
		emptyL, emptyR := mat.NewDense(1, n, nil), mat.NewDense(n, 1, nil)
		// The two paths differ by δ/(1-δ) for δ=2⁻⁶⁰, or by (1+ε)(1−ε)−1.
		for _, dynamic := range []bool{false, true} {
			var s *System
			var err error
			if dynamic {
				s, err = NewFromSlices(1, 1, 1, []float64{0}, []float64{1}, []float64{1}, nil, 0)
				if err == nil {
					err = s.SetInternalDelay(tau, left, right, emptyL, emptyR, loop)
				}
			} else {
				s, err = NewGain(mat.NewDense(1, 1, nil), 0)
				if err == nil {
					err = s.SetInternalDelay(tau, nil, nil, left, right, loop)
				}
			}
			if err != nil {
				t.Fatal(err)
			}
			v, err := s.ZeroDelayApprox()
			if err != nil || v == nil {
				t.Fatalf("n=%d dynamic=%t: %v, %v", n, dynamic, v, err)
			}
			got := v.D.At(0, 0)
			if dynamic {
				got = v.A.At(0, 0)
				if p, err := s.Poles(); err != nil || len(p) != 1 || p[0] != complex(tc.want, 0) {
					t.Errorf("n=%d closed poles = %v, %v, want %g", n, p, err, tc.want)
				}
			}
			if got != tc.want {
				t.Errorf("n=%d dynamic=%t: got %g, want %g", n, dynamic, got, tc.want)
			}
		}
	}
}

func TestClosureCombinedPrecision(t *testing.T) {
	n := exactDetMaxOrder + 1
	eta := math.SmallestNonzeroFloat64
	for _, name := range []string{"underflow", "condition", "compounded"} {
		k := 2
		if name == "underflow" {
			k = n
		}
		tau := make([]float64, k)
		for i := range tau {
			tau[i] = 1
		}
		left, right := mat.NewDense(1, k, nil), mat.NewDense(k, 1, nil)
		d22 := mat.NewDense(k, k, nil)
		base, want := 0., 0.
		switch name {
		case "underflow":
			base, want = -0x1p60, 1
			left.Set(0, 0, 0x1p60)
			right.Set(0, 0, 1)
			d22.Set(0, 0, 0x1p-60)
			for j := 1; j < n; j++ {
				left.Set(0, j, float64(2*(j%2)-1)*eta)
				right.Set(j, 0, eta)
			}
		case "condition":
			d22.Set(0, 0, 0x1p-55)
			d22.Set(0, 1, 1)
			d22.Set(1, 0, 1-0x1p-44)
			left.Set(0, 0, 1)
			right.Set(0, 0, 1)
			want = 0x1p44 / (1 - 0x1p-11)
		case "compounded":
			d22.Set(0, 1, 1)
			d22.Set(1, 1, 0x1p-55)
			left.Set(0, 0, 1)
			right.Set(0, 0, 1)
			right.Set(1, 0, -1+0x1p-18)
			base = -0x1p-18 + 0x1p-36
			want = 0x1p-36 - (1-0x1p-18)*0x1p-55/(1-0x1p-55)
		}
		for _, dynamic := range []bool{false, true} {
			s, err := NewGain(mat.NewDense(1, 1, []float64{base}), 0)
			if err != nil {
				t.Fatal(err)
			}
			if dynamic {
				s, err = NewFromSlices(1, 1, 1, []float64{base}, []float64{1}, []float64{1}, nil, 0)
				if err != nil {
					t.Fatal(err)
				}
				err = s.SetInternalDelay(tau, left, right, mat.NewDense(1, k, nil), mat.NewDense(k, 1, nil), d22)
			} else {
				err = s.SetInternalDelay(tau, nil, nil, left, right, d22)
			}
			if err != nil {
				t.Fatal(err)
			}
			z, err := s.ZeroDelayApprox()
			if z == nil || err != nil {
				t.Errorf("%s dynamic %t: closure %v, %v", name, dynamic, z, err)
				continue
			}
			got := z.D.At(0, 0)
			if dynamic {
				got = z.A.At(0, 0)
				for _, q := range []func() ([]complex128, error){s.Poles, s.PolesDetail} {
					if poles, err := q(); err != nil || len(poles) != 1 || !(math.Abs(real(poles[0])/want-1) < 1e-12) {
						t.Errorf("%s: poles %v %v, want %g", name, poles, err, want)
					}
				}
			}
			if !(math.Abs(got/want-1) < 1e-12) {
				t.Errorf("%s dynamic %t: closure %g, want %g", name, dynamic, got, want)
			}
		}
	}
}

func TestSubnormalGridMaskedHold(t *testing.T) {
	for _, c := range []float64{0, 0x1p319} {
		s, err := NewFromSlices(2, 1, 1, []float64{-0x1p80, 1, 0, -1}, []float64{0x1p80, .5}, []float64{c, 0x1p400}, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		const tf = 2 * math.SmallestNonzeroFloat64
		want := 0x1p-674 + c*0x1p-993
		r, err := Step(s, tf)
		if r == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("c=%g: %v, %v", c, r, err)
		}
		k := len(r.T) - 1
		if got := r.Y.At(0, k); r.T[k] != tf || !(math.Abs(got/want-1) < 1e-7) {
			t.Errorf("c=%g: t=%g y=%g want %g, %v", c, r.T[k], got, want, err)
		}
	}
}

func TestTinyHoldScale(t *testing.T) {
	for _, b := range []int{-1, -13, -27, -100, -300, -500} {
		x := math.Ldexp(1, b)
		sys, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{x}, []float64{0x1p400}, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		tf := math.Ldexp(1, -1074-b)
		r, err := Step(sys, tf)
		if r == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("b=%d Step = %v, %v", b, r, err)
		}
		j := len(r.T) - 1
		want := 0x1p-674
		if r.T[j] != tf || !(math.Abs(r.Y.At(0, j)/want-1) < 1e-7) {
			t.Errorf("b=%d t=%g y=%g want %g", b, r.T[j], r.Y.At(0, j), want)
		}
	}
}

func TestSubnormalResponseSpacing(t *testing.T) {
	sys, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{1}, []float64{1}, nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, ticks := range []float64{1, 2, 149, 151, 300, 301, 100003, 0x1p32 + 15,
		59_999_999_999, 95_000_000_099, 99_999_999_999, 100_000_000_099, 0x1p52 - 1, 0x1p52, 0x1p52 + 1, 0x1p53, 0x1p56 + 32} {
		end := ticks * math.SmallestNonzeroFloat64
		v, dt, err := newTimeResponsePlanner(sys).grid(end, 0)
		if err != nil || len(v) < 2 || len(v) > autoMaxSamples || v[len(v)-1] != end {
			t.Fatalf("ticks %g: n=%d, %v", ticks, len(v), err)
		}
		if !(dt > 0) || dt != end/float64(len(v)-1) {
			t.Fatalf("ticks %g: dt=%g for %d intervals", ticks, dt, len(v)-1)
		}
		if ticks >= 99_999_999_999 && len(v) != 101 {
			t.Errorf("ticks %g: got %d intervals, want 100", ticks, len(v)-1)
		}
		for j, x := range v {
			if j > 0 && x <= v[j-1] || j < len(v)-1 && x != dt*float64(j) {
				t.Fatalf("ticks %g: t[%d]=%g at step %g", ticks, j, x, dt)
			}
		}
		// Measure the endpoint discrepancy in whole subnormal units.
		gap := math.Abs(dt*float64(len(v)-1)-end) / math.SmallestNonzeroFloat64
		if gap*1e9 > dt/math.SmallestNonzeroFloat64 {
			t.Errorf("ticks %g: endpoint off by %g ulps at step %g", ticks, gap, dt)
		}
		if _, err := validateUniformTimeGrid("grid", v); err != nil {
			t.Errorf("ticks %g: %v", ticks, err)
		}
	}
}
