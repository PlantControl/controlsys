package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestZOHInputExponentSpan(t *testing.T) {
	a := mat.NewDense(3, 3, []float64{-1, .5, 0, 0, 0, 0, 0, 0, -1})
	b := mat.NewDense(3, 1, []float64{0, 0x1p60, 0x1p-1022})
	sys := mustNew(t, a, b, mat.NewDense(1, 3, []float64{1, 0, 0}), mat.NewDense(1, 1, nil), 0)
	out, err := sys.C2D(1, C2DOptions{})
	if err != nil {
		t.Fatal(err)
	}
	decay := math.Exp(-1)
	want := mat.NewDense(3, 3, []float64{decay, .5 * (1 - decay), 0, 0, 1, 0, 0, 0, decay})
	if !mat.EqualApprox(out.A, want, 2e-14) {
		t.Errorf("Ad = %v, want %v", mat.Formatted(out.A), mat.Formatted(want))
	}
	for i, w := range []float64{.5 * decay, 1, 1 - decay} {
		scale := -60
		if i == 2 {
			scale = 1022
		}
		if v := math.Ldexp(out.B.At(i, 0), scale); !(math.Abs(v-w) <= 2e-14) {
			t.Errorf("scaled Bd[%d]=%g, want %g", i, v, w)
		}
	}
	mapped, g, err := sys.C2DMap(1, C2DOptions{})
	if err != nil || g == nil || !mat.Equal(out.A, mapped.A) || !mat.Equal(out.B, mapped.B) {
		t.Errorf("C2DMap changed hold or lost map: %v", err)
	}
}

func TestZOHInputProductOverflows(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{-1, .5, 0, -2})
	b := mat.NewDense(2, 1, []float64{0x1p1022, 0})
	sys := mustNew(t, a, b, mat.NewDense(1, 2, []float64{0x1p-1022, 0}), mat.NewDense(1, 1, nil), 0)
	out, err := sys.C2D(4, C2DOptions{})
	if err != nil {
		t.Fatal(err)
	}
	e := math.Exp(-4)
	want := mat.NewDense(2, 2, []float64{e, .5 * (e - e*e), 0, e * e})
	if !mat.EqualApprox(out.A, want, 1e-13) || !(math.Abs(math.Ldexp(out.B.At(0, 0), -1022)-(1-e)) < 1e-13) || out.B.At(1, 0) != 0 {
		t.Errorf("unexpected Ad %v or Bd %v", mat.Formatted(out.A), mat.Formatted(out.B))
	}
}

func TestZOHTransitionIgnoresInputScale(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{-.75, .125, -.5, -.25})
	b := mat.NewDense(2, 4, []float64{.25, .5, 0x1p1023, 0, -.125, .25, 0, 0x1p1023}).Slice(0, 2, 0, 2).(*mat.Dense)
	ref, gg := zohAugmented(a, mat.DenseCopyOf(b), .125)
	for _, e := range []int{0, 5, 16, 80, 510, 900} {
		v := mat.DenseCopyOf(b)
		v.Set(0, 1, math.Ldexp(b.At(0, 1), e))
		v.Set(1, 1, math.Ldexp(b.At(1, 1), e))
		ad, bd := zohAugmented(a, v, .125)
		if !mat.Equal(ad, ref) {
			t.Errorf("2^%d changed the state transition", e)
		}
		for i := range 2 {
			for j := range 2 {
				x := math.Ldexp(bd.At(i, j), -e*j)
				if !(math.Abs(x/gg.At(i, j)-1) <= 1e-13) {
					t.Errorf("2^%d: scaled Bd[%d,%d]=%g want %g", e, i, j, x, gg.At(i, j))
				}
			}
		}
	}
	ad, bd := zohAugmented(a, b, .125)
	if !mat.Equal(ad, ref) || !mat.Equal(bd, gg) {
		t.Error("padded input changed the hold")
	}
}

func TestZOHGradedHoldProducts(t *testing.T) {
	const eta = math.SmallestNonzeroFloat64
	decay := math.Exp(-1)
	for _, tc := range []struct {
		name  string
		a, b  []float64
		dt    float64
		scale int
		want  float64
	}{
		{"same-column", []float64{-1, 0x1p-1000, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1}, []float64{0, 0x1p500, 0x1p1000, 0x1p-1000}, 1, 500, 1 - 2*decay},
		{"raw-A-dt-underflow", []float64{-0x1p600, 0x1p-500, 0, -0x1p600}, []float64{0, 0x1p1000}, 0x1p-600, 700, 1 - 2*decay},
		{"two-hop", []float64{-1, 0x1p-550, 0, 0, -1, 0x1p-550, 0, 0, -1}, []float64{0, 0, 0x1p1000}, 1, 100, 1 - 2.5*decay},
		{"raw-B-dt-underflow", []float64{40}, []float64{eta}, .25, 1074, math.Round(math.Expm1(10) / 40)},
		{"above-10.8", []float64{-11}, []float64{0x1p500}, 1, -500, -math.Expm1(-11) / 11},
	} {
		t.Run(tc.name, func(t *testing.T) {
			n := len(tc.b)
			a, b := mat.NewDense(n, n, tc.a), mat.NewDense(n, 1, tc.b)
			ad, bd := zohAugmented(a, b, tc.dt)
			if got := math.Ldexp(bd.At(0, 0), tc.scale); !(math.Abs(got-tc.want) <= 1e-13*math.Abs(tc.want)) {
				t.Errorf("scaled Gamma[0] %.16g, want %.16g", got, tc.want)
			}
			if got, want := ad.At(0, 0), math.Exp(tc.a[0]*tc.dt); !(math.Abs(got-want) <= 1e-13*want) {
				t.Errorf("Phi[0,0] %.16g, want %.16g", got, want)
			}
		})
	}
}

func TestC2DScaledZOHFractionalDelay(t *testing.T) {
	f := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	s := mustNew(t, f(-1), f(0x1p60), f(0x1p-60), f(0), 0)
	s.InputDelay = []float64{.5}
	d, err := s.C2D(1, C2DOptions{})
	if err != nil {
		t.Error(err)
	}
	if d == nil {
		t.Fatal("missing discrete model")
	}
	var cb mat.Dense
	cb.Mul(d.C, d.B)
	if got, want := cb.At(0, 0), -math.Expm1(-.5); !(math.Abs(got-want) < 1e-13) {
		t.Errorf("first-step gain %.17g, want %.17g", got, want)
	}
}

func TestZOHDenseProjector(t *testing.T) {
	// P = 1·vᵀ is a non-orthogonal projector. A = -I-hP has a
	// repeated slow mode even when every entry is large.
	v := []float64{128, -255, 128}
	for _, h := range []float64{0x1p14, 0x1p22, 0x1p30} {
		a := mat.NewDense(3, 5, nil).Slice(0, 3, 0, 3).(*mat.Dense)
		b := mat.NewDense(3, 4, nil).Slice(0, 3, 0, 2).(*mat.Dense)
		for i := range 3 {
			for j, z := range v {
				a.Set(i, j, -h*z)
			}
			a.Set(i, i, a.At(i, i)-1)
		}
		b.Set(0, 0, 1)
		b.Set(1, 1, 1)
		sys := mustNew(t, a, b, mat.NewDense(1, 3, []float64{0, 1, 0}), mat.NewDense(1, 2, nil), 0)
		for _, dt := range []float64{.1, 1} {
			d, err := sys.C2D(dt, C2DOptions{})
			if d == nil || valueErr(err) != nil {
				t.Fatalf("h=%g dt=%g: %v", h, dt, err)
			}
			for i := range 3 {
				for j, z := range v {
					slow := -z
					if i == j {
						slow++
					}
					want := slow * math.Exp(-dt)
					if got := d.A.At(i, j); !(math.Abs(got-want) <= 1e-10*math.Abs(want)) {
						t.Fatalf("h=%g dt=%g Ad[%d,%d]=%g, want %g", h, dt, i, j, got, want)
					}
					if j == 2 {
						continue
					}
					want = slow*-math.Expm1(-dt) + z/(h+1)
					if got := d.B.At(i, j); !(math.Abs(got-want) <= 1e-10*math.Abs(want)) {
						t.Fatalf("h=%g dt=%g Bd[%d,%d]=%g, want %g", h, dt, i, j, got, want)
					}
				}
			}
		}
	}
}

func TestZOHScalarSubnormalStep(t *testing.T) {
	const dt = .25
	for _, x := range []float64{-0x1p-1074, 0x1p-1074, 3 * 0x1p-1074, -6 * 0x1p-1074, 0x1p-1022, -2} {
		a := mat.NewDense(2, 2, []float64{-0x1p20, 0, 0, x})
		s := mustNew(t, a, mat.NewDense(2, 1, []float64{0, 1}), mat.NewDense(1, 2, []float64{0, 1}), mat.NewDense(1, 1, nil), 0)
		want := dt
		if x == -2 {
			want = -0.5 * math.Expm1(-2*dt)
		}
		d, err := s.C2D(dt, C2DOptions{})
		var wantErr error
		if x == 0x1p-1022 {
			// The continuous DC gain is finite, but the sampled pole rounds to 1.
			wantErr = ErrAccuracyUnverified
		}
		if !errors.Is(err, wantErr) || d == nil || !(math.Abs(d.B.At(1, 0)-want) < 1e-15) {
			t.Errorf("pole %g: ZOH %v, error %v, want integral %g and error %v", x, d, err, want, wantErr)
		}
		r, err := Lsim(s, mat.NewDense(2, 1, []float64{1, 1}), []float64{0, dt}, nil)
		if err != nil || r == nil || !(math.Abs(r.Y.At(0, 1)-want) < 1e-15) {
			t.Errorf("pole %g: Lsim %v, error %v, want %g", x, r, err, want)
		}
	}
}

func TestC2DUnsplitSchurAccuracy(t *testing.T) {
	const dt = 100
	a := mat.NewDense(3, 3, []float64{
		-0x1.f4p+09, 0x1.a95379f1d43e7p+37, -0x1.1b8eee10c692p+38,
		0, -0x1.6872b020c49bbp-07, -0x1.7bb8204e727dbp+57,
		0, 0, -0x1.8p+03,
	})
	s := mustNew(t, a, mat.NewDense(3, 1, []float64{1, 1, 1}), mat.NewDense(1, 3, []float64{1, 1, 1}), mat.NewDense(1, 1, nil), 0)
	d, err := s.C2D(dt, C2DOptions{})
	if d == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("ZOH: result %t, error %v", d != nil, err)
	}
	want := parlettExp(a, dt)
	var diff mat.Dense
	diff.Sub(d.A, want)
	if gap := mat.Norm(&diff, math.Inf(1)) / mat.Norm(want, math.Inf(1)); err == nil && !(gap < 1e-7) {
		t.Fatalf("ZOH transition has relative error %g without warning", gap)
	}
}

func TestZOHDenseStridedRotation(t *testing.T) {
	const h = 0x1p14
	pad := math.NaN()
	a := mat.NewDense(2, 3, []float64{0, -h, pad, h, 0, pad}).Slice(0, 2, 0, 2).(*mat.Dense)
	b := mat.NewDense(2, 4, []float64{1, 0, pad, pad, 0, 1, pad, pad}).Slice(0, 2, 0, 2).(*mat.Dense)
	phi, gamma := zohDenseHold(a, b, 1, math.Sqrt2*h)
	if phi == nil || gamma == nil {
		t.Fatal("no dense hold")
	}
	sn, cs := math.Sincos(h)
	wantPhi := mat.NewDense(2, 2, []float64{cs, -sn, sn, cs})
	wantIntegral := mat.NewDense(2, 2, []float64{sn, cs - 1, 1 - cs, sn})
	const tol = 32 * 0x1p-52
	if !mat.EqualApprox(phi, wantPhi, tol) {
		t.Errorf("state transition %v, want %v", mat.Formatted(phi), mat.Formatted(wantPhi))
	}
	gamma.Scale(h, gamma)
	if !mat.EqualApprox(gamma, wantIntegral, tol) {
		t.Errorf("scaled integral %v, want %v", mat.Formatted(gamma), mat.Formatted(wantIntegral))
	}
}

// An unnecessary change of Padé degree moves a pole close to one
// enough to multiply the stored DC gain by more than six.
func TestZOHModerateInputNearDC(t *testing.T) {
	b := mat.NewDense(3, 1, []float64{-0.8816550119520411, -0.6790707504805926, -0.513480780869057})
	c := mat.NewDense(1, 3, []float64{1.2611202718067218, -0.8451110613263402, 1.4585879039603462})
	for _, data := range [][]float64{
		{
			-0.034719730115362356, 0.006627063048610708, 0.012866959515326919,
			0.16001988324207944, -0.030543493660208615, -0.059302573889297786,
			-0.17609366061085371, 0.03361154561469159, 0.0652594359323482,
		},
		{
			-0.03471973011536236, 0.00662706304861071, 0.012866959515326917,
			0.16001988324207944, -0.030543493660208622, -0.05930257388929778,
			-0.17609366061085374, 0.033611545614691596, 0.06525943593234819,
		},
	} {
		sys := mustNew(t, mat.NewDense(3, 3, data), b, c, mat.NewDense(1, 1, nil), 0)
		out, err := sys.C2D(1, C2DOptions{})
		if err != nil {
			t.Fatal(err)
		}
		g, _, ok0 := exactDCGainAtNonsingular(nil, sys.A, sys.B, sys.C, sys.D, 0)
		h, _, ok1 := exactDCGainAtNonsingular(nil, out.A, out.B, out.C, out.D, 1)
		if !ok0 || !ok1 {
			t.Fatal("unresolved DC gain")
		}
		if e := math.Abs(h.At(0, 0)/g.At(0, 0) - 1); !(e < .125) {
			t.Errorf("relative DC error %g: gain %g became %g", e, g.At(0, 0), h.At(0, 0))
		}
	}
}

func TestZOHModerateInputPreservesIntegrator(t *testing.T) {
	// The zero mode has left eigenvector (0,1,0,2,0) and residues -6 and -12.
	a := mat.NewDense(5, 5, []float64{
		-.5, 1, 0, 0, -.5,
		0, 0, 0, 1, 0,
		.5, 1, -2, 0, -1,
		0, 0, 0, -.5, 0,
		.5, 1, 0, 0, -.5,
	})
	b := mat.NewDense(5, 2, []float64{0, -1, .5, 2, 0, 0, .5, .5, 1, 2})
	c := mat.NewDense(1, 5, []float64{2, -1, 2, .5, -1})
	sys := mustNew(t, a, b, c, mat.NewDense(1, 2, nil), 0)
	plain, err := sys.C2D(1, C2DOptions{})
	if err != nil {
		t.Fatal(err)
	}
	mapped, _, err := sys.C2DMap(1, C2DOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for i, s := range []*System{sys, plain, mapped} {
		if !descriptorDCPencilSingular(s) {
			t.Errorf("model %d lost the exact DC pole", i)
			continue
		}
		g, err := s.DCGain()
		if err != nil {
			t.Fatal(err)
		}
		for j := range 2 {
			if !math.IsInf(g.At(0, j), -1) {
				t.Errorf("model %d channel %d: DC gain %g, want -Inf", i, j, g.At(0, j))
			}
		}
	}
}
