package controlsys

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// scaledGap is max|y·2^-k − ref| / max|ref| over responses on one grid.
func scaledGap(t *testing.T, got, ref *TimeResponse, k int) float64 {
	t.Helper()
	if got == nil || ref == nil || len(got.T) != len(ref.T) {
		t.Fatalf("responses on different grids")
	}
	gr, rr := got.Y.RawMatrix(), ref.Y.RawMatrix()
	if gr.Rows != rr.Rows || gr.Cols != rr.Cols {
		t.Fatalf("response shapes differ")
	}
	gap, peak := 0.0, 0.0
	for i := range gr.Rows {
		for j := range gr.Cols {
			x, y := math.Ldexp(gr.Data[i*gr.Stride+j], -k), rr.Data[i*rr.Stride+j]
			gap, peak = math.Max(gap, math.Abs(x-y)), math.Max(peak, math.Abs(y))
		}
	}
	return gap / peak
}

func lsimPattern(n, m int) *mat.Dense {
	u := mat.NewDense(n, m, nil)
	for k := range n {
		for j := range m {
			u.Set(k, j, float64((k+j)%5)-2)
		}
	}
	return u
}

func uniformGrid(n int, dt float64) []float64 {
	t := make([]float64, n)
	for k := range t {
		t[k] = float64(k) * dt
	}
	return t
}

// The unscaled product B·u is normal even for the smallest input.
func TestLsimScaledTinyInput(t *testing.T) {
	sys := mustNew(t, mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{0x1p600}), mat.NewDense(1, 1, []float64{0x1p-500}), mat.NewDense(1, 1, nil), 0)
	twin := mustNew(t, mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), 0)
	ts := uniformGrid(50, 0.1)
	for _, e := range []int{-1074, -1060} {
		u := mat.NewDense(50, 1, nil)
		ut := mat.NewDense(50, 1, nil)
		for k := range 50 {
			u.Set(k, 0, math.Ldexp(1, e))
			ut.Set(k, 0, 1)
		}
		got, err := Lsim(sys, u, ts, nil)
		if err != nil {
			t.Fatalf("u 2^%d: %v", e, err)
		}
		ref, err := Lsim(twin, ut, ts, nil)
		if err != nil {
			t.Fatal(err)
		}
		if g := scaledGap(t, got, ref, 100+e); !(g <= 1e-12) {
			t.Errorf("u 2^%d: %.3g of peak off", e, g)
		}
	}
}

// The held-out grading of planted/2 moved Step by 2.2% of peak. The
// rotated seed 50 moved Step by 184% and Lsim by 1.5% on amd64.
func TestTimeResponseScaledStiffTwins(t *testing.T) {
	planted := stiffPlantedCase(rand.New(rand.NewPCG(2, 0x5713ff)))
	rot, _ := nearSingularEFold(t, 50)
	_, nonmix := nearSingularEFold(t, 126)
	n, _, _ := rot.Dims()
	for _, tc := range []struct {
		name   string
		sys    *System
		r      []int
		eb, ec int
	}{
		{"planted", planted, []int{-239, 227, 41, 606}, 100, 61},
		{"held-out", planted, []int{-108, 162, 124, -322}, 3, 6},
		{"rotated", rot, make([]int, n), 471, 522},
		{"nonmixing", nonmix, []int{215, -94, 617}, -22, 74},
	} {
		t.Run(tc.name, func(t *testing.T) {
			twin := tc.sys
			scaled := twin.Copy()
			scaled.A.Apply(func(i, j int, x float64) float64 { return math.Ldexp(x, tc.r[i]-tc.r[j]) }, twin.A)
			scaled.B.Apply(func(i, _ int, x float64) float64 { return math.Ldexp(x, tc.eb+tc.r[i]) }, twin.B)
			scaled.C.Apply(func(_, j int, x float64) float64 { return math.Ldexp(x, tc.ec-tc.r[j]) }, twin.C)
			scaled.D.Apply(func(_, _ int, x float64) float64 { return math.Ldexp(x, tc.eb+tc.ec) }, twin.D)
			check := func(name string, got *TimeResponse, err error, ref *TimeResponse, rerr error) {
				t.Helper()
				if got == nil || ref == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) || rerr != nil && !errors.Is(rerr, ErrAccuracyUnverified) {
					t.Fatalf("%s: got %v, %v, twin %v, %v", name, got != nil, err, ref != nil, rerr)
				}
				if err == nil {
					if rerr != nil {
						t.Fatalf("%s: scaled verified despite twin warning: %v", name, rerr)
					}
					if g := scaledGap(t, got, ref, tc.eb+tc.ec); !(g <= 1e-7) {
						t.Errorf("%s: %.3g of peak off the twin", name, g)
					}
				}
			}
			ref, rerr := Step(twin, 0)
			got, err := Step(scaled, 0)
			check("Step", got, err, ref, rerr)
			_, m, _ := twin.Dims()
			ts := uniformGrid(201, ref.T[len(ref.T)-1]/200)
			u := lsimPattern(len(ts), m)
			ref, rerr = Lsim(twin, u, ts, nil)
			got, err = Lsim(scaled, u, ts, nil)
			check("Lsim", got, err, ref, rerr)
		})
	}
}

func TestTimeResponseScaledTriangularCoupling(t *testing.T) {
	sys := mustNew(t, mat.NewDense(2, 2, []float64{-1, 0x1p100, 0, -2}), mat.NewDense(2, 1, []float64{0, 1}), mat.NewDense(1, 2, []float64{0x1p-100, 0}), mat.NewDense(1, 1, nil), 0)
	resp, err := Step(sys, 1)
	if resp == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Step returned a response %t, err %v", resp != nil, err)
	}
	if err == nil {
		got := resp.Y.At(0, len(resp.T)-1)
		want := 0.5 * math.Pow(-math.Expm1(-1), 2)
		if !(math.Abs(got-want) <= 1e-7*want) {
			t.Fatalf("Step(1) = %g with nil error, want %g", got, want)
		}
	}
}

func TestTimeResponseScaledPreservesInvalidDelay(t *testing.T) {
	sys := mustNew(t, mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{0x1p600}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), 0)
	sys.Delay = &mat.Dense{}
	check := func(name string, r *TimeResponse, err error) {
		t.Helper()
		if r != nil || !errors.Is(err, ErrDimensionMismatch) {
			t.Errorf("%s with empty delay: response %t, err %v", name, r != nil, err)
		}
	}
	r, err := Impulse(sys, 1)
	check("Impulse", r, err)
	r, err = Initial(sys, mat.NewVecDense(1, []float64{0x1p600}), 1)
	check("Initial", r, err)
	r, err = Lsim(sys, mat.NewDense(2, 1, []float64{0x1p-600, 0}), []float64{0, 1}, nil)
	check("Lsim", r, err)
}

func TestTimeResponseScaledIntermediateUnderflow(t *testing.T) {
	a := mat.NewDense(4, 4, []float64{
		0, 0x1p400, 0, 0,
		0, 0, 0x1p-100, 0,
		0, 0, 0, 0,
		0, 0, 0, 0,
	})
	sys := mustNew(t, a, mat.NewDense(4, 1, []float64{0x1p-100, 0, 0x1p-400, 0x1p1000}), mat.NewDense(1, 4, []float64{1, 0, 0, 0}), mat.NewDense(1, 1, nil), 1)
	check := func(api string, r *TimeResponse, err error, index int, want float64) {
		t.Helper()
		if r == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("%s: response %t err %v", api, r != nil, err)
		}
		if got := r.Y.RawMatrix().Data[index]; err == nil && got != want {
			t.Errorf("%s sample %d: got %g without warning, want %g", api, index, got, want)
		}
	}
	r, err := Step(sys, 3)
	check("Step", r, err, 3, 0x1p-99)
	r, err = Impulse(sys, 3)
	check("Impulse", r, err, 3, 0x1p-100)
	r, err = Initial(sys, mat.NewVecDense(4, []float64{0x1p-100, 0, 0x1p-400, 0x1p600}), 3)
	check("Initial", r, err, 2, 0x1p-100)
	r, err = Lsim(sys, mat.NewDense(4, 1, []float64{1, 1, 1, 1}), []float64{0, 1, 2, 3}, nil)
	check("Lsim", r, err, 3, 0x1p-99)
}

func TestTimeResponseScaledInactiveChannel(t *testing.T) {
	sys := mustNew(t, mat.NewDense(2, 2, []float64{0, 0x1p400, 0, 0}), mat.NewDense(2, 2, []float64{0x1p1000, 0, 0, 0x1p-400}), mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 2, []float64{0, 1}), 1)
	r, err := Lsim(sys, mat.NewDense(3, 2, []float64{0, 0x1p-100, 0, 0, 0, 0}), []float64{0, 1, 2}, nil)
	if r == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Lsim: response %t err %v", r != nil, err)
	}
	if got := r.Y.RawMatrix().Data[2]; err == nil && got != 0x1p-100 {
		t.Fatalf("Lsim: got %g without warning, want 2^-100", got)
	}
}

func TestTimeResponseScaledTriangularSplit(t *testing.T) {
	sys := mustNew(t, mat.NewDense(3, 3, []float64{-0x1p80, 0, 0, 0, -1, 0.5, 0, 0, -2}), mat.NewDense(3, 1, []float64{0, 0x1p60, 0}), mat.NewDense(1, 3, []float64{0, 0x1p60, 0}), mat.NewDense(1, 1, nil), 0)
	r, err := Lsim(sys, mat.NewDense(2, 1, []float64{1, 1}), []float64{0, 1}, nil)
	if err != nil || r == nil {
		t.Fatalf("Lsim: response %t err %v", r != nil, err)
	}
	want := -math.Expm1(-1)
	if got := math.Ldexp(r.Y.RawMatrix().Data[1], -120); !(math.Abs(got-want) < 1e-12) {
		t.Fatalf("scaled Lsim: got %g want %g", got, want)
	}
}

func TestTimeResponseScaledAutonomousTriangular(t *testing.T) {
	sys := &System{A: mat.NewDense(2, 2, []float64{-0x1p20, .25, 0, -1}), C: mat.NewDense(1, 2, []float64{1, 0})}
	r, err := Lsim(sys, nil, []float64{0, 1}, mat.NewVecDense(2, []float64{0, 1}))
	if r == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Lsim: response %t err %v", r != nil, err)
	}
	want := 0.25 * math.Exp(-1) / (0x1p20 - 1)
	if got := r.Y.RawMatrix().Data[1]; err == nil && !(math.Abs(got-want) < 1e-7*want) {
		t.Fatalf("Lsim: got %g want %g", got, want)
	}
}

func TestTimeResponseScaledExactZeros(t *testing.T) {
	sys := mustNew(t, mat.NewDense(2, 2, []float64{-1, 0, .5, -2}), mat.NewDense(2, 1, []float64{0, 0x1p20}), mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, []float64{1}), 0)
	r, err := Impulse(sys, 1)
	if err != nil || r == nil || !allZeroDense(r.Y) {
		t.Fatalf("Impulse drops continuous D: response %t err %v", r != nil, err)
	}
	sys.InputDelay = []float64{2}
	r, err = Step(sys, 1)
	if err != nil || r == nil || !allZeroDense(r.Y) {
		t.Fatalf("Step before input arrival: response %t err %v", r != nil, err)
	}
}

func TestTimeResponseScaledStiffRange(t *testing.T) {
	_, twin := nearSingularEFold(t, 225)
	// At the last automatic sample, t = 7/λmax, the triangular
	// step is 385.4674482811024. Multiplying by 2^1016 overflows.
	const want = 385.4674482811024
	for _, k := range []int{1015, 1016, 1020} {
		sys := twin.Copy()
		sys.B.Scale(0x1p510, twin.B)
		sys.C.Scale(math.Ldexp(1, k-510), twin.C)
		sys.D.Scale(math.Ldexp(1, k), twin.D)
		r, err := Step(sys, 0)
		if k >= 1016 {
			if r != nil || !errors.Is(err, ErrOverflow) {
				t.Fatalf("2^%d: response %t, error %v", k, r != nil, err)
			}
			continue
		}
		if r == nil || err != nil || !allFiniteDense(r.Y) {
			t.Fatalf("2^%d: response %t, error %v", k, r != nil, err)
		}
		if got := math.Ldexp(r.Y.At(0, len(r.T)-1), -k); !(math.Abs(got-want) <= 1e-7*want) {
			t.Fatalf("2^%d: scaled final sample %g, want %g", k, got, want)
		}
	}
}

func checkScaledFinal(t *testing.T, api string, r *TimeResponse, err error, want float64) {
	t.Helper()
	if r == nil || r.Y == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("%s: response %t err %v", api, r != nil, err)
		return
	}
	got := r.Y.RawMatrix().Data[len(r.T)-1]
	if !isFinite(got) || err == nil && !(math.Abs(got/want-1) <= 1e-7) {
		t.Errorf("%s: got %.16g err %v, want %.16g or an unverified estimate", api, got, err, want)
	}
}

func TestTimeResponseScaledMixedTinySamples(t *testing.T) {
	sys := mustNew(t, mat.NewDense(1, 1, nil), mat.NewDense(1, 1, []float64{0x1p600}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{0x1p-422}), 0)
	grid, u := make([]float64, 257), make([]float64, 257)
	for i := range grid {
		grid[i], u[i] = float64(i)*.25, math.SmallestNonzeroFloat64
	}
	u[256] = 0x1p-24
	r, err := Lsim(sys, mat.NewDense(len(u), 1, u), grid, nil)
	checkScaledFinal(t, "Lsim", r, err, 0x1p-446+0x1p-468)
}

func TestTimeResponseScaledSplitRange(t *testing.T) {
	a := mat.NewDense(4, 4, []float64{
		-0x1p80, 0, 0, 0,
		0, -1, .5, 0,
		0, 0, -2, 0,
		0, 0, 0, -3,
	})
	b := mat.NewDense(4, 1, []float64{0, 0x1p60, 0, 0x1p-1022})
	c := mat.NewDense(1, 4, []float64{0, 0x1p60, 0, 0})
	d := mat.NewDense(1, 1, nil)
	sys := mustNew(t, a, b, c, d, 0)
	r, err := Lsim(sys, mat.NewDense(2, 1, []float64{1, 1}), []float64{0, 1}, nil)
	want := -math.Expm1(-1) * 0x1p120
	checkScaledFinal(t, "capped scale", r, err, want)
	sys = mustNew(t, mat.DenseCopyOf(a.Slice(0, 3, 0, 3)), mat.DenseCopyOf(b.Slice(0, 3, 0, 1)), mat.DenseCopyOf(c.Slice(0, 1, 0, 3)), d, 0)
	sys.InputDelay = []float64{1}
	r, err = Lsim(sys, mat.NewDense(3, 1, []float64{1, 1, 1}), []float64{0, 1, 2}, nil)
	checkScaledFinal(t, "delayed", r, err, want)
}

func TestTimeResponseScaledTriangularDrives(t *testing.T) {
	sys := mustNew(t, mat.NewDense(2, 2, []float64{-1, 0x1p100, 0, -2}), mat.NewDense(2, 1, []float64{0, 0x1p100}), mat.NewDense(1, 2, []float64{0x1p100, 0}), mat.NewDense(1, 1, nil), 0)
	x0 := mat.NewVecDense(2, []float64{0, 0x1p-200})
	want := math.Exp(-1) - math.Exp(-2)
	r, err := Initial(sys, x0, 1)
	checkScaledFinal(t, "Initial", r, err, want)
	r, err = Lsim(sys, mat.NewDense(2, 1, nil), []float64{0, 1}, x0)
	checkScaledFinal(t, "Lsim", r, err, want)
	sys.B.Set(1, 0, 1)
	sys.C.Set(0, 0, 0x1p-100)
	sys.InputDelay = []float64{1}
	r, err = Lsim(sys, mat.NewDense(3, 1, []float64{1, 1, 1}), []float64{0, 1, 2}, nil)
	checkScaledFinal(t, "delayed Lsim", r, err, .5*math.Pow(math.Expm1(-1), 2))
}

func TestTimeResponseScaledSmallInterval(t *testing.T) {
	sys := mustNew(t, mat.NewDense(1, 1, []float64{-0x1p-400}), mat.NewDense(1, 1, []float64{0x1p200}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), 0)
	r, err := Lsim(sys, mat.NewDense(2, 1, []float64{0x1p800, 0x1p800}), []float64{0, 0x1p-700}, mat.NewVecDense(1, []float64{0x1p300}))
	checkScaledFinal(t, "Lsim", r, err, 0x1p301)
}

func TestTimeResponseScaledLargeDrive(t *testing.T) {
	sys := mustNew(t, mat.NewDense(2, 2, []float64{0, 0x1p-600, 0, 0}), mat.NewDense(2, 1, []float64{0, 1}), mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, nil), 0)
	r, err := Lsim(sys, mat.NewDense(2, 1, []float64{0x1p800, 0x1p800}), []float64{0, 1}, mat.NewVecDense(2, []float64{0x1p200, 0}))
	checkScaledFinal(t, "Lsim", r, err, 1.5*0x1p200)
}

func TestLsimScaledTinyInputRetainsStoredTrace(t *testing.T) {
	for _, k := range []int{342, 360, 405} {
		s := mustNew(t, mat.NewDense(1, 1, []float64{math.Ldexp(1, k)}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), 1)
		r, err := Lsim(s, mat.NewDense(5, 1, []float64{0x1p-600, 0, 0, 0, 0}), []float64{0, 1, 2, 3, 4}, nil)
		if r == nil || r.Y.At(0, 4) != math.Ldexp(1, 3*k-600) || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("pole 2^%d: got %v, %v", k, r, err)
		}
	}
}

func TestLsimScaledDescriptorFold(t *testing.T) {
	scalar := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	for _, tc := range []struct{ a, e, d, dt, u, want float64 }{
		{-0x1p-200, 0x1p900, 0x1p-100, 0x1p800, 1, 0x1p-99},
		{-0x1p-600, 0x1p600, 0, 0x1p600, 0x1p-600, 0x1p-600},
		{-0x1p-600, 0x1p600, 0, 0x1p800, 0x1p-600, 0x1p-400},
	} {
		s, err := NewDescriptor(scalar(tc.a), scalar(1), scalar(1), scalar(tc.d), scalar(tc.e), 0)
		if err != nil {
			t.Fatal(err)
		}
		r, err := Lsim(s, mat.NewDense(2, 1, []float64{tc.u, tc.u}), []float64{0, tc.dt}, nil)
		checkScaledFinal(t, "descriptor", r, err, tc.want)
		if r != nil && r.Y.At(0, 1) != tc.want {
			t.Errorf("E=%g: got %g, want %g", tc.e, r.Y.At(0, 1), tc.want)
		}
	}
}

func TestTimeResponseScaledBalancedUpdates(t *testing.T) {
	twin, graded := gradedDiscreteTwin(t)
	u := mat.NewDense(5, 1, []float64{1, -.5, 0, 2, 1})
	grid := uniformGrid(5, twin.Dt)
	for _, free := range []bool{false, true} {
		var x0, g0 *mat.VecDense
		if free {
			x0 = mat.NewVecDense(3, []float64{1, -1, 2})
			g0 = mat.NewVecDense(3, []float64{1, -0x1p520, 0x1p-469})
		}
		want, err := Lsim(twin, u, grid, x0)
		if err != nil {
			t.Fatal(err)
		}
		got, err := Lsim(graded, u, grid, g0)
		if err != nil {
			t.Fatalf("graded Lsim, x0=%t: %v", free, err)
		}
		requireScaledResponse(t, "balanced Lsim", got.Y, want.Y, 0, 1e-12)
	}
}

func TestInitialScaledUnusedDrive(t *testing.T) {
	s := explicitOverflowOracle(t, 0)
	s.D.Set(0, 0, 0x1p1000)
	x := mat.NewVecDense(2, []float64{0x1p-666, -3 * 0x1p-666})
	r, err := Initial(s, x, 2)
	if err != nil || r == nil {
		t.Fatalf("Initial: %v, %v", r, err)
	}
	for i, tau := range r.T {
		want := -.5*math.Exp(-tau) - 1.5*math.Exp(-2*tau)
		if y := math.Ldexp(r.Y.At(0, i), 166); !(math.Abs(y-want) < 1e-12) {
			t.Fatalf("Initial(%g) / 2^-166 = %g, want %g", tau, y, want)
		}
	}
	s.D.Set(0, 0, math.Inf(1))
	if r, err := Initial(s, x, 2); r != nil || !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("non-finite D: %v, %v", r, err)
	}
}

func TestTimeResponseScaledOverflowInOrdinaryHold(t *testing.T) {
	for _, op := range []string{"Step", "Impulse", "Lsim"} {
		t.Run(op, func(t *testing.T) {
			s := mustNew(t, mat.NewDense(2, 2, []float64{1, 0, .25, -2}), mat.NewDense(2, 1, []float64{0x1p510, 0}), mat.NewDense(1, 2, []float64{0x1p511, 0}), mat.NewDense(1, 1, nil), 0)
			run := func() (*TimeResponse, error) {
				switch op {
				case "Step":
					return Step(s, 3)
				case "Impulse":
					return Impulse(s, 3)
				default:
					return Lsim(s, mat.NewDense(4, 1, []float64{1, 1, 1, 1}), []float64{0, 1, 2, 3}, nil)
				}
			}
			if r, err := run(); r != nil || !errors.Is(err, ErrOverflow) {
				t.Fatalf("2^1021: response %t, error %v", r != nil, err)
			}
			s.C.Scale(.25, s.C)
			r, err := run()
			if r == nil || err != nil || !allFiniteDense(r.Y) {
				t.Fatalf("2^1019: response %t, error %v", r != nil, err)
			}
			want := math.Expm1(3)
			if op == "Impulse" {
				want = math.Exp(3)
			}
			if got := math.Ldexp(r.Y.At(0, len(r.T)-1), -1019); !(math.Abs(got-want) <= 1e-7*want) {
				t.Fatalf("2^1019: scaled final sample %g, want %g", got, want)
			}
		})
	}
}

func TestTimeResponseScaledContractiveCycle(t *testing.T) {
	a := mat.NewDense(5, 5, nil)
	a.Set(0, 1, 0x1p300)
	a.Set(1, 0, 0x1p-302)
	s := mustNew(t, a, mat.NewDense(5, 1, []float64{1, 0, 0, 0, 0}), mat.NewDense(1, 5, []float64{1, 0, 0, 0, 0}), mat.NewDense(1, 1, nil), 1)
	r, err := Step(s, 12)
	if err != nil || r == nil {
		t.Fatalf("Step: %v, %v", r, err)
	}
	for k := range r.T {
		want := (1 - math.Pow(.25, float64((k+1)/2))) / .75
		if v := r.Y.At(0, k); v != want {
			t.Errorf("step %d = %g, want %g", k, v, want)
		}
	}
}
