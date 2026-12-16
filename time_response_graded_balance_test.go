package controlsys

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// gradedTwin returns a stable non-symmetric model and its exact
// power-of-two grading x̂ᵢ = 2^rᵢ·xᵢ with B·2^eb and C·2^ec, so that
// y_graded = 2^(eb+ec)·y_twin (RS2HVH).
func gradedTwin(t *testing.T, r []int, eb, ec int) (twin, graded *System) {
	t.Helper()
	A := mat.NewDense(3, 3, []float64{
		-1, 2, 0.5,
		-0.3, -2, 1,
		0.2, -0.4, -3,
	})
	B := mat.NewDense(3, 1, []float64{1, 0.5, -1})
	C := mat.NewDense(1, 3, []float64{1, -1, 0.5})
	D := mat.NewDense(1, 1, []float64{0.25})
	twin, err := New(A, B, C, D, 0)
	if err != nil {
		t.Fatal(err)
	}
	Ag, Bg, Cg := mat.NewDense(3, 3, nil), mat.NewDense(3, 1, nil), mat.NewDense(1, 3, nil)
	for i := range 3 {
		for j := range 3 {
			Ag.Set(i, j, math.Ldexp(A.At(i, j), r[i]-r[j]))
		}
		Bg.Set(i, 0, math.Ldexp(B.At(i, 0), eb+r[i]))
		Cg.Set(0, i, math.Ldexp(C.At(0, i), ec-r[i]))
	}
	Dg := mat.NewDense(1, 1, []float64{math.Ldexp(0.25, eb+ec)})
	graded, err = New(Ag, Bg, Cg, Dg, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !(maxAbsEntry(graded.A) > geevBignum) {
		t.Fatal("fixture A is not graded beyond geevBignum")
	}
	return twin, graded
}

// requireScaledResponse fails unless got·2^-k matches want within tol·peak.
func requireScaledResponse(t *testing.T, name string, got, want *mat.Dense, k int, tol float64) {
	t.Helper()
	r, c := want.Dims()
	if gr, gc := got.Dims(); gr != r || gc != c {
		t.Fatalf("%s: response %dx%d, want %dx%d", name, gr, gc, r, c)
	}
	peak, d := 0.0, 0.0
	for i := range r {
		for j := range c {
			peak = math.Max(peak, math.Abs(want.At(i, j)))
			d = math.Max(d, math.Abs(math.Ldexp(got.At(i, j), -k)-want.At(i, j)))
		}
	}
	if !(d <= tol*peak) {
		t.Errorf("%s: off the twin by %.3g of peak %.3g", name, d/peak, peak)
	}
}

// RS2HVH: a graded A is simulated after exact power-of-two balancing; the
// response is the twin's, scaled, with a nil error where the ZOH model
// passes the DC gate.
func TestTimeResponseGradedBalancedMatchesTwin(t *testing.T) {
	r := []int{0, 500, -480}
	eb, ec := 37, -55
	twin, graded := gradedTwin(t, r, eb, ec)
	k := eb + ec

	step, err := Step(graded, 0)
	if err != nil {
		t.Fatalf("Step: %v", err)
	}
	N := len(step.T)
	ones := mat.NewDense(N, 1, nil)
	for i := range N {
		ones.Set(i, 0, 1)
	}
	ref, err := Lsim(twin, ones, step.T, nil)
	if err != nil {
		t.Fatal(err)
	}
	requireScaledResponse(t, "Step", step.Y, ref.Y, k, 1e-9)

	imp, err := Impulse(graded, 0)
	if err != nil {
		t.Fatalf("Impulse: %v", err)
	}
	refImp, err := Lsim(twin, mat.NewDense(len(imp.T), 1, nil), imp.T, mat.NewVecDense(3, []float64{1, 0.5, -1}))
	if err != nil {
		t.Fatal(err)
	}
	requireScaledResponse(t, "Impulse", imp.Y, refImp.Y, k, 1e-9)

	x0 := mat.NewVecDense(3, nil)
	x0Twin := mat.NewVecDense(3, nil)
	for i := range 3 {
		x0.SetVec(i, math.Ldexp(1, eb+r[i]))
		x0Twin.SetVec(i, 1)
	}
	ini, err := Initial(graded, x0, 0)
	if err != nil {
		t.Fatalf("Initial: %v", err)
	}
	refIni, err := Lsim(twin, mat.NewDense(len(ini.T), 1, nil), ini.T, x0Twin)
	if err != nil {
		t.Fatal(err)
	}
	requireScaledResponse(t, "Initial", ini.Y, refIni.Y, k, 1e-9)

	ts := make([]float64, 101)
	u := mat.NewDense(len(ts), 1, nil)
	for i := range ts {
		ts[i] = 0.05 * float64(i)
		u.Set(i, 0, float64(i%5)-2)
	}
	ls, err := Lsim(graded, u, ts, x0)
	if err != nil {
		t.Fatalf("Lsim: %v", err)
	}
	refLs, err := Lsim(twin, u, ts, x0Twin)
	if err != nil {
		t.Fatal(err)
	}
	requireScaledResponse(t, "Lsim", ls.Y, refLs.Y, k, 1e-9)
}

// gradedDiscreteTwin is the ZOH model at 0.1 of gradedTwin's model and its
// exact grading with r = (0, 520, -470) (RS2HVH).
func gradedDiscreteTwin(t *testing.T) (twin, graded *System) {
	t.Helper()
	r := []int{0, 520, -470}
	twinC, gradedC := gradedTwin(t, r, 0, 0)
	twin, err := twinC.C2D(0.1, C2DOptions{})
	if err != nil {
		t.Fatal(err)
	}
	graded = gradedC.Copy()
	graded.Dt = 0.1
	for i := range 3 {
		for j := range 3 {
			graded.A.Set(i, j, math.Ldexp(twin.A.At(i, j), r[i]-r[j]))
		}
		graded.B.Set(i, 0, math.Ldexp(twin.B.At(i, 0), r[i]))
		graded.C.Set(0, i, math.Ldexp(twin.C.At(0, i), -r[i]))
	}
	return twin, graded
}

// RS2HVH: a discrete graded model is simulated in its balanced coordinates.
func TestTimeResponseGradedDiscreteMatchesTwin(t *testing.T) {
	twin, graded := gradedDiscreteTwin(t)
	got, err := Step(graded, 0)
	if err != nil {
		t.Fatalf("Step: %v", err)
	}
	want, err := Step(twin, got.T[len(got.T)-1])
	if err != nil {
		t.Fatal(err)
	}
	requireScaledResponse(t, "Step", got.Y, want.Y, 0, 1e-12)
}

// RS2HVH: a graded descriptor is not balanced; its response comes with
// ErrAccuracyUnverified.
func TestTimeResponseGradedDescriptorUnverified(t *testing.T) {
	_, graded := gradedTwin(t, []int{0, 500, -480}, 0, 0)
	A, B := mat.DenseCopyOf(graded.A), mat.DenseCopyOf(graded.B)
	A.Scale(2, A)
	B.Scale(2, B)
	E := eyeDense(3)
	E.Scale(2, E)
	desc, err := NewDescriptor(A, B, graded.C, graded.D, E, 0)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := Step(desc, 0)
	if !errors.Is(err, ErrAccuracyUnverified) || resp == nil || !strings.Contains(err.Error(), "descriptor or internal-delay model") {
		t.Fatalf("Step of a graded descriptor: resp %v, err %v; want a response with ErrAccuracyUnverified for the descriptor", resp != nil, err)
	}
}

// RS2HVH: a graded model with a pole at DC has no DC gain to check its ZOH
// model against, so its response is unverified.
func TestTimeResponseGradedIntegratorUnverified(t *testing.T) {
	A := mat.NewDense(2, 2, []float64{0, 0x1p600, 0, -1})
	B := mat.NewDense(2, 1, []float64{0, 0x1p-600})
	C := mat.NewDense(1, 2, []float64{1, 0})
	sys, err := New(A, B, C, mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := Step(sys, 0)
	if !errors.Is(err, ErrAccuracyUnverified) || resp == nil {
		t.Fatalf("Step of a graded integrator: resp %v, err %v; want a response with ErrAccuracyUnverified", resp != nil, err)
	}
	resp, err = Initial(sys, mat.NewVecDense(2, []float64{0, 0x1p-600}), 0)
	if !errors.Is(err, ErrAccuracyUnverified) || resp == nil {
		t.Fatalf("Initial of a graded integrator: resp %v, err %v; want a response with ErrAccuracyUnverified", resp != nil, err)
	}
}

// RS2HVH: a stiff model scaled uniformly in time (lit/nse-rot/1518 with
// A, B by 2^486, C, D by 2^486): its DC gate's bar is far beyond the line,
// and its step response moves by most of its peak between two power-of-two
// coordinate choices; it is returned with ErrAccuracyUnverified.
func TestStepGradedRoundingSensitiveUnverified(t *testing.T) {
	A := mat.NewDense(3, 3, []float64{
		-0x1.b4b66432f0066p+533, -0x1.1bef3ed2c4a55p+534, 0x1.a749d0f8e0973p+533,
		-0x1.1bef3ed2c4a1ap+534, -0x1.7135340b6e9ebp+534, 0x1.1334e8ca60258p+534,
		0x1.a749d0f8e09ap+533, 0x1.1334e8ca6024dp+534, -0x1.9a46e0d24a874p+533,
	})
	B := mat.NewDense(3, 1, []float64{-0x1.fd90c54a827a1p+534, -0x1.4b4d0b12f17bbp+535, 0x1.ede6e69cc06ebp+534})
	C := mat.NewDense(1, 3, []float64{0x1.de000802a8135p+484, -0x1.a0863685c036p+480, -0x1.cc947ef74e9e8p+484})
	D := mat.NewDense(1, 1, []float64{-0x1.2d9e67cb13092p+484})
	sys, err := New(A, B, C, D, 0)
	if err != nil {
		t.Fatal(err)
	}
	g := gradedTimeResponse(sys, nil)
	if !g.graded || g.unverified {
		t.Fatalf("fixture not balanced: graded %v unverified %v (%s)", g.graded, g.unverified, g.why)
	}
	resp, err := Step(sys, 0)
	if !errors.Is(err, ErrAccuracyUnverified) || resp == nil {
		t.Fatalf("Step: resp %v, err %v; want a response with ErrAccuracyUnverified", resp != nil, err)
	}
}

// RS2HVH: where the run in balanced coordinates yields no response, the
// model runs as stored: its response with ErrAccuracyUnverified, or its
// error.
func TestTimeResponseGradedBalancedFailureRunsStored(t *testing.T) {
	_, graded := gradedTwin(t, []int{0, 500, -480}, 0, 0)
	stored := &TimeResponse{T: []float64{0, 1}, Y: mat.NewDense(2, 1, []float64{0, 1})}
	storedErr := error(nil)
	run := func(s *System, _ *mat.VecDense, _ float64) (*TimeResponse, error) {
		if s != graded {
			return nil, fmt.Errorf("balanced: %w", ErrOverflow)
		}
		if storedErr != nil {
			return nil, storedErr
		}
		return stored, nil
	}
	resp, err := gradedRun("Step", graded, nil, 0, true, run)
	if resp != stored || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("resp stored %v, err %v; want the stored response with ErrAccuracyUnverified", resp == stored, err)
	}
	storedErr = fmt.Errorf("stored: %w", ErrOverflow)
	resp, err = gradedRun("Step", graded, nil, 0, true, run)
	if resp != nil || !errors.Is(err, ErrOverflow) || errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("resp %v, err %v; want the stored error", resp != nil, err)
	}
}

// RS2HVH: the run in shifted coordinates must reproduce Y within
// ¼·1e-7·max|Y|; a shifted run moved by 3e-8 of peak leaves the response
// unverified, one moved by 2e-8 keeps it nil.
func TestTimeResponseGradedReproductionLine(t *testing.T) {
	_, graded := gradedTwin(t, []int{0, 500, -480}, 37, -55)
	for _, tc := range []struct {
		move    float64
		wantNil bool
	}{{3e-8, false}, {2e-8, true}} {
		calls := 0
		run := func(s *System, _ *mat.VecDense, tf float64) (*TimeResponse, error) {
			calls++
			r, err := Step(s, tf)
			if err != nil || calls == 1 {
				return r, err
			}
			raw := r.Y.RawMatrix()
			for i := range raw.Data {
				raw.Data[i] *= 1 + tc.move
			}
			return r, nil
		}
		resp, err := gradedRun("Step", graded, nil, 0, true, run)
		if resp == nil || calls != 2 {
			t.Fatalf("move %g: resp %v calls %d, err %v", tc.move, resp != nil, calls, err)
		}
		if tc.wantNil && err != nil {
			t.Errorf("move %g: err %v, want nil", tc.move, err)
		}
		if !tc.wantNil && !errors.Is(err, ErrAccuracyUnverified) {
			t.Errorf("move %g: err %v, want ErrAccuracyUnverified", tc.move, err)
		}
	}
}

// RS2HVH: a graded model whose response exceeds float64 range only once
// mapped back from its balanced coordinates returns ErrOverflow and no
// response.
func TestStepGradedResponseBeyondRangeOverflows(t *testing.T) {
	_, g0 := gradedTwin(t, []int{0, 500, -480}, 0, 0)
	B, C := mat.DenseCopyOf(g0.B), mat.DenseCopyOf(g0.C)
	B.Scale(0x1p520, B)
	C.Scale(0x1p540, C)
	graded, err := New(g0.A, B, C, mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	if g := gradedTimeResponse(graded, nil); g.unverified || g.scale == 0 {
		t.Fatalf("fixture: unverified %v scale %d, want balanced with a scale", g.unverified, g.scale)
	}
	resp, err := Step(graded, 0)
	if !errors.Is(err, ErrOverflow) || resp != nil {
		t.Fatalf("Step: resp %v, err %v; want ErrOverflow and no response", resp != nil, err)
	}
}

// RS2HVH: planted/33 (grad) passes the DC gate, but the gate's bar is far
// above the 1e-7 line of its DC gain, so the gate does not resolve the
// response to that line; Step returns it with ErrAccuracyUnverified.
func TestStepGradedDCBarBeyondLineUnverified(t *testing.T) {
	A := mat.NewDense(5, 5, []float64{
		-0x1.ac784e37d7789p-02, 0, 0x1.a720d29466fa1p-377, 0, 0,
		0x1.167999fb26a3dp+650, -0x1.b1c91f127434ep+00, 0x1.0d9196e9cd1ap+269, 0, 0x1.21ea7d13778cap+350,
		0, 0, -0x1.2f61066fbc1f8p-01, 0, 0,
		-0x1.3e44a14dd4c7cp-264, 0x1.6259c4a69f55bp-916, -0x1.048f54b749b4p-641, -0x1.e14ad3294fd21p+00, 0x1.912ae958facb6p-566,
		-0x1.c649df708f6p+296, 0, 0x1.96d7ab4d06ffp-78, 0, -0x1.b3fcde0822b7ap+50,
	})
	B := mat.NewDense(5, 2, []float64{
		0x1.63d1c8c073c91p-220, 0x1.18af982ff10c8p-219,
		-0x1.3f1acb3ed6eep+431, 0x1.402fe80f69c94p+432,
		0, 0,
		0x1.21bd1423bb43ep-483, -0x1.db18de3729901p-483,
		0x1.e2a22fae5e4eep+127, -0x1.0976601d5b47ep+131,
	})
	C := mat.NewDense(2, 5, []float64{
		-0x1.c817115422b63p+188, 0x1.42d8bb2e18c05p-461, 0x1.9f1c710d9205p-188, 0x1.ff960184ca3abp+453, 0x1.df5c4c24a8caap-112,
		0x1.939242c2b06d4p+187, -0x1.c7754f9f28181p-461, -0x1.d1e2f71ccc47p-189, 0x1.002ff166ddf67p+454, 0x1.2d6cb522ceaf6p-112,
	})
	sys, err := New(A, B, C, mat.NewDense(2, 2, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := Step(sys, 0)
	if !errors.Is(err, ErrAccuracyUnverified) || resp == nil || !strings.Contains(err.Error(), "exceeds the 1e-7 line") {
		t.Fatalf("Step: resp %v, err %v; want a response with ErrAccuracyUnverified, DC bar beyond the line", resp != nil, err)
	}
}

// RS2HVH: a power-of-two shift leaves a discrete recursion's rounding as
// it is, so a discrete model is reproduced in coordinates that round its
// entries differently.
func TestTimeResponseGradedDiscreteReproducedRounded(t *testing.T) {
	_, d := gradedDiscreteTwin(t)
	g := gradedTimeResponse(d, nil)
	if g.unverified {
		t.Fatalf("fixture unverified: %s", g.why)
	}
	var second *System
	calls := 0
	run := func(s *System, _ *mat.VecDense, tf float64) (*TimeResponse, error) {
		calls++
		if calls == 2 {
			second = s
		}
		return Step(s, tf)
	}
	if _, err := gradedRun("Step", d, nil, 0, true, run); err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatal(err)
	}
	if second == nil {
		t.Fatalf("no reproduction run (calls %d)", calls)
	}
	rounded := false
	n, _, _ := d.Dims()
	for i := range n {
		for j := range n {
			a, b := g.sys.A.At(i, j), second.A.At(i, j)
			if a != 0 && b != 0 {
				if _, e := math.Frexp(b / a); math.Ldexp(1, e-1) != math.Abs(b/a) {
					rounded = true
				}
			}
		}
	}
	if !rounded {
		t.Error("discrete reproduction ran in power-of-two coordinates")
	}
}

// RS2HVH: a continuous model is reproduced in coordinates shifted from the
// balanced ones by powers of two other than 1.
func TestTimeResponseGradedReproducedShifted(t *testing.T) {
	_, graded := gradedTwin(t, []int{0, 500, -480}, 0, 0)
	g := gradedTimeResponse(graded, nil)
	var second *System
	calls := 0
	run := func(s *System, _ *mat.VecDense, tf float64) (*TimeResponse, error) {
		calls++
		if calls == 2 {
			second = s
		}
		return Step(s, tf)
	}
	if _, err := gradedRun("Step", graded, nil, 0, true, run); err != nil {
		t.Fatal(err)
	}
	if second == nil {
		t.Fatalf("no reproduction run (calls %d)", calls)
	}
	moved := false
	for i := range 3 {
		for j := range 3 {
			a, b := g.sys.A.At(i, j), second.A.At(i, j)
			if a == 0 {
				continue
			}
			r := math.Abs(b / a)
			if f, _ := math.Frexp(r); f != 0.5 {
				t.Fatalf("A[%d,%d] ratio %g is not a power of two", i, j, r)
			}
			moved = moved || r != 1
		}
	}
	if !moved {
		t.Error("reproduction ran in the balanced coordinates themselves")
	}
}

// RS2HVH, 3YL2XH: nse-twin/8 scaled in time by 2^644 passes the DC gate
// and its shifted reproduction. Initial's free exponential was one
// exponential of the stiff A, 0.11 of peak off the exact free response,
// while Lsim from x0 was not; it now takes the split hold of Lsim and
// returns nil within 1e-10 of Lsim from x0. The Lsim cross-check still
// refuses a free response moved by 1e-6 of its peak.
func TestInitialGradedLsimCrossCheck(t *testing.T) {
	A := mat.NewDense(3, 3, []float64{
		-0x1.8ff46deea735bp+644, 0x1.6354ab0ccc387p+643, -0x1.547ff57026286p+642,
		0, -0x1.075bd40ee2bddp+645, -0x1.a19bfa20b8a2p+641,
		0, 0, -0x1.249b70255c578p+696,
	})
	B := mat.NewDense(3, 1, []float64{-0x1.2a6613e5c0fbp+332, 0x1.cc8e59ca68f22p+332, 0x1.497098b0be053p+382})
	C := mat.NewDense(1, 3, []float64{-0x1.9094b0313bb4cp+296, 0x1.fc60382891e68p+296, -0x1.873df6af2734p+292})
	D := mat.NewDense(1, 1, []float64{-0x1.3d450652b4669p-18})
	sys, err := New(A, B, C, D, 0)
	if err != nil {
		t.Fatal(err)
	}
	x0 := mat.NewVecDense(3, []float64{1, 1, 1})
	resp, err := Initial(sys, x0, 0)
	if err != nil || resp == nil {
		t.Fatalf("Initial: resp %v, err %v; want nil", resp != nil, err)
	}
	free := *sys
	free.B, free.D = mat.NewDense(3, 1, nil), mat.NewDense(1, 1, nil)
	ls, err := Lsim(&free, mat.NewDense(len(resp.T), 1, nil), resp.T, x0)
	if err != nil {
		t.Fatalf("Lsim from x0: %v", err)
	}
	if gap, ok := timeResponseGap(resp, ls); !ok || !(gap <= 1e-10) {
		t.Fatalf("Initial off Lsim from x0 by %.3g of its peak", gap)
	}
	g := gradedTimeResponse(sys, x0)
	inner, err := initial(g.sys, g.x0, resp.T[len(resp.T)-1])
	if err != nil {
		t.Fatal(err)
	}
	if err := g.freeAgrees(inner); err != nil {
		t.Fatalf("cross-check of the balanced run: %v", err)
	}
	peak := mat.Max(inner.Y)
	if p := -mat.Min(inner.Y); p > peak {
		peak = p
	}
	inner.Y.Set(0, len(inner.T)/2, inner.Y.At(0, len(inner.T)/2)+1e-6*peak)
	if err := g.freeAgrees(inner); err == nil || !strings.Contains(err.Error(), "differs from Lsim from x0") {
		t.Fatalf("cross-check of a response moved by 1e-6: %v; want it refused", err)
	}
}
