package controlsys

import (
	"math"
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
