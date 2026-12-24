package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// UT2VKR: FreqResponse consumers keep a response left unverified
// (ErrAccuracyUnverified) and return it with that error; a hard error still
// returns no value.

// unverifiedAtDC has an integrator whose residue is just above rounding: its
// response at DC is unverified, and close to 1/(s+2) elsewhere.
func unverifiedAtDC(t *testing.T) (*System, []float64, *FreqResponseMatrix) {
	t.Helper()
	sys, err := NewFromSlices(2, 1, 1, []float64{-1, 1, 1, -1}, []float64{1, -(1 - 0x1.8p-44)}, []float64{1, 0}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	sys.InputName, sys.OutputName = []string{"u"}, []string{"y"}
	omega := []float64{0, 1}
	ref, err := sys.FreqResponse(omega)
	if ref == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("FreqResponse = %v, %v; want value with ErrAccuracyUnverified", ref, err)
	}
	return sys, omega, ref
}

// singularEverywhere is det(sE − A) ≡ 0: FreqResponse returns
// ErrSingularTransform with no value.
func singularEverywhere(t *testing.T) *System {
	t.Helper()
	sys, err := NewDescriptor(mat.NewDense(1, 1, nil), mat.NewDense(1, 1, []float64{1}),
		mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	sys.InputName, sys.OutputName = []string{"u"}, []string{"y"}
	return sys
}

func certifiedLag(t *testing.T, pole, gain float64) *System {
	t.Helper()
	sys, err := NewFromSlices(1, 1, 1, []float64{-pole}, []float64{1}, []float64{gain}, []float64{0.5}, 0)
	if err != nil {
		t.Fatal(err)
	}
	sys.InputName, sys.OutputName = []string{"u"}, []string{"y"}
	return sys
}

func sameBits(a, b float64) bool { return math.Float64bits(a) == math.Float64bits(b) }

func sameComplexBits(a, b complex128) bool {
	return sameBits(real(a), real(b)) && sameBits(imag(a), imag(b))
}

func wantUnverified(t *testing.T, op string, value bool, err error) {
	t.Helper()
	if !value || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("%s: value %v, err %v; want value with ErrAccuracyUnverified", op, value, err)
	}
}

func wantHardError(t *testing.T, op string, value bool, err error) {
	t.Helper()
	if value || err == nil || errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("%s: value %v, err %v; want no value with a hard error", op, value, err)
	}
}

func TestBodeNicholsSigmaKeepUnverifiedResponse(t *testing.T) {
	sys, omega, ref := unverifiedAtDC(t)
	want := bodeResultFromResponse(ref.Omega, ref.Data, ref.P, ref.M, nil, nil)

	bode, err := sys.Bode(omega, 0)
	wantUnverified(t, "Bode", bode != nil, err)
	if !slices.EqualFunc(bode.magDB, want.magDB, sameBits) || !slices.EqualFunc(bode.phase, want.phase, sameBits) {
		t.Errorf("Bode = %v %v, want %v %v from FreqResponse", bode.magDB, bode.phase, want.magDB, want.phase)
	}

	nichols, err := sys.Nichols(omega, 0)
	wantUnverified(t, "Nichols", nichols != nil, err)
	if !slices.EqualFunc(nichols.magDB, want.magDB, sameBits) {
		t.Errorf("Nichols gain = %v, want %v", nichols.magDB, want.magDB)
	}
	for k := range omega {
		shift := math.Ceil(want.phase[0]/360) * 360
		if got := nichols.PhaseAt(k, 0, 0); !sameBits(got, want.phase[k]-shift) {
			t.Errorf("Nichols phase[%d] = %v, want %v", k, got, want.phase[k]-shift)
		}
	}

	sigma, err := sys.Sigma(omega, 0)
	wantUnverified(t, "Sigma", sigma != nil, err)
	for k := range omega {
		if got, w := sigma.At(k, 0), cmplx.Abs(ref.At(k, 0, 0)); !sameBits(got, w) {
			t.Errorf("Sigma[%d] = %v, want %v", k, got, w)
		}
	}
}

func TestNyquistFRDKeepUnverifiedResponse(t *testing.T) {
	sys, omega, ref := unverifiedAtDC(t)

	ny, err := sys.Nyquist(omega, 0)
	wantUnverified(t, "Nyquist", ny != nil, err)
	for k := range omega {
		if !sameComplexBits(ny.Contour[k], ref.At(k, 0, 0)) {
			t.Errorf("Nyquist contour[%d] = %v, want %v", k, ny.Contour[k], ref.At(k, 0, 0))
		}
	}
	if !sameComplexBits(ny.ContourN[0], cmplx.Conj(ref.At(1, 0, 0))) {
		t.Errorf("Nyquist contourN[0] = %v, want %v", ny.ContourN[0], cmplx.Conj(ref.At(1, 0, 0)))
	}

	frd, err := sys.FRD(omega)
	wantUnverified(t, "FRD", frd != nil, err)
	for k := range omega {
		if !sameComplexBits(frd.Response[k][0][0], ref.At(k, 0, 0)) {
			t.Errorf("FRD[%d] = %v, want %v", k, frd.Response[k][0][0], ref.At(k, 0, 0))
		}
	}
}

func TestModelArrayFreqResponseKeepsUnverifiedModel(t *testing.T) {
	sys, omega, ref := unverifiedAtDC(t)
	lag := certifiedLag(t, 2, 3)
	arr, err := NewModelArray([]int{3}, []*System{lag, sys, nil})
	if err != nil {
		t.Fatal(err)
	}
	out, err := arr.FreqResponse(omega)
	wantUnverified(t, "ModelArray.FreqResponse", out != nil, err)
	got, gerr := out.ResponseFlat(1)
	if gerr != nil || !slices.EqualFunc(got.Data, ref.Data, sameComplexBits) {
		t.Errorf("model 1 = %v, %v; want %v", got, gerr, ref.Data)
	}
	if first, ferr := out.ResponseFlat(0); ferr != nil || first == nil {
		t.Errorf("model 0 = %v, %v; want its response", first, ferr)
	}
	if _, verr := out.ResponseFlat(2); !errors.Is(verr, ErrVoidModel) {
		t.Errorf("void slot: %v, want ErrVoidModel", verr)
	}

	hard, err := NewModelArray([]int{2}, []*System{sys, singularEverywhere(t)})
	if err != nil {
		t.Fatal(err)
	}
	out, err = hard.FreqResponse(omega)
	wantHardError(t, "ModelArray.FreqResponse after unverified", out != nil, err)
}

func TestFreqResponseConsumersHardErrorNoValue(t *testing.T) {
	sys := singularEverywhere(t)
	omega := []float64{1e-18, 1}
	singular := func(op string, value bool, err error) {
		t.Helper()
		wantHardError(t, op, value, err)
		if !errors.Is(err, ErrSingularTransform) {
			t.Errorf("%s: %v, want FreqResponse's ErrSingularTransform", op, err)
		}
	}
	bode, err := sys.Bode(omega, 0)
	singular("Bode", bode != nil, err)
	nichols, err := sys.Nichols(omega, 0)
	singular("Nichols", nichols != nil, err)
	sigma, err := sys.Sigma(omega, 0)
	singular("Sigma", sigma != nil, err)
	frd, err := sys.FRD(omega)
	singular("FRD", frd != nil, err)
	ny, err := sys.Nyquist(omega, 0)
	wantHardError(t, "Nyquist", ny != nil, err)
}

func TestTuningGoalHardErrorNoValue(t *testing.T) {
	lag := certifiedLag(t, 2, 3)
	for name, g := range map[string]func() (TuningGoal, error){
		"singular WR":     func() (TuningGoal, error) { return NewWeightedGainGoal("u", "y", lag, singularEverywhere(t)) },
		"singular system": func() (TuningGoal, error) { return NewGainGoal("u", "y", 2) },
	} {
		goal, err := g()
		if err != nil {
			t.Fatal(err)
		}
		if goal, err = goal.WithFocus(0.1, 10); err != nil {
			t.Fatal(err)
		}
		sys := lag
		if name == "singular system" {
			sys = singularEverywhere(t)
		}
		res, err := goal.Evaluate(sys)
		wantHardError(t, name, res.GoalName != "", err)
	}
}

// cycleLaplacianModel is the order-(k+1) model whose first k states form
// −L, L the Laplacian of a k-cycle (an exact eigenvalue at 0, irreducible),
// and whose last state is a decoupled stable pole.
func cycleLaplacianModel(t *testing.T, k int) *System {
	t.Helper()
	n := k + 1
	a := make([]float64, n*n)
	for i := range k {
		a[i*n+i] = -2
		a[i*n+(i+1)%k] = 1
		a[i*n+(i+k-1)%k] = 1
	}
	a[k*n+k] = -1
	b, c := make([]float64, n), make([]float64, n)
	for i := range n {
		b[i], c[i] = 1, 1
	}
	b[1] = 0.5
	c[2] = -0.25
	sys, err := NewFromSlices(n, 1, 1, a, b, c, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}
