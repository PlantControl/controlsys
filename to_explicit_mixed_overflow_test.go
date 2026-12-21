package controlsys

import (
	"errors"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func mixedOverflowDescriptor(t *testing.T, small, dt float64) *System {
	t.Helper()
	const e = 0x1p-10
	sys, err := NewDescriptor(mat.NewDense(2, 2, []float64{-e, 0, 0, -e}),
		mat.NewDense(2, 2, []float64{small, 0, 0, 0x1p1023}),
		mat.NewDense(1, 2, []float64{0x1p600, 0}), mat.NewDense(1, 2, nil),
		mat.NewDense(2, 2, []float64{e, 0, 0, e}), dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func TestToExplicitMixedOverflow(t *testing.T) {
	for _, tc := range []struct {
		name        string
		small, gain float64
		warn        bool
	}{
		{"zeroed", 0x1p-800, 0x1p-190, false},
		{"rounded", 3 * 0x1p-51, 3 * 0x1p559, false},
		{"subnormal", 0x1p-1074, 0x1p-464, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sys := mixedOverflowDescriptor(t, tc.small, 0)
			got, err := sys.ToExplicit()
			if got == nil || got.E != nil || (err != nil) != tc.warn || tc.warn && !errors.Is(err, ErrAccuracyUnverified) {
				t.Fatalf("ToExplicit = %v, %v", got, err)
			}
			if v := got.B.At(0, 0) * got.C.At(0, 0); v != tc.gain {
				t.Fatalf("gain = %g, want %g", v, tc.gain)
			}
			if got.B.At(1, 1) == 0 || got.B.At(0, 1) != 0 || got.B.At(1, 0) != 0 ||
				sys.B.At(0, 0) != tc.small || sys.B.At(1, 1) != 0x1p1023 || sys.C.At(0, 0) != 0x1p600 {
				t.Fatal("lost input or mutated original")
			}
		})
	}
}

func TestToExplicitMixedOverflowColumn(t *testing.T) {
	sys := mixedOverflowDescriptor(t, 0x1p-800, 0)
	sys.A.Set(1, 0, 0x1p-11)
	sys.B = mat.NewDense(2, 1, []float64{0x1p-800, 0x1p1023})
	sys.D = mat.NewDense(1, 1, nil)
	got, err := sys.ToExplicit()
	if err != nil || got == nil || got.A.At(1, 0) != 0.5 || got.A.At(0, 1) != 0 || got.B.At(0, 0) != 0x1p-1007 ||
		got.B.At(1, 0) != 0x1p816 || got.C.At(0, 0) != 0x1p817 {
		t.Fatalf("ToExplicit = %v, %v", got, err)
	}
}

func TestSimulateMixedOverflow(t *testing.T) {
	sys := mixedOverflowDescriptor(t, 0x1p-800, 0.25)
	u := mat.NewDense(2, 2, []float64{1, 0, 0, 0})
	resp, err := sys.Simulate(u, nil, &SimulateOpts{FinalState: true})
	if err != nil || resp == nil || resp.Y.At(0, 0) != 0 || resp.Y.At(0, 1) != 0x1p-190 ||
		resp.XFinal == nil || resp.XFinal.AtVec(0) != -0x1p-790 || resp.XFinal.AtVec(1) != 0 {
		t.Fatalf("Simulate = %v, %v", resp, err)
	}
}

func TestDescriptorMixedOverflowConsumers(t *testing.T) {
	sys := mixedOverflowDescriptor(t, 0x1p-610, 0)
	check := func(op string, got *System, err error) {
		t.Helper()
		if err != nil || got == nil || got.E != nil || got.B.At(0, 0)*got.C.At(0, 0) != 1 || got.B.At(0, 1) != 0 {
			t.Fatalf("%s lost 1/(s+1): %v, %v", op, got, err)
		}
	}
	for _, op := range []string{"H2Norm", "HinfNorm", "Norm"} {
		got, err := normExplicitForm(sys, op)
		check(op, got, err)
	}
	stable, err := Stabsep(sys)
	if err != nil {
		t.Fatal(err)
	}
	check("Stabsep", stable.Stable, nil)
	slow, err := Modsep(sys, 2)
	if err != nil {
		t.Fatal(err)
	}
	check("Modsep", slow.Slow, nil)
}

func TestToExplicitMixedOverflowRecovered(t *testing.T) {
	sys := mixedOverflowDescriptor(t, 0x1p-800, 0)
	sys.A = mat.NewDense(2, 2, []float64{-0x1p-70, 0x1p40, 0, -0x1p10})
	sys.E.Set(0, 0, 0x1p-90)
	sys.B.Set(1, 1, 0x1p983)
	if !descriptorERankDeficient(sys.E) || sys.recoveredPencil() == nil {
		t.Fatal("expected full rank only after balancing")
	}
	got, err := sys.ToExplicit()
	if got == nil || valueErr(err) != nil || got.E != nil || got.A.At(0, 1) != 0x1p130 ||
		got.B.At(0, 0)*got.C.At(0, 0) != 0x1p-110 || got.B.At(1, 1) == 0 {
		t.Fatalf("ToExplicit = %v, %v", got, err)
	}
}

// B₁·2^-1024 is exact. The triangular solve would lose its product with
// the multiplier 2^-500 before balancing the explicit realization.
func TestToExplicitMixedOverflowCoupling(t *testing.T) {
	e := mat.NewDense(3, 3, []float64{0x1p-10, 0, 0, 0x1p-510, 0x1p-10, 0, 0, 0, 0x1p-10})
	var a mat.Dense
	a.Scale(-1, e)
	sys, err := NewDescriptor(&a,
		mat.NewDense(3, 2, []float64{1, 0, 0, 0, 0, 0x1p1023}),
		mat.NewDense(1, 3, []float64{0, 0x1p490, 0}),
		mat.NewDense(1, 2, nil), e, 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := sys.ToExplicit()
	if valueErr(err) != nil || got == nil || got.B.At(1, 0)*got.C.At(0, 1) != -1 || got.B.At(1, 1) != 0 {
		t.Fatalf("ToExplicit = %v, %v", got, err)
	}
}
