package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// The first equation is scaled by 2⁻⁸⁰. Its pole is finite and controls
// the entire input response, even though E fails rank as stored.
func gradedRankModel(t *testing.T, pole, dt float64) *System {
	t.Helper()
	const k = 0x1p-80
	sys, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{pole * k, 0.25 * k, 0, -0.25}),
		mat.NewDense(2, 1, []float64{k, 0}),
		mat.NewDense(1, 2, []float64{1, 0}),
		mat.NewDense(1, 1, []float64{0.125}),
		mat.NewDense(2, 2, []float64{k, 0, 0, 1}), dt)
	if err != nil {
		t.Fatal(err)
	}
	if exactMATLABFullRank(t, sys.E) {
		t.Fatal("fixture must fail the stored E rank test")
	}
	return sys
}

func TestDescriptorBalancedRankConsumers(t *testing.T) {
	for _, dt := range []float64{0, 0.1} {
		sys := gradedRankModel(t, 2, dt)
		sys.StateName = []string{"fast", "slow"}
		poles, unverified := checkPolesDetail(t, "graded", sys)
		if unverified {
			t.Fatalf("dt=%g: uncertified count for %v", dt, poles)
		}
		requirePolesMatch(t, poles, []complex128{2, -0.25}, 1e-14)
		if ok, err := sys.IsProper(); err != nil || !ok {
			t.Fatalf("dt=%g: IsProper = %t, %v", dt, ok, err)
		}
		ex, err := sys.ToExplicit()
		if err != nil {
			t.Fatal(err)
		}
		wantA := mat.NewDense(2, 2, []float64{2, 0.25, 0, -0.25})
		wantB := mat.NewDense(2, 1, []float64{1, 0})
		if ex.E != nil || !mat.Equal(ex.A, wantA) || !mat.Equal(ex.B, wantB) || !mat.Equal(ex.C, sys.C) || !mat.Equal(ex.D, sys.D) || ex.Dt != dt {
			t.Fatalf("dt=%g: wrong fold in original coordinates: %+v", dt, ex)
		}
		if len(ex.StateName) != 2 || ex.StateName[0] != "fast" {
			t.Fatalf("fold state names %v", ex.StateName)
		}
		ex.StateName[0] = "renamed"
		if sys.StateName[0] != "fast" {
			t.Fatal("fold aliases caller's state names")
		}
		sep, err := Stabsep(sys)
		if sep == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("dt=%g: Stabsep: %v", dt, err)
		}
		for part, pole := range map[*System]complex128{sep.Stable: -0.25, sep.Unstable: 2} {
			got, err := part.Poles()
			if err != nil {
				t.Fatal(err)
			}
			requirePolesMatch(t, got, []complex128{pole}, 1e-13)
		}
		assertSplitSum(t, "graded", ex, sep.Stable, sep.Unstable)
		step, serr := Step(sys, 0)
		imp, ierr := Impulse(sys, 0)
		if dt == 0 {
			requireAutoHorizon(t, "Step", step, serr, 141, 3.5, []autoHorizonSample{{0, 0.125}, {140, 0.125 + math.Expm1(7)/2}})
			requireAutoHorizon(t, "Impulse", imp, ierr, 141, 3.5, []autoHorizonSample{{0, 1}, {140, math.Exp(7)}})
		} else {
			requireAutoHorizon(t, "Step", step, serr, 11, 1, []autoHorizonSample{{0, 0.125}, {10, 1023.125}})
			requireAutoHorizon(t, "Impulse", imp, ierr, 11, 1, nil)
		}
	}
}

func TestDescriptorBalancedRankSingleSide(t *testing.T) {
	for _, stable := range []bool{true, false} {
		sign := 1.0
		if stable {
			sign = -1
		}
		sys := gradedRankModel(t, sign*2, 0)
		sys.A.Set(1, 1, sign*0.25)
		sep, err := Stabsep(sys)
		if err != nil {
			t.Fatal(err)
		}
		full, gain := sep.Stable, sep.Unstable
		if !stable {
			full, gain = gain, full
		}
		if n, _, _ := gain.Dims(); n != 0 || full.E == nil || !mat.Equal(full.A, sys.A) || !mat.Equal(full.E, sys.E) {
			t.Fatalf("stable=%t: expected exact descriptor plus a static gain", stable)
		}
		if !mat.Equal(sep.Stable.D, sys.D) || sep.Unstable.D.At(0, 0) != 0 {
			t.Fatal("D must go to the stable part")
		}
	}
}

func TestDescriptorBalancedRankFoldRange(t *testing.T) {
	sys := gradedRankModel(t, -2, 0)
	sys.C.Set(0, 0, math.MaxFloat64)
	got, err := sys.ToExplicit()
	if err != nil || !mat.Equal(got.C, sys.C) {
		t.Fatalf("large output map: %v, %v", got, err)
	}
	sys.B.Set(0, 0, math.MaxFloat64)
	if got, err := sys.ToExplicit(); got != nil || !errors.Is(err, ErrOverflow) {
		t.Fatalf("oversize input and output maps: %v, %v", got, err)
	}
	sys = gradedRankModel(t, -0x1p48, 0)
	got, err = sys.ToExplicit()
	if !errors.Is(err, ErrAccuracyUnverified) || got == nil || got.A.At(0, 0) != -0x1p48 {
		t.Fatalf("ill-conditioned balanced fold: %v, %v", got, err)
	}
}

func TestDescriptorBalancedRankDroppedPole(t *testing.T) {
	// Ê₁₁=2⁻⁵⁰ clears the rank floor, but clearing its QZ block
	// still fits the 4(n+5)ε drop budget of Poles.
	sys := polesDetailDescriptor(t, 2, []float64{-0x1p36, 0x1p-7, 0, -1}, []float64{0x1p-64, 0, 0, 1})
	bp, ok := newBalancedPencil(sys.A, sys.E, 2)
	if !ok || bp.lossy || !exactMATLABFullRank(t, bp.e) {
		t.Fatal("fixture needs full rank after balancing")
	}
	p, unverified := checkPolesDetail(t, "near-infinite", sys)
	if !unverified || len(p) != 1 || p[0] != -1 {
		t.Fatalf("near-infinite pole retained or certified: %v, %t", p, unverified)
	}
	if got, err := sys.ToExplicit(); got != nil || !errors.Is(err, ErrDescriptorSingular) {
		t.Fatalf("folded with fewer than n poles: %v, %v", got, err)
	}
}

func TestDescriptorBalancedRankInternalDelayFold(t *testing.T) {
	sys := gradedRankModel(t, -2, 0)
	sys.LFT = &LFTDelay{
		Tau: []float64{0.5},
		B2:  mat.NewDense(2, 1, []float64{0x1p-79, -1}),
		C2:  mat.NewDense(1, 2, []float64{0.5, 3}),
		D12: mat.NewDense(1, 1, nil),
		D21: mat.NewDense(1, 1, nil),
		D22: mat.NewDense(1, 1, nil),
	}
	got, err := sys.ToExplicit()
	if err != nil {
		t.Fatal(err)
	}
	if got.LFT == nil || !mat.Equal(got.LFT.B2, mat.NewDense(2, 1, []float64{2, -1})) || !mat.Equal(got.LFT.C2, sys.LFT.C2) {
		t.Fatalf("internal maps not in the caller's state coordinates: %+v", got.LFT)
	}
}

func TestDampDescriptorBalancedPoles(t *testing.T) {
	// MV6EDX grd/dsc/nse-rot/8 loses a pole as stored. The second
	// model has a non-representable balancing.
	for _, tc := range []struct {
		n          int
		a, e       []float64
		unverified bool
	}{
		{3, []float64{
			-0x1.4be566c8e99b1p+93, -0x1.e8d9360fe5b0ep+71, -0x1.99ed0380fe209p+57,
			-0x1.99ed0380fe209p+78, -0x1.2de39b467dfap+57, -0x1.fa4cf3403bdcdp+42,
			-0x1.e8d9360fe5b33p+78, -0x1.6802f2de7f4f1p+57, -0x1.2de39b467df99p+43,
		}, []float64{0x1p44, 0, 0, 0, 0, 0x1p-9, 0, 0x1p13, 0}, false},
		{2, []float64{1, 1e300, 0x1p-1000, 0x1p-1060}, []float64{1e300, 1, 1e300, 0x1p-1000}, true},
	} {
		sys := polesDetailDescriptor(t, tc.n, tc.a, tc.e)
		want, perr := sys.Poles()
		got, err := Damp(sys)
		if len(want) == 0 || len(got) != len(want) || errors.Is(err, ErrAccuracyUnverified) != tc.unverified || (err == nil) != (perr == nil) {
			t.Fatalf("Damp = %v, %v; Poles = %v, %v", got, err, want, perr)
		}
		for i, z := range want {
			if got[i].Pole != z {
				t.Errorf("Damp[%d] = %v, want %v", i, got[i].Pole, z)
			}
		}
	}
}
