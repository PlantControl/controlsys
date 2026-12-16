package controlsys

import (
	"cmp"
	"math"
	"math/cmplx"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// nearInfiniteQZ is a hand-built QZ: a 1×1 block of cost 1 at 0.5, a pair
// ±i·0.25 + 2 of cost hypot(pair), 1×1 blocks at 3 and 4 of costs c3, c4,
// and a β = 0 block.
func nearInfiniteQZ(pair, c3, c4 float64) (pencilQZ, []complex128) {
	n := 6
	qz := pencilQZ{
		alphar: []float64{0.5, 2 * pair, 2 * pair, 3 * c3, 4 * c4, 1},
		alphai: []float64{0, 0.25 * pair, -0.25 * pair, 0, 0, 0},
		beta:   []float64{1, pair, pair, c3, c4, 0},
		t:      make([]float64, n*n),
		whole:  true,
	}
	for i, v := range []float64{1, pair, pair, c3, c4, 0} {
		qz.t[i*n+i] = v
	}
	return qz, finitePoles(qz.alphar, qz.alphai, qz.beta, 0)
}

func TestDropNearInfiniteClearsCheapBlocks(t *testing.T) {
	qz, poles := nearInfiniteQZ(1e-20, 3e-11, 4e-11)
	if len(poles) != 5 {
		t.Fatalf("setup: %d finite poles, want 5", len(poles))
	}
	pick := func(idx ...int) []complex128 {
		out := []complex128{}
		for _, i := range idx {
			out = append(out, poles[i])
		}
		return out
	}
	for _, tc := range []struct {
		budget float64
		want   []complex128
	}{
		{1e-21, poles},
		{1e-11, pick(0, 3, 4)},
		{4.5e-11, pick(0, 4)},
		{5.1e-11, pick(0)},
		{2, pick()},
	} {
		got := dropNearInfinite(slices.Clone(poles), qz, 6, tc.budget)
		if got == nil || !slices.Equal(got, tc.want) {
			t.Errorf("budget %g: got %v, want %v", tc.budget, got, tc.want)
		}
	}
}

func TestDropNearInfiniteKeepsUnmatchedPoles(t *testing.T) {
	qz, poles := nearInfiniteQZ(1e-20, 3e-11, 4e-11)
	lone := slices.DeleteFunc(slices.Clone(poles), func(p complex128) bool { return imag(p) < 0 })
	if got := dropNearInfinite(slices.Clone(lone), qz, 6, 1e-11); !slices.Equal(got, lone) {
		t.Errorf("half pair: got %v, want the pair kept", got)
	}
	fold := append(slices.Clone(poles), 7)
	if got := dropNearInfinite(fold, qz, 6, 0.5); !slices.Equal(got, []complex128{poles[0], 7}) {
		t.Errorf("fold value: got %v, want [%v 7]", got, poles[0])
	}
	qz.whole = false
	if got := dropNearInfinite(slices.Clone(poles), qz, 6, 1); !slices.Equal(got, poles) {
		t.Errorf("deflated: got %v, want all kept", got)
	}
}

// A graded singular descriptor (census grd/sing/matched/1, arm64 literals):
// E spans 2^±11 with two zero rows. The stored rank floor of E drops two O(1)
// poles near 1 as infinite and returns 5 of the 7 finite exact poles with
// nil, two of them misplaced; the balanced pencil, its rank floor measured there, keeps all 7
// (MV6EDX). exact holds the census oracle roots (Aberth, 256+ bits).
func TestPolesGradedSingularDescriptorKeepsFinitePoles(t *testing.T) {
	A := denseFromHex(t, 9, []string{
		"0x1.ffae27f155284p-12", "0x1.340abd913f3bp+25", "0x1.ff811fb8fa027p+16", "-0x1.7f013ad2f5aefp-20", "0x1p-06", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x1.ff023f71f404ep+10", "0x1.a8ad4582a5bcap+02", "-0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "-0x1.a8ad4582a5bcap-26", "0x1.ff023f71f404ep-16", "-0x1.7f013ad2f5aefp-50", "0x1p-36", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x1.ff2cab9ab7afap-24", "0x1.42a5ea81b98f3p-23", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "-0x1.42a5ea81b98f3p-44", "0x1.ff2cab9ab7afap-25", "0x1.01de064c488a8p-22", "0x1.ffec0c4a76d2ep+10", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1.ffd81894eda5bp-04", "0x1.fc2323ba296fdp+29", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "-0x1.fc2323ba296fdp-12", "0x1.ffd81894eda5bp+39", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p+19", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p-14",
	})
	E := denseFromHex(t, 9, []string{
		"0x1p-11", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x1p+11", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x1p-15", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x1p-23", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p-24", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p-03", "0x0p+00", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p+40", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p-06",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00",
	})
	sys, err := NewDescriptor(A, mat.NewDense(9, 1, nil), mat.NewDense(1, 9, nil), mat.NewDense(1, 1, nil), E, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	stored, err := storedGeneralizedPoles(A, E, 9)
	if err != nil {
		t.Fatal(err)
	}
	if len(stored) != 5 {
		t.Fatalf("setup: %d stored poles, want 5", len(stored))
	}
	exact := []complex128{
		complex(0.9983876825679936, 0.0012308048612169025), complex(0.9983876825679936, -0.0012308048612169025),
		complex(0.9980640246012713, 0.0016200135875459203), complex(0.9980640246012713, -0.0016200135875459203),
		complex(0.9996955568120244, 0.0019383898311757235), complex(0.9996955568120244, -0.0019383898311757235),
		0.9993755800338282,
	}
	got, err := sys.Poles()
	if err != nil {
		t.Fatal(err)
	}
	requirePolesMatch(t, got, exact, 1e-6)
}

// pencilPoles marks the poles of a staircase-deflated block as not those of
// the whole-pencil QZ, so dropNearInfinite leaves them: an index-2 chain
// beside a finite pole at 2 takes the deflated path.
func TestPencilPolesDeflatedNotWhole(t *testing.T) {
	A := mat.NewDense(3, 3, []float64{1, 0, 0, 0, 1, 0, 0, 0, 2})
	E := mat.NewDense(3, 3, []float64{0, 1, 0, 0, 0, 0, 0, 0, 1})
	poles, qz, err := pencilPoles(A, E, 3)
	if err != nil {
		t.Fatal(err)
	}
	if qz.whole || len(poles) != 1 || poles[0] != 2 {
		t.Errorf("poles %v whole %v, want [2] from the deflated block", poles, qz.whole)
	}
	A2 := mat.NewDense(2, 2, []float64{1, 0, 0, 2})
	E2 := mat.NewDense(2, 2, []float64{1, 0, 0, 1})
	if _, qz, err := pencilPoles(A2, E2, 2); err != nil || !qz.whole {
		t.Errorf("identity E: whole %v, %v, want true", qz.whole, err)
	}
}

// A graded discrete descriptor plant (PC5MJF census grd/nsdz/56) with exact
// poles −1.19 and about −5.5e14, both outside the unit circle. The huge
// one's QZ block costs more than 4(n+5)ε‖Ê‖F, the rounding bar of IsStable
// and Nyquist, though less than the Poles bar, so it stays finite and their
// counts see both unstable poles (MV6EDX).
func TestPolesDescriptorHugePoleBeyondDropBarKept(t *testing.T) {
	A := denseFromHex(t, 2, []string{
		"-0x1.9d0cb5bef5bbp-03", "-0x1.5b4e1a06335b5p-39",
		"0x1.1f35cd6d719a6p+09", "0x1.85b297f086b41p-30",
	})
	E := denseFromHex(t, 2, []string{
		"0x1.74ec2d2a68554p-03", "0x1.099c890e4b5f7p-46",
		"-0x1.e9c855c464273p+08", "-0x1.5cd81bbd16c1ep-35",
	})
	B := rectFromHex(t, 2, 1, []string{"0x1.77e0bbfad8052p-20", "-0x1.a54519796412ep-13"})
	C := rectFromHex(t, 1, 2, []string{"0x1.a9f4fdecbed4cp+20", "-0x1.b58db0e4bc57p-17"})
	sys, err := NewDescriptor(A, B, C, rectFromHex(t, 1, 1, []string{"-0x1.ff48681716914p-03"}), E, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	p, err := sys.Poles()
	if err != nil || len(p) != 2 {
		t.Fatalf("Poles = %v, %v, want 2 poles, nil", p, err)
	}
	slices.SortFunc(p, func(a, b complex128) int { return cmp.Compare(cmplx.Abs(a), cmplx.Abs(b)) })
	if math.Abs(real(p[0])+1.18993) > 1e-4 || imag(p[0]) != 0 || real(p[1]) > -1e14 || imag(p[1]) != 0 {
		t.Errorf("Poles = %v, want −1.18993 and about −5.5e14", p)
	}
	if ok, err := sys.IsStable(); ok || err != nil {
		t.Errorf("IsStable = %v, %v, want false, nil", ok, err)
	}
}
