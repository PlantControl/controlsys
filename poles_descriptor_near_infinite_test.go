package controlsys

import (
	"cmp"
	"math"
	"math/cmplx"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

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
