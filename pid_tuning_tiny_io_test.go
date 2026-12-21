package controlsys

import (
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestPidtuneTinyEquivalentIO(t *testing.T) {
	base := stiffPlantedCase(rand.New(rand.NewPCG(10, 0x5713ff)))
	for _, wc := range []float64{0, 0.5} {
		ref := pow2ScaledSystem(t, base, 0, -502, -502, nil)
		want, err := Pidtune(ref, PidtunePI, wc, nil)
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range []int{-1011, -980, -700, -500, -105, 7} {
			sys := pow2ScaledSystem(t, base, 0, e, -1004-e, nil)
			before := sys.Copy()
			got, err := Pidtune(sys, PidtunePI, wc, nil)
			if err != nil {
				t.Errorf("wc %g B exponent %d: %v", wc, e, err)
				continue
			}
			if !(math.Abs(got.Kp/want.Kp-1) < 1e-10 && math.Abs(got.Ki/want.Ki-1) < 1e-10) {
				t.Errorf("wc %g B exponent %d: Kp %.15g Ki %.15g want %.15g %.15g", wc, e, got.Kp, got.Ki, want.Kp, want.Ki)
			}
			if !mat.Equal(before.A, sys.A) || !mat.Equal(before.B, sys.B) || !mat.Equal(before.C, sys.C) || !mat.Equal(before.D, sys.D) {
				t.Fatal("input changed")
			}
		}
	}
}

func TestIONormalisedTinyChannels(t *testing.T) {
	for _, c := range []struct{ eb, ec int }{{-480, -480}, {0, -900}, {-900, 0}, {-600, 600}, {600, -600}} {
		sys := cubeLoop(t, c.eb, c.ec, c.eb+c.ec < 0)
		io := ioNormalised(sys)
		if io == nil || io.k != c.eb+c.ec {
			t.Errorf("missing normalisation for %v: %v", c, io)
			continue
		}
		if maxAbsEntry(io.sys.B) != 1 || maxAbsEntry(io.sys.C) != 1 {
			t.Errorf("B or C not normalised: %v", c)
		}
		e, err := newSISOEval(sys)
		if err != nil {
			t.Fatal(err)
		}
		h, ok := e.ioAt(e.td.frequencyPoint(math.Sqrt(3)))
		target := -math.Ldexp(1, io.k-3)
		if !ok || !(cmplx.Abs(h-complex(target, 0)) <= 1e-13*math.Abs(target)) {
			t.Errorf("B,C %v h=%v want %g", c, h, target)
		}
		if e.overflowCrossing(math.Sqrt(3)) {
			t.Fatal("underflow classified as an overflow")
		}
	}
	s := cubeLoop(t, -600, -600, false)
	r := ioNormalised(s)
	if r == nil || r.k != -1200 {
		t.Fatal("missing normalisation")
	}
	if h, ok := r.scaleUp(complex(1, 0x1p200)); ok || h != 0 {
		t.Fatalf("lost real part: %v %v", h, ok)
	}
	if h, ok := r.scaleUp(complex(0x1p126, -0x1p130)); !ok || h != complex(0x1p-1074, -0x1p-1070) {
		t.Fatalf("exact round trip: %v %v", h, ok)
	}
	s.D = mat.NewDense(1, 1, []float64{1})
	if ioNormalised(s) != nil {
		t.Fatal("scaled D overflows")
	}
}

func TestIONormalisedStridedModel(t *testing.T) {
	s := cubeLoop(t, -700, 0, false)
	a := mat.NewDense(3, 4, nil)
	a.Copy(s.A)
	for i := range 3 {
		a.Set(i, 3, 0x1p980)
	}
	s.A = a.Slice(0, 3, 0, 3).(*mat.Dense)
	b := mat.NewDense(3, 2, nil)
	b.Copy(s.B)
	for i := range 3 {
		b.Set(i, 1, 0x1p910)
	}
	s.B = b.Slice(0, 3, 0, 1).(*mat.Dense)
	io := ioNormalised(s)
	if io == nil || io.k != -700 || maxAbsEntry(io.sys.B) != 1 {
		t.Fatalf("strided model: %+v", io)
	}
	ref := cubeLoop(t, -26, 0, false)
	if ioNormalised(ref) != nil {
		t.Fatal("scaled at threshold")
	}
}

func TestPidtuneEquivalentLoopCrossings(t *testing.T) {
	base := stiffPlantedCase(rand.New(rand.NewPCG(10, 0x5713ff)))
	want, err := Pidtune(base, PidtunePI, 0.42179818379497885, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, pair := range [][2]int{{0, 0}, {-24, 24}, {-25, 25}, {-500, 500}, {500, -500}, {500, 518}, {-1011, 7}, {7, -1011}} {
		b, c := pair[0], pair[1]
		sys := pow2ScaledSystem(t, base, 0, b, c, nil)
		got, err := Pidtune(sys, PidtunePI, 0, nil)
		if err != nil {
			t.Errorf("B,C %v: %v", pair, err)
			continue
		}
		kp, ki := math.Ldexp(got.Kp, b+c), math.Ldexp(got.Ki, b+c)
		if !(math.Abs(kp/want.Kp-1) < 1e-10 && math.Abs(ki/want.Ki-1) < 1e-10) {
			t.Errorf("B,C %v: normalized Kp %g Ki %g want %g %g", pair, kp, ki, want.Kp, want.Ki)
		}
	}
}
