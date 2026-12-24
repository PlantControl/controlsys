package controlsys

import (
	"errors"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestSubnormalDescriptorModalParts(t *testing.T) {
	for _, coupled := range []bool{false, true} {
		sys := mixedOverflowDescriptor(t, 0x1p-1074, 0)
		if coupled {
			sys.E.Set(1, 0, 0x1p-10)
			sys.A.Set(1, 0, 0x1p-11)
		}
		before := sys.Copy()
		ex, err := sys.ToExplicit()
		if !errors.Is(err, ErrAccuracyUnverified) || ex == nil || ex.E != nil || ex.B.At(0, 0)*ex.C.At(0, 0) != 0x1p-464 {
			t.Fatalf("coupled=%t: ToExplicit = %v, %v", coupled, ex, err)
		}
		check := func(name string, dyn, empty *System) {
			t.Helper()
			if dyn == nil || dyn.E != nil || !mat.Equal(dyn.A, ex.A) || !mat.Equal(dyn.B, ex.B) || !mat.Equal(dyn.C, ex.C) || !allZeroDense(dyn.D) {
				t.Errorf("coupled=%t: %s lost the transfer: %v", coupled, name, dyn)
			}
			if n, m, p := empty.Dims(); n != 0 || m != 2 || p != 1 || !allZeroDense(empty.D) {
				t.Errorf("coupled=%t: %s complement = %v", coupled, name, empty)
			}
		}
		stable, err := Stabsep(sys)
		if valueErr(err) != nil {
			t.Fatal(err)
		}
		check("Stabsep", stable.Stable, stable.Unstable)
		slow, err := Modsep(sys, 2)
		if valueErr(err) != nil {
			t.Fatal(err)
		}
		check("Modsep slow", slow.Slow, slow.Fast)
		fast, err := Modsep(sys, 0.5)
		if valueErr(err) != nil {
			t.Fatal(err)
		}
		check("Modsep fast", fast.Fast, fast.Slow)
		if !bitsEqualSystem(sys, before) || !bitsEqualDense(sys.E, before.E) {
			t.Fatal("changed original descriptor")
		}
	}
}

func TestSubnormalDescriptorRetryResidual(t *testing.T) {
	sys := mixedOverflowDescriptor(t, 0x1p-1074, 0)
	sys.E.Set(0, 0, 0x1.8p-10)
	sys.A.Set(0, 0, -0x1.8p-10)
	out, k, err := balancedExplicitForm(sys, "test")
	if err != nil {
		t.Fatal(err)
	}
	// With η = 2^-1074, 1.5η − η rounds to zero even with an FMA.
	x, _, ok := sys.retryOverflowInputs(out, k, nil)
	if ok || x == nil || x.At(0, 0) != 0x1p-1074 {
		t.Fatalf("retry = %v, verified=%t", x, ok)
	}
}

func TestSubnormalDescriptorModalPrecision(t *testing.T) {
	for _, mixed := range []bool{false, true} {
		sys := mixedOverflowDescriptor(t, 0x1p-1074, 0)
		sys.E.Set(0, 0, 0x1.8p-10)
		sys.A.Set(0, 0, -0x1.8p-10)
		if mixed {
			sys.A.Set(1, 1, 0x1p-9)
		}
		check := func(name string, part *System, err error) {
			t.Helper()
			if part == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
				t.Fatalf("%s mixed=%t: %v", name, mixed, err)
			}
			if err != nil {
				return
			}
			const want = 0x1p-464 / 1.5
			gain := real(sepEval320(t, part, 0)[0])
			if !(gain >= want*(1-1e-13) && gain <= want*(1+1e-13)) {
				t.Errorf("%s mixed=%t: first DC gain %g, want %g", name, mixed, gain, want)
			}
		}
		stable, err := Stabsep(sys)
		if stable == nil {
			t.Fatalf("Stabsep: %v", err)
		}
		check("Stabsep", stable.Stable, err)
		slow, err := Modsep(sys, 1.5)
		if slow == nil {
			t.Fatalf("Modsep: %v", err)
		}
		check("Modsep", slow.Slow, err)
	}
}

func TestSubnormalDescriptorModalUnderflow(t *testing.T) {
	sys := underflowDescriptor(t, 0)
	stable, err := Stabsep(sys)
	if valueErr(err) != nil || stable == nil || real(sepEval320(t, stable.Stable, 0)[0]) != 0x1p-80 {
		t.Fatalf("Stabsep: %v, %v", stable, err)
	}
	split, err := Modsep(sys, 2)
	if valueErr(err) != nil || split == nil || real(sepEval320(t, split.Slow, 0)[0]) != 0x1p-80 {
		t.Fatalf("Modsep: %v, %v", split, err)
	}
}

func TestSubnormalDescriptorModalPrecisionReversed(t *testing.T) {
	sys := mixedOverflowDescriptor(t, 0x1p-1074, 0)
	sys.E.Set(0, 0, 0x1.8p-10)
	sys.A.Set(0, 0, 0x1.8p-9)
	sys.C.Set(0, 1, 0x1p-1023)
	sys.D.Set(0, 1, -5)
	before := sys.Copy()
	check := func(name string, first, second *System, err error, d1 float64) {
		t.Helper()
		if first == nil || second == nil || first.n() != 1 || second.n() != 1 ||
			first.D.At(0, 1) != d1 || second.D.At(0, 1) != -5-d1 {
			t.Fatalf("%s: incorrect states or feedthrough: %v, %v", name, first, second)
		}
		if err != nil {
			return
		}
		x, y := sepEval320(t, first, 0), sepEval320(t, second, 0)
		const want = -0x1p-465 / 1.5
		if !(real(y[0])/want >= 1-1e-13 && real(y[0])/want <= 1+1e-13) || real(x[0]) != 0 ||
			real(x[1]) != 0x1p10+d1 || real(y[1]) != -5-d1 {
			t.Errorf("%s: DC contributions = %v, %v", name, x, y)
		}
	}
	stable, err := Stabsep(sys)
	if stable == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Stabsep: %v", err)
	}
	check("Stabsep", stable.Stable, stable.Unstable, err, -5)
	slow, err := Modsep(sys, 1.5)
	if slow == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Modsep: %v", err)
	}
	check("Modsep", slow.Slow, slow.Fast, err, 0)
	if !bitsEqualSystem(sys, before) || !bitsEqualDense(sys.E, before.E) {
		t.Fatal("changed the input descriptor")
	}
}
