package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// integratorDescriptor has an exact pole at s = 0 (first column of A
// zero) and an ill-conditioned triangular E; with decoupled it has a
// second output reached only by a state no path joins to the integrator.
func integratorDescriptor(t *testing.T, decoupled bool) *System {
	t.Helper()
	A := mat.NewDense(3, 3, []float64{0, 0.4, -0.3, 0, -1.2, 0.5, 0, 0.2, -0.8})
	E := mat.NewDense(3, 3, []float64{1, 0.3, -0.2, 0, 1, 0.4, 0, 0, 1e-7})
	B := mat.NewDense(3, 1, []float64{0.7, -1.1, 0.9})
	C := mat.NewDense(1, 3, []float64{1, 0.5, -0.4})
	D := mat.NewDense(1, 1, []float64{0.2})
	if decoupled {
		A.Set(2, 1, 0)
		A.Set(0, 2, 0)
		A.Set(1, 2, 0)
		E.Set(0, 2, 0)
		E.Set(1, 2, 0)
		C = mat.NewDense(2, 3, []float64{1, 0.5, 0, 0, 0, 0.6})
		D = mat.NewDense(2, 1, []float64{0.2, -0.1})
	}
	sys, err := NewDescriptor(A, B, C, D, E, 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// An entry of DCGain that is infinite (a pole at DC) is not checked: a
// SISO descriptor with an integrator keeps its nil ZOH, FOH and Tustin.
// The finite entry of the mixed model is within the singular-pencil bound.
func TestC2DDescriptorDCContractIntegrator(t *testing.T) {
	siso := integratorDescriptor(t, false)
	g, err := siso.DCGain()
	if err != nil || !math.IsInf(g.At(0, 0), 0) {
		t.Fatalf("setup: DCGain %v, %v; want ±Inf", g, err)
	}
	mixed := integratorDescriptor(t, true)
	g, err = mixed.DCGain()
	if err != nil || !math.IsInf(g.At(0, 0), 0) || math.IsInf(g.At(1, 0), 0) {
		t.Fatalf("setup: DCGain %v, %v; want ±Inf and a finite entry", g, err)
	}
	for _, m := range []C2DMethod{C2DMethodZOH, C2DMethodFOH, C2DMethodTustin} {
		if out, err := siso.C2D(0.1, C2DOptions{Method: m}); err != nil || out == nil {
			t.Errorf("SISO %s: %v, want nil", m, err)
		}
		if out, err := mixed.C2D(0.1, C2DOptions{Method: m}); err != nil || out == nil {
			t.Errorf("mixed %s: %v, want a verified model", m, err)
		}
	}
}

// A's 2×2 block is the singular [3 6; 1 2]. The other channel has DC
// gain 1/2 and must pass the finite-entry bound independently. With
// a fused multiply-add the LU pivot 2 − (1/3)·6 is 2⁻⁵² and not 0, so the
// descriptor bar of that LU would pass anything; without one it is 0.
func TestC2DDescriptorDCContractPoleBesideFiniteEntry(t *testing.T) {
	A := mat.NewDense(3, 3, []float64{
		-3, -6, 0,
		-1, -2, 0,
		0, 0, -1.5})
	E := mat.NewDense(3, 3, []float64{1, 0.25, 0, 0, 1, 0, 0, 0, 0x1p-20})
	B := mat.NewDense(3, 1, []float64{1, -0.5, 0.75})
	C := mat.NewDense(2, 3, []float64{1, 0.5, 0, 0, 0, 1})
	sys, err := NewDescriptor(A, B, C, mat.NewDense(2, 1, nil), E, 0)
	if err != nil {
		t.Fatal(err)
	}
	g, err := sys.DCGain()
	if err != nil || !math.IsInf(g.At(0, 0), 0) || math.IsInf(g.At(1, 0), 0) {
		t.Fatalf("setup: DCGain %v, %v; want ±Inf and a finite entry", g, err)
	}
	for _, m := range []C2DMethod{C2DMethodZOH, C2DMethodFOH, C2DMethodTustin} {
		if out, err := sys.C2D(0.1, C2DOptions{Method: m}); err != nil || out == nil {
			t.Errorf("%s: %v, want a verified model", m, err)
		}
	}
}

// A descriptor without inputs or outputs has no DC gain to check (DCGain
// returns ErrDimensionMismatch): C2D stays nil.
func TestC2DDescriptorDCContractNoChannels(t *testing.T) {
	A := mat.NewDense(3, 3, []float64{-1, 0.3, 0.2, 0.4, -2, 0.1, 0, 0, -0.5})
	E := mat.NewDense(3, 3, []float64{1, 0.2, 0, 0, 1, 0, 0, 0, 1e-6})
	for _, d := range [][2]int{{0, 1}, {1, 0}} {
		m, p := d[0], d[1]
		sys, err := NewDescriptor(A, newDense(3, m), newDense(p, 3), newDense(p, m), E, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, meth := range []C2DMethod{C2DMethodZOH, C2DMethodFOH, C2DMethodTustin} {
			if out, err := sys.C2D(0.1, C2DOptions{Method: meth}); err != nil || out == nil {
				t.Errorf("m=%d p=%d %s: %v", m, p, meth, err)
			}
		}
	}
}
