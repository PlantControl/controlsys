package controlsys

import (
	"errors"
	"fmt"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// stiffImpulseCase is stiffGridCase(k) with D21 = 0; with two set, a
// second internal delay of another length leaves no exact delay chain.
func stiffImpulseCase(t *testing.T, k float64, two bool, inputDelay float64) *System {
	t.Helper()
	sys := stiffGridCase(t, k)
	tau := []float64{0.3}
	b2, c2, d12 := []float64{0.4, -0.3, 0.2}, []float64{0.3, 0.5, -0.4}, []float64{0.5}
	if two {
		tau = []float64{0.3, 0.45}
		b2 = []float64{0.4, 0.25, -0.3, -0.1, 0.2, 0.35}
		c2 = []float64{0.3, 0.5, -0.4, -0.2, 0.15, 0.3}
		d12 = []float64{0.5, -0.3}
	}
	q := len(tau)
	if err := sys.SetInternalDelay(tau, mat.NewDense(3, q, b2), mat.NewDense(q, 3, c2),
		mat.NewDense(1, q, d12), mat.NewDense(q, 1, nil), mat.NewDense(q, q, nil)); err != nil {
		t.Fatal(err)
	}
	if inputDelay > 0 {
		sys.InputDelay = []float64{inputDelay}
	}
	return sys
}

// Impulse of a stiff-E descriptor with internal delays and D21 = 0 follows
// the LU fold (KFHDB7 R6/R7): off the exact chain it is the free response
// of the fold from x(0⁺) = (E⁻¹B)_j, as Initial samples it, never the step
// form of impulseAsStepModel, whose C·B cancellation against a state of
// size cond(E) overflowed (SULGHY). nil in the band (cond(E) 1e4 to 1e6),
// unverified from 1e6 on the free response and on the chain alike; with
// I/O delays the step form is kept, unverified off the chain from 1e4.
// Over tFinal 1 the fold's chain fits its budget.
func TestImpulseInternalDelayStiffDescriptorFoldRoutes(t *testing.T) {
	for _, tc := range []struct {
		k          float64
		two        bool
		inputDelay float64
		chain      bool
		unverified bool
	}{
		{5, true, 0, false, false},
		{8, true, 0, false, true},
		{8, false, 0, true, true},
		{5, true, 0.2, false, true},
	} {
		name := fmt.Sprintf("k %g two %t input delay %g", tc.k, tc.two, tc.inputDelay)
		sys := stiffImpulseCase(t, tc.k, tc.two, tc.inputDelay)
		var lu mat.LU
		lu.Factorize(sys.E)
		cond := lu.Cond()
		if cond < illConditionedECond || (cond >= foldAccurateECond) != (tc.k > 6) {
			t.Fatalf("%s: cond(E) %.3g outside its band", name, cond)
		}
		got, err := Impulse(sys, 1)
		switch {
		case tc.unverified && !errors.Is(err, ErrAccuracyUnverified):
			t.Fatalf("%s: err %v, want ErrAccuracyUnverified", name, err)
		case !tc.unverified && err != nil:
			t.Fatalf("%s: %v", name, err)
		case got == nil || !allFiniteDense(got.Y):
			t.Fatalf("%s: no finite response", name)
		}
		if tc.inputDelay > 0 {
			continue
		}
		fz, _, _, err := sys.timeResponseForm(nil)
		if err != nil {
			t.Fatal(err)
		}
		const tf = 1.0
		var want *TimeResponse
		if tc.chain {
			var ok bool
			if want, ok, err = delayChainAuto(t.Context(), fz, tf, impulseResponse); err != nil || !ok {
				t.Fatalf("%s: no delay chain of the fold: %v", name, err)
			}
		} else {
			n, _, _ := fz.Dims()
			b := mat.NewVecDense(n, nil)
			b.CopyVec(fz.B.ColView(0))
			if want, err = Initial(fz, b, tf); err != nil {
				t.Fatalf("%s: Initial of the fold: %v", name, err)
			}
		}
		if len(got.T) != len(want.T) || !mat.Equal(got.Y, want.Y) {
			t.Errorf("%s: Impulse is not the fold's route (chain %t)", name, tc.chain)
		}
		if peak := mat.Norm(got.Y, math.Inf(1)); !(peak > 0) {
			t.Errorf("%s: zero response", name)
		}
	}
}

// Impulse of a two-input, two-output stiffImpulseCase (cond(E) 1e5, two
// delay lengths) stacks the fold's free response from each column of E⁻¹B
// as every Impulse does: row j·p + i is output i of input j.
func TestImpulseInternalDelayStiffDescriptorFreeResponseLayout(t *testing.T) {
	one := stiffImpulseCase(t, 5, true, 0)
	sys, err := NewDescriptor(one.A, mat.NewDense(3, 2, []float64{1, 0.3, -0.5, 0.8, 0.7, -0.2}),
		mat.NewDense(2, 3, []float64{0.6, -0.4, 0.9, -0.3, 0.7, 0.2}), mat.NewDense(2, 2, []float64{0.1, 0, 0.2, -0.1}), one.E, 0)
	if err != nil {
		t.Fatal(err)
	}
	L := one.LFT
	if err := sys.SetInternalDelay(L.Tau, L.B2, mat.NewDense(2, 3, []float64{0.3, 0.5, -0.4, -0.2, 0.15, 0.3}),
		mat.NewDense(2, 2, []float64{0.5, -0.3, 0.1, 0.4}), mat.NewDense(2, 2, nil), mat.NewDense(2, 2, nil)); err != nil {
		t.Fatal(err)
	}
	got, err := Impulse(sys, 1)
	if err != nil {
		t.Fatal(err)
	}
	fz, _, _, err := sys.timeResponseForm(nil)
	if err != nil {
		t.Fatal(err)
	}
	for j := range 2 {
		b := mat.NewVecDense(3, nil)
		b.CopyVec(fz.B.ColView(j))
		want, err := Initial(fz, b, 1)
		if err != nil {
			t.Fatal(err)
		}
		for i := range 2 {
			if !mat.Equal(got.Y.RowView(2*j+i), want.Y.RowView(i)) {
				t.Errorf("row %d is not output %d of input %d", 2*j+i, i, j)
			}
		}
	}
}
