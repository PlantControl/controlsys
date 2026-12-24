package controlsys

import (
	"errors"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func wantC2DOverflow(t *testing.T, name string, d *System, err error) {
	t.Helper()
	if !errors.Is(err, ErrOverflow) || d != nil {
		t.Errorf("%s = %v, %v; want nil, ErrOverflow", name, d, err)
	}
}

func explicitOverflowingHold(t *testing.T) *System {
	t.Helper()
	sys, err := New(
		mat.NewDense(2, 2, []float64{1e4, 1, 0, -2}),
		mat.NewDense(2, 1, []float64{1, 1}),
		mat.NewDense(1, 2, []float64{1, 1}),
		mat.NewDense(1, 1, []float64{0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// e^{1e4·0.1} overflows on every arch, with or without delays, so this is the
// same symptom as the rounding-dependent stiff descriptor below (4MJ46B).
func TestC2DExplicitExponentialOverflowReturnsError(t *testing.T) {
	const dt = 0.1
	for _, m := range []C2DMethod{C2DMethodZOH, C2DMethodFOH, C2DMethodImpulse} {
		d, err := explicitOverflowingHold(t).C2D(dt, C2DOptions{Method: m})
		wantC2DOverflow(t, "C2D "+string(m), d, err)

		d, g, err := explicitOverflowingHold(t).C2DMap(dt, C2DOptions{Method: m})
		wantC2DOverflow(t, "C2DMap "+string(m), d, err)
		if g != nil {
			t.Errorf("C2DMap %s: map %v with error", m, g)
		}
	}
	for _, m := range []C2DMethod{C2DMethodZOH, C2DMethodFOH} {
		sys := explicitOverflowingHold(t)
		err := sys.SetInternalDelay([]float64{0.25},
			mat.NewDense(2, 1, []float64{0.3, -0.2}),
			mat.NewDense(1, 2, []float64{0.4, -0.3}),
			mat.NewDense(1, 1, []float64{0}),
			mat.NewDense(1, 1, []float64{0}),
			mat.NewDense(1, 1, []float64{0}))
		if err != nil {
			t.Fatal(err)
		}
		d, err := sys.C2D(dt, C2DOptions{Method: m})
		wantC2DOverflow(t, "C2D internal delay "+string(m), d, err)
	}
}

// Resampling to a longer period reaches the same conversion through d2c:
// e^{ln(1e5)/0.01} overflows.
func TestD2DExponentialOverflowReturnsError(t *testing.T) {
	sys, err := New(
		mat.NewDense(2, 2, []float64{1e5, 1, 0, 0.5}),
		mat.NewDense(2, 1, []float64{1, 1}),
		mat.NewDense(1, 2, []float64{1, 1}),
		mat.NewDense(1, 1, []float64{0}), 0.01)
	if err != nil {
		t.Fatal(err)
	}
	d, err := sys.D2D(1, D2DOptions{})
	wantC2DOverflow(t, "D2D", d, err)
}

// C2DMap FOH of the same pencil at c=1e10 can have a finite result and NaN in
// the Γ1 block of G, on seeds that depend on the arch (4MJ46B). C2DMap
// follows C2D (T3IVBX): a split C2D refuses is its ErrSchurFailed with no
// model, and an unverified result comes with G and ErrAccuracyUnverified.
func TestC2DMapStiffDescriptorFOHMapIsFiniteOrError(t *testing.T) {
	const c, dt = 1e10, 0.1
	for seed := range uint64(100) {
		sys := stiffRotatedDescriptor(t, rand.New(rand.NewPCG(seed, 777)),
			[]float64{-1, c, 1, 0, -2, 1, 0, 0, -1},
			[]float64{1, 1, 1e-13}, []float64{1, 1.3, 1.6}, []float64{1, .8, .6})
		d, g, err := sys.C2DMap(dt, C2DOptions{Method: C2DMethodFOH})
		if errors.Is(err, ErrAccuracyUnverified) && d != nil && g != nil {
			if nf := requireFiniteSystem("C2DMap", d); nf != nil {
				t.Errorf("seed %d: unverified with %v", seed, nf)
			}
			err = nil
		}
		if err != nil {
			if !(errors.Is(err, ErrOverflow) || errors.Is(err, ErrSchurFailed)) || d != nil || g != nil {
				t.Errorf("seed %d: %v, %v, %v; want nil, nil, ErrOverflow or ErrSchurFailed", seed, d, g, err)
			}
			continue
		}
		if nf := requireFiniteDense("C2DMap", "G", g); nf != nil {
			t.Errorf("seed %d: nil error with %v", seed, nf)
		}
	}
}

// Lsim of a plant diverging beyond float64 range returns ErrOverflow and no
// response, as Step does, on the plain path and through the rational part of
// held delay feedback (4MJ46B, 5EKNHC).
func TestLsimDivergenceReturnsOverflowWhereC2DOverflows(t *testing.T) {
	delayed := explicitOverflowingHold(t)
	err := delayed.SetInternalDelay([]float64{0.25},
		mat.NewDense(2, 1, []float64{0.3, -0.2}),
		mat.NewDense(1, 2, []float64{0.4, -0.3}),
		mat.NewDense(1, 1, []float64{0}),
		mat.NewDense(1, 1, []float64{0}),
		mat.NewDense(1, 1, []float64{0}))
	if err != nil {
		t.Fatal(err)
	}
	delayed.InputDelay = []float64{0.05}
	const steps = 5
	grid := make([]float64, steps)
	u := mat.NewDense(steps, 1, nil)
	for i := range steps {
		grid[i] = 0.1 * float64(i)
		u.Set(i, 0, 1)
	}
	for name, sys := range map[string]*System{"explicit": explicitOverflowingHold(t), "held delay feedback": delayed} {
		r, err := Lsim(sys, u, grid, nil)
		if !errors.Is(err, ErrOverflow) || r != nil {
			t.Errorf("%s: response %v, err %v; want none and ErrOverflow", name, r, err)
		}
	}
}
