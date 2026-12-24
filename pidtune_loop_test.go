package controlsys

import (
	"errors"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// pidtuneLoopPlant returns a random SISO plant of order n with sample time
// dt, scrambled by a non-orthogonal similarity so A is not Hessenberg, and
// with feedthrough d.
func pidtuneLoopPlant(t *testing.T, rng *rand.Rand, n int, dt, d float64) *System {
	t.Helper()
	if n == 0 {
		s, err := NewGain(mat.NewDense(1, 1, []float64{d}), dt)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	a, b, c := mat.NewDense(n, n, nil), mat.NewDense(n, 1, nil), mat.NewDense(1, n, nil)
	for i := range n {
		for j := range n {
			a.Set(i, j, 2*(rng.Float64()-0.5))
		}
		a.Set(i, i, a.At(i, i)-0.5)
		b.Set(i, 0, 2*rng.Float64()-1)
		c.Set(0, i, 2*rng.Float64()-1)
	}
	if dt > 0 {
		a.Scale(0.5, a)
	}
	s, err := New(a, b, c, mat.NewDense(1, 1, []float64{d}), dt)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// pidtuneLoopController returns a random controller of kind k (P, I, PI,
// PDF, PIDF, ideal PD) sampled at dt.
func pidtuneLoopController(rng *rand.Rand, k int, dt float64) PID2 {
	g := func() float64 { return 4 * (rng.Float64() - 0.5) }
	f := []PIDFormula{ForwardEuler, BackwardEuler, Trapezoidal}
	c := PID2{Kp: g(), Dt: dt, IFormula: f[rng.IntN(3)], DFormula: f[rng.IntN(3)]}
	switch k {
	case 1:
		c.Kp, c.Ki = 0, g()
	case 2:
		c.Ki = g()
	case 3:
		c.Kd, c.Tf = g(), 0.01+rng.Float64()
	case 4:
		c.Ki, c.Kd, c.Tf = g(), g(), 0.01+rng.Float64()
	case 5:
		c.Kd = g()
	}
	return c
}

// Every back-off step of an automatic I design on 1/((s−2)(s+1)) is
// closed-loop unstable. Reusing the loop buffers keeps the ~61 failing
// designs within a few allocations each (about 10000 before).
func TestPidtuneScreenBoundBackoffAllocs(t *testing.T) {
	plant := makePlant(t, []float64{1}, []float64{1, -1, -2})
	if _, err := Pidtune(plant, PidtuneI, 0, nil); !errors.Is(err, ErrPIDTuningTargetUnattainable) {
		t.Fatalf("err = %v, want ErrPIDTuningTargetUnattainable", err)
	}
	if raceEnabled {
		t.Skip("race detector inflates allocation counts")
	}
	if a := testing.AllocsPerRun(5, func() { _, _ = Pidtune(plant, PidtuneI, 0, nil) }); a > 1800 {
		t.Fatalf("%g allocations, want <= 1800", a)
	}
}
