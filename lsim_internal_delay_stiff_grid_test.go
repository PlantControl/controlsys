package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// stiffGridCase is a 3-state descriptor with one internal delay τ = 0.3
// whose pencil, in generalized Schur form, has the slow poles −0.6 and −1.75
// and the stiff pole −0.9·10^k, so cond(E) grows as 10^k while the slow
// dynamics stay put. The orthogonal Q and Z are fixed rotations.
func stiffGridCase(t *testing.T, k float64) *System {
	t.Helper()
	rot := func(i, j int, th float64) *mat.Dense {
		r := mat.NewDense(3, 3, []float64{1, 0, 0, 0, 1, 0, 0, 0, 1})
		c, s := math.Cos(th), math.Sin(th)
		r.Set(i, i, c)
		r.Set(j, j, c)
		r.Set(i, j, -s)
		r.Set(j, i, s)
		return r
	}
	orth := func(a, b, c float64) *mat.Dense {
		var q, tmp mat.Dense
		tmp.Mul(rot(0, 1, a), rot(1, 2, b))
		q.Mul(&tmp, rot(0, 2, c))
		return &q
	}
	Q, Z := orth(0.7, -0.4, 1.1), orth(-0.3, 0.9, 0.5)
	Ta := mat.NewDense(3, 3, []float64{-0.6, 0.3, -0.2, 0, -1.4, 0.25, 0, 0, -0.9})
	Te := mat.NewDense(3, 3, []float64{1, 0.2, -0.1, 0, 0.8, 0.3, 0, 0, math.Pow(10, -k)})
	var A, E, tmp mat.Dense
	tmp.Mul(Q, Ta)
	A.Mul(&tmp, Z)
	tmp.Mul(Q, Te)
	E.Mul(&tmp, Z)
	sys, err := NewDescriptor(&A, mat.NewDense(3, 1, []float64{1, -0.5, 0.7}), mat.NewDense(1, 3, []float64{0.6, -0.4, 0.9}),
		mat.NewDense(1, 1, []float64{0.1}), &E, 0)
	if err != nil {
		t.Fatal(err)
	}
	if err := sys.SetInternalDelay([]float64{0.3}, mat.NewDense(3, 1, []float64{0.4, -0.3, 0.2}), mat.NewDense(1, 3, []float64{0.3, 0.5, -0.4}),
		mat.NewDense(1, 1, []float64{0.5}), mat.NewDense(1, 1, []float64{0.2}), mat.NewDense(1, 1, nil)); err != nil {
		t.Fatal(err)
	}
	return sys
}

// stiffGridExponents are the exponents k of stiffGridCase, cond(E) from
// about 1e6 to 1e15.
func stiffGridExponents() []float64 {
	var ks []float64
	for k := 6.0; k <= 15; k += 0.5 {
		ks = append(ks, k)
	}
	return ks
}

// Without a budget for the exact chain of the split the fallback
// still chooses between the LU fold and the parts hold using dt·ρ.
func TestLsimInternalDelayStiffDescriptorRouteMovesWithGridSpacing(t *testing.T) {
	crossover := func(dt float64) float64 {
		for _, k := range stiffGridExponents() {
			sys := stiffGridCase(t, k)
			if _, _, ok := stiffLFTSampled(sys, nil, dt); ok {
				var lu mat.LU
				lu.Factorize(sys.E)
				return lu.Cond()
			}
		}
		return math.Inf(1)
	}
	fine, coarse := crossover(1e-4), crossover(1e-2)
	t.Logf("crossover cond(E): %.3g at dt 1e-4, %.3g at dt 1e-2", fine, coarse)
	if shift := math.Log10(coarse / fine); !(shift >= 1.5 && shift <= 2.5) {
		t.Errorf("crossover moved by 10^%.3g from dt 1e-4 to 1e-2, want about 10^2", shift)
	}
}

// The same active feedback chain fits both grids. Check its output
// against the 320-bit method of steps across the former crossover.
func TestLsimInternalDelayStiffDescriptorKeepsBetterRoute(t *testing.T) {
	skipSlowUnderRace(t)
	times := []float64{0.11, 0.29, 0.43, 0.61, 0.79, 0.97, 1.13}
	for _, k := range stiffGridExponents() {
		sys := stiffGridCase(t, k)
		if !matlabRankFull(t, sys.E) {
			continue
		}
		var lu mat.LU
		lu.Factorize(sys.E)
		cond := lu.Cond()
		o := newLFTStepOracle(t, sys)
		want := make([]float64, len(times))
		for i, tt := range times {
			want[i] = o.response(0, nil, tt)[0]
		}
		for _, dt := range []float64{1e-2, 1e-4} {
			n := int(math.Round(1.2 / dt))
			tt, u := lsimStepGrid(n, 1, 1.2, []lsimStep{{0, 0, 1}})
			r, err := Lsim(sys, u, tt, nil)
			if err != nil {
				t.Fatalf("k %g dt %g: Lsim: %v", k, dt, err)
			}
			worst := 0.0
			for i, at := range times {
				worst = math.Max(worst, stepOracleRel(r.Y.At(0, int(math.Round(at/dt))), want[i]))
			}
			const tol = 1e-7
			if worst > tol {
				t.Errorf("k %g (cond(E) %.3g) dt %g: Lsim off the pencil by %.3g, want <= %.3g", k, cond, dt, worst, tol)
			}
		}
	}
}
