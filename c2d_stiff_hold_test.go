package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// stiffHoldOracleChecks compares C2D (ZOH, FOH, impulse) at dt and Step(5)
// of sys with the exact methods applied to the 320-bit modes. Step returns
// nil, or with stepUnverified a response with an error wrapping
// ErrAccuracyUnverified.
func stiffHoldOracleChecks(t *testing.T, name string, sys *System, modes stepOracleModes, dt, c2dTol, stepTol float64, stepUnverified bool) {
	t.Helper()
	_, m, p := sys.Dims()
	for _, mt := range []struct {
		method C2DMethod
		want   func(i, j int, z complex128) complex128
	}{
		{C2DMethodZOH, func(i, j int, z complex128) complex128 { return modes.zoh(i, j, dt, z) }},
		{C2DMethodFOH, func(i, j int, z complex128) complex128 { return modes.foh(i, j, dt, z) }},
		{C2DMethodImpulse, func(i, j int, z complex128) complex128 { return modes.impulseTail(i, j, dt, z) }},
	} {
		d, err := sys.C2D(dt, C2DOptions{Method: mt.method})
		if err != nil && (d == nil || !errors.Is(err, ErrAccuracyUnverified)) {
			t.Errorf("%s %s: C2D: %v", name, mt.method, err)
			continue
		}
		if mt.method == C2DMethodImpulse {
			d = d.Copy()
			d.D.Zero()
		}
		worst := 0.0
		for _, th := range []float64{0.05, 0.5, 2, 3} {
			z := cmplx.Exp(complex(0, th))
			g := pencilResponse(t, d, z)
			for i := range p {
				for j := range m {
					want := mt.want(i, j, z)
					worst = math.Max(worst, cmplx.Abs(g[i][j]-want)/math.Max(1, cmplx.Abs(want)))
				}
			}
		}
		if !(worst <= c2dTol) {
			t.Errorf("%s %s: C2D(%g) off the exact hold by %.3g", name, mt.method, dt, worst)
		}
	}
	st, err := Step(sys, 5)
	if stepUnverified {
		if st == nil || !errors.Is(err, ErrAccuracyUnverified) {
			t.Errorf("%s: Step: response %t, err %v; want a response, unverified", name, st != nil, err)
			return
		}
	} else if err != nil {
		t.Errorf("%s: Step: %v", name, err)
		return
	}
	worst := 0.0
	_, cols := st.Y.Dims()
	for s := 1; s < cols; s++ {
		for j := range m {
			for i := range p {
				worst = math.Max(worst, stepOracleRel(st.Y.At(j*p+i, s), modes.step(i, j, st.T[s])))
			}
		}
	}
	if !(worst <= stepTol) {
		t.Errorf("%s: Step off the exact response by %.3g", name, worst)
	}
}

// twoStiffDescriptor is the reviewer's "vis" draw (seed i, PCG stream
// 383801): A = U·F·V, E = U·W·V with F upper triangular, W diagonal in
// [0.5, 1.5) except two trailing singular values in [4e-16, 1e-14] and
// [1e-4, 1e-3]. Both stiff modes land in one fast part of stiffPencilSplit.
func twoStiffDescriptor(t *testing.T, i uint64) *System {
	t.Helper()
	rng := rand.New(rand.NewPCG(i, 383801))
	n := 2 + rng.IntN(5)
	m, p := 1, 1
	if rng.IntN(3) == 0 {
		m, p = 1+rng.IntN(2), 1+rng.IntN(2)
	}
	logu := func(lo, hi float64) float64 {
		return math.Exp(math.Log(lo) + rng.Float64()*(math.Log(hi)-math.Log(lo)))
	}
	n = max(n, 3)
	small := []float64{logu(4e-16, 1e-14), logu(1e-4, 1e-3)}
	F, W := mat.NewDense(n, n, nil), mat.NewDense(n, n, nil)
	for r := range n {
		F.Set(r, r, rng.NormFloat64()-0.3)
		W.Set(r, r, 0.5+rng.Float64())
		for c := r + 1; c < n; c++ {
			F.Set(r, c, rng.NormFloat64())
		}
	}
	for q, s := range small {
		W.Set(n-1-q, n-1-q, s)
	}
	b, c, D := mat.NewDense(n, m, nil), mat.NewDense(p, n, nil), mat.NewDense(p, m, nil)
	for r := range n {
		for j := range m {
			b.Set(r, j, rng.NormFloat64())
		}
		for j := range p {
			c.Set(j, r, rng.NormFloat64())
		}
	}
	for r := range p {
		for j := range m {
			D.Set(r, j, rng.NormFloat64())
		}
	}
	U, V := randomOrthogonal(rng, n), randomOrthogonal(rng, n)
	var T, A, E, B, C mat.Dense
	T.Mul(U, F)
	A.Mul(&T, V)
	T.Mul(U, W)
	E.Mul(&T, V)
	B.Mul(U, b)
	C.Mul(c, V)
	sys, err := NewDescriptor(&A, &B, &C, D, &E, 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// A dense A whose modes are all stiff (-1e10 and -3e10 rotated by 30°) is
// one fast cluster: its ZOH, FOH and impulse integrals come from
// A⁻¹(e^{A·dt} − I)·B, while the squarings of one augmented exponential
// kept them only to ~1e-6.
func TestC2DAllStiffDenseMatchesExactHold(t *testing.T) {
	c, s := math.Cos(math.Pi/6), math.Sin(math.Pi/6)
	U := mat.NewDense(2, 2, []float64{c, -s, s, c})
	var T, A mat.Dense
	T.Mul(U, mat.NewDense(2, 2, []float64{-1e10, 0, 0, -3e10}))
	A.Mul(&T, U.T())
	sys, err := New(&A, mat.NewDense(2, 1, []float64{2e10, -1e10}), mat.NewDense(1, 2, []float64{1, 0.5}), mat.NewDense(1, 1, []float64{0.3}), 0)
	if err != nil {
		t.Fatal(err)
	}
	pol, err := sys.Poles()
	if err != nil {
		t.Fatal(err)
	}
	modes, ok := newStepOracleModes(sys, pol)
	if !ok {
		t.Fatalf("oracle did not resolve the poles %v", pol)
	}
	stiffHoldOracleChecks(t, "all stiff", sys, modes, 0.1, 1e-12, 1e-9, false)
}
