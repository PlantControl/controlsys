package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// descriptorOfCondition is a random plant with modes between 0.1 and 10 rad/s
// whose dense E has condition 10^decades, which adds modes as fast as that.
func descriptorOfCondition(t *testing.T, rng *rand.Rand, n int, decades float64) *System {
	t.Helper()
	random := func(r, c int) *mat.Dense {
		out := mat.NewDense(r, c, nil)
		out.Apply(func(_, _ int, _ float64) float64 { return rng.NormFloat64() }, out)
		return out
	}
	orthogonal := func() *mat.Dense {
		var qr mat.QR
		qr.Factorize(random(n, n))
		var q mat.Dense
		qr.QTo(&q)
		return &q
	}
	u, v := orthogonal(), orthogonal()
	a, e := mat.NewDense(n, n, nil), mat.NewDense(n, n, nil)
	for i := range n {
		a.Set(i, i, -math.Pow(10, 2*rng.Float64()-1))
		e.Set(i, i, 1)
		if i > 0 {
			a.Set(i-1, i, rng.NormFloat64())
		}
	}
	e.Set(n-1, n-1, math.Pow(10, -decades))
	var ua, ue mat.Dense
	ua.Mul(u, a)
	ue.Mul(u, e)
	a.Mul(&ua, v)
	e.Mul(&ue, v)
	sys, err := NewDescriptor(a, random(n, 1), random(1, n), random(1, 1), e, 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// A model C2D returns without a warning matches the exact discretization of
// the pencil, however ill-conditioned E is.
func TestC2DDescriptorAccurateOrUnverified(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 41))
	const dt = 0.1
	accurate := 0
	for trial := range 150 {
		decades := float64(trial % 15)
		sys := descriptorOfCondition(t, rng, 2+trial%4, decades)
		for _, method := range []C2DMethod{C2DMethodZOH, C2DMethodFOH, C2DMethodTustin} {
			d, err := sys.C2D(dt, C2DOptions{Method: method})
			if errors.Is(err, ErrAccuracyUnverified) && d != nil && decades >= 7 {
				continue
			}
			if err != nil {
				t.Errorf("cond 1e%g %s: %v", decades, method, err)
				continue
			}
			exact := pencilDiscreteOracle(t, sys, method, dt, nil)
			worst, peak := 0.0, 0.0
			for _, angle := range []float64{0.01, 0.1, 0.5, 2, 3} {
				z := cmplx.Exp(complex(0, angle))
				want := exact(0, 0, z)
				worst = math.Max(worst, cmplx.Abs(discreteLFTResponse(t, d, z)[0][0]-want))
				peak = math.Max(peak, cmplx.Abs(want))
			}
			if !(worst <= 1e-6*peak) {
				t.Errorf("cond 1e%g %s: off by %.2g of the peak without a warning", decades, method, worst/peak)
			}
			accurate++
		}
	}
	if accurate < 200 {
		t.Errorf("only %d models compared", accurate)
	}
}

func TestD2CInvertsC2D(t *testing.T) {
	rng := rand.New(rand.NewPCG(8, 15))
	for trial := range 60 {
		n := 1 + trial%6
		descriptor := descriptorOfCondition(t, rng, n, 0)
		sys, err := descriptor.ToExplicit()
		if err != nil {
			t.Fatal(err)
		}
		for _, method := range []C2DMethod{C2DMethodZOH, C2DMethodFOH, C2DMethodTustin} {
			d, err := sys.C2D(0.05, C2DOptions{Method: method})
			if err != nil {
				t.Fatalf("trial %d %s: %v", trial, method, err)
			}
			back, err := d.D2C(D2COptions{Method: method})
			if err != nil {
				t.Fatalf("trial %d %s: D2C: %v", trial, method, err)
			}
			for _, pair := range [][2]*mat.Dense{{back.A, sys.A}, {back.B, sys.B}, {back.C, sys.C}, {back.D, sys.D}} {
				if gap := maxDiff(pair[0], pair[1]); gap > 1e-9*(1+mat.Norm(pair[1], 1)) {
					t.Errorf("trial %d %s: round trip off by %.2g", trial, method, gap)
				}
			}
		}
	}
}
