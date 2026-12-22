package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"
)

func TestEvalFrDiskPoleChannels(t *testing.T) {
	const q = 0x1p-55
	sys, err := NewFromSlices(3, 2, 2, []float64{
		1, q, 0, -q, 1, 0, 0, 0, 0,
	}, []float64{1, 0, 0, 0, 3, 2}, []float64{1, 0, 2, 0, 0, -1}, []float64{0, 1, 3, .5}, .001)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []float64{-1, 1} {
		z := complex(1, s*q)
		g, err := sys.EvalFr(z)
		if !errors.Is(err, ErrAccuracyUnverified) || len(g) != 2 || len(g[0]) != 2 || len(g[1]) != 2 {
			t.Fatalf("EvalFr(%v) = %v, %v", z, g, err)
		}
		// The (1,0) limit 3−3/z cancels to second order in the real part.
		want := [2][2]complex128{
			{complex(math.Inf(1), 0), complex(5, -4*s*q)},
			{complex(3*q*q, 3*s*q), complex(-1.5, 2*s*q)},
		}
		for i, r := range want {
			for j, v := range r {
				if g[i][j] != v {
					t.Errorf("EvalFr(%v)[%d,%d] = %v, want %v", z, i, j, g[i][j], v)
				}
			}
		}
	}
}

func TestEvalFrDiskRepeatedPole(t *testing.T) {
	const q = 0x1p-55
	sys, err := NewFromSlices(4, 2, 1, []float64{
		1, q, 1, 0,
		-q, 1, 0, 1,
		0, 0, 1, q,
		0, 0, -q, 1,
	}, []float64{0, 0, 0, 0, 1, 0, 0, 0}, []float64{1, 0, 0, 0}, []float64{0, 7}, .125)
	if err != nil {
		t.Fatal(err)
	}
	for _, z := range []complex128{1 + q*1i, 1 - q*1i} {
		g, err := sys.EvalFr(z)
		if !errors.Is(err, ErrAccuracyUnverified) || len(g) != 1 || len(g[0]) != 2 || !cmplx.IsInf(g[0][0]) || g[0][1] != 7 {
			t.Errorf("EvalFr(%v) = %v, %v, want pole and 7 with accuracy warning", z, g, err)
		}
	}
}
