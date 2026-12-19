package controlsys

import (
	"errors"
	"math"
	"slices"
	"strings"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestLsimStiffSylvesterRefusal(t *testing.T) {
	i := slices.IndexFunc(bandRefusedCases, func(k bandDescriptorCase) bool { return k.name == "strad1m/69" })
	if i < 0 {
		t.Fatal("missing strad1m/69 fixture")
	}
	sys := bandRefusedCases[i].sys(t)
	refused := sys.zeroStateRoute().fold.refused
	if !errors.Is(refused, ErrSchurFailed) || !errors.Is(refused, ErrNotConverged) {
		t.Fatalf("EK refusal %v lost the Schur error chain", refused)
	}
	tt, u := bandLsimInput()
	r, err := Lsim(sys, u, tt, nil)
	if err == nil || !strings.Contains(err.Error(), "cannot be separated reliably") || strings.Contains(err.Error(), "Schur decomposition failed to converge") {
		t.Fatalf("EK split diagnostic: %v", err)
	}
	if r == nil {
		if !errors.Is(err, ErrSchurFailed) || !errors.Is(err, ErrNotConverged) {
			t.Fatalf("nil response with %v, want ErrSchurFailed", err)
		}
	} else if !errors.Is(err, ErrAccuracyUnverified) || !allFiniteDense(r.Y) {
		t.Fatalf("EK fallback: got %v, want finite response and ErrAccuracyUnverified", err)
	}
}

func TestStiffSylvesterSignalLoss(t *testing.T) {
	const k, d = 0x1p60, 0x1p-20
	check := func(r *TimeResponse, err error, want float64) {
		t.Helper()
		if r == nil {
			if !errors.Is(err, ErrSchurFailed) || strings.Contains(err.Error(), "Schur decomposition failed to converge") {
				t.Errorf("refused split: %v", err)
			}
			return
		}
		got := r.Y.At(0, len(r.T)-1)
		if !isFinite(got) || err != nil && !errors.Is(err, ErrAccuracyUnverified) || err == nil && !(math.Abs(got-want) <= 1e-7) {
			t.Errorf("got %g with %v, want %g or an unverified estimate", got, err, want)
		}
	}

	// Rounding 1/(1−d) to q cancels the fast output. The initial
	// condition amplifies the discarded d³/(1−d) by 1/d³.
	const q = 1 + d + d*d
	sys := descriptorFromSlices(t, 3, 1, 1,
		[]float64{-k, 0, 0, 0, -k, -k / d, 0, 0, -k / d}, []float64{1, 0, 0},
		[]float64{1, q, 0}, []float64{0}, []float64{1, 1, 0, 0, d, 1, 0, 0, 1}, 0)
	r, err := Initial(sys, mat.NewVecDense(3, []float64{-k * q, k, 0}), d/k)
	check(r, err, (math.Exp(-d)-math.Exp(-1))/(1-d))

	// A small residual of the split does not bound the phase error
	// of a rotation sampled after 2^38 radians.
	sys = descriptorFromSlices(t, 4, 1, 1,
		[]float64{0, -k, 0, 0, k, 0, 0, 0, 0, 0, -k, -k / d, 0, 0, 0, -k / d}, []float64{0, 1, 0, 0},
		[]float64{1, 0, 2, 1}, []float64{0}, []float64{1, 0, 1, 0, 0, 1, 0, 0, 0, 0, d, 1, 0, 0, 0, 1}, 0)
	grid := []float64{0, 0x1p-22, 0x1p-21, 3 * 0x1p-22}
	r, err = Lsim(sys, mat.NewDense(4, 1, nil), grid, mat.NewVecDense(4, []float64{1, 0, 0, 0}))
	check(r, err, math.Cos(k*grid[3]))
}
