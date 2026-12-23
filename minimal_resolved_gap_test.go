package controlsys

import (
	"math"
	"math/rand/v2"
	"testing"
)

// nearSingularEFoldOf is one fold of nearSingularEFold, for seeds whose
// other member has no explicit form.
func nearSingularEFoldOf(t *testing.T, seed uint64, rotated bool) *System {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 7704))
	n := 2 + rng.IntN(5)
	m, p := 1, 1
	if rng.IntN(3) == 0 {
		m, p = 1+rng.IntN(2), 1+rng.IntN(2)
	}
	k := math.Exp(math.Log(0.2) + rng.Float64()*(math.Log(2.5)-math.Log(0.2)))
	sys, twin := nearSingularEDraw(t, rng, n, m, p, k)
	if !rotated {
		sys = twin
	}
	ex, err := sys.ToExplicit()
	if err != nil {
		t.Fatal(err)
	}
	return ex
}

// TestReduceResolvedGapPerSideCount checks the per-side count of the
// resolved-gap check (N3P7NO): on these stiff continuous models (‖A‖ up to
// ~1e15 against O(1) slow poles) the staircase cut drops a slow state that
// carries O(1) of the response, and the global count n + nr alone accepts
// it, met by fast-scale points that cannot see the slow poles (exact
// deviation 0.03..3.5 of the response beyond the model's own bound). Each
// must keep its order: the folds unreduced, planted 182 at the structural
// remainder's 5.
func TestReduceResolvedGapPerSideCount(t *testing.T) {
	unobs := &ReduceOpts{Mode: ReduceUnobservable}
	for _, tc := range []struct {
		name string
		sys  func() *System
		want int
	}{
		{"twin 33", func() *System { return nearSingularEFoldOf(t, 33, false) }, 3},
		{"twin 1518", func() *System { return nearSingularEFoldOf(t, 1518, false) }, 3},
		{"twin 1903", func() *System { return nearSingularEFoldOf(t, 1903, false) }, 3},
		{"rotated 1518", func() *System { return nearSingularEFoldOf(t, 1518, true) }, 3},
		{"rotated 1076", func() *System { return nearSingularEFoldOf(t, 1076, true) }, 4},
		{"planted 26", func() *System { return stiffPlantedCase(rand.New(rand.NewPCG(26, 0x5713ff))) }, 4},
		{"planted 182", func() *System { return stiffPlantedCase(rand.New(rand.NewPCG(182, 0x5713ff))) }, 5},
	} {
		sys := tc.sys()
		res, err := sys.Reduce(unobs)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if res.Order != tc.want {
			t.Errorf("%s: order %d, want %d", tc.name, res.Order, tc.want)
			continue
		}
		if e := reducedResponseErr(t, sys, res.Sys, slowProbePoints); e > 1e-8 {
			t.Errorf("%s: response error %g", tc.name, e)
		}
	}
}

// TestReduceResolvedGapDiscreteGlobalCount checks that a discrete model
// takes the global count alone (N3P7NO): fuzz case 4265, whose gap path
// early-accepted the staircase's order-5 cut on amd64 by the float probe
// alone. The order-5 cut, where it is accepted, must be within Reduce's
// contract of the stored model at and beside its poles; on arm64 it is
// 1.07·tol off inside a shared-pole window, which the double-double
// judgement of the window refutes (HO6UP6), so the order is kept there,
// and arm64 takes the band, not the gap path, even on main: there
// TestReduceResolvedGapDiscreteGlobalCountLiteral covers the gap path.
func TestReduceResolvedGapDiscreteGlobalCount(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	var kind uint8
	var v [fzNVals]float64
	for range 4266 {
		kind = uint8(rng.IntN(256))
		for i := range v {
			v[i] = 3 * rng.NormFloat64()
		}
	}
	sys := fzDecode(t, kind, v).System(t, fzSysOpts{})
	res, err := sys.MinimalRealization()
	if err != nil {
		t.Fatal(err)
	}
	switch res.Order {
	case 5:
		if c, at := contractSweepAtPoles(sys, res.Sys, math.Sqrt(eps())); c > 1 {
			t.Errorf("order 5 cut off by %.3g·tol·max(scale, terms) at %v", c, at)
		}
	case 6:
	default:
		t.Errorf("order %d, want 5 or 6", res.Order)
	}
}
