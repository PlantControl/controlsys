package controlsys

import (
	"math"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestC2DMapStiffInternalHolds(t *testing.T) {
	// Samples of the original pencil at 0, 1, 4, 10 and 20 periods.
	// Taylor series at 100 and 148 decimal digits round identically.
	for _, tc := range []struct {
		name           string
		dt             float64
		free, zoh, foh [5]float64
	}{
		{
			name: "strad2-lft:lft/256", dt: 0.0001,
			free: [5]float64{-1.936021815381029, -1.4676941363673428, -1.467077263478458, -1.4658444698785673, -1.463792631499302},
			zoh:  [5]float64{-2.0860218153810286, -2.93051742283267, -0.3719238928350838, 4.74420026943515, 13.267925694337896},
			foh:  [5]float64{-2.0860218153810286, -2.155014004708899, 0.4035205306047789, 5.5195267339870595, 14.043055651102668},
		},
		{
			name: "strad1m-lft:lft/212", dt: 0.01,
			free: [5]float64{-4.1763238463514485, -1.1561201244571453, -1.0748090482802675, -0.9291974569624875, -0.7296647039722507},
			zoh:  [5]float64{-4.326323846351448, -1.1727475774362053, -1.00372229124491, -0.6774723278731282, -0.16246711441052383},
			foh:  [5]float64{-4.326323846351448, -1.2183239877818255, -1.0490051418890352, -0.7221969468304839, -0.20634040014199664},
		},
	} {
		i := slices.IndexFunc(internalDelayDCGateRows, func(r internalDelayDCGateRow) bool { return r.name == tc.name })
		if i < 0 {
			t.Fatal(tc.name)
		}
		r := internalDelayDCGateRows[i]
		sys, err := NewDescriptor(r.A, r.B, r.C, r.D, r.E, 0)
		if err != nil {
			t.Fatal(err)
		}
		if err = sys.SetInternalDelay(r.tau, r.B2, r.C2, r.D12, r.D21, r.D22); err != nil {
			t.Fatal(err)
		}
		for _, method := range []C2DMethod{C2DMethodZOH, C2DMethodFOH} {
			discrete, g, err := sys.C2DMap(tc.dt, C2DOptions{Method: method})
			if err != nil || g == nil || discrete == nil {
				t.Fatalf("%s %s: model %t, map %t, err %v", tc.name, method, discrete != nil, g != nil, err)
			}
			// The delay input is independent here so both input columns and
			// their initial-state corrections are observable.
			held := conversionAugmentedRational(discrete)
			for _, drive := range []bool{false, true} {
				want := tc.free
				z := mat.NewVecDense(7, []float64{1, -1.25, 1.5, -1.75, 2, 0, 0})
				u := z.SliceVec(5, 7).(*mat.VecDense)
				if drive {
					u.SetVec(0, .375)
					u.SetVec(1, -.5)
					want = tc.zoh
					if method == C2DMethodFOH {
						want = tc.foh
					}
				}
				var x, y, w, bu mat.VecDense
				x.MulVec(g, z)
				for k := 0; k <= 20; k++ {
					if j := slices.Index([]int{0, 1, 4, 10, 20}, k); j >= 0 {
						y.MulVec(held.C, &x)
						w.MulVec(held.D, u)
						y.AddVec(&y, &w)
						got := y.AtVec(0)
						if !(math.Abs(got-want[j]) <= 1e-12*math.Max(1, math.Abs(want[j]))) {
							t.Errorf("%s %s drive=%t sample %d got %.16g, want %.16g", tc.name, method, drive, k, got, want[j])
						}
					}
					x.MulVec(held.A, &x)
					bu.MulVec(held.B, u)
					x.AddVec(&x, &bu)
					if drive {
						u.SetVec(0, u.AtVec(0)-.125)
						u.SetVec(1, u.AtVec(1)+.25)
					}
				}
			}
		}
	}
}
