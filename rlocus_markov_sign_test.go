package controlsys

import (
	"math"
	"slices"
	"testing"
)

func TestRootLocusUnresolvedGainAngles(t *testing.T) {
	// The frozen realizations have no resolved Markov parameter. The
	// first three have structural leading zeros. In the others the
	// floating-point sign changed with fused multiply-add.
	cases := map[int]int{10234: 6, 11097: 7, 11857: 3, 10508: 2, 12286: 2, 10268: -4}
	seen := 0
	for _, c := range rvSweep5.frozenCases(t) {
		signed, ok := cases[c.ID]
		if !ok {
			continue
		}
		seen++
		for _, sign := range []int{1, -1} {
			for _, k := range []int{0, -24, 24} {
				v := c
				v.B, v.C = slices.Clone(c.B), slices.Clone(c.C)
				for j := range v.B {
					v.B[j] = math.Ldexp(c.B[j], k)
					v.C[j] = float64(sign) * math.Ldexp(c.C[j], -k)
				}
				out := rvRun(v)
				degree := int(math.Abs(float64(signed)))
				if out.Err != "" || out.Unv != (c.ID == 10234) || len(out.Asym) != degree || len(out.Arr) != c.N+c.InDelay+c.OutDelay-degree {
					t.Errorf("RV5/%d sign=%d k=%d: error %q, warning %v, angles %v, %d arrivals", c.ID, sign, k, out.Err, out.Unv, out.Asym, len(out.Arr))
					continue
				}
				phase := math.Pi
				if signed*sign < 0 {
					phase = 0
				}
				for j, w := range out.Asym {
					want := (phase + 2*math.Pi*float64(j)) / float64(degree)
					if !(math.Abs(math.Remainder(w-want, 2*math.Pi)) < 1e-12) {
						t.Errorf("RV5/%d sign=%d k=%d: angle %d is %g, want %g", c.ID, sign, k, j, w, want)
						break
					}
				}
			}
		}
	}
	if seen != len(cases) {
		t.Fatalf("tested %d of %d frozen loops", seen, len(cases))
	}
}
