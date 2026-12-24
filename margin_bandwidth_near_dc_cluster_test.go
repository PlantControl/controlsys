package controlsys

import (
	"math"
	"math/big"
	"math/cmplx"
	"testing"
)

// bandwidthNearDCClusterOracle is the first ω where |H| falls 3 dB below
// |H(DC)| by bandwidthDipGainSq (320-bit): the first of 30 log-spaced ν per
// decade from 1e-22 past which |H|² is below the level, bisected in ν.
func bandwidthNearDCClusterOracle(sys *System) float64 {
	target := bandwidthDipGainSq(sys, 0)
	target.Mul(target, bandwidthDipF(math.Pow(10, -3.0/10)))
	below := func(nu float64) bool { return bandwidthDipGainSq(sys, nu).Cmp(target) < 0 }
	prev := 1e-22
	for k := 1; k <= 30*40; k++ {
		nu := 1e-22 * math.Pow(10, float64(k)/30)
		if !below(nu) {
			prev = nu
			continue
		}
		lo, hi := prev, nu
		for range 200 {
			mid := math.Sqrt(lo * hi)
			if mid <= lo || mid >= hi {
				break
			}
			if below(mid) {
				hi = mid
			} else {
				lo = mid
			}
		}
		if sys.IsDiscrete() {
			return 2 * math.Atan(hi) / sys.Dt
		}
		return hi
	}
	return math.Inf(1)
}

// Poles within 1e-14 of DC in a permuted-triangular A with entries up to
// 1e4 leave the DC gain at 1e41–1e54, which DCGain certifies, while
// dcResolvent declines (condition ~1e40) and both double-double solves fail
// or misread |L| near the crossing: Bandwidth returned +Inf for the
// discrete rows and 3.3054e-17 against 3.3053e-17 for the continuous one,
// with nil (HKBAQT; F4nearDCTriangle census rows 922, 997, 1034, 1100).
func TestBandwidthNearDCPoleCluster(t *testing.T) {
	tests := []struct {
		name    string
		dt      float64
		a, b, c []float64
		d       float64
	}{
		{
			name: "discrete, DC gain 5e41", dt: 0.1,
			a: []float64{
				0.99678011478222672, 0, 0, -45.26813158249071, 0, 0,
				-863.37686321127012, 0.9915128236358105, 0, -4.0573557598410215, 0, 0,
				4.3760011700891468, -3.1016874875302647, 0.99994025732310465, 95.753951131603856, 0, 0,
				0, 0, 0, 0.99982577555596297, 0, 0,
				0.20604719089207479, -100.27582092184012, -207.68636158268677, 0.0064118962345007533, 0.99999999999999412, 0,
				171.05380766616148, -6.2451970783917945, 1.6196080745780161, 0.0019958243165173438, 0.078523163105456817, 0.99999999956490015,
			},
			b: []float64{-0.98285876360357571, 1.8445890281015149, 1.3118659717602663, -2.3458730367002358, 0.23730761268098352, 1.0091524876032296},
			c: []float64{0.28067944901824204, -1.7897216331376322, -1.0517126267614572, -0.40419366806333912, -0.96970086153424084, -0.085249091414129827},
			d: 0.16310354737820248,
		},
		{
			name: "discrete, DC gain -1e41", dt: 0.1,
			a: []float64{
				0.99977291584452932, 0, 0, 0, 0, 0,
				-0.09475175099034161, 0.99999999999788181, -23.735517036195368, 0.26789560319275918, -17.42064078232152, -0.015319364584223595,
				0.0035890430272879003, 0, 0.99999999999168399, 2.0103439950239972, 0.080250956906869689, 0,
				1.1898451184143455, 0, 0, 0.99999995307097911, 26.57034807785201, 0,
				0.00092853394464933569, 0, 0, 0, 0.9999999341824799, 0,
				-0.48650793036898082, 0, 0.014307175033470638, -28.256524943422804, -445.38292471840816, 0.99913464430271759,
			},
			b: []float64{0.12180169964000953, 0.01213159093594901, 0.29782628389861698, -0.64256344265867249, 1.5068349818695808, -0.32242934927242617},
			c: []float64{-0.89273574741623873, 2.4828044928374866, -0.65570121498864797, -0.85395304138798267, -0.50091416299857805, -0.047794765699443742},
			d: -1.151300817655569,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			sys, err := NewFromSlices(6, 1, 1, tc.a, tc.b, tc.c, []float64{tc.d}, tc.dt)
			if err != nil {
				t.Fatal(err)
			}
			want := bandwidthNearDCClusterOracle(sys)
			if math.IsInf(want, 0) {
				t.Fatal("oracle found no crossing")
			}
			got, err := Bandwidth(sys, -3)
			if err != nil {
				t.Fatalf("Bandwidth: %v", err)
			}
			if rel := math.Abs(got/want - 1); !(rel <= 1e-9) {
				t.Errorf("Bandwidth = %.17g, oracle %.17g (rel %.3g)", got, want, rel)
			}
		})
	}
}

// ddFallbackSystem balances as well as permutes: in an upper-triangular A
// with entries from 1e-157 to 2e184, ddSISOSolve overflows forming states
// near 1e156 times entries near 1e184, while the balanced realization
// resolves the response of the same model (HKBAQT; F9extremeScale census
// row 2153).
func TestBandwidthFallbackRealizationExtremeScale(t *testing.T) {
	sys, err := NewFromSlices(3, 1, 1,
		[]float64{
			-9.9999999999999999e+51, -6.5422225499989852e+179, -2.3357749623052804e+184,
			0, -9.9999999999999998e-20, 2.7060499176688235e-62,
			0, 0, -9.9999999999999978e-157,
		},
		[]float64{-0.001895437674829914, -0.20972287088326069, -0.68308799019238853},
		[]float64{1.3592983885309462, 0.6216097497307882, 1.7560421609260812},
		[]float64{0.92995573354421601}, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, w := range []float64{0, 1e-157, 1e-156} {
		pt := newTimeDomain(0).frequencyPoint(w)
		if _, ok := ddSISOResponse(sys, pt); ok {
			t.Fatalf("ω=%g: ddSISOSolve resolved the unbalanced model", w)
		}
		fb := ddFallbackSystem(sys)
		if fb == nil {
			t.Fatal("ddFallbackSystem: nil")
		}
		h, ok := ddSISOResponse(fb, pt)
		if !ok {
			t.Fatalf("ω=%g: fallback not resolved", w)
		}
		want, _ := new(big.Float).Sqrt(bandwidthDipGainSq(sys, w)).Float64()
		if got := cmplx.Abs(h); !(math.Abs(got/want-1) <= 1e-12) {
			t.Errorf("ω=%g: |H| = %.17g, oracle %.17g", w, got, want)
		}
	}
}
