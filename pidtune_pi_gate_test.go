package controlsys

import (
	"errors"
	"math/big"
	"testing"
)

func TestPidtuneResonantPI(t *testing.T) {
	for _, tc := range []struct {
		name       string
		n          int
		a, b, c, d []float64
		kp, ki     float64
	}{
		{"subnormal gains", 5,
			[]float64{-0x1.0eb7faa6d9b58p-01, -0x1.c4785799332bep-06, -0x1.4b2431ec43757p-04, -0x1.5157c8fa2f98dp-01, 0x1.5658b373031e4p-04,
				-0x1.884473780b76cp-07, -0x1.6e50731f32bd7p-01, -0x1.7c22ea9f9330bp-03, 0x1.085ceeac6f678p-04, -0x1.4bf5f5583d69fp-01,
				0x1.05605afb31395p-01, -0x1.51d36fa6fb53ep-01, -0x1.8befe2ded9b6cp-04, 0x1.9acbeef8a0886p-01, -0x1.e245b47294676p-02,
				-0x1.394f7ffbd21e2p-01, 0x1.2c8d34ff1dd22p-03, -0x1.9f77bca94107p-06, -0x1.9cf6d57be9d69p-01, 0x1.b4bb66d7320f6p-03,
				0x1.b81d25786c92ap-01, -0x1.fee71556ed572p-03, -0x1.661d992daa5b4p-04, 0x1.d435d6853ba42p-02, -0x1.8fc35881a0e8ep+00},
			[]float64{0x1.be301cc359cd4p+449, 0x1.45425c8c9ff52p+450, -0x1.9348e685db2d8p+448, 0x1.afd662ead0199p+450, 0x1.bf2c4aee5491p+450},
			[]float64{0x1.4748e73401057p+566, -0x1.2f1ec9379318p+567, 0x1.cb327dc5ba865p+565, 0x1.59058249830bcp+562, 0x1.11e5c89388c97p+566},
			[]float64{0x0p+00},
			-8.4444650068991e-310, -5.183742566067e-312,
		},
		{"adjacent crossings", 4,
			[]float64{-0x1.41b67313ad05p+497, -0x1.0eae5b08bd297p+498, -0x1.077f732e436p+498, 0x1.e558081819e3cp+498,
				-0x1.722bfb3282c88p+494, -0x1.7dc03383d6d2p+497, 0x1.dd30ff8d8c774p+493, -0x1.0199b753bf32p+499,
				-0x1.703a69375b2ap+493, -0x1.37dfc95fc5238p+496, -0x1.7eb84d4934e18p+497, -0x1.347e19ea5a067p+499,
				-0x1.8c5a772fdb602p+499, 0x1.287271ba09c66p+498, 0x1.73b7a354661fcp+497, -0x1.1314e8a3a0ce2p+497},
			[]float64{0x1.344361607ba67p+495, -0x1.e4cf57ac213abp+496, 0x1.1ef599c9b22ffp+498, 0x1.83848b60669eap+495},
			[]float64{0x1.3ddfbe7df6823p+498, 0x1.c973f8d1681d5p+496, 0x1.805360648283p+495, -0x1.3202748cced9cp+495},
			[]float64{0x0p+00},
			-9.060408191387941e-150, -2.5687449625921426,
		},
		{"nearly repeated poles", 2,
			[]float64{0x1.148733c6a40b7p+00, 0x1.1522ded724218p+00,
				0x0p+00, -0x1.0b202cf4f7f77p+53},
			[]float64{-0x1.3e94bbb1fd28p+01, 0x1.b3e0cbc9b0b69p+49},
			[]float64{-0x1.d492c6bfce02p-02, 0x1.3cf368c5c1a78p-02},
			[]float64{-0x1.1ce37fdf471cap-01},
			0.9471607880047331, 0.062249562480618144,
		},
		{"scaled input", 2,
			[]float64{-0x1.d1f1022885fd5p+48, -0x1.b6180c858398dp+49,
				-0x1.b6180c8583986p+49, -0x1.9be928d0870b2p+50},
			[]float64{0x1.66e74e5d50d41p+649, 0x1.51740a09800ccp+650},
			[]float64{-0x1.5fd4c7b1bf958p+354, -0x1.36955f346e79fp+358},
			[]float64{0x1.a16fb9ea56113p+954},
			2.874848189170041e-289, 1.2423621978487488e-290,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g, err := NewFromSlices(tc.n, 1, 1, tc.a, tc.b, tc.c, tc.d, 0)
			if err != nil {
				t.Fatal(err)
			}
			got, err := Pidtune(g, PidtunePI, 0, nil)
			if err != nil {
				if got != nil || !errors.Is(err, ErrPIDTuningTargetUnattainable) && !errors.Is(err, ErrAccuracyUnverified) {
					t.Fatalf("got %+v, %v", got, err)
				}
				return
			}
			if got == nil || got.Kp == tc.kp && got.Ki == tc.ki {
				t.Fatalf("accepted invalid design %+v", got)
			}
			gate := &pidtuneGate{plant: g, p: pidTuningPlant{modes: pidTuningModes(g)}}
			if err := gate.checkResonantPI(got, 58.5); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestPidtuneRootSigns(t *testing.T) {
	p := func(c ...int64) ipoly {
		v := make(ipoly, len(c))
		for i, a := range c {
			v[i] = big.NewInt(a)
		}
		return v
	}
	// Roots -1, 0, 1 (double), 2 and 3. Only the three distinct positive ones count.
	r := ipolyMul(ipolyMul(p(0, 1, 1), p(1, -2, 1)), p(6, -5, 1))
	for _, tc := range []struct {
		q        ipoly
		sum      int
		negative bool
	}{
		{p(1), 3, false},
		{p(-1), -3, true},
		{p(-1, 1), 2, false},
		{p(-2, 1), 0, true},
		{p(2, -3, 1), 1, false},
		{p(3, -4, 1), -1, true},
		{r, 0, false},
		{p(15, -16, 4), 1, true},
	} {
		if got := pidRootSigns(r, tc.q); got != tc.sum {
			t.Errorf("query %v got %d want %d", tc.q, got, tc.sum)
		}
		if pidNegativeAtRoot(r, tc.q) != tc.negative {
			t.Errorf("wrong sign decision for %v", tc.q)
		}
	}
}

func TestPidtunePILoop(t *testing.T) {
	for _, tc := range []struct {
		dt   float64
		form PIDFormula
		want int64
	}{
		{0, ForwardEuler, 19},
		{.5, ForwardEuler, 3},
		{.5, BackwardEuler, 5},
		{.5, Trapezoidal, 4},
	} {
		p := loopPolys{k: 2, dt: tc.dt, num: ipoly{big.NewInt(1)}, den: ipoly{big.NewInt(1)}}
		n, d := p.piLoop(&PID{Kp: 3, Ki: 4, Dt: tc.dt, IFormula: tc.form})
		v := new(big.Int).Add(n[0], n[1])
		if d[0].Sign() != 0 || v.Cmp(new(big.Int).Mul(d[1], big.NewInt(tc.want))) != 0 {
			t.Fatalf("dt=%g formula %v: %v/%v", tc.dt, tc.form, n, d)
		}
	}
}
