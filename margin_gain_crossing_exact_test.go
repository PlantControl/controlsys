package controlsys

import (
	"errors"
	"math"
	"math/big"
	"testing"
)

// TestAllMarginGainCrossingHugeFrequency: the single gain crossing of the
// stored loop lies at ω ≈ 1e285 (axis-hid/1-unc, ovf variant), where the
// exact isolation needed ~2000 bisections and stopped at its 400 cap; the
// float search found none and AllMargin reported no crossing with nil
// (6KWGJ3). Expectations from census/6kwgj3/exact/exactmarg.py.
func TestAllMarginGainCrossingHugeFrequency(t *testing.T) {
	checkExactMargins(t, []exactMarginCase{{
		name: "axis-hid/1-unc|ovf",
		a:    []float64{-0x1.2050ff686e042p+00, 0x1.3067ca853000bp+01, 0x1.9fd50896202c1p+03, 0x1.421260df197f9p+01, -0x1.d4e90964f7857p+00, 0x1.a3823b77ef445p-03, -0x1.9ed2ec0bfbe95p+03, -0x1.21e62c8a06ddbp+02, -0x1.8166753d4b068p+03, 0x1.a95689af1358bp+03, 0x1.5e42e8f9048a3p-02, -0x1.b1cde415311d4p+02, -0x1.1de00a996f5bbp+00, 0x1.6adbe268476b6p+01, 0x1.5e8d4d401dc13p+02, -0x1.687584ce91369p+00},
		b:    []float64{-0x1.b7dfbda19ac41p+445, -0x1.948580b02155dp+447, 0x1.5b0a5a51cd344p+446, -0x1.175d8b54840cap+448},
		c:    []float64{0x1.19c14e8d5ed9dp+500, -0x1.229744638cfd9p+498, -0x1.3d5a94b51e65ep+501, 0x1.4c7b700733db7p+500},
		gc:   []float64{5.40022519388003e+285},
		pm:   []float64{-90},
	}})
}

// TestAllMarginGainCrossingNearNyquist: with N(−1) = 0 and |L| ~ 1e300
// (matched/21, edge variant) |L| falls through 1 at θ = π − O(1e-261),
// which rounds to the Nyquist frequency fl(π)/Ts. It is a crossing of the
// stored model, reported at fl(π)/Ts with its exact phase margin; it was
// dropped with nil (6KWGJ3). Expectations from exactmarg.py, the PM also
// from census/6kwgj3/indep/nyqcheck.py (Fractions).
func TestAllMarginGainCrossingNearNyquist(t *testing.T) {
	checkExactMargins(t, []exactMarginCase{{
		name: "matched/21|edge",
		a:    []float64{0x1.fb593b0013702p-01, -0x1.dc149f65d82p-10, 0x1.fbfe223e116d8p+00, 0x1p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.f90df8d4917cdp-01, 0x1.fbfe223e116d8p+00, 0x1p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.f7fc447c22dafp-01, 0x1p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.f6c1a1c301be7p-01, 0x1.99a5258541d1cp+08, 0x1.faefb8974e4e4p+01, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.f5df712e9c9c7p-01, 0x1.39a8f1fdbbe2cp-07, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, -0x1.39a8f1fdbbe2cp-07, 0x1.f5df712e9c9c7p-01},
		b:    []float64{0, 0, 0, 0x1.281846760106ep+365, 0, 0x1.281846760106ep+365},
		c:    []float64{0x1.fdac9d8009b81p+609, -0x1.dc149f65d82p+599, 0x1.fbfe223e116d8p+609, 0x1p+609, 0, 0},
		dt:   0x1.47ae147ae147bp-07,
		ph:   []float64{1.2601992642661417, 314.15926438736517},
		gm:   []float64{-6056.68481683887, -5214.337375823357},
		gc:   []float64{math.Pi / 0x1.47ae147ae147bp-07},
		pm:   []float64{-90},
	}})
}

// TestAllMarginGainCrossingsOneUlpApart: |L| grazes 1, crossing it twice
// within an ulp or two of ω. The exact sign of |N|² − |D|² changes at no
// float between them, so the float search lost both and AllMargin reported
// none, or one, with nil (6KWGJ3). Each is the float its root rounds to;
// the phase margins at the two roots differ by over 100° yet share a float
// ω, so they are not resolved: ErrAccuracyUnverified, the crossings found.
// Expectations from exactmarg.py.
func TestAllMarginGainCrossingsOneUlpApart(t *testing.T) {
	for _, c := range []exactMarginCase{{
		name: "axis-hid/19-unobs",
		a:    []float64{-0x1.41b67313ad04fp-01, -0x1.6d4a678ef43ecp+00, -0x1.60ba07cff7268p+00, 0x1.2f2f93b48ddep+01, 0x1.1de5334c3ba2fp-02, -0x1.7dc03383d6d1fp-01, 0x1.caa635f532311p-03, -0x1.85d4e46b6bd31p+00, 0x1.36e3055fe3b45p-02, -0x1.e18cc468acad3p-02, -0x1.7eb84d4934e17p-01, -0x1.37f72ae232feap+00, -0x1.c8de06d85c4c3p+01, 0x1.5627cefbee6acp-01, -0x1.dca4dd2137f9ep-02, -0x1.1314e8a3a0ce2p-01},
		b:    []float64{0x1.cfa60424cc8eep-01, -0x1.84b4c16df3097p-01, 0x1.ef8a37030e3f5p-01, -0x1.c1893e9221f5fp-03},
		c:    []float64{0x1.f254a25e7ebe3p-02, 0x1.77071200967acp-01, 0x1.5ceba952ed82ap-02, 0x1.0985aab2dcdd4p-02},
		gc:   []float64{3.3390151841604596, 3.33901518416046},
	}, {
		name: "axis-hid/3-unc",
		a:    []float64{0x1.889435844b415p-03, -0x1.3981a3be97847p-02, -0x1.c00f5a838f1e6p-03, 0x1.1d7e1d7bdb14ep-02, 0x1.4cc5441711151p+00, 0x1.181037184f2f9p-02, 0x1.14ca330fec457p-02, -0x1.2d0083f60aa26p-02, -0x1.9abb1c5f8c02bp-01, -0x1.b4760fa2415bdp-02, 0x1.1a7510b423124p-02, 0x1.1a24ec99f74a4p-01, 0x1.468b794bb135ep-03, 0x1.905de3a923debp+00, 0x1.16ef636a9058cp-01, 0x1.0576a68b8e23p-03},
		b:    []float64{0x1.219126957c195p-01, 0x1.34f8f1ffee531p-01, -0x1.b6cdb369f088cp+00, 0x1.9955a94a531cap-03},
		c:    []float64{-0x1.0bdda5699e5f1p-02, 0x1.32825890ad6aap+00, 0x1.cf9d23a6cbf29p-03, 0x1.a0c80c3b0d0d5p+00},
		dt:   0x1.999999999999ap-04,
		gc:   []float64{4.470055026734214, 18.44694451402047, 18.446944514020476},
	}} {
		if _, err := AllMargin(c.system(t)); !errors.Is(err, ErrAccuracyUnverified) {
			t.Errorf("%s: AllMargin err %v, want ErrAccuracyUnverified", c.name, err)
		}
		res, err := allMargin(c.system(t), true)
		if !errors.Is(err, ErrAccuracyUnverified) || res == nil {
			t.Errorf("%s: allMargin err %v, want ErrAccuracyUnverified with a result", c.name, err)
			continue
		}
		ok := len(res.GainCrossFreqs) == len(c.gc)
		for i := 0; ok && i < len(c.gc); i++ {
			ok = math.Abs(res.GainCrossFreqs[i]-c.gc[i]) <= 1e-12*c.gc[i]
		}
		if !ok {
			t.Errorf("%s: gain crossings %v, want %v", c.name, res.GainCrossFreqs, c.gc)
		}
	}
}

// TestIsolatePositiveWideRootRange: roots 1/(3·2^1200) and 3·2^1200, and
// 1/(3·2^1200) and 1/(5·2^1200), need over 1200 bisections; the isolation's depth spans the roots' range instead of
// a fixed 400 (6KWGJ3).
func TestIsolatePositiveWideRootRange(t *testing.T) {
	r := new(big.Int).Lsh(big.NewInt(3), 1200)
	mid := new(big.Int).Mul(r, r)
	mid.Add(mid, big.NewInt(1)).Neg(mid)
	f := new(big.Int).Lsh(big.NewInt(5), 1200)
	tinyMid := new(big.Int).Add(r, f)
	for _, p := range []ipoly{
		{new(big.Int).Set(r), mid, new(big.Int).Set(r)},
		{big.NewInt(1), tinyMid.Neg(tinyMid), new(big.Int).Mul(r, f)},
	} {
		roots, ok := isolatePositive(p)
		if !ok || len(roots) != 2 {
			t.Fatalf("isolatePositive: %d roots, ok %v; want 2", len(roots), ok)
		}
		for _, r := range roots {
			if !r.exact && p.signAt(r.lo, r.q) == p.signAt(r.hi, r.q) {
				t.Errorf("interval (%v, %v)/2^%d does not bracket a root", r.lo, r.hi, r.q)
			}
		}
	}
}

// TestGainCrossingsExactUnresolvedIsUnverified: where the loop is in the
// exact crossing polynomial's scope but the polynomial's crossings are not
// resolved (here two roots 2^-500 apart, below the isolation's separation
// cap), the gain crossings are ErrAccuracyUnverified, not the float
// search's (6KWGJ3).
func TestGainCrossingsExactUnresolvedIsUnverified(t *testing.T) {
	sys, err := NewFromSlices(1, 1, 1, []float64{-1}, []float64{1}, []float64{2}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	r, err := newRationalLoop(sys)
	if err != nil {
		t.Fatal(err)
	}
	p500 := new(big.Int).Lsh(big.NewInt(1), 500)
	c2 := new(big.Int).Mul(big.NewInt(9), p500)
	c1 := new(big.Int).Mul(big.NewInt(6), p500)
	c1.Add(c1, big.NewInt(3)).Neg(c1)
	c0 := new(big.Int).Add(p500, big.NewInt(1))
	r.counter, r.counterGamma = &crossingCounter{p: ipoly{c0, c1, c2}}, 1
	if ws, err := r.gainCrossings(1); !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("gainCrossings = %v, %v; want ErrAccuracyUnverified", ws, err)
	}
}

// TestAllMarginGainCrossingNyquistPencilRoot: L = k(z+1)/z, k = 1e20,
// crosses |L| = 1 at θ = π − 2·asin(1/(2k)), which rounds to fl(π)/Ts;
// there z+1 ≈ jδ, so L ≈ −j and PM = 90°. The pencil puts its root at
// z = −1 too: one crossing, reported once (6KWGJ3).
func TestAllMarginGainCrossingNyquistPencilRoot(t *testing.T) {
	checkExactMargins(t, []exactMarginCase{{
		name: "k(z+1)/z",
		a:    []float64{0}, b: []float64{1}, c: []float64{1e20}, d: 1e20, dt: 0.1,
		gc: []float64{math.Pi / 0.1},
		pm: []float64{90},
	}})
	sys, err := NewFromSlices(1, 1, 1, []float64{0}, []float64{1}, []float64{1e20}, []float64{1e20}, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	r, err := newRationalLoop(sys)
	if err != nil {
		t.Fatal(err)
	}
	r.gamma = 1
	if ws, ok := r.exactCrossings([]float64{r.nyquist()}, r.nyquist()); !ok || len(ws) != 1 {
		t.Errorf("exactCrossings with the pencil's Nyquist root = %v, %v; want one crossing", ws, ok)
	}
}

// TestPidtuneGainCrossingAtNyquist: AllMargin reports the gain crossing
// of matched/3 (edge variant) just below the exact Nyquist frequency at
// fl(π)/Ts, where no design can sit (wc must lie below it). Pidtune passes
// over it, as over one above math.MaxFloat64, and designs as before
// (6KWGJ3); the design is stable with PM 60° at ω = 0.0609 by an exact
// check (census/6kwgj3/pidexact/verifyd.py).
func TestPidtuneGainCrossingAtNyquist(t *testing.T) {
	c := exactMarginCase{
		a:  []float64{0x1.fff008014c834p-01, 0x1p+00, 0, 0, 0, 0, 0, 0x1.ff14e78b5613p-01, 0x1.0683a33eaf435p+15, 0x1.ffdef9767968ap+01, 0x1.41b61bd4adc53p+12, 0x1.fff3edbc90ea8p+01, 0, 0, 0x1.ffbdf2ecf2d14p-01, 0x1.f30b15886b9dap-14, 0, 0, 0, 0, -0x1.f30b15886b9dap-14, 0x1.ffbdf2ecf2d14p-01, 0x1.41b61bd4adc53p+12, 0x1.fff3edbc90ea8p+01, 0, 0, 0, 0, 0x1.ffe7db7921d4fp-01, 0x1.975893e319adbp-11, 0, 0, 0, 0, -0x1.975893e319adbp-11, 0x1.ffe7db7921d4fp-01},
		b:  []float64{0, 0x1.f5a3bc97e0744p+481, 0, 0x1.f5a3bc97e0744p+481, 0, 0x1.f5a3bc97e0744p+481},
		c:  []float64{0x1.fff80400a641ap+465, 0x1p+465, 0, 0, 0, 0},
		dt: 0x1.0624dd2f1a9fcp-10,
	}
	sys := c.system(t)
	res, err := AllMargin(sys)
	if err != nil || len(res.GainCrossFreqs) == 0 || res.GainCrossFreqs[len(res.GainCrossFreqs)-1] != math.Pi/c.dt {
		t.Fatalf("AllMargin = %v, %v; want a gain crossing at fl(π)/Ts", res, err)
	}
	pid, err := Pidtune(sys, PidtunePI, 0, nil)
	if err != nil {
		t.Fatalf("Pidtune: %v", err)
	}
	if kp, ki := 0x1.7dc188d51bc6ep-1019, 0x1.80545fb9c1a63p-1021; math.Abs(pid.Kp-kp) > 1e-9*kp || math.Abs(pid.Ki-ki) > 1e-9*ki {
		t.Errorf("Kp, Ki = %g, %g; want %g, %g", pid.Kp, pid.Ki, kp, ki)
	}
}
