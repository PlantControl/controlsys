package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// exactMarginCase is a SISO loop of a census row (literal data) with the
// crossings and margins of the stored model from an independent exact
// oracle, census/7yccj2/exact/exactmarg.py: Python Fractions,
// Faddeev–LeVerrier on (A, B, C, D), Sturm isolation of the crossing
// polynomials, roots bisected to 2^-200 relative (7YCCJ2).
type exactMarginCase struct {
	name           string
	a, b, c        []float64
	d, dt          float64
	ph, gm, gc, pm []float64
}

func (c exactMarginCase) system(t *testing.T) *System {
	t.Helper()
	n := len(c.b)
	sys, err := New(mat.NewDense(n, n, append([]float64(nil), c.a...)), mat.NewDense(n, 1, append([]float64(nil), c.b...)), mat.NewDense(1, n, append([]float64(nil), c.c...)), mat.NewDense(1, 1, []float64{c.d}), c.dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func checkExactMargins(t *testing.T, cases []exactMarginCase) {
	t.Helper()
	near := func(x, y, tol float64) bool { return math.Abs(x-y) <= tol*max(1, math.Abs(y)) }
	for _, c := range cases {
		res, err := AllMargin(c.system(t))
		if err != nil {
			t.Errorf("%s: AllMargin: %v", c.name, err)
			continue
		}
		ok := len(res.PhaseCrossFreqs) == len(c.ph) && len(res.GainCrossFreqs) == len(c.gc)
		for i := 0; ok && i < len(c.ph); i++ {
			ok = math.Abs(res.PhaseCrossFreqs[i]-c.ph[i]) <= 1e-12*c.ph[i] && near(res.GainMargins[i], c.gm[i], 1e-12)
		}
		for i := 0; ok && i < len(c.gc); i++ {
			ok = math.Abs(res.GainCrossFreqs[i]-c.gc[i]) <= 1e-12*c.gc[i] && near(res.PhaseMargins[i], c.pm[i], 1e-12)
		}
		if !ok {
			t.Errorf("%s: phase %v GM %v gain %v PM %v, want %v %v %v %v", c.name, res.PhaseCrossFreqs, res.GainMargins, res.GainCrossFreqs, res.PhaseMargins, c.ph, c.gm, c.gc, c.pm)
		}
	}
}

// TestAllMarginFlatPhaseBiproperCrossing: on biproper loops with D < 0 the
// phase nears −180° asymptotically, flat to 1e-7° over percents of ω. The
// pencil root of L − L~ fell 2% (nse-rot/56) and 1% (lit/nse-rot/171-redraw)
// off the crossing, and polish accepted it unbracketed on |f| ≤ 1e-7°
// (7YCCJ2 F3). The crossings are the exact ones of the stored model.
func TestAllMarginFlatPhaseBiproperCrossing(t *testing.T) {
	checkExactMargins(t, []exactMarginCase{
		{
			name: "nse-rot/56",
			a:    []float64{-0x1.80bcc0240106bp+49, -0x1.928b438b81e82p+50, -0x1.928b438b81e77p+50, -0x1.a52cc1f0e34c7p+51},
			b:    []float64{-0x1.29d14689e8f1ep+47, -0x1.3799ee0a90759p+48},
			c:    []float64{0x1.0394280d8dd02p+00, -0x1.22c527dd8b10bp+01},
			d:    -0x1.7cc309355da7ap-01, dt: 0x0p+00,
			ph: []float64{220086575.96080953}, gm: []float64{4.305763285574376},
			gc: []float64{}, pm: []float64{},
		},
		{
			name: "lit/nse-rot/171-redraw",
			a:    []float64{0x1.ff3e69fb928a8p+46, 0x1.804ea3cdba20dp+47, 0x1.54f0b5189f193p+48, 0x1.804ea3cdba1c2p+47, 0x1.20e33c15ecaa8p+48, 0x1.0049cc7b18b7fp+49, 0x1.54f0b5189f196p+48, 0x1.0049cc7b18b88p+49, 0x1.c6bc328b94006p+49},
			b:    []float64{0x1.d73313a247cdep+47, 0x1.62349adea5ff1p+48, 0x1.3a3c416e37e07p+49},
			c:    []float64{-0x1.b9db7d6ee84bfp-02, -0x1.29223aca38a1cp-01, 0x1.d7a01844d932ap-01},
			d:    -0x1.0dff51e9a525p-04, dt: 0x0p+00,
			ph: []float64{56841407.64007202}, gm: []float64{11.347471503034738},
			gc: []float64{0.3021226479140087}, pm: []float64{149.2077534273405},
		},
	})
}

// TestAllMarginTinyResponsePhaseCrossings: census row matched-hid/2-unobs-true
// as generated on amd64 crosses −180° at 120.16 and 245.86 with |L| about
// 1e-12 and 5e-16 (GM 239 and 313 dB). The pencil of L − L~ had no root
// near either, and the scan towards Nyquist met them in pairs with the
// 0° crossings between, so on real x86 the first was lost (7YCCJ2 F6). The
// crossings come from the exact phase polynomial, whatever the pencil.
func TestAllMarginTinyResponsePhaseCrossings(t *testing.T) {
	checkExactMargins(t, []exactMarginCase{
		{
			name: "matched-hid/2-unobs-true amd64",
			a:    []float64{0x1.dcfbf8a8e380bp+03, -0x1.56a0fef0a57e6p+05, -0x1.935dac39de826p+02, 0x1.0d1a900a4243ep+03, -0x1.ebc7d839a0a59p+05, 0x1.8427633adb83ep+02, -0x1.8fa811c1f7db8p+03, -0x1.328126dfeede8p+03, 0x1.3565c84e4d6f9p+04, -0x1.cb3384cbb884dp+05, -0x1.20589b9e10162p+03, 0x1.6231f72a76e4bp+03, -0x1.452dab76a538bp+06, 0x1.240630b665294p+03, -0x1.048af52a13578p+04, -0x1.94c704716033ap+03, 0x1.754a4ef3b1acfp+01, -0x1.006257d51a8e8p+04, 0x1.df0dc62e996b4p-02, 0x1.47dce98923559p+02, -0x1.3f35322ef0c01p+04, 0x1.c2591d4531936p+00, -0x1.295226ee95bdap+02, -0x1.585d5354d71b1p+01, 0x1.d74207e47c11bp+01, -0x1.9208a90cf88b2p+03, -0x1.4895c572ab03cp+01, 0x1.6574711d8c1f3p+01, -0x1.074861a34d3fdp+04, 0x1.331534f9f28c5p+01, -0x1.cfde6a38a2238p+01, -0x1.257ae3893b8dep+01, -0x1.eb6e60fad809p+03, 0x1.7e43bd35a34edp+05, 0x1.af3f79de4b878p+02, -0x1.31417505620e3p+03, 0x1.0a88925933345p+06, -0x1.cdbc6160e22ep+02, 0x1.aeb0bf19ab866p+03, 0x1.4966a13a8ca0ap+03, 0x1.000d2cc52c1fp+03, -0x1.2990e40269a4dp+04, -0x1.0700933014fabp+02, 0x1.276a2653173aap+01, -0x1.b64307e5c2d51p+04, 0x1.ed814689aad96p+01, -0x1.5ddd4fc2320fdp+02, -0x1.2561f4bb2749cp+02, 0x1.e8e22b7fd7fp+04, -0x1.77b461d935639p+06, -0x1.c0e3e6f566702p+03, 0x1.17ce0649f5965p+04, -0x1.04fe24988b68cp+07, 0x1.bd991e8d2153ep+03, -0x1.a95ce0e0494d9p+04, -0x1.4c9bf4976e36ap+04, -0x1.c1b0a6023f738p+01, 0x1.477ad59a795bfp+03, 0x1.54feae5fae5b5p+01, -0x1.751c7ad10b4cep-01, 0x1.dfd6e6141cadep+03, -0x1.2cc8a3e69c70cp+01, 0x1.6b8b640f49ed9p+01, 0x1.9e7233e220382p+01},
			b:    []float64{-0x1.7c9a3c85826ep-02, -0x1.306a2f36dde74p-02, -0x1.fff9eca79f192p-02, 0x1.8aff14bb09c8bp-07, 0x1.ee667cf98248p-04, -0x1.20daf6c3e52bfp-01, 0x1.11eadc6ca9ea5p-01, -0x1.66cd61158615dp-01},
			c:    []float64{0x1.57d6d3764ae68p+00, 0x1.670d64f2524a6p+00, -0x1.66a8204c4416p+01, -0x1.18113f1b40eb6p+00, -0x1.88a7248f4f5ep-03, 0x1.cb1be6a4bd3a9p+00, -0x1.5cd4a7fc27dfep-04, -0x1.bcddb4aef5131p-01},
			d:    0x0p+00, dt: 0x1.47ae147ae147bp-07,
			ph: []float64{1.6555700177755477, 120.16068956390488, 245.85836254642516, 314.1592653589793}, gm: []float64{-16.37267348319196, 238.83565731569792, 313.465854353872, 304.7718823236815},
			gc: []float64{2.4257090278155644}, pm: []float64{-90.06934168839513},
		},
	})
}

// TestAllMarginHiddenAxisModeMargins: census axis-hid/axis-kept rows carry
// an uncontrollable or unobservable mode within ~1e-15 of the boundary, a
// pole and zero that nearly cancel beside crossings. axis-hid/5-unc crosses
// −180° at 0.70442642725982, 2e-13 below the pole pair, where the double
// solve's phase is off ~0.4°, and the pencil missed it. The margins there
// change by degrees or dB per ulp of ω, so evaluated at the float ω they
// were off: PM 160.75° for 161.00° (axis-hid/4-unc), GM −290.125 for
// −290.097 dB (axis-kept/14-unc), PM −14.70° for −11.28° (axis-hid/17-unc);
// they come from the exact polynomials at the root. Under B·2^−554,
// C·2^−448 (axis-hid/11-unobs unf) |L| at Nyquist is subnormal and its
// GM read 6410.0007 for 6410.0099 dB (7YCCJ2 F7).
func TestAllMarginHiddenAxisModeMargins(t *testing.T) {
	checkExactMargins(t, []exactMarginCase{
		{
			name: "axis-hid/5-unc",
			a:    []float64{-0x1.480eff9075c93p+01, -0x1.9d87d33f8f11ep-01, -0x1.b586090faf933p-02, 0x1.d201e9a8bb973p-02, -0x1.ffb966d6b854fp-01, 0x1.012575cac2411p-01, -0x1.ec29c388f24b7p-02, -0x1.49c72eeeee9c5p+00, -0x1.206d72525ab1p-08, -0x1.28e53473f2a65p-02, 0x1.1223a83413b7ep-02, -0x1.32c60c1b6b411p+00, -0x1.2de6b7526607fp-02, 0x1.238e0329a99bfp-01, -0x1.5e1a1c450828dp+01, 0x1.5b7094b3d9dd5p-06, 0x1.6f4d060fcfdf1p-04, -0x1.db4cb0d2b0761p-01, 0x1.145b38188cb5p-02, 0x1.45a14f09b8093p+00, 0x1.39cb85f76c55fp-02, -0x1.35227493b1829p+00, 0x1.65c96800de054p-01, 0x1.62edc0626745ap+00, 0x1.6b20e7b6c50f7p-01, 0x1.102260bbe52dbp+00, -0x1.81f5a9d1729p-05, 0x1.c67e5110da9e4p-01, -0x1.718ab893b3074p-01, -0x1.0ada901d2fa38p-04, -0x1.8a6dd7f8adedap-04, -0x1.89a6ac69afd8cp-04, 0x1.4f87902131ea2p+00, 0x1.910472e192249p-01, 0x1.8636f89850b4fp-07, -0x1.7aee5753b0a41p-04},
			b:    []float64{0x1.eb27a73a8ee44p-01, -0x1.f5f44cbb629bfp-02, 0x1.adb3749377be5p+00, 0x1.d0eccfa5aec37p-01, -0x1.4c6358dba35f5p-02, -0x1.21a98045a3965p+00},
			c:    []float64{-0x1.d798f0de2bcfdp-01, -0x1.5bf1cec665bc2p-02, -0x1.5362a91e821bap-02, -0x1.1d166000bb2a9p+00, -0x1.5e341dc7137cp-04, -0x1.6561fcfc44e37p+00},
			d:    0x0p+00, dt: 0x0p+00,
			ph: []float64{0.6293686088463261, 0.7044264272598195}, gm: []float64{15.869925826243563, 15.741779132944417},
			gc: []float64{0.7044264272599517, 0.7044264272599522}, pm: []float64{94.76407724804787, -82.26404344722863},
		},
		{
			name: "axis-hid/4-unc",
			a:    []float64{-0x1.bd02cd86050bap-01, 0x1.4244cc06aca21p-03, 0x1.73629a6dc03eep-07, 0x1.1277d44aad30dp-04, 0x1.481d5dc541b7dp+00, -0x1.0f358aac84812p-01, -0x1.fd5e5c67dbd28p-02, -0x1.effff62bf00ccp-02, -0x1.3b51695564d0cp-01, 0x1.5021dae33f49p-04, -0x1.614da102c4275p-05, 0x1.09ce789167189p-02, -0x1.7cf9d5e11e3b5p-02, 0x1.0aac9882153fp-03, -0x1.1e309f27ba687p-04, -0x1.7d53ed0ee0692p-02},
			b:    []float64{0x1.87e4c1d10653ap-03, 0x1.f4a5b02e653f9p-02, 0x1.4293301d7ec5bp-03, 0x1.a841512d7a388p-03},
			c:    []float64{-0x1.6eb0182e6ad82p+00, -0x1.59f3612943015p-02, -0x1.00535f09ca3fdp-04, -0x1.e0ccf5a84f09ep-04},
			d:    0x0p+00, dt: 0x1.999999999999ap-04,
			ph: []float64{}, gm: []float64{},
			gc: []float64{31.41592653589792}, pm: []float64{160.99977118631645},
		},
		{
			name: "axis-kept/14-unc",
			a:    []float64{0x1.1f7b056e6db53p-01, -0x1.3d8632769ce1ap-02, -0x1.b98ce1f91f50fp-02, -0x1.a6f65ee77266ap-02, -0x1.f25b019b86231p-03, 0x1.66b3c1a2143e6p-01, 0x1.ce6b55696a7a9p-04, 0x1.614f04f0b89d2p-01, 0x1.40efbcf4d32d1p-04, 0x1.0cc2f78d27ea8p-02, 0x1.4665b822cf2f3p+00, 0x1.df92f9ccd0a2ep-03, 0x1.38621fcf24974p-02, 0x1.47b818f89efdfp-05, -0x1.e2982fc290564p-01, -0x1.0b3cd44a0a5e4p-03},
			b:    []float64{-0x1.d3ed7acf0959fp-03, -0x1.0118d7c18a1c4p-01, 0x1.baf3b83f8f669p-01, -0x1.d36e352f5bbb6p-01},
			c:    []float64{-0x1.6dfd9abfc5457p-03, 0x1.2943c834b190ep+01, 0x1.48b46c832b91ap-03, 0x1.f9658c02ff46ep-04},
			d:    0x0p+00, dt: 0x1.999999999999ap-04,
			ph: []float64{3.1123815439432367}, gm: []float64{-290.09692814073713},
			gc: []float64{11.477940658336884}, pm: []float64{-168.47587775263784},
		},
		{
			name: "axis-hid/17-unc",
			a:    []float64{-0x1.adaef2d2fc2c1p-03, 0x1.3b08da65ab129p-02, -0x1.01225d1956abap-01, 0x1.2607ae07b202ep-06, -0x1.54b2e4500b29p-01, 0x1.1c64ba02b60d9p-02, -0x1.651e7d7acdb0ap+00, 0x1.306600328e309p-01, -0x1.4e6e05d615568p-01, -0x1.34f03d9a073p-04, -0x1.2d27bf98c29c2p-03, 0x1.910f366a4ea3dp-01, 0x1.c264b659742ddp-02, 0x1.700292702c961p-04, 0x1.027e7d2e659e1p-01, -0x1.01cf30ebe87d3p-02},
			b:    []float64{-0x1.a2ced9c13228ap-04, 0x1.8b2feab5cf617p-01, 0x1.e9cd1c55a445ap-04, -0x1.2013676883e79p-03},
			c:    []float64{-0x1.a571096243ed9p+00, -0x1.fae4f6d30fac4p-03, 0x1.774e4b161f23bp+00, -0x1.36109f273a756p+00},
			d:    0x0p+00, dt: 0x1.999999999999ap-04,
			ph: []float64{31.415926442214968, 31.41592653589793}, gm: []float64{0.28559979726719786, -11.860462570254862},
			gc: []float64{31.415926535897924}, pm: []float64{-11.280308376175071},
		},
		{
			name: "axis-hid/11-unobs unf",
			a:    []float64{0x1.53d8fad9c6cdep-01, 0x1.703995504d6c1p-01, -0x1.521bdf3bacd9cp-04, 0x1.02fc5a7748001p-04, 0x1.a9adf52258286p-05, 0x1.27820fa76dd96p-02, 0x1.20410b1095d73p-01, 0x1.4afb1b03a8959p-06, -0x1.88277e9c9e2ep-03, -0x1.0d7f401b6028ap-06, 0x1.cd205eca689d9p-03, 0x1.b9967715f5a26p-02, 0x1.ade4b26e4589ep-01, -0x1.3e7d35809df4dp-01, -0x1.b43e99fd9bc6bp-02, 0x1.22c8044f89a48p-01, -0x1.8f0e6a29a469cp-02, -0x1.443f397fb5eap-01, 0x1.33a38bb096fe2p-01, 0x1.2c48d6fc795fap-01, 0x1.0d8ebda99b11ap-04, 0x1.7e3fcc31cd738p-02, 0x1.1bf4593da61bep-02, -0x1.bef45fb4c4781p-02, 0x1.babbaefc256f6p-03},
			b:    []float64{-0x1.c75ee24846b78p-516, 0x1.21b3a2a58f023p-519, 0x1.1ab7280ca039dp-516, 0x1.aefd67999b12dp-517, -0x1.d051097617991p-515},
			c:    []float64{-0x1.077b162bf66c1p-550, 0x1.78870740f7d12p-552, 0x1.4b7c34d8fd999p-554, 0x1.38407d8491dffp-550, 0x1.a17c433523ee3p-551},
			d:    0x0p+00, dt: 0x1.999999999999ap-04,
			ph: []float64{31.41592653589793}, gm: []float64{6410.009912335504},
			gc: []float64{}, pm: []float64{},
		},
	})
}

// TestAllMarginCoincidentGainCrossingsUnverified: census row axis-hid/12-unc
// crosses |L| = 1 twice within one ulp of ω ≈ 20.9445 beside a hidden mode,
// with PM 79.31° and 143.83°: float64 holds one ω for both, and AllMargin
// reported the first PM twice with nil (7YCCJ2 F7).
func TestAllMarginCoincidentGainCrossingsUnverified(t *testing.T) {
	c := exactMarginCase{
		a:  []float64{0x1.161ca0727f74cp-01, -0x1.9e2fb7330b16bp-01, 0x1.e85afa371337ap-02, -0x1.97a35ad527c39p-01, -0x1.0bc0c7073670cp-01, 0x1.09820af617d6ep-02, 0x1.012637d01456ep-01, 0x1.f76486bd1a8c5p-01, -0x1.032c31f623ffep-04, -0x1.dae05c89d1d32p-04, -0x1.afde8844263eap-03, -0x1.1c066a8ed6025p-02, -0x1.12a5c01aeb047p+00, -0x1.1291edc6a6a6dp-01, -0x1.4824267601b53p-03, 0x1.1c8ed365fec33p-01, 0x1.0cac2cdafb444p-02, 0x1.c5aa58a193e29p-02, -0x1.6f0935f79343cp-01, 0x1.7475096049cc4p-08, -0x1.f78da10d5cd22p-02, -0x1.34f0a5ff12f31p+00, -0x1.045f6411e2f27p-02, -0x1.2877e027d9672p-02, 0x1.d31d95e145e42p-08},
		b:  []float64{-0x1.6bebb9f803d48p-04, 0x1.75d4a0a15fb8dp+00, -0x1.a4047185aa45bp-01, -0x1.1fa8ac869a201p-01, -0x1.1081c4a494c6dp-01},
		c:  []float64{0x1.e5afea8721dd5p-03, 0x1.5d115fbbc0203p-02, 0x1.44fb63ca924fp-04, -0x1.ffc9400c1b50bp+00, -0x1.c2fecef70a6fep-02},
		dt: 0x1.999999999999ap-04,
	}
	if res, err := AllMargin(c.system(t)); !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("AllMargin = %+v, %v; want ErrAccuracyUnverified", res, err)
	}
}
