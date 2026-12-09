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

// TestAllMarginPhaseCrossingsWithinOneUlp: beside a hidden mode two roots
// of the phase polynomial can lie within an ulp or two of ω. Each crossing
// is the float its own root rounds to, with the margin at that root:
// axis-hid/16-unc and axis-hid/7-unc unf cross −180° twice 1–2 ulps
// apart, axis-hid/10-unobs crosses −180° and 0° within one ulp of 44.06,
// axis-hid/12-unobs unf likewise at 20.94. Sign tests of Q at floats
// cannot part them, and they were reported unresolved or missed (7YCCJ2).
func TestAllMarginPhaseCrossingsWithinOneUlp(t *testing.T) {
	checkExactMargins(t, []exactMarginCase{
		{
			name: "axis-hid/16-unc",
			a:    []float64{0x1.88c828177c5a3p-01, -0x1.049df76419edcp-04, 0x1.b33e5dfe55cdfp-03, -0x1.28180ad91554p-01, 0x1.043c2a6b8a23dp+00, -0x1.38435be867547p-01, -0x1.1f075dc15b32ap-01, 0x1.00479f8d53ffp+00, -0x1.8db09d0557a45p-03, -0x1.cbbe5504b5ac2p-01, -0x1.58e18354b1cf7p-07, -0x1.c74f3bd98e345p-02, 0x1.5d43aa12190ffp-05, 0x1.3887efe7d212fp-04, -0x1.a5d93e8946477p-02, 0x1.a29a84c2b4cbbp-04},
			b:    []float64{0x1.d2f8e299ad89bp-06, 0x1.e525423ae0b7fp-02, 0x1.6f1ed67334647p-01, 0x1.275fdef4b1637p-02},
			c:    []float64{0x1.e46502a4c6a1ep-02, -0x1.e13f836d8a864p-01, 0x1.5929190f90b63p-03, 0x1.fdf6039ed7abfp-02},
			d:    0x0p+00, dt: 0x1.999999999999ap-04,
			ph: []float64{4.956732320492316, 4.956732320492317}, gm: []float64{7.534694475176496, 24.09351898641093},
			gc: []float64{}, pm: []float64{},
		},
		{
			name: "axis-hid/7-unc unf",
			a:    []float64{-0x1.320a109237666p+00, -0x1.953e6d2ae1faep-06, 0x1.e1e22f3ca2609p-05, 0x1.98cad543b40b8p-03, 0x1.8996f003709fap-01, 0x1.429a1ba61e4cap-01, -0x1.661f3793ab6cdp-04, 0x1.3de55643ab808p-01, 0x1.9e08ad18cfd27p-01, -0x1.c62c1e3998979p-03, 0x1.0e3ce2f24c711p-04, 0x1.8ba4855c9b3e6p-01, -0x1.9a067b1fac3f7p-04, -0x1.45aac657dc5dbp+00, 0x1.341edd1caa5f8p-01, -0x1.0f4888d4364bp-01, 0x1.45a2ccd47456ap-03, -0x1.4dc5ecf457da5p-03, 0x1.3501dbb09c5f1p-02, 0x1.1c01effab2066p-01, -0x1.37f8465c11506p-01, 0x1.90019f319c6e2p-02, -0x1.f56e16b5f1a7bp-02, -0x1.9e935fcdfe529p-03, 0x1.f90c206d5caf9p-01},
			b:    []float64{0x1.240e47b188adcp-533, -0x1.07c10c2965e27p-532, 0x1.300c8db9b2f6p-533, -0x1.0d0836568efd1p-533, 0x1.10ee2bdd71866p-532},
			c:    []float64{0x1.ddaf56ec59fecp-538, -0x1.5c416f23d048fp-535, 0x1.0f5250766f052p-534, -0x1.8e56cb7c07bd7p-534, 0x1.682df1ea3f018p-533},
			d:    0x0p+00, dt: 0x1.999999999999ap-04,
			ph: []float64{26.037778767487314, 26.037778767487318, 31.41592653589793}, gm: []float64{6400.699602303212, 6414.4919303968745, 6405.18213976487},
			gc: []float64{}, pm: []float64{},
		},
		{
			name: "axis-hid/10-unobs",
			a:    []float64{-0x1.8591ec2f816e7p+00, -0x1.8b71d5e77e2fdp+03, 0x1.4c80e58ae6af3p-01, 0x1.3b8dbaaf07fe9p+02, -0x1.3c4a621415f5dp+03, 0x1.9ab45b19b1434p+03, -0x1.d4eed0371cbafp-01, 0x1.9041199738538p+00, 0x1.2449143b2e825p+04, 0x1.aced2d3396386p+04, -0x1.a1e16e86fc4e1p-01, -0x1.17ce300a6787ap+01, -0x1.587e0f4262b0cp+01, -0x1.82d20a5a601f6p+00, -0x1.1b37f47a88adap+02, -0x1.66953cac1c4c9p+01, -0x1.39814164d43f5p+04, 0x1.ec8369da88ebdp-02, -0x1.34cfa0e00cdc9p-01, -0x1.83d97731733c7p+04, 0x1.44ce8f59a2c15p+03, -0x1.ad5bb71af9ff9p+04, 0x1.eb8372760b2cdp+01, 0x1.778ec900a7f93p+04, 0x1.f15bf3163a667p-02},
			b:    []float64{0x1.131f417156e1ap+00, 0x1.c58fe78ecf02ep-01, 0x1.d315eaf594d63p-01, -0x1.6de08da271fb5p-01, 0x1.5b959b180e33ep-02},
			c:    []float64{-0x1.36faaa03f9958p+01, 0x1.1406af0847001p-05, -0x1.39a52ba411f99p-05, 0x1.0d4809ff3b36cp+00, 0x1.858d42f26dd3fp-02},
			d:    0x0p+00, dt: 0x0p+00,
			ph: []float64{44.062579937857336}, gm: []float64{34.735276330847725},
			gc: []float64{2.241547078775774}, pm: []float64{-45.57815195818074},
		},
		{
			name: "axis-hid/12-unobs unf",
			a:    []float64{0x1.161ca0727f74cp-01, -0x1.8f4c26d5ef646p-02, -0x1.5cdd8d23466dbp-03, 0x1.9c4e4feed57fbp-03, -0x1.4d0574bb6ba54p-01, -0x1.472279341de45p-03, 0x1.012637d01456ep-01, 0x1.7394bd50b8a22p-04, -0x1.284a266783a4cp-01, -0x1.170c3e8090fb2p+00, 0x1.beda7ca6a34f4p-02, 0x1.3aeeb9cb9877p-01, -0x1.12a5c01aeb047p+00, -0x1.7b2f4fb608e1cp-01, -0x1.ab1bd67603772p-01, -0x1.c45036d5bcc09p-02, 0x1.8e3ab6963cc6fp-01, 0x1.4b728e402c2c1p-01, -0x1.6f0935f79343dp-01, 0x1.e61f66b020d03p-06, -0x1.750445a4f2691p-02, -0x1.dc936a38f8a8dp-03, 0x1.adc6359f23215p-02, -0x1.4108026d5a4dp-02, 0x1.d31d95e145e16p-08},
			b:    []float64{0x1.67287668d436cp-352, 0x1.0761fd7faa805p-350, -0x1.29d01291f45f4p-352, -0x1.14aa67abc891cp-349, -0x1.d575c855d278dp-351},
			c:    []float64{-0x1.9e96df46887a8p-704, 0x1.8b6df6214a811p-702, -0x1.ccf9f786bb986p-703, -0x1.99231bdf5cf4dp-703, -0x1.c8b63ca4785f3p-706},
			d:    0x0p+00, dt: 0x1.999999999999ap-04,
			ph: []float64{20.944537154450266, 31.41592653589793}, gm: []float64{6332.031128167117, 6307.732119574261},
			gc: []float64{}, pm: []float64{},
		},
	})
}

// TestAllMarginExactUnevaluableLoop: kalman-d0/18/3.1.2 under B·2^≈500,
// C·2^≈530 is singular to the double solve at every ω, so AllMargin
// failed with "loop response at ω=10: singular complex matrix" though its
// one crossing, at Nyquist, and its gain margin come from the exact
// polynomials and need no evaluation (7YCCJ2).
func TestAllMarginExactUnevaluableLoop(t *testing.T) {
	checkExactMargins(t, []exactMarginCase{
		{
			name: "kalman-d0/18/3.1.2 edge",
			a:    []float64{-0x1.2c5c515d81f12p-04, 0x1.3b2f7bb2895edp+00, -0x1.14af7058c3e6fp-01, -0x1.a14b382431135p+00, -0x1.ad4ffa2d0f7b2p+00, -0x1.255a3a2596437p-02, -0x1.f69c2800872d9p-03, -0x1.298f3a62dc418p-02, -0x1.1b19c573a8bfep-02, 0x1.446c55387e1ep-04, 0x1.fe026f6d34ecep-04, 0x1.396a9d249ec16p-02, -0x1.0a3754c992598p-01, 0x1.f43ea17769a88p-05, 0x1.68c18ec114584p-02, 0x1.0cfbfa727e6bp+00, 0x1.0fbe7beb7512ap+00, 0x1.059a5a105b6e4p+00, -0x1.bc2096314684p+00, -0x1.d7788c2637812p-03, -0x1.960fa223763c4p-01, 0x1.d9db8a3a0cfcap-01, 0x1.082b3d41090aep+01, -0x1.99b1281895577p-04, -0x1.4ccb251a247bp+00, 0x1.e5933fd3bf12fp-02, -0x1.f79e7273f10edp-01, 0x1.8ddd96c848c9cp-01, 0x1.07e2ef168f97ap-02, -0x1.00ad5eb78346p+00, -0x1.5f2b5b99db2c7p+00, -0x1.914ed50b0f361p-03, -0x1.90b767e1ab8b2p-02, 0x1.b44845be89d1p-02, 0x1.69aa680de704dp-02, -0x1.6c9a4e3150972p-04},
			b:    []float64{0x1.271b0f6429ed2p+505, 0x1.48ec23c41a897p+504, -0x1.1302bc4274294p+505, 0x1.9f67a006d3ea3p+504, -0x1.1aa0faf8d9f96p+504, -0x1.3ab7a20d49cb9p+503},
			c:    []float64{-0x1.3331a1e3c3382p+531, -0x1.0c3febc8efdc7p+530, -0x1.0b601d2b7f707p+532, 0x1.8d0d562605fe6p+532, -0x1.35be6a9d18035p+532, -0x1.d2e4de595bfe3p+530},
			d:    0x0p+00, dt: 0x1.999999999999ap-04,
			ph: []float64{31.41592653589793}, gm: []float64{-6267.495557054119},
			gc: []float64{}, pm: []float64{},
		},
	})
}

// TestAllMarginGainCrossingBeyondFloat: census edge variants, B and C
// scaled by up to ~2^600. kalman-d0/2/4.1.1 crosses |L| = 1 above
// math.MaxFloat64, where no ω can be reported, so the result is
// unverified; while the float solve overflowed this was masked by the
// phase path's unverified result, which the exact phase polynomial now
// resolves (7YCCJ2). axis-kept/7-unc crosses at 6.5e302, in range.
func TestAllMarginGainCrossingBeyondFloat(t *testing.T) {
	beyond := exactMarginCase{
		a: []float64{-0x1.5e25d47b8c6f6p+01, 0x1.395623f075635p+00, 0x1.01c871d8d89ecp+01, -0x1.32e2aafe9b5b7p+00, 0x0p+00, 0x1.b62234470e89dp-01, 0x1.4d905d8d456ebp+00, -0x1.d3a2b21b0d8a9p+00, -0x1.57ddae30e5852p+00, 0x1.a4ae1d5e099dep-04, 0x0p+00, -0x1.ad9567e660a37p-01, 0x1.2026f2e49d3a6p-01, 0x1.d18b3d49bbc08p-03, -0x1.153c806db0724p-01, -0x1.b1e59d1b652d2p+00, 0x0p+00, -0x1.1b1df487b48ccp-03, 0x1.0c4dc7c1fadafp-01, 0x1.ef3d1d4e8b2p-04, 0x1.c6e8127d6d9dfp-01, -0x1.53c4a3101596ep+00, 0x0p+00, 0x1.aaaf08b97e306p-01, -0x1.4ffe756cad2cp-02, -0x1.574ae1435b6c5p-01, -0x1.070427fd65921p-02, -0x1.82531c3ce272cp-01, 0x1.69424f52f4716p-01, 0x1.5f1efeaa75044p-04, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.7ea771ac5bb72p-01},
		b: []float64{-0x1.7162fde4e1c4cp+449, -0x1.753b375df4a1p+449, 0x1.094676cf6f0d6p+448, -0x1.9d93fc0070a5bp+449, -0x1.53949a74d0189p+449, 0x0p+00},
		c: []float64{-0x1.7e6e86bac64bfp+603, 0x1.7f124acf06332p+602, 0x1.1e7d566ebee4bp+603, 0x1.2f109127402e4p+603, 0x0p+00, -0x1.126fabe9d428ep+603},
	}
	if res, err := AllMargin(beyond.system(t)); !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("kalman-d0/2/4.1.1 edge: AllMargin = %+v, %v; want ErrAccuracyUnverified", res, err)
	}
	checkExactMargins(t, []exactMarginCase{
		{
			name: "axis-kept/7-unc edge",
			a:    []float64{-0x1.0eb7faa6d9b58p-01, 0x1.6090118ceb64dp-02, 0x1.806e5b0169d82p-02, -0x1.94f1ad320dd0cp-01, 0x1.5a13ea32571cdp-01, -0x1.8919baa23ef37p-02, -0x1.6e50731f32bd8p-01, -0x1.ec99f4ff752f1p-02, -0x1.6cc893843e935p-03, -0x1.056400380e55cp-01, 0x1.bc4a73cf3de73p-05, -0x1.751e5f9e4b112p-02, -0x1.8befe2ded9b68p-04, 0x1.995a7b904b9f2p-02, 0x1.5972d9169d1efp-03, -0x1.eb6b3787e7ccap-02, 0x1.8ec21fecca0cap-02, 0x1.8245e69661614p-02, -0x1.9cf6d57be9d6bp-01, 0x1.1a0273f211696p-01, 0x1.11a8a368ebb34p-02, -0x1.8c9774ebd4d3dp-02, -0x1.744343a4a6c6bp-01, 0x1.ea3a8832c7648p-04, -0x1.8fc35881a0e8ep+00},
			b:    []float64{0x1.ffdea8cb34f01p+513, 0x1.7fe2f19e9836fp+513, -0x1.dc91d5145cdp+513, 0x1.f497cf5aa32b3p+514, 0x1.bd56a414525a3p+513},
			c:    []float64{0x1.059a5b2c25e29p+494, -0x1.539bcaf47e7cdp+494, 0x1.f886a0b44c7c6p+494, -0x1.cfca02ec37c9bp+492, 0x1.6973dd2defc8ap+495},
			d:    0x0p+00, dt: 0x0p+00,
			ph: []float64{0.01871117247390483, 2.6216687804125582}, gm: []float64{-6395.672371444717, -6049.282667900863},
			gc: []float64{6.498857652311378e+302}, pm: []float64{-90.0},
		},
	})
}

// TestPidtuneGainCrossingBeyondFloat: census row planted/34 under
// B·2^≈450–500, C·2^≈565 (edge) crosses |G| = 1 above math.MaxFloat64, so
// AllMargin of the plant is unverified. That crossing is no crossover to
// design at; the PI design at the one below it, Kp, Ki here, is exact-
// checked stable with one crossover, PM 66.2997° (census/7yccj2/pidexact,
// verify.py), and stays nil (7YCCJ2).
func TestPidtuneGainCrossingBeyondFloat(t *testing.T) {
	c := exactMarginCase{
		a: []float64{-0x1.dadd7d2958652p+00, 0x1.f33a999a1741p-08, 0x1.c42522141c894p-02, 0x1.74893628dea32p-05, 0x0p+00, 0x0p+00, -0x1.6ba5e440ba8b5p-02, 0x0p+00, 0x1.327f99fa40b8cp+03, 0x0p+00, 0x0p+00, -0x1.f5ed1f00f347cp-09, -0x1.af82e3ea44f64p+48, 0x1.251c2bfd0f559p-02, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, -0x1.04d0bbc0dfb27p+01, 0x0p+00, 0x1.4bb144ca627d8p+04, 0x1.3a41e2d1ca289p-02, -0x1.cdb423b3cd239p+03, 0x1.79273df280ebap+01, -0x1.d6a5f62805e02p-01},
		b: []float64{-0x1.22b24b9be9b7ap+449, 0x1.fb464c7d311bep+454, 0x1.48ab5fcb814fep+498, 0x1.4a0befe3265cp+454, -0x1.d0989881b8b1ap+455},
		c: []float64{-0x1.376f10b68b813p+569, -0x1.65b885728465p+562, -0x1.3c4bfc2e3a24cp+566, -0x1.39d7ab7afdc72p+564, 0x0p+00},
	}
	sys := c.system(t)
	if _, err := AllMargin(sys); !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("AllMargin err %v, want ErrAccuracyUnverified", err)
	}
	pid, err := Pidtune(sys, PidtunePI, 0, nil)
	if err != nil {
		t.Fatalf("Pidtune: %v", err)
	}
	if kp, ki := -0x1.e66badde7bb8dp-1021, -0x1.0001d3cef2557p-968; math.Abs(pid.Kp-kp) > 1e-9*math.Abs(kp) || math.Abs(pid.Ki-ki) > 1e-9*math.Abs(ki) {
		t.Errorf("Kp, Ki = %g, %g; want %g, %g", pid.Kp, pid.Ki, kp, ki)
	}
}

// TestAllMarginExactPhaseRootClasses pins root classes of the exact phase
// polynomial (7YCCJ2): an even-multiplicity root where the phase touches −180°
// at ω = 1/√3 (not dyadic, L = −3) is no crossover; the factor a pole pair on
// the jω axis shares with the phase polynomial is no crossover and does not
// stop the exact path; a mode at z = −1 that the realization does not show
// cancels from L(−1) = −6, which crosses at Nyquist. Oracle: exactmarg.py.
func TestAllMarginExactPhaseRootClasses(t *testing.T) {
	checkExactMargins(t, []exactMarginCase{
		{
			name: "tangent −180° touch, even root of the phase polynomial",
			a:    []float64{0x0p+00, 0x0p+00, -0x1p+00, 0x1p+00, 0x0p+00, -0x1.8p+01, 0x0p+00, 0x1p+00, -0x1.8p+01},
			b:    []float64{-0x1.8p+01, -0x1p+03, -0x1.2p+03},
			c:    []float64{0x0p+00, 0x0p+00, 0x1p+00},
			ph:   []float64{}, gm: []float64{},
			gc: []float64{8.836908448686565}, pm: []float64{-76.39974138423361},
		},
		{
			name: "pole pair on the jω axis",
			a:    []float64{0x0p+00, 0x0p+00, -0x0p+00, 0x1p+00, 0x0p+00, -0x1p+00, 0x0p+00, 0x1p+00, -0x0p+00},
			b:    []float64{0x1p+01, 0x1p+00, 0x0p+00},
			c:    []float64{0x0p+00, 0x0p+00, 0x1p+00},
			ph:   []float64{}, gm: []float64{},
			gc: []float64{1.610687125532097}, pm: []float64{-51.15399263436393},
		},
		{
			name: "hidden mode at z = −1",
			a:    []float64{-0x1.8p-01, 0x1p-02, 0x1p-02, -0x1.8p-01},
			b:    []float64{0x1p+00, 0x1p+00},
			c:    []float64{0x1.8p+01, 0x0p+00},
			dt:   0x1.999999999999ap-04,
			ph:   []float64{31.41592653589793}, gm: []float64{-15.563025007672874},
			gc: []float64{}, pm: []float64{},
		},
	})
}
