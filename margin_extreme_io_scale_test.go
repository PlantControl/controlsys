package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// ioScaledLoop is the SISO loop (a, b, c, 0) with B scaled by 2^eb and C by
// 2^ec, exactly.
func ioScaledLoop(t *testing.T, a, b, c []float64, dt float64, eb, ec int) *System {
	t.Helper()
	n := len(b)
	bs, cs := make([]float64, n), make([]float64, n)
	for i := range n {
		bs[i], cs[i] = math.Ldexp(b[i], eb), math.Ldexp(c[i], ec)
		if math.Ldexp(bs[i], -eb) != b[i] || math.Ldexp(cs[i], -ec) != c[i] {
			t.Fatalf("scaling 2^%d, 2^%d not exact", eb, ec)
		}
	}
	sys, err := New(mat.NewDense(n, n, append([]float64(nil), a...)), mat.NewDense(n, 1, bs), mat.NewDense(1, n, cs), mat.NewDense(1, 1, []float64{0}), dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// matchedHidUnobs is the census row matched-hid/2-unobs-true (AERIZF): a
// discrete order-8 loop, Δt = 0.01, with an unobservable mode.
var matchedHidUnobs = struct {
	a, b, c []float64
	dt      float64
}{
	a:  []float64{0x1.dcfbf8a8e3843p+03, -0x1.56a0fef0a5818p+05, -0x1.935dac39de88ep+02, 0x1.0d1a900a4246ep+03, -0x1.ebc7d839a0aadp+05, 0x1.8427633adb833p+02, -0x1.8fa811c1f7dfdp+03, -0x1.328126dfeee14p+03, 0x1.3565c84e4d72ap+04, -0x1.cb3384cbb8892p+05, -0x1.20589b9e101b8p+03, 0x1.6231f72a76e7fp+03, -0x1.452dab76a53bep+06, 0x1.240630b6652a1p+03, -0x1.048af52a135ap+04, -0x1.94c7047160373p+03, 0x1.754a4ef3b1c64p+01, -0x1.006257d51a933p+04, 0x1.df0dc62e99691p-02, 0x1.47dce989235c9p+02, -0x1.3f35322ef0c0ap+04, 0x1.c2591d4531a7cp+00, -0x1.295226ee95bb6p+02, -0x1.585d5354d7206p+01, 0x1.d74207e47c149p+01, -0x1.9208a90cf88f6p+03, -0x1.4895c572ab04cp+01, 0x1.6574711d8c274p+01, -0x1.074861a34d415p+04, 0x1.331534f9f290bp+01, -0x1.cfde6a38a222p+01, -0x1.257ae3893b8ep+01, -0x1.eb6e60fad80f7p+03, 0x1.7e43bd35a352ap+05, 0x1.af3f79de4b8fbp+02, -0x1.3141750562116p+03, 0x1.0a8892593336ap+06, -0x1.cdbc6160e230dp+02, 0x1.aeb0bf19ab897p+03, 0x1.4966a13a8ca37p+03, 0x1.000d2cc52c1b9p+03, -0x1.2990e40269a57p+04, -0x1.0700933014fdcp+02, 0x1.276a2653173c3p+01, -0x1.b64307e5c2da1p+04, 0x1.ed814689aad4bp+01, -0x1.5ddd4fc232142p+02, -0x1.2561f4bb27497p+02, 0x1.e8e22b7fd7f4cp+04, -0x1.77b461d935672p+06, -0x1.c0e3e6f56676cp+03, 0x1.17ce0649f59a5p+04, -0x1.04fe24988b6b1p+07, 0x1.bd991e8d21562p+03, -0x1.a95ce0e049506p+04, -0x1.4c9bf4976e39p+04, -0x1.c1b0a6023f74ap+01, 0x1.477ad59a795e9p+03, 0x1.54feae5fae5fdp+01, -0x1.751c7ad10b512p-01, 0x1.dfd6e6141cb42p+03, -0x1.2cc8a3e69c6f3p+01, 0x1.6b8b640f49f39p+01, 0x1.9e7233e2203aep+01},
	b:  []float64{-0x1.7c9a3c85826e2p-02, -0x1.306a2f36dde79p-02, -0x1.fff9eca79f1a1p-02, 0x1.8aff14bb09e3cp-07, 0x1.ee667cf98249p-04, -0x1.20daf6c3e52c4p-01, 0x1.11eadc6ca9ea8p-01, -0x1.66cd611586157p-01},
	c:  []float64{0x1.57d6d3764ac32p+00, 0x1.670d64f25266fp+00, -0x1.66a8204c4418dp+01, -0x1.18113f1b40f77p+00, -0x1.88a7248f504b8p-03, 0x1.cb1be6a4bd2efp+00, -0x1.5cd4a7fc288e8p-04, -0x1.bcddb4aef507p-01},
	dt: 0x1.47ae147ae147bp-07,
}

// TestAllMarginExtremeIOScalePhaseCrossings: an exact I/O scaling by
// 2^1011 or 2^980 leaves the phase, so the four phase crossings of the
// stored loop, the last at Nyquist, stay; the crossings and margins are the
// exact ones of the stored data (integer crossing polynomial, 400 bits).
// The double-double noise bound of the Nyquist scan overflowed on
// ‖C‖²·‖x‖² and read every scan crossing and Nyquist as noise (AERIZF).
func TestAllMarginExtremeIOScalePhaseCrossings(t *testing.T) {
	m := matchedHidUnobs
	wantW := []float64{1.6878694753466355, 101.47755839858445, 268.24046095189436, math.Pi / m.dt}
	for _, c := range []struct {
		name   string
		eb, ec int
		gm     []float64
	}{
		{"edge 2^1011", 519, 492, []float64{-6096.134396192087, -5856.253007324903, -5778.074017320764, -5779.756059451061}},
		{"ovf 2^980", 555, 425, []float64{-5909.495798880417, -5669.614410013233, -5591.435420009095, -5593.117462139393}},
	} {
		sys := ioScaledLoop(t, m.a, m.b, m.c, m.dt, c.eb, c.ec)
		res, err := AllMargin(sys)
		if err != nil {
			t.Fatalf("%s: AllMargin: %v", c.name, err)
		}
		if len(res.GainCrossFreqs) != 0 {
			t.Errorf("%s: gain crossings %v, want none", c.name, res.GainCrossFreqs)
		}
		if len(res.PhaseCrossFreqs) != len(wantW) {
			t.Fatalf("%s: phase crossings %v, want %v", c.name, res.PhaseCrossFreqs, wantW)
		}
		for i, w := range res.PhaseCrossFreqs {
			if math.Abs(w-wantW[i]) > 1e-9*wantW[i] {
				t.Errorf("%s: phase crossing %d at %v, want %v", c.name, i, w, wantW[i])
			}
			if math.Abs(res.GainMargins[i]-c.gm[i]) > 1e-6 {
				t.Errorf("%s: gain margin %d %v dB, want %v", c.name, i, res.GainMargins[i], c.gm[i])
			}
		}
		mr, err := Margin(sys)
		if err != nil {
			t.Fatalf("%s: Margin: %v", c.name, err)
		}
		if w, ok := mr.PhaseCrossover(); !ok || math.Abs(w-wantW[2]) > 1e-9*wantW[2] || math.Abs(mr.GainMargin-c.gm[2]) > 1e-6 {
			t.Errorf("%s: Margin GM %v dB at %v (%v), want %v at %v", c.name, mr.GainMargin, w, ok, c.gm[2], wantW[2])
		}
	}
}

var axisHidUnc = struct {
	a, b, c []float64
	dt      float64
}{
	a:  []float64{0x1.3dac3a2914139p-01, -0x1.782a962adbeedp-02, 0x1.1f42938fc9835p-02, 0x1.eec50d9cd5652p-02, 0x1.7ee47d33a055cp-02, -0x1.baf72c47e05b6p-02, 0x1.b02f89436eap-03, -0x1.9fc5643a42fb7p-01, 0x1.8449cbbf2401bp-01, 0x1.676f602cc9f15p+00, -0x1.eee018a6d435ap-04, -0x1.74212b3388f9bp-02, -0x1.04a840de52b9ap-03, 0x1.cf86e3724ea86p-02, 0x1.1233e7c9e7547p-01, 0x1.af5570045347p-03, -0x1.398f57eb711b6p-01, 0x1.6a40226be9375p-01, -0x1.cf55b42616ed7p-03, 0x1.299881877940bp-01, -0x1.7e4b1810b76bdp-04, 0x1.a442b2f1c68e5p-03, -0x1.130194a128c32p-01, 0x1.f5ed822201921p-02, 0x1.03d5b66521db4p-04, -0x1.27cc0e40dfefep-02, 0x1.de872e6e67ae9p-03, -0x1.88934eb39ffbep-03, -0x1.7a2ab7ad9b369p-02, 0x1.527597f20bbdep-02, -0x1.4c7d2184700e7p-06, 0x1.34fae4817ac45p-03, -0x1.1e6e781fcbb81p-03, 0x1.0942325a285e6p-07, 0x1.3ad48ea2972adp-02, 0x1.266392b8f8ddep-01},
	b:  []float64{-0x1.eadc8e15220bap-02, 0x1.30e7861c407d5p-01, -0x1.45ae6111f43e9p+00, 0x1.8bb0952cf3c64p-02, 0x1.9c45292d40b6bp-02, 0x1.86ac42a6c531dp-05},
	c:  []float64{0x1.144501fc47783p+01, 0x1.b254d743ef839p-04, 0x1.db17c60075f89p-02, -0x1.1276754c3dc89p-03, 0x1.23023808b7b36p+00, 0x1.2441c0d442781p-01},
	dt: 0x1.999999999999ap-04,
}

// TestAllMarginExtremeIOScaleRealPencil: with B ~ 2^432 and C ~ 2^581 the
// L − L~ pencil is swamped by B·C and QZ lost every boundary root, the
// crossing at 2.3089 and the pair beside Nyquist (AERIZF, axis-hid/0-unc).
// Exact crossings and margins of the stored data (integer polynomial).
func TestAllMarginExtremeIOScaleRealPencil(t *testing.T) {
	m := axisHidUnc
	wantW := []float64{2.308902025702042, 31.415926485378577, math.Pi / m.dt}
	for _, c := range []struct {
		name   string
		eb, ec int
		gm     []float64
	}{
		{"edge 2^1013", 432, 581, []float64{-6116.126294209853, -6114.732359532081, -6131.784354721234}},
		{"ovf 2^947", 336, 611, []float64{-5718.766699933399, -5717.372765255627, -5734.424760444779}},
	} {
		sys := ioScaledLoop(t, m.a, m.b, m.c, m.dt, c.eb, c.ec)
		res, err := AllMargin(sys)
		if err != nil {
			t.Fatalf("%s: AllMargin: %v", c.name, err)
		}
		if len(res.PhaseCrossFreqs) != len(wantW) {
			t.Fatalf("%s: phase crossings %v, want %v", c.name, res.PhaseCrossFreqs, wantW)
		}
		for i, w := range res.PhaseCrossFreqs {
			if math.Abs(w-wantW[i]) > 1e-10*wantW[i] {
				t.Errorf("%s: phase crossing %d at %v, want %v", c.name, i, w, wantW[i])
			}
			if math.Abs(res.GainMargins[i]-c.gm[i]) > 1e-6 {
				t.Errorf("%s: gain margin %d %v dB, want %v", c.name, i, res.GainMargins[i], c.gm[i])
			}
		}
	}
}

// TestDDSISOPhaseNoiseIOScaleExact: the double-double response and its
// noise bounds scale with an exact I/O scaling instead of overflowing on
// ‖C‖²·‖x‖² (AERIZF).
func TestDDSISOPhaseNoiseIOScaleExact(t *testing.T) {
	m := matchedHidUnobs
	base := ioScaledLoop(t, m.a, m.b, m.c, m.dt, 0, 0)
	td := newTimeDomain(m.dt)
	for _, e := range [][2]int{{519, 492}, {555, 425}} {
		sys := ioScaledLoop(t, m.a, m.b, m.c, m.dt, e[0], e[1])
		for _, w := range []float64{1.6878694753466355, 268.24046095189436, 300} {
			h0, s0, c0, ok0 := ddSISOPhaseNoise(base, td.frequencyPoint(w))
			h, s, c, ok := ddSISOPhaseNoise(sys, td.frequencyPoint(w))
			if !ok0 || !ok {
				t.Fatalf("2^%d ω=%g: solve failed (%v, %v)", e[0]+e[1], w, ok0, ok)
			}
			k := e[0] + e[1]
			scaled := func(v float64) float64 { return math.Ldexp(v, -k) }
			if d := cmplx.Abs(complex(scaled(real(h)), scaled(imag(h))) - h0); d > 1e-12*cmplx.Abs(h0) {
				t.Errorf("2^%d ω=%g: response %v, unscaled %v", k, w, h, h0)
			}
			for _, p := range [][2]float64{{s, s0}, {c, c0}} {
				if v := scaled(p[0]); math.IsInf(p[0], 0) || !(math.Abs(v-p[1]) <= 1e-12*p[1]) {
					t.Errorf("2^%d ω=%g: noise bound %v, unscaled %v", k, w, p[0], p[1])
				}
			}
		}
	}
}

// TestAllMarginNyquistNoiseBoundOverflowUnverified: L = 2^600/(z − 0.5) +
// 2^600/(z − 0.25), realized with C·x split across states (b = [1, 2^600],
// c = [2^600, 1]), crosses −180° at Nyquist only. Its double-double noise
// bound 2^−90·‖C‖·‖x‖ ≈ 2^1110 leaves float64 range while L(−1) ≈ −2^600
// does not: the crossing cannot be told from noise, so the result is
// unverified rather than nil without it (AERIZF).
func TestAllMarginNyquistNoiseBoundOverflowUnverified(t *testing.T) {
	big := math.Ldexp(1, 600)
	sys, err := New(mat.NewDense(2, 2, []float64{0.5, 0, 0, 0.25}), mat.NewDense(2, 1, []float64{1, big}), mat.NewDense(1, 2, []float64{big, 1}), mat.NewDense(1, 1, []float64{0}), 0.1)
	if err != nil {
		t.Fatal(err)
	}
	res, err := AllMargin(sys)
	if err == nil {
		if len(res.PhaseCrossFreqs) != 1 || math.Abs(res.PhaseCrossFreqs[0]-math.Pi/0.1) > 1e-12 {
			t.Fatalf("AllMargin = %+v, nil; want the Nyquist crossing or ErrAccuracyUnverified", res)
		}
		return
	}
	if !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("AllMargin error %v, want ErrAccuracyUnverified", err)
	}
}
