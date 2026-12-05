package controlsys

import (
	"errors"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// planted130Row is census row planted/130 (VYL6H5).
func planted130Row() *System {
	a := mat.NewDense(4, 4, []float64{-0x1.0ad0de295c682p+01, 0x0p+00, 0x0p+00, 0x0p+00, -0x1.8b8a42476a7cp+04, -0x1.9889a2c7868dp+00, 0x1.1319bdf44d526p-02, -0x1.861a22943ef19p+00, -0x1.384748a0a18f4p+05, 0x0p+00, -0x1.6f6bb6a3bc122p+42, 0x0p+00, -0x1.5730d74ed12bp-01, 0x0p+00, -0x1.4260444771acdp-02, -0x1.0c372d9b97443p+01})
	b := mat.NewDense(4, 2, []float64{-0x1.7debaf1412bcp-05, 0x1.2044943caad65p-05, -0x1.b4ba656980964p+00, -0x1.30e06a66af0fp+02, -0x1.37c2af78e9abdp+44, -0x1.0bb213dd65262p+44, -0x1.f7167fad31d92p-02, -0x1.073886299dc29p+00})
	c := mat.NewDense(1, 4, []float64{-0x1.24bf27b50f487p+03, 0x1.41049081266cp-03, -0x1.0074dbe6098fp-02, 0x1.d8c76da903dap-01})
	d := mat.NewDense(1, 2, []float64{0x0p+00, 0x0p+00})
	return &System{A: a, B: b, C: c, D: d, Dt: 0x0p+00}
}

// planted27Row is census row planted/27 (VYL6H5).
func planted27Row() *System {
	a := mat.NewDense(6, 6, []float64{-0x1.150fe7691a306p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.704e923bf851ap+03, -0x1.a9aa07841e4fcp+48, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.140ad7fb5e743p+04, 0x1.3af8a58101aabp+05, -0x1.3a31cb0570ffcp-01, -0x1.064bc582f9e88p+00, 0x0p+00, 0x0p+00, 0x1.301ae8656a416p+03, 0x1.44a1c7a018ee4p-05, -0x1.0ab721ccefdddp-07, -0x1.76a78dab19244p-10, -0x1.949afbd3ba9c8p+33, 0x0p+00, -0x1.6aaf1777b91d8p-08, 0x1.5112db27aafp-03, 0x1.67f471cc05c1p-09, 0x1.9aef2ff41c50bp-06, 0x1.158efd47234c9p+03, -0x1.6c46eb6a9d42p-01, 0x1.d37b355fb911cp-04, 0x1.607498f48d878p+02, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, -0x1.ccc9d40c0edd7p+00})
	b := mat.NewDense(6, 2, []float64{0x0p+00, 0x0p+00, -0x1.0079c9b459f11p+48, -0x1.edb9b65a9fb31p+51, -0x1.ac5ad73589656p+04, 0x1.c943ab6f27712p+01, -0x1.21a55a5f81d7ep+27, 0x1.7d6762d4af8b9p+29, -0x1.5962b3647d8fcp-02, -0x1.43efd7d62507ap-02, 0x1.9d0188e59a0fcp-01, 0x1.07faccafa904bp+01})
	c := mat.NewDense(2, 6, []float64{-0x1.b9777bb58341p+01, 0x1.10cd9256b6279p-06, -0x1.c80b02b9cb8c4p-04, -0x1.b438ba1ed93a7p+04, 0x0p+00, 0x1.5a64bf847d018p-03, -0x1.1c98ba90812fcp+01, -0x1.3e8a28661ca78p-04, 0x1.276b6e216874ep-04, -0x1.4158c05f31e88p+04, 0x0p+00, 0x1.56d5a308dc383p-01})
	d := mat.NewDense(2, 2, []float64{0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00})
	return &System{A: a, B: b, C: c, D: d, Dt: 0x0p+00}
}

// matched11GradRow is census row matched/11 with its grad variant's state
// grading, B·2^9, C·2^23 (VYL6H5).
func matched11GradRow() *System {
	a := mat.NewDense(8, 8, []float64{0x1.ffb7fea791058p-01, -0x1.199df50327p+178, 0x1.e775f1063e6d6p-651, 0x1p+271, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.ff374e9ab864ap-01, 0x1.e775f1063e6d6p-841, 0x1p+81, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.ff85269d29ef6p-01, 0x1.0cc2e4c4994efp+922, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, -0x1.0cc2e4c4994efp-948, 0x1.ff85269d29ef6p-01, 0x1.1d4c8bbc05c85p-822, 0x1.ffa1f1c1ef064p-462, 0x1.fe4e521af8b7cp-374, 0x1.ffbaee5c2bd06p-326, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.ff43e383de0c9p-01, 0x1.cac2a280bdec9p+360, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, -0x1.cac2a280bdec9p-380, 0x1.ff43e383de0c9p-01, 0x1.fe4e521af8b7cp+89, 0x1.ffbaee5c2bd06p+137, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.ff75dcb857a0cp-01, 0x1.0094376ffd495p+48, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, -0x1.0094376ffd495p-66, 0x1.ff75dcb857a0cp-01})
	b := mat.NewDense(8, 1, []float64{0x0p+00, 0x0p+00, 0x0p+00, 0x1.5beed58f2308ep-602, 0x0p+00, 0x1.5beed58f2308ep-139, 0x0p+00, 0x1.5beed58f2308ep-275})
	c := mat.NewDense(1, 8, []float64{-0x1.00568333228p+286, -0x1.199df50327p+476, 0x1.e775f1063e6d6p-353, 0x1p+569, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00})
	d := mat.NewDense(1, 1, []float64{0x0p+00})
	return &System{A: a, B: b, C: c, D: d, Dt: 0x1.0624dd2f1a9fcp-10}
}

// nseTwin1540GradRow is census row nse-twin/1540 with its grad variant's
// state grading, B·2^−10, C·2^−12 (VYL6H5).
func nseTwin1540GradRow() *System {
	a := mat.NewDense(3, 3, []float64{-0x1.a4391d3d84a18p-01, -0x1.a29a013291df9p-444, -0x1.356890b9c1fb1p-963, 0x0p+00, -0x1.05df01065007ap-02, -0x1.688c32942a0b2p-522, 0x0p+00, 0x0p+00, 0x1.0595415ee5549p+50})
	b := mat.NewDense(3, 1, []float64{0x1.ee652bba6c4aep-277, -0x1.8f2fc05ade41dp+167, 0x1.fd096c7d559e7p+736})
	c := mat.NewDense(1, 3, []float64{0x1.fd7e5e4bac3c5p+251, 0x1.e59f638cb8927p-193, -0x1.850e39475c8fcp-711})
	d := mat.NewDense(1, 1, []float64{-0x1.a47ab893f67a7p-23})
	return &System{A: a, B: b, C: c, D: d, Dt: 0x0p+00}
}

// matched164GradRow is census row matched/164 with its grad variant's state
// grading (VYL6H5): the largest entries of B and of C sit on different
// states, so its I/O normal form scales the response, about 1e-11, by
// 2^−1259, below the float64 range.
func matched164GradRow() *System {
	a := mat.NewDense(5, 5, []float64{0x1.fb492a9fa21c3p-01, 0x1p-928, -0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.fa3782008715ep-01, -0x1.9b6e572b934p+275, 0x1.33d69eb2d0e01p-405, 0x1.fdfdbca8100b1p-398, 0x0p+00, 0x0p+00, 0x1.f57c3dcbbe17cp-01, 0x1.33d69eb2d0e01p-690, 0x1.fdfdbca8100b1p-683, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.fbfb795020162p-01, 0x1.a66dfc992927p+07, 0x0p+00, 0x0p+00, 0x0p+00, -0x1.a66dfc992927p-21, 0x1.fbfb795020162p-01})
	b := mat.NewDense(5, 1, []float64{0x0p+00, 0x1.154aa3cbf211ap+268, 0x1.154aa3cbf211ap-17, 0x0p+00, 0x1.154aa3cbf211ap+667})
	c := mat.NewDense(1, 5, []float64{0x1.dd45f105004p+592, 0x1p-325, -0x0p+00, 0x0p+00, 0x0p+00})
	d := mat.NewDense(1, 1, []float64{0x0p+00})
	return &System{A: a, B: b, C: c, D: d, Dt: 0x1.47ae147ae147bp-07}
}

// TestZPKModelStoredRouteKeepsMoreStates: planted/27's normal form is
// unverified and its transfer function drops states the stored model's
// keeps; the stored model's form, nil on its own route, is returned with
// ErrAccuracyUnverified (VYL6H5 R2.7).
func TestZPKModelStoredRouteKeepsMoreStates(t *testing.T) {
	sys := planted27Row()
	nf, _ := normalFormZPK(t, sys)
	st, serr := sys.zpkModel(nil)
	if serr != nil || st == nil {
		t.Fatalf("stored route: %v, want nil", serr)
	}
	if !(st.RowDegrees[0] > nf.RowDegrees[0]) {
		t.Fatalf("stored degrees %v, normal form %v: want more", st.RowDegrees, nf.RowDegrees)
	}
	got, err := sys.ZPKModel(nil)
	if got == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("result %v, err %v; want a value with ErrAccuracyUnverified", got != nil, err)
	}
	if !sameZPKBits(got, st, make([]int, len(st.RowDegrees))) {
		t.Error("value is not the stored route's")
	}
}

// TestZPKModelNormalFormKeepsMoreStates: planted/130 with B·2^450,
// C·2^491: the normal form is unverified and keeps more states than the
// scaled model's own conversion, so the unscaled model's normal-form value
// is returned, scaled (VYL6H5 R2.7).
func TestZPKModelNormalFormKeepsMoreStates(t *testing.T) {
	base, _ := normalFormZPK(t, planted130Row())
	sys := ioScaledRow(t, planted130Row(), 450, 491)
	st, _ := sys.zpkModel(nil)
	if st == nil || !slices.ContainsFunc(st.RowDegrees, func(d int) bool { return d < base.RowDegrees[0] }) {
		t.Fatal("stored route keeps as many states")
	}
	got, err := sys.ZPKModel(nil)
	if got == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("result %v, err %v; want a value with ErrAccuracyUnverified", got != nil, err)
	}
	k := slices.Repeat([]int{450 + 491}, len(base.RowDegrees))
	if !sameZPKBits(got, base, k) {
		t.Error("value is not the unscaled normal form's")
	}
}

// TestZPKModelGradedNormalFormCollapseKeepsStoredOrder: matched/11 grad's
// normal-form transfer function has order 0, its response below the
// float64 range; the stored model keeps [6] and its form is returned
// unverified (VYL6H5 R2.7, R2.8).
func TestZPKModelGradedNormalFormCollapseKeepsStoredOrder(t *testing.T) {
	got, err := matched11GradRow().ZPKModel(nil)
	if got == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("result %v, err %v; want a value with ErrAccuracyUnverified", got != nil, err)
	}
	if !slices.Equal(got.RowDegrees, []int{6}) {
		t.Errorf("row degrees %v, want [6]", got.RowDegrees)
	}
}

// TestZPKModelUnderflowedResponseUnverified: matched/164 grad's normal form
// has a response that underflows to 0 at every point the row check
// judges, where its bounds are 0 too: the points are undetermined (R2.8),
// not verified against the zero model, and the stored form [5] is returned
// unverified. Its normal form given as the stored model (nil with gain 0
// before R2.8, PWLO63) is unverified too.
func TestZPKModelUnderflowedResponseUnverified(t *testing.T) {
	sys := matched164GradRow()
	got, err := sys.ZPKModel(nil)
	if got == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("result %v, err %v; want a value with ErrAccuracyUnverified", got != nil, err)
	}
	if !slices.Equal(got.RowDegrees, []int{5}) {
		t.Errorf("row degrees %v, want [5]", got.RowDegrees)
	}
	nf, _, _, ok := ioNormalized(sys)
	if !ok {
		t.Fatal("scaling not exact")
	}
	if r, err := nf.ZPKModel(nil); r == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("normal form: result %v, err %v; want a value with ErrAccuracyUnverified", r != nil, err)
	}
}

// TestZPKModelGradedSmallResponseKeepsNil: nse-twin/1540 grad has a small
// but normal normal-form response; R2.8 leaves its points judged, and the
// form is returned with nil.
func TestZPKModelGradedSmallResponseKeepsNil(t *testing.T) {
	if _, err := nseTwin1540GradRow().ZPKModel(nil); err != nil {
		t.Errorf("err %v, want nil", err)
	}
}

// TestZPKModelZeroRowsStayNil: a zero by exact cancellation and a zero
// channel beside a live one keep their nil: their terms, or the point's
// scale, are normal (R2.8).
func TestZPKModelZeroRowsStayNil(t *testing.T) {
	cases := []struct {
		name       string
		n, m       int
		a, b, c, d []float64
		dt         float64
	}{
		{"cancel", 4, 1, []float64{-1, 2, 0, 0, -3, -4, 0, 0, 0, 0, -1, 2, 0, 0, -3, -4}, []float64{1, 2, 1, 2}, []float64{1, 3, -1, -3}, []float64{0}, 0},
		{"cancel-discrete", 4, 1, []float64{0.5, 0.2, 0, 0, -0.3, 0.4, 0, 0, 0, 0, 0.5, 0.2, 0, 0, -0.3, 0.4}, []float64{1, 2, 1, 2}, []float64{1, 3, -1, -3}, []float64{0}, 0.1},
		{"zero-channel", 2, 2, []float64{-1, 2, -3, -4}, []float64{1, 0, 2, 0}, []float64{1, 3}, []float64{0, 0}, 0},
	}
	for _, c := range cases {
		sys, err := New(mat.NewDense(c.n, c.n, c.a), mat.NewDense(c.n, c.m, c.b), mat.NewDense(1, c.n, c.c), mat.NewDense(1, c.m, c.d), c.dt)
		if err != nil {
			t.Fatal(err)
		}
		if res, err := sys.ZPKModel(nil); res == nil || err != nil {
			t.Errorf("%s: result %v, err %v; want nil", c.name, res != nil, err)
		}
	}
}

// kalmanD082Row is census row kalman-d0/82/4.2.2 (VYL6H5).
func kalmanD082Row() *System {
	a := mat.NewDense(8, 8, []float64{-0x1.d8d4f9ed450fp+00, 0x1.ab36a06b4b89fp-05, 0x1.02389172d56ecp-01, 0x1.043b01281da19p-03, -0x1.731c69d8d83dfp-01, 0x1.9b32ce9cd0f89p-03, 0x1.1eae3e3be9da1p-02, 0x1.5f8bc89424e5bp-01, 0x1.2b4f02f6641aap-01, -0x1.241b65f82f4cbp-04, -0x1.bcdc80348740cp-02, 0x1.aa003840b75a8p-01, 0x1.2ff7a0109d96fp-02, -0x1.847bb80f3909bp-02, -0x1.ad8c1836a85ep-02, 0x1.08b0f9bdb916ap-04, 0x1.230a1e25cbf86p+00, -0x1.e00556c31a59p-01, -0x1.cb3d0dec906eap+00, 0x1.0aebed7caf273p+00, -0x1.36e27757c99c6p-03, -0x1.60455fc8052cp+00, -0x1.c1054a1dab0b8p+00, -0x1.71e4fcd0bb554p-03, -0x1.43684263f5212p-01, 0x1.a7c5190b78b87p-01, -0x1.02995d12211e3p-06, -0x1.36b1e8eac48a7p-04, 0x1.2f87c88486aa6p-05, 0x1.a6a7134176ac1p-03, -0x1.7ba9963dc5db8p-01, 0x1.4ea1f7b7455b9p-04, 0x1.4c924e3d9268bp-01, 0x1.13ee145127c28p+01, 0x1.2d7b1c3b72172p-01, -0x1.0c0304ed575f1p-01, 0x1.ea15fabdc8639p+00, 0x1.15f0847593c76p+01, 0x1.18246dac8c9d8p+01, 0x1.f09bac929236ap-02, -0x1.c542da7ea969dp-01, 0x1.252a6aa3155b9p-02, 0x1.17cd3a30e5d0bp-02, -0x1.6aa70fdc29a0dp-02, -0x1.d15c7ade5adeap-02, 0x1.e124921738fbep-01, 0x1.e217049fa9428p-03, 0x1.3c8b3ed18bfc6p-01, -0x1.0a2abe8c46cdcp-03, 0x1.e954539dd51f9p-02, -0x1.f2a9d17660392p-06, -0x1.2254354ce3978p-01, -0x1.beb1a5e15f1ecp-01, 0x1.52187fc59637bp-05, -0x1.25f1326c8d98fp+01, -0x1.976947479a467p-02, 0x1.1aee5e45aa666p-02, 0x1.d0dd921d3a6eap-04, -0x1.d99c74beb2793p+00, 0x1.7921573c0a2fdp+00, -0x1.0f7706d15e9f5p-01, 0x1.23cf6ed470e09p-02, -0x1.1a9f8291d1edfp+01, 0x1.d3d2810e161dap-02})
	b := mat.NewDense(8, 1, []float64{-0x1.f144d693c93b5p-04, -0x1.08820bf63fb7cp+00, 0x1.8ad962ad79307p+00, 0x1.1c30733de17aap-03, 0x1.57b20304051d3p-01, -0x1.a5121c2d00196p-01, -0x1.1784bdb373497p+00, 0x1.06676d545bde1p-01})
	c := mat.NewDense(2, 8, []float64{0x1.a65e1d94e5812p-08, 0x1.e320d869afbp-09, -0x1.0c256bd2229ffp-07, -0x1.c7cb85f066d53p-07, 0x1.c5b32f706aacdp-09, -0x1.3cf4b551ca0bfp-07, 0x1.91b983c703f3p-09, 0x1.14006c297bbe8p-09, -0x1.090cffafdf336p-08, 0x1.802bc23a37b77p-08, -0x1.03fcdb3caa704p-07, -0x1.2f82b31ecaa5cp-07, -0x1.ca3eb6ba7174ap-11, -0x1.3c40510562a71p-08, -0x1.2d78f4e8ad9c5p-08, -0x1.1e23cfb5188dcp-11})
	d := mat.NewDense(2, 1, []float64{0x0p+00, 0x0p+00})
	return &System{A: a, B: b, C: c, D: d, Dt: 0x0p+00}
}

// TestZPKModelSubnormalGainKeepsNormalForm: kalman-d0/82 with B·2^−540,
// C·2^−517 has a verified normal form whose gain maps to a subnormal, and
// a stored conversion that keeps more states. The form is unverified only
// by its gain (R2.6), so the normal form's value is returned, not the
// stored model's (R2.7 acts on the normal form's own verdict).
func TestZPKModelSubnormalGainKeepsNormalForm(t *testing.T) {
	base, err := kalmanD082Row().ZPKModel(nil)
	if err != nil {
		t.Fatalf("unscaled: %v", err)
	}
	_, _, p := kalmanD082Row().Dims()
	sys := ioScaledExact(t, kalmanD082Row(), -540, slices.Repeat([]int{-517}, p))
	nf, _ := normalFormZPK(t, sys)
	if st, _ := sys.zpkModelMoreStates(nil, nf.RowDegrees); st == nil {
		t.Fatal("stored route keeps no more states")
	}
	got, err := sys.ZPKModel(nil)
	if got == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("result %v, err %v; want a value with ErrAccuracyUnverified", got != nil, err)
	}
	if !slices.Equal(got.RowDegrees, base.RowDegrees) {
		t.Fatalf("row degrees %v, want the normal form's %v", got.RowDegrees, base.RowDegrees)
	}
	for i := range p {
		for j := range got.ZPK.Poles[i] {
			if !slices.Equal(got.ZPK.Poles[i][j], base.ZPK.Poles[i][j]) || !slices.Equal(got.ZPK.Zeros[i][j], base.ZPK.Zeros[i][j]) {
				t.Errorf("(%d,%d): roots are not the normal form's", i, j)
			}
		}
	}
}
