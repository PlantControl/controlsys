package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// nseTwin8Row is census row nse-twin/8 (VYL6H5).
func nseTwin8Row() *System {
	a := mat.NewDense(3, 3, []float64{-0x1.8ff46deea735bp+00, 0x1.6354ab0ccc387p-01, -0x1.547ff57026286p-02, 0x0p+00, -0x1.075bd40ee2bddp+01, -0x1.a19bfa20b8a2p-03, 0x0p+00, 0x0p+00, -0x1.249b70255c578p+52})
	b := mat.NewDense(3, 1, []float64{-0x1.2a6613e5c0fbp+01, 0x1.cc8e59ca68f22p+01, 0x1.497098b0be053p+51})
	c := mat.NewDense(1, 3, []float64{-0x1.9094b0313bb4cp+00, 0x1.fc60382891e68p+00, -0x1.873df6af2734p-04})
	d := mat.NewDense(1, 1, []float64{-0x1.3d450652b4669p-01})
	return &System{A: a, B: b, C: c, D: d, Dt: 0x0p+00}
}

// fz4214TimeRow is census row fz/4214 with its time variant: A·2^−400,
// B·2^−590, C·2^207 (VYL6H5).
func fz4214TimeRow() *System {
	a := mat.NewDense(5, 5, []float64{0x1.c6f84a2813321p-386, -0x1.555096f302818p-387, -0x1.13f6abdab90bap-383, 0x1.052cd0ee7d8e7p-384, 0x1.57b53836a4fb2p-382, 0x1.70120546648e5p-384, -0x1.fc9f0ac295969p-386, -0x1.d2208dd91ab26p-382, 0x1.b96e380da5b2ep-383, 0x1.225e4a5b4e5cdp-380, -0x1.ab22be27fb358p-391, 0x1.421c15e42e8c4p-392, 0x1.04b05c8cc6863p-388, -0x1.ebe9c211c72f9p-390, -0x1.42958046c431p-387, 0x1.cf02844c5882dp-399, -0x1.ca064e67992e1p-405, 0x1.d3fe4cda10465p-394, -0x1.ffdfc815aca77p-396, -0x1.d9f667361fca6p-393, -0x1.0b8a9e6e7e3dap-405, 0x1.08a92f4b65a98p-411, -0x1.0e6bce6380725p-400, 0x1.583cd3b4caeb7p-401, 0x1.454e8a609ae25p-396})
	b := mat.NewDense(5, 2, []float64{-0x1.9b8c9253cc1dfp-592, -0x1.2cd033a2ff59bp-591, -0x1.fac9e6edb553dp-591, 0x1.3ebf62c8c7b99p-591, -0x1.056cc05fcbc72p-593, 0x1.d757ae9669979p-591, 0x1.d7d2c17912096p-591, -0x1.0a526511b815dp-593, 0x1.3dc7d1b86ce4bp-591, -0x1.faf6809a687c7p-591})
	c := mat.NewDense(1, 5, []float64{0x1.9158f94f8958p+189, -0x1.09cedf0ec542dp+191, 0x1.1e1dc64a5222p+189, 0x1.b71e25dcef424p+190, -0x1.aafb87977b9dap+190})
	d := mat.NewDense(1, 2, []float64{-0x1.53d3ea8fcb555p+14, -0x1.6889318dedb4dp+15})
	return &System{A: a, B: b, C: c, D: d, Dt: 0x0p+00}
}

// matched1131Row is census row matched/1131 (VYL6H5).
func matched1131Row() *System {
	a := mat.NewDense(5, 5, []float64{0x1.fc1df0bc8ef77p-01, 0x1.67a04e3f21ap-09, 0x1p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.fb2b5993454d6p-01, 0x1p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.f67e5ca8179d4p-01, 0x1.2de08d5e1dd16p+09, 0x1.fe62c7f1f1f7cp+01, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.fcc58fe3e3ef9p-01, 0x1.af73a98c31a9bp-08, 0x0p+00, 0x0p+00, 0x0p+00, -0x1.af73a98c31a9bp-08, 0x1.fcc58fe3e3ef9p-01})
	b := mat.NewDense(5, 1, []float64{0x0p+00, 0x0p+00, 0x1.bccf72f0037bep-30, 0x0p+00, 0x1.bccf72f0037bep-30})
	c := mat.NewDense(1, 5, []float64{0x1.fe0ef85e477bcp+00, 0x1.67a04e3f21ap-09, 0x1p+00, 0x0p+00, 0x0p+00})
	d := mat.NewDense(1, 1, []float64{0x0p+00})
	return &System{A: a, B: b, C: c, D: d, Dt: 0x1.47ae147ae147bp-07}
}

// kalmanD0543Row is census row kalman-d0/543/4.1.2 (PWLO63).
func kalmanD0543Row() *System {
	a := mat.NewDense(7, 7, []float64{-0x1.54765b290dfbep+00, 0x1.00ae0f0f14de5p-05, 0x1.da9e0b08ceb91p-03, 0x1.14029af8a105bp-02, -0x1.8c4cad37db636p+00, -0x1.63caa7a2da66ep-01, -0x1.9e40d8ee1a3cfp-01, 0x1.4dd2a6debde8ep-03, 0x1.28265a8eadc0cp-01, 0x1.b6b3e5c7b0784p-01, -0x1.bbfce24903daep-02, -0x1.e704fc4ff3d9ep+00, 0x1.7564537c21b1ep-01, -0x1.252f13d1d0d4cp+00, -0x1.5b2315da08fb5p-02, 0x1.c3bc9827995c5p-04, 0x1.5f455c69ccb81p-02, 0x1.ab16436c90a0bp-03, 0x1.63d80e54ebb52p-01, 0x1.de5da5f91be8cp-03, -0x1.a2cc01b875124p-03, -0x1.596fd4bbbeedfp-03, 0x1.4ba6eff277496p-05, -0x1.cd67a02fe3051p-04, 0x1.6cc636af9dd58p-01, 0x1.9e3e20aa40cacp-02, 0x1.09cafd4801971p+00, 0x1.29c93606b31d1p-02, -0x1.ab8ca935fc09ap+00, 0x1.8abe4574102c7p-01, 0x1.fa569bbbba356p-01, -0x1.03b7c648f402ap-01, -0x1.71cc08cdc73dep+01, 0x1.e757a224af17bp-02, -0x1.bd788dafe264bp-01, 0x1.b7665fef754f7p-05, -0x1.d5b60295219c1p-01, 0x1.c07792c3c9147p+00, 0x1.cda6280197334p-06, 0x1.bdd8c97605deap-01, -0x1.33ac85b6bd4bep+00, 0x1.f9579686bcbf2p-02, 0x1.7b38d99925b91p-06, -0x1.87a42d929b501p-05, -0x1.c3ea06782ef67p+00, 0x1.691f0b654437ap+00, 0x1.1d521b6eb5eep-01, 0x1.4a51c46ff22dbp+00, -0x1.65cf4397e7d57p+01})
	b := mat.NewDense(7, 1, []float64{0x1.a522911b8c4e2p-02, -0x1.7f4b04fc6bf33p-02, 0x1.e558b4a472a69p-02, 0x1.42f96744f9a1ap-01, 0x1.4fdf24a1eec2cp-01, -0x1.aee94d3136dfp+00, 0x1.a297c9300aaf5p-02})
	c := mat.NewDense(1, 7, []float64{-0x1.6e1e8f7c1167ep-27, 0x1.249e83316097cp-26, -0x1.4d22bc2f506c4p-28, -0x1.097b3d746aaaap-28, 0x1.3f8a3b9880be1p-28, 0x1.298792580f2a8p-26, -0x1.f16e1fc444c39p-27})
	d := mat.NewDense(1, 1, []float64{0x0p+00})
	return &System{A: a, B: b, C: c, D: d, Dt: 0x0p+00}
}

func ioScaledRow(t *testing.T, sys *System, eb, ec int) *System {
	t.Helper()
	return ioScaledExact(t, sys, eb, []int{ec})
}

func sameZPKScaled(t *testing.T, got, base *ZPK, k int) {
	t.Helper()
	for i := range base.Gain {
		for j := range base.Gain[i] {
			if !slices.Equal(got.Zeros[i][j], base.Zeros[i][j]) || !slices.Equal(got.Poles[i][j], base.Poles[i][j]) {
				t.Errorf("(%d,%d): roots differ from the unscaled model's", i, j)
			}
			if g, want := got.Gain[i][j], math.Ldexp(base.Gain[i][j], k); g != want {
				t.Errorf("(%d,%d): gain %v, want %v", i, j, g, want)
			}
		}
	}
}

// TestZPKModelTransferFunctionOverflowScaledReturnsZPK: nse-twin/8 with
// B·2^487, C·2^496 overflows TransferFunction's coefficients; its I/O
// normal form does not, so ZPKModel returns the unscaled model's form with
// the gain scaled, verified as there (VYL6H5 R2.2″).
func TestZPKModelTransferFunctionOverflowScaledReturnsZPK(t *testing.T) {
	base, err := nseTwin8Row().ZPKModel(nil)
	if err != nil {
		t.Fatalf("unscaled: %v", err)
	}
	sys := ioScaledRow(t, nseTwin8Row(), 487, 496)
	if _, err := sys.TransferFunction(nil); err == nil {
		t.Fatal("TransferFunction of the scaled model: nil error, want overflow")
	}
	got, err := sys.ZPKModel(nil)
	if err != nil {
		t.Fatalf("scaled: %v", err)
	}
	sameZPKScaled(t, got.ZPK, base.ZPK, 487+496)
}

// TestZPKModelNormalFormOverflowUsesStoredModel: fz/4214's time variant
// carries A·2^−400 compensated by B·2^−590; its I/O normal form overflows
// the transfer function's coefficients and gives no value, so the stored
// model decides (VYL6H5 R2.2″).
func TestZPKModelNormalFormOverflowUsesStoredModel(t *testing.T) {
	sys := fz4214TimeRow()
	nf, eb, ec, ok := ioNormalized(sys)
	if !ok || nf == sys {
		t.Fatal("scaling not exact or already normal")
	}
	if res, _, _ := zpkModelMapped(nf, nil, eb, ec); res != nil {
		t.Fatal("normal form gave a value")
	}
	got, err := sys.ZPKModel(nil)
	if err != nil {
		t.Fatalf("err %v, want nil", err)
	}
	want, _ := sys.zpkModel(nil)
	sameZPKScaled(t, got.ZPK, want.ZPK, 0)
}

// TestZPKModelMappedGainOverflowErrors: kalman-d0/543 with B·2^700,
// C·2^700 has finite data and a gain beyond the double range: no form
// exists, and ZPKModel returns an error without a value.
func TestZPKModelMappedGainOverflowErrors(t *testing.T) {
	sys := ioScaledRow(t, kalmanD0543Row(), 700, 700)
	nf, eb, ec, ok := ioNormalized(sys)
	if !ok {
		t.Fatal("scaling not exact")
	}
	if r, _ := nf.zpkModel(nil); r == nil {
		t.Fatal("normal form gave no value")
	}
	res, err := sys.ZPKModel(nil)
	if r, _, _ := zpkModelMapped(nf, nil, eb, ec); r != nil {
		t.Fatal("mapped gain finite")
	}
	if res != nil || err == nil {
		t.Fatalf("result %v, err %v; want an error without a value", res != nil, err)
	}
}

// The raw pencil zeros of matched/1131 missed the response near −1 by
// up to 5e5 times the tolerance after scaling B and C. The refined zeros
// must now pass both there and on the original model.
func TestZPKModelEdgeScaledVerifiedAsTwin(t *testing.T) {
	sys := matched1131Row()
	base, err := sys.ZPKModel(nil)
	if err != nil {
		t.Fatal(err)
	}
	got, err := ioScaledRow(t, sys, 437, 584).ZPKModel(nil)
	if err != nil {
		t.Fatal(err)
	}
	sameZPKScaled(t, got.ZPK, base.ZPK, 437+584)
	o := newStepOraclePencil(sys)
	for _, w := range []float64{0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2} {
		s := -cmplx.Exp(complex(0, w))
		want := matchedOracleTransfer(o, s)
		for k, z := range []*ZPK{base.ZPK, got.ZPK} {
			v, e := z.Eval(s)
			if e != nil {
				t.Fatal(e)
			}
			q := v[0][0]
			if k != 0 {
				q = complex(math.Ldexp(real(q), -1021), math.Ldexp(imag(q), -1021))
			}
			if d := cmplx.Abs(q - want); !(d <= 1e-34+1e-8*cmplx.Abs(want)) {
				t.Errorf("form %d, H(%g) = %v, oracle %v (absolute error %.3g)", k, s, q, want, d)
			}
		}
	}
}

// TestZPKModelSubnormalMappedGainUnverified: kalman-d0/543 returns nil;
// with B·2^−468, C·2^−559 its gain maps to a subnormal, which is not a
// valid value (PWLO63 R2.6): the form is returned unverified.
func TestZPKModelSubnormalMappedGainUnverified(t *testing.T) {
	if _, err := kalmanD0543Row().ZPKModel(nil); err != nil {
		t.Fatalf("unscaled: %v", err)
	}
	got, err := ioScaledRow(t, kalmanD0543Row(), -468, -559).ZPKModel(nil)
	if got == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("result %v, err %v; want a value with ErrAccuracyUnverified", got != nil, err)
	}
}

// TestZPKModelExactSubnormalMappedGainUnverified: 1/(s+1/2) with B·2^−515,
// C·2^−515 maps its gain 1 exactly to 2^−1030, a subnormal; exactness does
// not make it a valid value (PWLO63 R2.6): the form is returned unverified
// with the gain 2^−1030.
func TestZPKModelExactSubnormalMappedGainUnverified(t *testing.T) {
	sys := &System{A: mat.NewDense(1, 1, []float64{-0.5}), B: mat.NewDense(1, 1, []float64{1}), C: mat.NewDense(1, 1, []float64{1}), D: mat.NewDense(1, 1, []float64{0})}
	base, err := sys.ZPKModel(nil)
	if err != nil || base.ZPK.Gain[0][0] != 1 {
		t.Fatalf("unscaled: result %v, err %v; want gain 1, nil", base, err)
	}
	got, err := ioScaledRow(t, sys, -515, -515).ZPKModel(nil)
	if got == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("result %v, err %v; want a value with ErrAccuracyUnverified", got != nil, err)
	}
	if g := got.ZPK.Gain[0][0]; g != 0x1p-1030 {
		t.Errorf("gain %v, want 2^-1030", g)
	}
}
