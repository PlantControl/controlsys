package controlsys

import (
	"errors"
	"math"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// nseRot33 is the QMVNHR census row nse-rot/33 (VYL6H5): its transfer
// function's zero-pole-gain form is off the response by ≈ 20× the bar.
func nseRot33(t *testing.T, eb, ec int) *System {
	t.Helper()
	a := mat.NewDense(3, 3, []float64{-0x1.290fcbac918ccp+48, 0x1.0778e5cfd0e11p+46, 0x1.660ae4d86f47ep+48, 0x1.0778e5cfd0e1p+46, -0x1.d35c97f936e67p+43, -0x1.3d8ed041158fap+46, 0x1.660ae4d86f49p+48, -0x1.3d8ed0411589dp+46, -0x1.af8aa3d1f4d02p+48})
	b := mat.NewDense(3, 2, []float64{-0x1.fdd8871317893p+46, -0x1.009b8598d1b53p+50, 0x1.c4324606a5b0dp+44, 0x1.c72f4351bf188p+47, 0x1.3340e58ab148cp+47, 0x1.3548aef2385c5p+50})
	c := mat.NewDense(1, 3, []float64{0x1.000bef9f2c6acp+01, -0x1.cb38f2ce34939p-01, -0x1.d05b331a69e6cp-04})
	d := mat.NewDense(1, 2, []float64{0x1.344bcb918f0efp-01, 0x1.83ec9bdef73c4p-01})
	return scaleIOExact(t, a, b, c, d, 0, []int{eb, eb}, ec)
}

// scaleIOExact returns (A, B·diag(2^eb), 2^ec·C, 2^ec·D·diag(2^eb), dt),
// failing t when a scaling rounds.
func scaleIOExact(t *testing.T, a, b, c, d *mat.Dense, dt float64, eb []int, ec int) *System {
	t.Helper()
	n, m := b.Dims()
	bs, cs, ds := mat.NewDense(n, m, nil), mat.NewDense(1, n, nil), mat.NewDense(1, m, nil)
	ld := func(x float64, k int) float64 {
		y := math.Ldexp(x, k)
		if math.Ldexp(y, -k) != x {
			t.Fatalf("2^%d·%v rounds", k, x)
		}
		return y
	}
	for j := range m {
		for i := range n {
			bs.Set(i, j, ld(b.At(i, j), eb[j]))
		}
		ds.Set(0, j, ld(d.At(0, j), eb[j]+ec))
	}
	for i := range n {
		cs.Set(0, i, ld(c.At(0, i), ec))
	}
	sys, err := New(a, bs, cs, ds, dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// ioScaledExact returns sys with all of B scaled by 2^eb and row i of C by
// 2^ec[i], D to match, failing t when a scaling rounds.
func ioScaledExact(t *testing.T, sys *System, eb int, ec []int) *System {
	t.Helper()
	n, m, p := sys.Dims()
	bs, cs, ds := mat.NewDense(n, m, nil), mat.NewDense(p, n, nil), mat.NewDense(p, m, nil)
	ld := func(x float64, k int) float64 {
		y := math.Ldexp(x, k)
		if math.Ldexp(y, -k) != x {
			t.Fatalf("2^%d·%v rounds", k, x)
		}
		return y
	}
	for i := range n {
		for j := range m {
			bs.Set(i, j, ld(sys.B.At(i, j), eb))
		}
	}
	for i := range p {
		for j := range n {
			cs.Set(i, j, ld(sys.C.At(i, j), ec[i]))
		}
		for j := range m {
			ds.Set(i, j, ld(sys.D.At(i, j), eb+ec[i]))
		}
	}
	out, err := New(sys.A, bs, cs, ds, sys.Dt)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

// normalFormZPK is ZPKModel's normal-form route on sys (R2.2″): the form
// of ioNormalized(sys) with the gains mapped back, before R2.7.
func normalFormZPK(t *testing.T, sys *System) (*ZPKResult, error) {
	t.Helper()
	nf, eb, ec, ok := ioNormalized(sys)
	if !ok {
		t.Fatal("scaling not exact")
	}
	if nf == sys {
		return sys.zpkModel(nil)
	}
	res, _, err := zpkModelMapped(nf, nil, eb, ec)
	if res == nil {
		t.Fatal("normal form gave no value")
	}
	return res, err
}

func sameZPKBits(a, b *ZPKResult, k []int) bool {
	if a.MinimalOrder != b.MinimalOrder || !slices.Equal(a.RowDegrees, b.RowDegrees) {
		return false
	}
	for i := range a.ZPK.Gain {
		for j := range a.ZPK.Gain[i] {
			if !slices.Equal(a.ZPK.Zeros[i][j], b.ZPK.Zeros[i][j]) || !slices.Equal(a.ZPK.Poles[i][j], b.ZPK.Poles[i][j]) || a.ZPK.Gain[i][j] != math.Ldexp(b.ZPK.Gain[i][j], k[i]) {
				return false
			}
		}
	}
	return true
}

// TestZPKModelIOScalingInvariant: for a model and its exact rescaling by
// one power of two on all of B and one per row of C, ZPKModel returns the
// same error class, and its normal-form route the same zeros, poles,
// orders and exactly scaled gains (VYL6H5 R2.2″: nse-rot/33 with B·2^486,
// C·2^478 used to drop three low-frequency points of the row check and
// return nil). A nil result is that form; an unverified one is that form
// or, where the model's own conversion keeps more states, that conversion
// (R2.7), so unverified values may differ between scalings. Each case's
// class is the unscaled result's: axis-kept/48-unc is unverified on arm64
// and nil under Rosetta.
func TestZPKModelIOScalingInvariant(t *testing.T) {
	clean := func() *System {
		a := mat.NewDense(3, 3, []float64{-1, 2, 0.5, -3, -0.25, 1, 0.75, -2, -4})
		b := mat.NewDense(3, 2, []float64{0x1.8p41, 0.5, -0x1.999999999999ap36, 0.25, 0x1.8p40, -2})
		c := mat.NewDense(2, 3, []float64{1e-9, -5e-8, 2e-9, 3, 0.125, -7})
		d := mat.NewDense(2, 2, []float64{0.375, -6, 0, 1e-3})
		sys, err := New(a, b, c, d, 0)
		if err != nil {
			t.Fatal(err)
		}
		return sys
	}
	cases := []struct {
		name string
		sys  *System
	}{
		{"nse-rot/33", nseRot33(t, 0, 0)},
		{"axis-kept/48-unc", axisKept48Row(t, 0, 0)},
		{"clean", clean()},
		{"clustered", zpkClusteredDiscreteMatched(t)},
	}
	scalings := []struct{ eb, ec0, ec1 int }{{0, 0, 0}, {486, 478, -300}, {-300, -200, 5}, {40, 11, 0}, {500, -480, 200}, {-3, 7, -500}}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := tc.sys.ZPKModel(nil)
			ref, _ := normalFormZPK(t, tc.sys)
			_, _, p := tc.sys.Dims()
			for _, s := range scalings {
				ec := []int{s.ec0, s.ec1}[:p]
				k := make([]int, p)
				for i := range k {
					k[i] = s.eb + ec[i]
				}
				sys := ioScaledExact(t, tc.sys, s.eb, ec)
				got, gerr := sys.ZPKModel(nil)
				if got == nil || errors.Is(gerr, ErrAccuracyUnverified) != errors.Is(err, ErrAccuracyUnverified) || (gerr == nil) != (err == nil) {
					t.Errorf("B·2^%d, C·2^%v: result %v, err %v; unscaled err %v", s.eb, ec, got != nil, gerr, err)
					continue
				}
				nf, _ := normalFormZPK(t, sys)
				if !sameZPKBits(nf, ref, k) {
					t.Errorf("B·2^%d, C·2^%v: normal-form route differs from the unscaled one's", s.eb, ec)
				}
				if sameZPKBits(got, nf, make([]int, p)) {
					continue
				}
				if st, _ := sys.zpkModelMoreStates(nil, nf.RowDegrees); gerr == nil || st == nil || !sameZPKBits(got, st, make([]int, p)) {
					t.Errorf("B·2^%d, C·2^%v: result is neither the normal form's nor the stored model's (R2.7)", s.eb, ec)
				}
			}
		})
	}
}

// TestZPKModelIOScaledKeepsVerdict: nse-rot/33 and its overflow-scaled
// twin both return the form with ErrAccuracyUnverified (VYL6H5).
func TestZPKModelIOScaledKeepsVerdict(t *testing.T) {
	for _, k := range [][2]int{{0, 0}, {486, 478}} {
		res, err := nseRot33(t, k[0], k[1]).ZPKModel(nil)
		if res == nil || !errors.Is(err, ErrAccuracyUnverified) {
			t.Errorf("B·2^%d, C·2^%d: result %v, err %v; want a value with ErrAccuracyUnverified", k[0], k[1], res != nil, err)
		}
	}
}

// TestZPKModelUnderflowedGainUnverified: kalman-d0/20/4.0.1 with
// B·2^−310, C·2^−763 (PWLO63): the gain underflows, the form is off the
// response by ≈ 100% and is returned with ErrAccuracyUnverified, not nil.
func TestZPKModelUnderflowedGainUnverified(t *testing.T) {
	a := mat.NewDense(5, 5, []float64{-0x1.374c1f44a884bp-01, 0x1.26aa054695d7p-01, -0x1.9772eee2636adp-04, -0x1.1f60398f4c02ap+00, 0x1.a6a0eef228a4ap-01, -0x1.3f9933e1fb5d5p-02, 0x1.fc0bbe074f003p-03, -0x1.01f15a98d8ee6p-04, 0x1.7ea912bc8b9fp-03, -0x1.0cc1044c5da4ap-01, -0x1.c38c5fd51c37ep-02, 0x1.e0dc95dcd2799p-02, 0x1.18296fc4cd25cp-01, -0x1.8b3f2a567fbb4p+00, 0x1.593585b0e0387p-01, 0x1.5fb7c20a75e45p-01, -0x1.7aaba044f79f7p-01, -0x1.93ae724e13209p-02, 0x1.0355d217710cdp+00, -0x1.d9f3d84ce079bp-01, -0x1.b5cb236f0c4d4p-02, 0x1.9dff68fd7bb3bp-03, -0x1.80a0db49d0f7dp-03, -0x1.233112d2255bep+00, 0x1.1b6c17128fcc4p+00})
	b := mat.NewDense(5, 2, []float64{0x1.9108b6c3b3ee7p-28, 0x1.72a1821a0dda6p-29, -0x1.0e6d89d5810e2p-30, -0x1.658eab59d8e2cp-28, 0x1.715c6dfb23caap-28, -0x1.382ea159a1f87p-30, -0x1.75b265a6c0fa9p-28, -0x1.03a3d5772f2b2p-29, -0x1.fef696286b244p-29, 0x1.ed908fdc3e781p-29})
	c := mat.NewDense(1, 5, []float64{0x1.2b3ad361f5ebbp-02, -0x1.4f8786aca6934p+06, -0x1.7c28925164e82p+06, -0x1.56865f6bc98bcp+06, -0x1.c17277157971ep+06})
	d := mat.NewDense(1, 2, nil)
	const dt = 0x1.999999999999ap-04
	sys := scaleIOExact(t, a, b, c, d, dt, []int{-310, -310}, -763)
	res, err := sys.ZPKModel(nil)
	if res == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("result %v, err %v; want a value with ErrAccuracyUnverified", res != nil, err)
	}
}

// axisKept48Row is census row axis-kept/48-unc scaled by B·2^eb, C·2^ec;
// axisKept48Cand is ZPKModel's value for the unscaled row (arm64) with its
// gain scaled by 2^(eb+ec).
func axisKept48Row(t *testing.T, eb, ec int) *System {
	a := mat.NewDense(3, 3, []float64{-0x1.5dca91e9d6f7fp-01, 0x1.a2e723ac293c1p-05, -0x1.295cb54c69042p-02, 0x1.689dbb7c0379ep-02, -0x1.e2ce510fa8643p-01, -0x1.83d5909f0dc8cp-02, -0x1.777b88d683962p-01, -0x1.e8ee1cdde5efp-04, -0x1.dc7d160d463aep-07})
	b := mat.NewDense(3, 1, []float64{0x1.9e6ce5c4cc4bcp-02, 0x1.54e14dbe58729p-01, -0x1.4eefb09c5893bp+00})
	c := mat.NewDense(1, 3, []float64{-0x1.a946d89334441p+01, 0x1.999e88360320cp-01, -0x1.2547a0e7a71e9p+00})
	d := mat.NewDense(1, 1, []float64{0})
	return scaleIOExact(t, a, b, c, d, 0x1.999999999999ap-04, []int{eb}, ec)
}

func axisKept48Cand(k int) *ZPK {
	return &ZPK{Dt: 0x1.999999999999ap-04, Zeros: [][][]complex128{{{complex(-0x1.5717f380ab246p-01, 0)}}}, Poles: [][][]complex128{{{complex(0x1.172e32a61f9aep-02, 0), complex(-0x1.ffffffffffffcp-01, 0)}}}, Gain: [][]float64{{math.Ldexp(0x1.5fae25404004p-01, k)}}}
}

// TestZPKRowCheckOverflowScaledRefutedAsUnscaled: axis-kept/48-unc with
// B·2^586, C·2^419 (VYL6H5) puts the response beyond the double range at
// the edge probe −1 + 1.55e-8i, where the stored-row check could judge
// nothing and kept the value with nil. The check of the normalised row
// refutes the candidate at the same point as on the unscaled row.
func TestZPKRowCheckOverflowScaledRefutedAsUnscaled(t *testing.T) {
	base := zpkProbeCheck(t, axisKept48Row(t, 0, 0), axisKept48Cand(0), 0)
	s0, ok0 := base.refuting()
	if base.v != zpkRefuted || !ok0 {
		t.Fatalf("unscaled: verdict %v, want refuted", base.v)
	}
	got := zpkProbeCheck(t, axisKept48Row(t, 586, 419), axisKept48Cand(1005), 0)
	s, ok := got.refuting()
	if got.v != zpkRefuted || !ok || s != s0 {
		t.Errorf("B·2^586, C·2^419: verdict %v at %v, want refuted at %v as unscaled", got.v, s, s0)
	}
}

// fz18177GradRow is census row fz/18177 with its grad variant's state
// grading 2^r, B·2^63, C·2^32 (VYL6H5).
func fz18177GradRow() *System {
	a := mat.NewDense(6, 6, []float64{-0x1.86fef4ed1ce71p+15, 0x1.6a310094a5f3fp+216, -0x1.fb44a0bb39dap-413, 0x1.8005697dec4efp-290, 0x1.801f3c2c2ebeap-128, 0x1.fbf5ac4e1ab66p+465, -0x1.0afa73a34c64ep-186, 0x1.00fc24f714753p+15, -0x1.55dbd9d85cf86p-614, 0x1.0134fdb441e48p-491, 0x1.037b9ec79d56bp-329, 0x1.55e5c8abbf774p+264, 0x1.3e90c3596a1a9p+443, -0x1.1610d2389b495p+644, 0x1.a00b7d09bebc4p+15, -0x1.347f0b91163cap+138, -0x1.37e9f9544a535p+300, -0x1.9a8958fbff2e1p+893, 0x1.723a4bbacb16cp+313, -0x1.4328f828bb34bp+514, 0x1.76a3144e58938p-116, 0x1.8a0eee2e2ed48p+08, -0x1.466005bc05031p+165, 0x1.296adc04be84fp+763, 0x1.b9890b4b0c66bp+153, -0x1.8166f5dae8154p+354, 0x1.becb3c95b7b7ap-276, 0x1.d5f5d4a5627f8p-152, -0x1.59cab11b24271p+06, 0x1.df45496339d7p+602, -0x1.3f1461ea0e70dp-440, 0x1.1683b5237ac08p-239, -0x1.42e138979d869p-869, -0x1.539f05230c708p-745, 0x1.b21234553852fp-588, -0x1.77b62f4b5ab4fp+09})
	b := mat.NewDense(6, 3, []float64{-0x1.f7a99158dc95ap+20, 0x1.5dac8687dc8e3p+19, 0x1.47217fa1aee61p+20, -0x1.becc092b3e94cp-183, 0x1.fe749bf26f17dp-182, -0x1.240122e421a98p-182, 0x1.80250acb37321p+449, 0x1.8905ab03d83efp+447, -0x1.e35a4058777f3p+449, 0x1.acea3ebd5ba9fp+327, -0x1.c9e3970a13d64p+327, 0x1.0b4bb19498accp+324, -0x1.355a32529b8f2p+165, -0x1.57399f7f7fd7p+166, 0x1.f53a5554d521dp+166, -0x1.ffaa9992a779ep-425, 0x1.1243b0013b3dep-425, 0x1.d57ccfe0be3a5p-426})
	c := mat.NewDense(3, 6, []float64{0x1.bf0799b190525p+60, 0x1.e72a8f4b95fbdp+262, -0x1.7d02b757e7216p-368, 0x1.629bffbeb9f93p-253, 0x1.7b38266fe857dp-85, -0x1.efee6fae181fep+505, 0x1.81f8c684b17b4p+61, -0x1.37867fc71f708p+259, -0x1.7561f6614a7d2p-368, 0x1.04e44b837c5cfp-246, 0x1.996416ca88b36p-86, -0x1.893e5d0fce406p+506, 0x1.6ee67090f814bp+61, -0x1.115dd920353dfp+263, -0x1.7c4b461fa22e4p-369, 0x1.8c4fcae0500dep-246, -0x1.08663eee7a8fcp-87, -0x1.6192a9f7cbe61p+506})
	d := mat.NewDense(3, 3, []float64{0x1.14a822e617c05p+98, 0x1.1de17df5604aep+98, 0x1.f3f0ef7b8f412p+97, -0x1.f3135579713c7p+97, -0x1.1dc6a876cc172p+98, -0x1.14e58174c731p+98, 0x1.9fd96e8cd6e5bp+97, 0x1.0d1280326b69ap+98, 0x1.1fbd40dabe4e4p+98})
	return &System{A: a, B: b, C: c, D: d}
}

// TestZPKModelRowCheckOneBExponent: fz/18177 grad scales the columns of B
// by different powers of two once graded. The contract of a row is relative
// to the largest of its entries, so B takes one exponent: with one per
// column the row check verified a form off the response (1.14×, VYL6H5
// R2.2′), which is returned with ErrAccuracyUnverified.
func TestZPKModelRowCheckOneBExponent(t *testing.T) {
	res, err := fz18177GradRow().ZPKModel(nil)
	if res == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("result %v, err %v; want a value with ErrAccuracyUnverified", res != nil, err)
	}
}
