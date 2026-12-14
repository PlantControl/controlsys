package controlsys

import (
	"math"
	"math/cmplx"
	"strings"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// rotatedFastPole is census key rotfast/19 (274LZQ): slow modes in
// [−2.2, −0.2] behind one fast mode ≈ −7.2e13, rotated by a random
// orthogonal Q, so A is dense at 1e13 and the float pencil determinacy at
// low frequency is η ≈ 0.82. Its TransferFunction has TF(0) = 2.962
// against the stored model's 4.035; ±1-ulp changes of A, B, C keep G(0)
// in [3.875, 4.223].
func rotatedFastPole(t *testing.T) *System {
	t.Helper()
	a := mat.NewDense(5, 5, []float64{
		-0x1.83fa8b739e323p+42, -0x1.3e1a0af91d087p+42, -0x1.1b2b8de31e122p+43, -0x1.ef449bc9dc24dp+43, -0x1.0e439d511aeefp+42,
		-0x1.3e1a0af91d501p+42, -0x1.04cf5a3164f8dp+42, -0x1.d056e766fee1ap+42, -0x1.961153be41df6p+43, -0x1.bb2d2338abdf8p+41,
		-0x1.1b2b8de31dcb8p+43, -0x1.d056e766ff02ap+42, -0x1.9d595fc61d234p+43, -0x1.6979efa21456bp+44, -0x1.8a828c0ecb7edp+42,
		-0x1.ef449bc9dc153p+43, -0x1.961153be41f85p+43, -0x1.6979efa214458p+44, -0x1.3c1cfca3d33d6p+45, -0x1.590058354390bp+43,
		-0x1.0e439d511b169p+42, -0x1.bb2d2338ac1b2p+41, -0x1.8a828c0ecb781p+42, -0x1.59005835438c7p+43, -0x1.78878790990cfp+41,
	})
	b := mat.NewDense(5, 1, []float64{-0x1.817e03659c41cp-01, 0x1.f7d3fcb92992ap-02, -0x1.04de5b9ebce52p-01, 0x1.f525800c496c7p-02, -0x1.cb4c5205e967fp-03})
	c := mat.NewDense(1, 5, []float64{-0x1.17cb5d69f3a1ep-01, -0x1.aaccdf29a393ap-01, -0x1.f3d685e062746p-01, -0x1.4e53c5e3baf5fp-02, -0x1.486a35ed12757p+00})
	sys, err := New(a, b, c, mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// frozenSISOTF is the SISO transfer function num/den.
func frozenSISOTF(num, den []float64) *TransferFunc {
	return &TransferFunc{Num: [][][]float64{{num}}, Den: [][]float64{den}}
}

// TestTransferFunctionRefutesBeyondTightDataBound: at low frequency the
// float pencil bound δ_data (28.2 at s = 0, scaled by 1/(1 − η)) exceeded
// the error 1.07 of TF, so no point refuted and the high-frequency points
// verified it (274LZQ). An entry the float bounds leave open is now judged
// by the second tier's refute rule, whose δ_data is the exact-inverse
// value (≈0.58 at s = 0). The TF is the one TransferFunction returns on
// arm64, frozen, judged for the stored model and its B·2⁻¹⁰⁰³, C·2¹¹ image
// (census variant mixC, judged at unit scale).
func TestTransferFunctionRefutesBeyondTightDataBound(t *testing.T) {
	sys := rotatedFastPole(t)
	num := []float64{0x1.40d586d49472bp-01, 0x1.4867b6dd8ca96p+45, 0x1.31da42c44fcd8p+47, 0x1.481d726c4d025p+45}
	den := []float64{0x1p+00, 0x1.060a84e18239fp+46, 0x1.1e8p+47, 0x1.0c028cdc6ce9cp+46, 0x1.bb178a698f8d7p+43}
	g0 := storedResponse320(identityPencil(sys), 0)[0][0]
	v, _ := tfEntryAt(num, den, 0)
	if d := cmplx.Abs(v - g0); d < 0.5 {
		t.Fatalf("premise: TF(0) = %v within %g of G(0) = %v", v, d, g0)
	}
	scaled := sys.Copy()
	scaled.B.Scale(0x1p-1003, scaled.B)
	scaled.C.Scale(0x1p11, scaled.C)
	snum := make([]float64, len(num))
	for i, x := range num {
		snum[i] = math.Ldexp(x, -992)
	}
	for _, tc := range []struct {
		name string
		sys  *System
		tf   *TransferFunc
	}{{"stored", sys, frozenSISOTF(num, den)}, {"mixC", scaled, frozenSISOTF(snum, den)}} {
		t.Run(tc.name, func(t *testing.T) {
			if ok, _, why := explicitRouteJudgeWhy(tc.sys, tfRouteExplicit, tc.tf, nil); ok {
				t.Fatalf("TF(0) = %v against G(0) = %v verified, want refuted", v, g0)
			} else if !strings.Contains(why, "refuted") {
				t.Fatalf("not verified (%s), want refuted", why)
			}
		})
	}
}

// TestTransferFunctionKeepsOpenEntriesWithinData: census key rotfast/0, the
// same construction, whose TF (arm64's, frozen) misses G at low frequency
// by a relative 1.7e-5, far beyond tol·T yet within the data bound, so its
// open entries reach the second tier, which does not refute them.
func TestTransferFunctionKeepsOpenEntriesWithinData(t *testing.T) {
	a := mat.NewDense(4, 4, []float64{
		-0x1.f0c0647f0c417p+33, -0x1.e9d13524db8c1p+36, 0x1.393f4c0fd6f96p+35, -0x1.05c2c8c4f36c4p+31,
		-0x1.e9d13524e3f27p+36, -0x1.e2facd9314348p+39, 0x1.34dfe176ca83ap+38, -0x1.021b5be30596ep+34,
		0x1.393f4c0ff9527p+35, 0x1.34dfe176cb24cp+38, -0x1.8b0fe33fe9cap+36, 0x1.4a20d9df2481ep+32,
		-0x1.05c2c8c730ed9p+31, -0x1.021b5be2a2c62p+34, 0x1.4a20d9e0657cdp+32, -0x1.13de089771e35p+28,
	})
	b := mat.NewDense(4, 1, []float64{0x1.238d77ab93183p-02, -0x1.1a9fb96b725d8p-02, -0x1.6240ca6a08e62p-01, 0x1.1e1c9723ab707p+00})
	c := mat.NewDense(1, 4, []float64{-0x1.ea6fb92acb7a3p-01, 0x1.d50c905eaa6aap-01, 0x1.3985dc4ae303p+01, -0x1.c4400ddf9efa9p-02})
	sys, err := New(a, b, c, mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	num := []float64{-0x1.5b61844bd560dp+01, -0x1.6e8dd17b1112p+41, -0x1.06df25343bp+44, -0x1.5297843c882f8p+44}
	den := []float64{0x1p+00, 0x1.0e2123a710466p+40, 0x1.6c760d63p+42, 0x1.44c6dc43ae127p+43, 0x1.7dda0c54862fep+42}
	g0 := storedResponse320(identityPencil(sys), 0)[0][0]
	v, _ := tfEntryAt(num, den, 0)
	if d := cmplx.Abs(v - g0); !(d > 1e-6*cmplx.Abs(g0)) {
		t.Fatalf("premise: TF(0) = %v within %g of G(0) = %v", v, d, g0)
	}
	if ok, _, why := explicitRouteJudgeWhy(sys, tfRouteExplicit, frozenSISOTF(num, den), nil); !ok {
		t.Fatalf("not verified: %s", why)
	}
}

// TestTransferFunctionRefutesOpenEntryNearContractBar: a non-symmetric
// model T·diag(−1, −2, −3, −2⁻⁴⁰)·T⁻¹ (T a product of unit triangular
// all-ones factors) whose 2⁻⁴⁰ mode is exactly uncontrollable and
// unobservable, so at s = 0 the float bound charges |C||R̂| ≈ 2⁴⁰ against
// rows of A that carry U (δ_data 2.4e-3, η ≈ 0.04) while the exact δ_data
// is 2e-14. The TF, the observable part times (s + z)/(s + 1e-12), misses
// G(0) by 1.5·tol·T: past the contract bar tol·T, short of 2·tol·T. The
// open entry must reach the second tier, which refutes it (274LZQ).
func TestTransferFunctionRefutesOpenEntryNearContractBar(t *testing.T) {
	a := mat.NewDense(4, 4, []float64{
		0x1p+01, -0x1p+01, -0x1.7fffffffffcp+02, 0x1.7fffffffff8p+02,
		0x1.8p+01, -0x1.8p+01, -0x1.7fffffffffcp+02, 0x1.7fffffffff8p+02,
		0x1p+01, 0x0p+00, -0x1.ffffffffffcp+02, 0x1.7fffffffff8p+02,
		0x1p+00, 0x0p+00, -0x1.ffffffffff8p+01, 0x1.7fffffffffp+01,
	})
	b := mat.NewDense(4, 1, []float64{0x1.2p+03, 0x1p+03, 0x1.8p+02, 0x1.8p+01})
	c := mat.NewDense(1, 4, []float64{0, 0, 1, -1})
	sys, err := New(a, b, c, mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	num := []float64{0x1.8p+01, 0x1.8000000000699p+03, 0x1.6000000001a63p+03, 0x1.830732cd5a34bp-37}
	den := []float64{0x1p+00, 0x1.8000000000466p+02, 0x1.6000000000d32p+03, 0x1.8000000003061p+02, 0x1.a636641c4df1ap-38}
	pencil := identityPencil(sys)
	ur, ui := exactPencilAt(pencil, 0)
	g0, T := exactEntry(pencil, ur, ui, 0, 0)
	v, _ := tfEntryAt(num, den, 0)
	tol := math.Sqrt(eps())
	if q := cmplx.Abs(v-g0) / (tol * math.Max(T, cmplx.Abs(g0))); !(q > 1.2 && q < 1.8) {
		t.Fatalf("premise: |TF(0) − G(0)| = %.3g·tol·max(T, |G|), want in (1.2, 1.8)", q)
	}
	if ok, _, why := explicitRouteJudgeWhy(sys, tfRouteExplicit, frozenSISOTF(num, den), nil); ok {
		t.Fatal("verified, want refuted at s = 0")
	} else if !strings.Contains(why, "refuted at (0+0i)") {
		t.Fatalf("not verified (%s), want refuted at s = 0", why)
	}
}
