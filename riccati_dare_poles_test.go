package controlsys

import (
	"errors"
	"math"
	"math/big"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// All three values of det give the same rounded matrix. Its unrounded
// characteristic polynomial is z² + det.
func TestDareNonNormalStability(t *testing.T) {
	const g = 1 << 31
	k := mat.NewDense(1, 3, []float64{1, 1, 91}).Slice(0, 1, 0, 2).(*mat.Dense)
	for _, det := range []float64{0.25, 1, 4} {
		for _, desc := range []bool{false, true} {
			u, v := 1., 1.
			var e *mat.Dense
			if desc {
				u, v = 2, 4
				e = mat.NewDense(2, 3, []float64{u, 0, 91, 0, v, 91}).Slice(0, 2, 0, 2).(*mat.Dense)
			}
			a := mat.NewDense(2, 3, []float64{0, 0, 91, -v * det / g, 0, 91}).Slice(0, 2, 0, 2).(*mat.Dense)
			b := mat.NewDense(2, 2, []float64{-u * g, 91, v * g, 91}).Slice(0, 2, 0, 1).(*mat.Dense)
			eig := make([]complex128, 2)
			if ok := closedLoopStable(a, b, k, e, eig); ok != (det < 1) {
				t.Errorf("det %g descriptor %v stable %v poles %v", det, desc, ok, eig)
			} else if ok && (cmplx.Abs(eig[0]+eig[1]) > 1e-14 || cmplx.Abs(eig[0]*eig[1]-complex(det, 0)) > 1e-14) {
				t.Errorf("det %g descriptor %v poles %v", det, desc, eig)
			}
		}
	}
}

func TestDareUnstableRoundedGain(t *testing.T) {
	for _, c := range weakLargeModeRows {
		if c.name != "arm64 10446" {
			continue
		}
		ref := riccatiExactReference(false, c.A, c.B, c.Q, c.R, nil, c.E, riccatiExactPrec)
		if !ref.OK {
			t.Fatal("missing reference")
		}
		// Rounding K alone moves the spectral radius from about 0.265 to 6.38.
		if xbStable(false, dareReferenceLoop(t, c.A, c.B, ref.K, c.E)) || closedLoopStable(c.A, c.B, ref.K, c.E, make([]complex128, 2)) {
			t.Fatal("accepted unstable rounded gain")
		}
		return
	}
	t.Fatal("missing 10446 fixture")
}

func TestDareNonNormalCertifiedPoles(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{
		-3725707.7183358762, -11115281.198850023,
		-595753.8359145361, -1777372.0563514822,
	})
	b := mat.NewDense(2, 2, []float64{
		-0.1778986042225606, 0.0666157649032955,
		1.1167280328211062, -0.47505044279431363,
	})
	q := mat.NewDense(2, 2, []float64{
		0.9999999999999999, 1.6053803650011427e-17,
		1.6053803650011427e-17, 0.9999999999999999,
	})
	r := mat.NewDense(2, 2, []float64{
		1, 0,
		0, 1,
	})
	e := mat.NewDense(2, 2, []float64{
		0.497235827971561, 0.7882967347469471,
		-1.5730227959410161, -0.3456035457404889,
	})
	checkDareReportedPoles(t, a, b, q, r, e, true)
}

func TestDareNonNormalDescriptorRecovery(t *testing.T) {
	a := mat.NewDense(5, 5, []float64{
		-0.7601298086829795, -1.531586036479622, 1.1850608466503258, 0.9978978839670435, 1.263688883553869,
		0.2473287935023506, 1.2034988000120737, -0.8717772800462096, 0.13469436810892865, -0.6430586896128025,
		0.9692802080119539, 0.8200777296962765, 0.18154182394308252, 1.4600213976129062, -1.6742524057803152,
		-0.11843316264271612, -0.7135025489584521, 3.0628319505775368, 0.543770212506833, 0.3131100460893721,
		-0.7919627905788816, -1.0256027989668994, -0.9512623586134974, 2.1800203849458764, 0.15621884772965833,
	})
	b := mat.NewDense(5, 1, []float64{
		0.46285558871276217,
		1.9078198775653126,
		0.12917008658908177,
		-0.17033567095282104,
		0.7181331851074483,
	})
	q := mat.NewDense(5, 5, []float64{
		2.996138724585864, 1.2238624446806408, -3.2340848565147535, -1.1070066249535824, -0.6050554629177751,
		1.2238624446806408, 5.031061740584758, 0.6078010297530623, -4.268944527700917, 0.5974272488519301,
		-3.2340848565147535, 0.6078010297530623, 8.676891359674201, 0.4186471571681797, 1.990905663054226,
		-1.1070066249535824, -4.268944527700917, 0.4186471571681797, 4.818385694349133, 0.13372456704342417,
		-0.6050554629177751, 0.5974272488519301, 1.990905663054226, 0.13372456704342417, 1.0848456739601942,
	})
	r := mat.NewDense(1, 1, []float64{
		0.8579351320536156,
	})
	e := mat.NewDense(5, 5, []float64{
		1.293365191185333, 0.9088355026662038, 0.11382285421303134, -0.1464080987722277, -0.47951491943726354,
		-1.0985707805157814, 0.4393322936028903, -0.09399874004480611, -0.7467641773605392, 0.2700302739570606,
		0.012060064485447667, 2.0386419336617716, -1.3128795311958048, -0.7282032172041978, 0.24894008094697873,
		0.5062060168906286, -1.2286573075135683, -0.3595455338680766, 0.09230181594433139, 0.3484947276579886,
		0.5180049461546157, 0.7951869101083239, -0.032956264397507075, -0.978792017505302, 0.3675568265954954,
	})
	checkDareReportedPoles(t, a, b, q, r, e, false)
}

// Joint rounding of the gain stabilizes this system, but recomputing
// the descriptor poles from a rounded A − BK gives a radius above 60.
func TestDareNonNormalRoundedWarning(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{-3309268.8326516883, 1101138.7009484558, 3661636.727466693, -1218386.8913280827})
	b := mat.NewDense(2, 1, []float64{0.4145508387893301, 0.37456060952021636})
	q := mat.NewDense(2, 2, []float64{1.0970314900656162, 1.6874617715402118, 1.6874617715402118, 5.052966242295634})
	r := mat.NewDense(1, 1, []float64{2.9325719893412683})
	e := mat.NewDense(2, 2, []float64{0.8704485610761538, 0.4922593854061626, -0.49225938540616276, 0.8704485610761539})
	checkDareReportedPoles(t, a, b, q, r, e, false)
}

func checkDareReportedPoles(t *testing.T, a, b, q, r, e *mat.Dense, certified bool) {
	t.Helper()
	n, m := b.Dims()
	ref := riccatiExactReference(false, a, b, q, r, nil, e, riccatiExactPrec)
	if !ref.OK {
		t.Fatal("missing reference")
	}
	dual, err := NewDescriptor(mat.DenseCopyOf(a.T()), eyeDense(n), mat.DenseCopyOf(b.T()), mat.NewDense(m, n, nil), mat.DenseCopyOf(e.T()), 1)
	if err != nil {
		t.Fatal(err)
	}
	for _, api := range []string{"Dare", "Dlqr", "Kalman"} {
		t.Run(api, func(t *testing.T) {
			var got *RiccatiResult
			var err error
			wantX := ref.X
			var wantK mat.Matrix = ref.K
			switch api {
			case "Dare":
				got, err = Dare(a, b, q, r, &RiccatiOpts{E: e})
			case "Dlqr":
				got, err = Dlqr(a, b, q, r, &RiccatiOpts{E: e})
				wantX = ref.Y
			case "Kalman":
				got, err = Kalman(dual, q, r, nil, nil)
				wantK = ref.K.T()
			}
			if got == nil || err != nil && (certified || !errors.Is(err, ErrAccuracyUnverified)) {
				t.Fatalf("result %v, error %v", got, err)
			}
			if ex, ek := relErr(got.X, wantX), relErr(got.K, wantK); !(ex < 1e-12 && ek < 1e-12) {
				t.Errorf("relative error X %g K %g", ex, ek)
			}
			gain := got.K
			if api == "Kalman" {
				gain = mat.DenseCopyOf(gain.T())
			}
			loop := dareReferenceLoop(t, a, b, gain, e)
			if len(got.Eig) != n || !xbStable(false, loop) {
				t.Fatalf("unstable gain or incomplete poles %v", got.Eig)
			}
			p := loop
			// Compare all power sums with traces of the stored-gain loop at 320 bits.
			for j := 1; j <= n; j++ {
				tr := new(big.Float).SetPrec(riccatiExactPrec)
				sum := complex(0, 0)
				for i, v := range got.Eig {
					if !(cmplx.Abs(v) < 1) {
						t.Fatalf("unstable pole %v", v)
					}
					tr.Add(tr, p.at(i, i))
					sum += cmplx.Pow(v, complex(float64(j), 0))
				}
				want, _ := tr.Float64()
				if !(cmplx.Abs(sum-complex(want, 0)) < 1e-11) {
					t.Fatalf("power %d got %v want %g", j, sum, want)
				}
				p = xbMul(p, loop)
			}
		})
	}
}

func dareReferenceLoop(t *testing.T, a, b, k, e *mat.Dense) xbMat {
	t.Helper()
	n, m := b.Dims()
	const p = riccatiExactPrec
	loop := xbAxpy(xbFrom(a, n, n, p), -1, xbMul(xbFrom(b, n, m, p), xbFrom(k, m, n, p)))
	x, _, ok := xbSolve(xbFrom(e, n, n, p), loop)
	if !ok {
		t.Fatal("singular E")
	}
	return x
}

// A pole at −1 + 3.1e−14 makes the stable count land inside an
// unsplit block on amd64 (zw46reg 1946). Reference from 320-bit
// doubling with a relative Riccati residual below 1e−80.
func TestDareNearUnitSchurBlock(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{-0.7136934554737967, -0.48528306133677573, 0.6456022024579079, -1.655720871228066})
	b := mat.NewDense(2, 1, []float64{0.013616028867585997, 0.008777195138948672})
	e := mat.NewDense(2, 2, []float64{1.1850420421832322, 0.211660138724913, -0.34176041685507114, 1.4793374477226382})
	q := mat.NewDense(2, 2, []float64{7.088911631693474, -3.663051090984574, -3.663051090984574, 1.89407542732997})
	r := mat.NewDense(1, 1, []float64{1.359720522617979})
	x := mat.NewDense(2, 2, []float64{761094673159.1688, -1180683222457.466, -1180683222457.466, 1831589315969.4397})
	k := mat.NewDense(1, 2, []float64{0.1529471952609864, -0.23777863879656716})
	for _, noScaling := range []bool{false, true} {
		res, err := Dare(a, b, q, r, &RiccatiOpts{E: e, NoScaling: noScaling})
		if err != nil {
			t.Fatalf("NoScaling=%v: %v", noScaling, err)
		}
		if !mat.EqualApprox(res.X, x, 5e-11) || !mat.EqualApprox(res.K, k, 1e-13) {
			t.Errorf("NoScaling=%v: X=%v K=%v", noScaling, mat.Formatted(res.X), mat.Formatted(res.K))
		}
	}
}

// The first reciprocal QZ retry splits a block on arm64 (zrwreg 27895).
// A split only at a later cost scale must leave the normal extended
// solve and its perturbation checks in control.
func TestDareSplitSeed(t *testing.T) {
	p := riccatiProblem{
		n: 2, m: 1,
		A:         mat.NewDense(2, 2, []float64{-0.706835761387165, -0.4003967164324677, -0.5691690392785488, 0.8212814902345066}),
		B:         mat.NewDense(2, 1, []float64{1.0783892317548234, -0.011615832962043554}),
		Q:         mat.NewDense(2, 2, []float64{0.9999999999999997, -1.3780090577037348e-16, -1.3780090577037348e-16, 1}),
		R:         mat.NewDense(1, 1, []float64{1}),
		E:         mat.NewDense(2, 2, []float64{0.8106617795510805, 0.5855147130304033, -0.5855147130304031, 0.8106617795510805}),
		rescueErr: errSplitQZ,
	}
	ref := riccatiExactReference(false, p.A, p.B, p.Q, p.R, nil, p.E, riccatiExactPrec)
	if !ref.OK {
		t.Fatal("missing reference")
	}
	if x := p.splitDareSeed(); x == nil || !mat.EqualApprox(x, ref.X, 1e-14) {
		t.Fatalf("first split: got %v, want %v", x, ref.X)
	}
	p.rescueErr = ErrSchurFailed
	if x := p.splitDareSeed(); x != nil {
		t.Fatalf("later split bypassed the extended solve: %v", x)
	}
}

// The rounded X loses digits in BᵀX(A−BK) even though EᵀXE is well
// resolved (zrwreg 21053). A different Schur retry exposed the loss.
func TestDareGainNearUnitPole(t *testing.T) {
	a := mat.NewDense(3, 3, []float64{
		0.32372577589235535, 0.47274670821080633, 0.8832288045246202,
		-0.5544884360146336, 0.44568862886375876, 0.9876978150201081,
		0.3323213909431557, 1.0483066121121545, -0.3291810496278845,
	})
	b := mat.NewDense(3, 1, []float64{1.1470561924482405, 0.480149343537698, -0.1299510498226903})
	q := mat.NewDense(3, 3, []float64{
		5.464088943292872, 2.41524730191922, 0.15813358287945586,
		2.41524730191922, 1.8226822130218479, -0.35421057407773987,
		0.15813358287945586, -0.35421057407773987, 0.6927190756350808,
	})
	r := mat.NewDense(1, 1, []float64{0.8012638404776735})
	e := mat.NewDense(3, 3, []float64{
		0.6190325402005319, -0.47703391751718255, -0.9755294720590556,
		-0.6282711552794482, 0.022561674442726304, -0.43988234067192045,
		0.4959589689544817, 1.1814246495769725, 0.5299204901824558,
	})
	opts := &RiccatiOpts{E: e}
	ref := riccatiExactReference(false, a, b, q, r, nil, e, riccatiExactPrec)
	if !ref.OK {
		t.Fatal("missing reference")
	}
	res, err := Dare(a, b, q, r, opts)
	if err != nil {
		t.Fatal(err)
	}
	if ex, ek := relErr(res.X, ref.X), relErr(res.K, ref.K); !(ex < 1e-12 && ek <= newtonTol) {
		t.Errorf("Dare: relative error X %g K %g", ex, ek)
	}

	// The QZ split depends on rounding. Exercise the retry on every CPU.
	p, err := newRiccatiProblem(a, b, q, r, opts)
	if err != nil {
		t.Fatal(err)
	}
	p.splitQZ = true
	x := ref.X.RawMatrix().Data
	k, err := p.dareGain(x)
	if err != nil {
		t.Fatal(err)
	}
	eig := make([]complex128, 3)
	if !p.descriptorGainCertified(false, k, x, x, eig) || p.xe != nil {
		t.Fatal("refined an unchanged gain on the cancellation estimate alone")
	}
	x1 := append([]float64(nil), x...)
	x1[4] = math.Nextafter(x1[4], math.Inf(1))
	if !p.descriptorGainCertified(false, k, x, x1, eig) || p.xe == nil {
		t.Fatal("no gain refinement after split block")
	}
	if ek := relErr(k, ref.K); !(ek < 1e-12) {
		t.Errorf("gain after split block: relative error %g", ek)
	}
}
