package controlsys

import (
	"math"
	"math/cmplx"
	"testing"
)

// clusteredMatchedDiscrete is matched C2D of a ZPK model at a sample time
// that maps every pole into a cluster within 2e-2 of z = 1.
func clusteredMatchedDiscrete(t *testing.T, zeros, poles []complex128, k, dt float64) *System {
	t.Helper()
	g, err := NewZPK(zeros, poles, k, 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := g.StateSpace()
	if err != nil {
		t.Fatal(err)
	}
	d, err := res.Sys.C2D(dt, C2DOptions{Method: C2DMethodMatched})
	if err != nil {
		t.Fatal(err)
	}
	return d
}

// MMAAZJ: on these models the observability cut drops modes whose last
// Hessenberg coupling is at rounding level in the Dgebal basis, and the TF
// misses the response near z = 1. The full-order den cannot do better: its
// coefficients, even rounded correctly from the exact poles, have den(1)
// dominated by rounding. For the literal (den(1) 2.3e-17 exact, -1.6e-15
// rounded) the correctly rounded full-order den is unstable by an exact
// Schur-Cohn test, and so is every +-1 ulp neighbour. For the second model
// the correctly rounded order-8 den is stable; the reason for the reduction
// there is DC accuracy (den(1) 3.3e-15 rounded vs 2.4e-15 exact), not
// stability. Every kept TF must match the 320-bit response away from the
// cluster; stability of the den is asserted only where a stable float64 den
// exists at the kept order.
//
// Seed 494 of the clustered matched generator (A, B, C as produced, dt 1e-3)
// keeps order 6 of 7 with den roots up to |z| = 1.00014. An exact rational
// Schur-Cohn test shows that both that den and the correctly rounded order-7
// den are unstable (rounded den(1) -6.7e-15 vs exact 2.7e-21), so stability
// is a precision limit there and only off-cluster accuracy is asserted.
func TestTransferFunctionClusteredDiscreteStaysStableAndMatchesAwayFromCluster(t *testing.T) {
	seed494, err := NewFromSlices(7, 1, 1,
		[]float64{
			0.9998469383735351, 1, 0, 0, 0, 0, 0,
			0, 0.9993088470507039, 0.00021433307470375418, 2863.3434910220685, 3.9970064372041003, 2100.965269244408, 3.9966335819366217,
			0, 0, 0.9990421317161187, 2863.3434910220685, 3.9970064372041003, 2100.965269244408, 3.9966335819366217,
			0, 0, 0, 0.99850321860205, 0.0013948774157214678, 0, 0,
			0, 0, 0, -0.0013948774157214678, 0.99850321860205, 2100.965269244408, 3.9966335819366217,
			0, 0, 0, 0, 0, 0.9983167909683107, 0.001900681768961769,
			0, 0, 0, 0, 0, -0.001900681768961769, 0.9983167909683107,
		},
		[]float64{0, 1, 1, 0, 1, 0, 1},
		[]float64{8.633442788491873e-20, 4.317051781729559e-20, 0, 0, 0, 0, 0},
		[]float64{0}, 0.001)
	if err != nil {
		t.Fatal(err)
	}
	// SWKJW4: the eight-pole model as matched C2D built it before the gain
	// moved onto B; the model matched builds now is checked within terms only.
	eightPoles, err := NewFromSlices(8, 1, 1,
		[]float64{
			0.9795175376367333, 0.003502084034532263, 0, 0, 0, 0, 0, 0,
			-0.003502084034532263, 0.9795175376367333, 1339.12372007311, 3.968345882171973, 951.8035504286739, 1, 0, 0,
			0, 0, 0.9841729410859865, 0.002939932702199153, 0, 0, 0, 0,
			0, 0, -0.002939932702199153, 0.9841729410859865, 951.8035504286739, 1, 0, 0,
			0, 0, 0, 0, 0.9914612777448286, 0.002092302846367733, 0, 0,
			0, 0, 0, 0, -0.002092302846367733, 0.9914612777448286, 249.85079667399964, 3.9892700634717766,
			0, 0, 0, 0, 0, 0, 0.9946350317358884, 0.015922764419246997,
			0, 0, 0, 0, 0, 0, -0.015922764419246997, 0.9946350317358884,
		},
		[]float64{0, 0, 0, 0, 0, 1, 0, 1},
		[]float64{5.136908879434764e-17, 5.330578906023782e-16, 3.605456977687278e-13, 1.0684375264424697e-15, 2.562636073755182e-13, 2.6924002044340137e-16, 0, 0},
		[]float64{0}, 0.01)
	if err != nil {
		t.Fatal(err)
	}
	cases := []struct {
		name      string
		sys       *System
		stable    bool
		termsOnly bool
	}{
		{"literal", clusteredMatchedDiscrete(t, []complex128{-0.5001, -1.0347},
			[]complex128{-0.4566 + 1.814i, -0.4566 - 1.814i, -0.7451 + 1.4472i, -0.7451 - 1.4472i, -1.5689, -1.6005}, 1.6263, 0.001), true, false},
		{"eight poles", eightPoles, true, false},
		{"eight poles from matched", clusteredMatchedDiscrete(t, []complex128{-2.1046125531510307},
			[]complex128{
				-2.068874567619866 + 0.3575300061345922i, -2.068874567619866 - 0.3575300061345922i,
				-0.5251289361561816 + 1.6007282981397544i, -0.5251289361561816 - 1.6007282981397544i,
				-1.5949182540218703 + 0.298720258881107i, -1.5949182540218703 - 0.298720258881107i,
				-0.8573159275781227 + 0.21103191696387205i, -0.8573159275781227 - 0.21103191696387205i,
			}, 1.7933080296139967, 0.01), true, true},
		{"seed 494", seed494, false, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d := tc.sys
			res, err := d.TransferFunction(nil)
			requireTFWithinTermsOrUnverified(t, d, res, err)
			if tc.termsOnly {
				return
			}
			if tc.stable {
				zpk, err := d.ZPKModel(nil)
				if valueErr(err) != nil {
					t.Fatal(err)
				}
				for _, r := range zpk.ZPK.Poles[0][0] {
					if cmplx.Abs(r) >= 1 {
						t.Errorf("pole %v outside the unit circle; model is stable", r)
					}
				}
			}
			o := newStepOraclePencil(d)
			peak := cmplx.Abs(matchedOracleTransfer(o, 1))
			for _, th := range []float64{0.3, 1, 3} {
				z := cmplx.Rect(1, th)
				want := matchedOracleTransfer(o, z)
				got, err := res.TF.Eval(z)
				if err != nil {
					t.Fatal(err)
				}
				if e := cmplx.Abs(got[0][0]-want) / cmplx.Abs(want); !(e <= 1e-6+1e-12*peak/cmplx.Abs(want)) || math.IsNaN(e) {
					t.Errorf("θ=%g: TF %v, oracle %v, rel err %.3g", th, got[0][0], want, e)
				}
			}
		})
	}
}
