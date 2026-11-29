package controlsys

import (
	"errors"
	"fmt"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// namedExplicitRow is a frozen explicit row with state names, which a
// result in the caller's coordinates keeps and a Schur one drops.
func namedExplicitRow(t *testing.T, name string) *System {
	t.Helper()
	sys := explicitDCGateSystem(t, name)
	n, _, _ := sys.Dims()
	sys.StateName = make([]string, n)
	for i := range n {
		sys.StateName[i] = fmt.Sprintf("x%d", i+1)
	}
	return sys
}

// explicitDCBars is the worst entry's |ĥ − g0| over the gate's bar of
// the explicit sys, without the ε·S allowance (so at least the contract's
// distance): ĥ and g0 exact for the stored entries of out and sys, out's
// delays closed. ok is false where an exact gain is singular.
func explicitDCBars(t *testing.T, sys, out *System) (float64, bool) {
	t.Helper()
	free, closed := ioDelayFree(sys), delayClosedAtDC(t, out)
	g0, ov0, ok0 := exactDCGainAtNonsingular(nil, free.A, free.B, free.C, free.D, 0)
	h, ov, ok := exactDCGainAtNonsingular(nil, closed.A, closed.B, closed.C, closed.D, 1)
	gate := newHoldGate(sys)
	if !ok0 || !ok || ov0 || ov || gate.err != nil {
		return 0, false
	}
	_, m, p := free.Dims()
	worst := 0.0
	for k := range p * m {
		worst = math.Max(worst, math.Abs(h.At(k/m, k%m)-g0.At(k/m, k%m))/holdGateBar(gate, k))
	}
	return worst, true
}

// assertSchurRescue checks C2D of the explicit sys by meth at dt where the
// model in the caller's coordinates fails the DC gate: C2D returns nil with
// the hold of the real Schur form of A, bitwise, without state names, its
// DC within the bar; C2DMap returns that model and class with G mapping the
// caller's state into it (Gx = Zᵀ; Gu = 0 for ZOH).
func assertSchurRescue(t *testing.T, sys *System, dt float64, meth C2DMethod) {
	t.Helper()
	key := fmt.Sprintf("%s dt %g", meth, dt)
	caller, err := sys.c2dUngated(dt, C2DOptions{Method: meth})
	if err != nil {
		t.Fatalf("%s: caller coordinates: %v", key, err)
	}
	if explicitHoldCheck(sys, caller) == nil {
		t.Fatalf("%s: the caller's coordinates pass the gate; the row no longer tests the retry", key)
	}
	schur, z, ok := realSchurPartZ(sys)
	if !ok || z == nil {
		t.Fatalf("%s: no real Schur form", key)
	}
	want, err := schur.c2dUngated(dt, C2DOptions{Method: meth})
	if err != nil {
		t.Fatalf("%s: Schur hold: %v", key, err)
	}
	got, err := sys.C2D(dt, C2DOptions{Method: meth})
	if err != nil {
		t.Fatalf("%s: C2D error %v, want nil", key, err)
	}
	if !bitsEqualSystem(got, want) {
		t.Errorf("%s: model is not the hold of the real Schur form", key)
	}
	if got.StateName != nil {
		t.Errorf("%s: state names %v, want none", key, got.StateName)
	}
	if bars, ok := explicitDCBars(t, sys, got); !ok || !(bars <= 1) {
		t.Errorf("%s: DC %.3g bars off DCGain (scored %t)", key, bars, ok)
	}
	gm, G, merr := sys.C2DMap(dt, C2DOptions{Method: meth})
	if merr != nil || gm == nil || !bitsEqualSystem(gm, got) {
		t.Fatalf("%s: C2DMap model or class not C2D's (%v)", key, merr)
	}
	n, m, _ := sys.Dims()
	var zt mat.Dense
	zt.CloneFrom(z.T())
	if !bitsEqualDense(mat.DenseCopyOf(G.Slice(0, n, 0, n)), &zt) {
		t.Errorf("%s: G_x is not Zᵀ", key)
	}
	if meth == C2DMethodZOH && mat.Norm(G.Slice(0, n, n, n+m), 1) != 0 {
		t.Errorf("%s: ZOH G has nonzero u0 columns", key)
	}
	var cw mat.Dense
	cw.Mul(gm.C, G.Slice(0, n, 0, n))
	cw.Sub(&cw, sys.C)
	if e := mat.Norm(&cw, 2) / mat.Norm(sys.C, 2); !(e <= 1e-9) {
		t.Errorf("%s: ‖C_d·G_x − C‖/‖C‖ = %.3g", key, e)
	}
}

// Dense non-normal explicit A with ‖A·dt‖ large, and near1 rows at
// dt = 1e-4, whose ZOH or FOH in the caller's coordinates is over the DC
// bar (condx/644 ZOH at dt = 1: 1.3e7 bars, 0.83 relative): the hold of
// the real Schur form is inside it and is returned nil (SJ4EWW Q2 = A).
func TestC2DExplicitSchurRetryRescues(t *testing.T) {
	for _, tc := range []struct {
		row  string
		dt   float64
		meth C2DMethod
	}{
		{"condx/644", 1, C2DMethodZOH},
		{"condx/644", 1, ""},
		{"condx/221", 1, C2DMethodZOH},
		{"condx/1233", 0.01, C2DMethodFOH},
		{"near1/180", 1e-4, C2DMethodZOH},
		{"near1/180", 1e-4, C2DMethodFOH},
		{"mimox/218", 1, C2DMethodZOH},
		{"mimox/218", 1, C2DMethodFOH},
	} {
		t.Run(tc.row+"/"+string(tc.meth), func(t *testing.T) {
			assertSchurRescue(t, namedExplicitRow(t, tc.row), tc.dt, tc.meth)
		})
	}
}

// Where the Schur hold fails the gate too (condx/644 FOH at dt = 1, Dd on
// the e^{ρ·dt} scale), or the method takes no retry (Tustin of near1/78
// and near1/48 at dt = 1e-4; near1/48's Schur Tustin would pass), the
// model in the caller's coordinates is returned, bitwise,
// with its state names and ErrAccuracyUnverified; C2DMap's G is that of
// those coordinates.
func TestC2DExplicitSchurRetryKeepsCallerCoordinates(t *testing.T) {
	for _, tc := range []struct {
		row  string
		dt   float64
		meth C2DMethod
	}{
		{"condx/644", 1, C2DMethodFOH},
		{"near1/78", 1e-4, C2DMethodTustin},
		{"near1/48", 1e-4, C2DMethodTustin},
	} {
		sys := namedExplicitRow(t, tc.row)
		key := fmt.Sprintf("%s %s dt %g", tc.row, tc.meth, tc.dt)
		want, err := sys.c2dUngated(tc.dt, C2DOptions{Method: tc.meth})
		if err != nil {
			t.Fatal(err)
		}
		got, err := sys.C2D(tc.dt, C2DOptions{Method: tc.meth})
		if !errors.Is(err, ErrAccuracyUnverified) || got == nil || !bitsEqualSystem(got, want) {
			t.Errorf("%s: %v, want the caller's coordinates with ErrAccuracyUnverified", key, err)
		}
		_, G, err := sys.C2DMap(tc.dt, C2DOptions{Method: tc.meth})
		wantG, gerr := conversionStateMap(sys, want, tc.meth, 0, false)
		if gerr != nil || !errors.Is(err, ErrAccuracyUnverified) || G == nil || !bitsEqualDense(G, wantG) {
			t.Errorf("%s: C2DMap G not that of the caller's coordinates (%v)", key, err)
		}
	}
}

// A fractional I/O delay is held in the coordinates the core was
// discretized in. condx/221 at dt = 1: with a 0.012345-sample input delay
// the Schur hold, its delay closed, is inside the bar and returned nil;
// with a 0.0234-sample output delay the delay spoils the Schur core's DC,
// so the model in the caller's coordinates comes back unverified, bitwise,
// with its state names (a Schur model is returned only with nil).
func TestC2DExplicitSchurRetryFractionalDelay(t *testing.T) {
	base := namedExplicitRow(t, "condx/221")
	in := base.Copy()
	in.InputDelay = []float64{0.012345}
	out, err := in.C2D(1, C2DOptions{})
	if err != nil {
		t.Fatalf("input delay: %v, want nil", err)
	}
	if out.StateName != nil {
		t.Errorf("input delay: state names %v, want none", out.StateName)
	}
	if bars, ok := explicitDCBars(t, base, out); !ok || !(bars <= 1) {
		t.Errorf("input delay: DC %.3g bars off (scored %t)", bars, ok)
	}
	od := base.Copy()
	od.OutputDelay = []float64{0.0234}
	want, err := od.c2dUngated(1, C2DOptions{})
	if err != nil {
		t.Fatal(err)
	}
	got, err := od.C2D(1, C2DOptions{})
	if !errors.Is(err, ErrAccuracyUnverified) || got == nil || !bitsEqualSystem(got, want) || (got.LFT != nil) != (want.LFT != nil) {
		t.Errorf("output delay: %v, want the caller's coordinates with ErrAccuracyUnverified", err)
	}
	if got != nil && len(got.StateName) == 0 {
		t.Error("output delay: state names dropped")
	}
}

// A dense result that passes in the caller's coordinates keeps them,
// bitwise, with its state names: condx/644 at dt = 0.01.
func TestC2DExplicitSchurRetryKeepsPassingCoordinates(t *testing.T) {
	sys := namedExplicitRow(t, "condx/644")
	for _, meth := range []C2DMethod{C2DMethodZOH, C2DMethodFOH} {
		want, err := sys.c2dUngated(1e-2, C2DOptions{Method: meth})
		if err != nil {
			t.Fatal(err)
		}
		got, err := sys.C2D(1e-2, C2DOptions{Method: meth})
		if err != nil || got == nil || !bitsEqualSystem(got, want) || len(got.StateName) == 0 {
			t.Errorf("condx/644 %s dt 0.01: %v; want nil in the caller's coordinates", meth, err)
		}
	}
}

// processResponseBasis takes the caller's coordinates whatever C2D
// returns: its initial-state basis is C·Φᵏ·e_j of the ungated ZOH of
// condx/644 at dt = 1, which C2D now returns in Schur coordinates.
func TestProcessResponseBasisKeepsCallerCoordinates(t *testing.T) {
	sys := explicitDCGateSystem(t, "condx/644")
	full, err := sys.c2dUngated(1, C2DOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if d, err := sys.C2D(1, C2DOptions{}); err != nil || bitsEqualSystem(d, full) {
		t.Fatalf("C2D: %v; want nil in Schur coordinates", err)
	}
	u := make([]float64, 20)
	for i := range u {
		u[i] = math.Sin(0.3 * float64(i))
	}
	_, basis, err := processResponseBasis(sys, u, 1, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	n, _, _ := sys.Dims()
	for j := range n {
		x := make([]float64, n)
		x[j] = 1
		for k := range u {
			want := 0.0
			for i := range n {
				want += sys.C.At(0, i) * x[i]
			}
			if math.Float64bits(basis[j][k]) != math.Float64bits(want) {
				t.Fatalf("basis[%d][%d] = %g, want %g (ungated ZOH)", j, k, basis[j][k], want)
			}
			next := make([]float64, n)
			for i := range n {
				v := full.B.At(i, 0) * 0
				for l := range n {
					v += full.A.At(i, l) * x[l]
				}
				next[i] = v
			}
			x = next
		}
	}
}

// D2D holds its D2C intermediate in that intermediate's coordinates: the
// ZOH of condx/1233 at dt = 0.01 resampled to dt = 0.02 by ZOH, whose
// intermediate fails the gate there while C2D of it holds it nil in Schur
// coordinates.
func TestD2DExplicitZOHIntermediateKeepsCoordinates(t *testing.T) {
	d, err := explicitDCGateSystem(t, "condx/1233").c2dUngated(0.01, C2DOptions{})
	if err != nil {
		t.Fatal(err)
	}
	cont, err := d.d2c(D2COptions{Method: C2DMethodZOH})
	if err != nil {
		t.Fatal(err)
	}
	want, err := cont.c2dUngated(0.02, C2DOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if schur, err := cont.C2D(0.02, C2DOptions{}); err != nil || bitsEqualSystem(schur, want) {
		t.Fatalf("C2D of the intermediate: %v; the row no longer tests D2D", err)
	}
	got, err := d.D2D(0.02, D2DOptions{Method: C2DMethodZOH})
	if err != nil {
		t.Fatal(err)
	}
	if !bitsEqualDense(got.A, want.A) || !bitsEqualDense(got.B, want.B) || !bitsEqualDense(got.C, want.C) || !bitsEqualDense(got.D, want.D) {
		t.Error("D2D model differs from the ungated conversion of its intermediate")
	}
}

// A hold that overflows returns ErrOverflow without a model, as before the
// retry: stfrx/201 (a pole near 123) by ZOH at dt = 10.
func TestC2DExplicitSchurRetryOverflow(t *testing.T) {
	sys := explicitDCGateSystem(t, "stfrx/201")
	for _, meth := range []C2DMethod{C2DMethodZOH, C2DMethodFOH} {
		out, err := sys.C2D(10, C2DOptions{Method: meth})
		if out != nil || !errors.Is(err, ErrOverflow) {
			t.Errorf("%s: %v (model %t), want ErrOverflow without a model", meth, err, out != nil)
		}
	}
}
