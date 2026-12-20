package controlsys

import (
	"errors"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// The boundary pole of nse-rot/1589 edge (ONK6ZI) is computed as exactly 0
// on arm64, so the base indent is 1e-4, but its rounding is about 1 and the
// stored pole is +0.084: the narrow contour encloses it, and main counted
// RHPZerosCL 1 against the exact 2 (closed-loop poles 6.0 and 3.9e14).
func TestNyquistWidenedIndentRoundedBoundaryPole(t *testing.T) {
	sys, err := New(
		mat.NewDense(2, 2, []float64{-0x1.976849e603b0dp+46, -0x1.3c10d2cf7112ep+48, -0x1.3c10d2cf711p+48, -0x1.ea67f800cd8e4p+49}),
		mat.NewDense(2, 1, []float64{-0x1.a7ffdf8db0962p+617, -0x1.48f0170646563p+619}),
		mat.NewDense(1, 2, []float64{0x1.54b4ad82bf388p+443, 0x1.54a1dfcabd864p+443}),
		mat.NewDense(1, 1, []float64{0x1.9bee0fa896248p+1012}), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if err != nil {
		t.Fatalf("Nyquist: %v", err)
	}
	if res.RHPPoles != 0 || res.RHPZerosCL != 2 {
		t.Fatalf("RHPPoles=%d RHPZerosCL=%d, want 0 and 2", res.RHPPoles, res.RHPZerosCL)
	}
}

// axis-kept/128-unobs time (ONK6ZI, amd64 draw): A scaled to 2^448, a
// boundary pole computed as 0 whose rounding is 7.8e120 while the stored
// pole is +8.7e118. Main counted RHPZerosCL 0 on amd64; the exact closed
// loop has one unstable pole.
func TestNyquistWidenedIndentTimeScaled(t *testing.T) {
	a := mat.NewDense(5, 5, []float64{-0x1.d4bdc7e14c849p+448, -0x1.4a95c20c4823dp+446, 0x1.3e5bbb8fd8cbcp+445, 0x1.d5544daf4291ap+447, -0x1.04520475041aep+445, -0x1.0eecbf873e886p+448, -0x1.08d23d3932f2ap+449, -0x1.9739cd395d864p+447, 0x1.49fd069deeef3p+447, 0x1.fb1972a29d1ep+445, -0x1.892248464863p+447, -0x1.01d290aef15a1p+447, -0x1.076e96b46731ep+448, -0x1.7057a6054938ap+447, -0x1.894252220b5e2p+445, 0x1.1b5d54f89a64p+443, 0x1.c63757154a1b6p+446, -0x1.2d3f42ea5e493p+448, -0x1.f932785fc3728p+448, 0x1.c2ce24a1aeaeap+446, -0x1.d03aa1e60e112p+447, -0x1.407eb6b5b0af8p+445, -0x1.af4846db365d6p+446, 0x1.970389b432f86p+445, -0x1.5e38102553acbp+448})
	b := mat.NewDense(5, 1, []float64{0x1.71aff6458b392p+534, 0x1.c37d15653a00fp+531, -0x1.00bd854c56884p+534, -0x1.53a60d3f33bb1p+534, 0x1.03711423f203ap+534})
	c := mat.NewDense(1, 5, []float64{-0x1.37e2b647bfed7p-78, -0x1.f73dec446e5a8p-77, 0x1.03e771fe1e93fp-76, 0x1.4caafbaeeba8cp-79, 0x1.7fcf1a5d2b843p-77})
	sys, err := New(a, b, c, mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if err != nil {
		t.Fatalf("Nyquist: %v", err)
	}
	if res.RHPPoles != 0 || res.RHPZerosCL != 1 {
		t.Fatalf("RHPPoles=%d RHPZerosCL=%d, want 0 and 1", res.RHPPoles, res.RHPZerosCL)
	}
}

// widenedIndentLoop returns a loop with open-loop poles ol (upper
// triangular A, B all ones) and closed-loop poles cl (C placed by
// interpolating det(sI−A)·(1 + C(sI−A)⁻¹B)), and the boundary Nyquist
// would build were ol[0] computed as 0 with rounding 1: base indent 1e-4,
// widened 2 (short of ol[1]/4).
func widenedIndentLoop(t *testing.T, ol, cl []float64) (*System, []complex128, nyquistBoundary) {
	t.Helper()
	n := len(ol)
	a := mat.NewDense(n, n, nil)
	for i := range n {
		a.Set(i, i, ol[i])
		for j := i + 1; j < n; j++ {
			a.Set(i, j, float64(1+i+2*j))
		}
	}
	b := mat.NewDense(n, 1, nil)
	for i := range n {
		b.Set(i, 0, 1)
	}
	m := mat.NewDense(n, n, nil)
	rhs := mat.NewVecDense(n, nil)
	for k := range n {
		s := float64(k + 1)
		si := mat.NewDense(n, n, nil)
		for i := range n {
			si.Set(i, i, s)
		}
		si.Sub(si, a)
		det := mat.Det(si)
		var x mat.VecDense
		if err := x.SolveVec(si, b.ColView(0)); err != nil {
			t.Fatal(err)
		}
		for j := range n {
			m.Set(k, j, det*x.AtVec(j))
		}
		want := 1.0
		for _, z := range cl {
			want *= s - z
		}
		rhs.SetVec(k, want-det)
	}
	var c mat.VecDense
	if err := c.SolveVec(m, rhs); err != nil {
		t.Fatal(err)
	}
	sys, err := New(a, b, mat.NewDense(1, n, c.RawVector().Data), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	poles := make([]complex128, n)
	bd := nyquistBoundary{
		continuous: true,
		clusters:   []boundaryCluster{{w0: 0}},
		cluster:    make([]int, n),
		errs:       make([]float64, n),
		errCap:     1e3,
	}
	for i := range n {
		bd.cluster[i], bd.errs[i] = -1, 1e-14
		if i > 0 {
			poles[i] = complex(ol[i], 0)
		}
	}
	bd.cluster[0], bd.errs[0] = 0, 1
	if r, r0 := bd.indentRadius(0, poles); r0 != nyquistIndentBase || !bd.widens(poles) {
		t.Fatalf("ring [%g, %g] does not widen", r0, r)
	}
	return sys, poles, bd
}

func checkNyquistCount(t *testing.T, ol, cl []float64, want int, wantGrown, wantUnverified bool) {
	t.Helper()
	sys, poles, bd := widenedIndentLoop(t, ol, cl)
	enc, enclosed, final, unverified, err := nyquistCount(sys, poles, bd, 0)
	if err != nil {
		t.Fatalf("nyquistCount: %v", err)
	}
	if enc+enclosed != want || final.grow != wantGrown || errors.Is(unverified, ErrAccuracyUnverified) != wantUnverified {
		t.Fatalf("count %d (widened contour %v), unverified %v; want %d (widened %v, unverified %v)", enc+enclosed, final.grow, unverified, want, wantGrown, wantUnverified)
	}
}

// The open-loop pole 0.5, computed as 0 with rounding 1, lies in the
// widened ring [1e-4, 2]: the base contour encloses it and undercounts the
// closed-loop pole 5; no closed-loop pole lies in the ring, so the widened
// count stands.
func TestNyquistCountWidenedWalkDiffers(t *testing.T) {
	checkNyquistCount(t, []float64{0.5, -10}, []float64{5, -20}, 1, true, false)
}

// A stable closed-loop pole at -1 in the ring is on neither contour's side
// and does not decide the count.
func TestNyquistCountWidenedWalkStableClosedLoopInRing(t *testing.T) {
	checkNyquistCount(t, []float64{0.5, -10}, []float64{5, -1}, 1, true, false)
}

// The open-loop pole is at 0 as computed, and the widened ring hides the
// closed-loop pole 1.5 the base contour counts: the base count stands.
func TestNyquistCountWidenedWalkBaseConfirmed(t *testing.T) {
	checkNyquistCount(t, []float64{0, -10}, []float64{1.5, -20}, 1, false, false)
}

// The ring holds both the open-loop pole 0.5 and the closed-loop pole 1.5:
// both contours count 1 (the base one encloses the open-loop pole, the
// widened one hides the closed-loop pole). Adding the hidden pole back gives
// the closed-loop count 2, which neither walk corroborates: flagged.
func TestNyquistCountWidenedWalkAddsHiddenClosedLoop(t *testing.T) {
	checkNyquistCount(t, []float64{0.5, -10, -30}, []float64{1.5, 5, -20}, 2, false, true)
}

// A defective closed-loop pole at 2 lies on the widened arc. Its rounding
// disk, with the rounding of forming the closed loop, reaches the base
// indentation across the axis (K5S6VG), so the count is flagged: the exact 2
// where the widened walk resolves the pole, the base count 1 where it is
// singular (Rosetta).
func TestNyquistCountWidenedWalkFails(t *testing.T) {
	sys, poles, bd := widenedIndentLoop(t, []float64{0.5, -10, -30}, []float64{2, 2, -20})
	enc, enclosed, _, unverified, err := nyquistCount(sys, poles, bd, 0)
	if err != nil || !errors.Is(unverified, ErrAccuracyUnverified) || enc+enclosed < 1 || enc+enclosed > 2 {
		t.Fatalf("count %d, unverified %v, err %v; want 1 or 2 flagged", enc+enclosed, unverified, err)
	}
}

// A defective closed-loop pole at -2 on the edge of the ring [1e-4, 2]
// within its rounding (split about 1e-8, first-order bound about 1e-7) is
// stable: neither contour counts it, and the widened count stands.
func TestNyquistCountWidenedWalkStableClosedLoopOnRingEdge(t *testing.T) {
	checkNyquistCount(t, []float64{0.5, -10, -30}, []float64{5, -2, -2}, 1, true, false)
}

// The widened radius 2 would cut the rounding disk of the closed-loop pole
// 2.5 in half were its rounding 1; it is moved past the disk, short of the
// open-loop pole -20.
func TestNyquistClearClosedLoopMovesRadius(t *testing.T) {
	poles := []complex128{0, -20}
	bd := nyquistBoundary{
		continuous: true,
		clusters:   []boundaryCluster{{w0: 0}},
		cluster:    []int{0, -1},
		errs:       []float64{1, 1e-14},
		errCap:     1e3,
		grow:       true,
	}
	bd.clearClosedLoop(closedLoopEigenvalues{vals: []complex128{2.5, -30}, errs: []float64{1, 1}, scale: 1, ok: true}, poles)
	if r, _ := bd.indentRadius(0, poles); !(r > 3.5 && r < 3.5000001) {
		t.Fatalf("widened radius %g, want just past 3.5", r)
	}
	cr := bd.closedLoopRing(closedLoopEigenvalues{vals: []complex128{2.5, -30}, errs: []float64{1, 1}, scale: 1, ok: true}, poles)
	if cr.outerAmb || cr.lo != 1 || cr.hi != 1 {
		t.Fatalf("closedLoopRing %+v, want the pole 2.5 counted in the ring", cr)
	}
	// With the open-loop pole at -14 the disk cannot be passed short of
	// 14/4: the radius stays at 2.
	poles[1] = -14
	bd.clearClosedLoop(closedLoopEigenvalues{vals: []complex128{2.5, -30}, errs: []float64{1, 1}, scale: 1, ok: true}, poles)
	if r, _ := bd.indentRadius(0, poles); r != 2 {
		t.Fatalf("widened radius %g, want 2 where the disk cannot be passed", r)
	}
}

// A defective closed-loop pole at 2 (rotated Jordan block [[1.52, 0.36],
// [-0.64, 2.48]]) splits by about 1e-8 with a first-order rounding of about
// 1e-7, on the edge of the ring [1e-4, 2]: within its rounding of the ring
// edge but not inside the ring by more.
func TestNyquistClosedLoopRingEdge(t *testing.T) {
	sys, err := New(
		mat.NewDense(2, 2, []float64{1.52, 0.36, -0.64, 2.48}),
		mat.NewDense(2, 1, nil),
		mat.NewDense(1, 2, nil),
		mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	poles := []complex128{0, -10}
	bd := nyquistBoundary{
		continuous: true,
		clusters:   []boundaryCluster{{w0: 0}},
		cluster:    []int{0, -1},
		errs:       []float64{1, 1e-14},
		errCap:     1e3,
		grow:       true,
	}
	if r, r0 := bd.indentRadius(0, poles); r != 2 || r0 != nyquistIndentBase {
		t.Fatalf("ring [%g, %g], want [1e-4, 2]", r0, r)
	}
	if cr := bd.closedLoopRing(newClosedLoopEigenvalues(sys), poles); cr.failed || cr.inside || !cr.outerAmb || cr.lo != 0 {
		t.Fatalf("closedLoopRing %+v, want an outer-edge pole only", cr)
	}
	if bd.closedLoopInGrownIndent(newClosedLoopEigenvalues(sys), poles) {
		t.Fatal("closed-loop pole within its rounding of the ring edge reported inside the ring")
	}
}

// nse-rot/783 (ONK6ZI census, arm64 draw): the boundary pole -0.32 has
// rounding 2.6, so the indentation widens to 5.1, cutting the rounding disk
// (1.8) of the closed-loop pole 4.6. The radius moves past the disk, the
// widened contour leaves the pole out and it is added back: RHPZerosCL is
// the exact 1. With the rounding of forming A − BC/(1+D) (B ≈ 2^48) the
// disk reaches the base indentation and the walk is flagged. The exact
// closed-loop polynomial has its only positive root between 4 and 5.
func TestNyquistWidenedIndentClearsClosedLoopDisk(t *testing.T) {
	sys, err := New(
		mat.NewDense(2, 2, []float64{-0x1.43240f7191437p+51, 0x1.26dee34f5ea87p+48, 0x1.26dee34f5ea8ap+48, -0x1.0d12dd588e429p+45}),
		mat.NewDense(2, 1, []float64{-0x1.b7c216d572c07p+48, 0x1.91491dbc8bc5fp+45}),
		mat.NewDense(1, 2, []float64{-0x1.20850c7f9c06dp-01, -0x1.5306ac288db47p-01}),
		mat.NewDense(1, 1, []float64{-0x1.3e0948fc3df9ep+00}), 0)
	if err != nil {
		t.Fatal(err)
	}
	checkNyquistRawIndent(t, sys, 0)
	res, err := sys.Nyquist(nil, 0)
	if err != nil || res == nil || res.RHPPoles != 0 || res.RHPZerosCL != 1 || res.Encirclements != 1 {
		t.Fatalf("want P=0, Z=1 and no warning, got %+v, %v", res, err)
	}
}

func TestNyquistWidenedVerdict(t *testing.T) {
	for _, c := range []struct {
		name    string
		zb, zg  int
		cr      closedLoopRing
		pick    int
		flagged bool
	}{
		{"agree", 1, 1, closedLoopRing{}, keepBase, false},
		{"agree with edge pole", 1, 1, closedLoopRing{outerAmb: true}, keepBase, false},
		{"agree but hidden pole", 1, 1, closedLoopRing{lo: 1, hi: 1}, addBack, true},
		{"agree hidden pole on edge", 1, 1, closedLoopRing{lo: 1, hi: 1, outerAmb: true}, keepBase, true},
		{"differ with edge pole", 0, 1, closedLoopRing{outerAmb: true}, takeWidened, true},
		{"differ, eigenvalues failed", 0, 1, closedLoopRing{failed: true}, takeWidened, true},
		{"hidden pole explains base", 2, 1, closedLoopRing{lo: 1, hi: 1}, keepBase, false},
		{"ambiguous pole explains base", 2, 1, closedLoopRing{lo: 0, hi: 1}, keepBase, false},
		{"open-loop pole in ring", 0, 1, closedLoopRing{}, takeWidened, false},
		{"both in ring", 1, 1, closedLoopRing{lo: 1, hi: 2}, addBack, true},
		{"base above range", 3, 1, closedLoopRing{lo: 0, hi: 1}, takeWidened, true},
		{"base below added back", 0, 1, closedLoopRing{lo: 1, hi: 1}, addBack, true},
	} {
		if pick, flagged := widenedVerdict(c.zb, c.zg, c.cr); pick != c.pick || flagged != c.flagged {
			t.Errorf("%s: widenedVerdict = %d, %v; want %d, %v", c.name, pick, flagged, c.pick, c.flagged)
		}
	}
}

// A closed-loop pole in the ring within its rounding of the stability
// boundary may count either way (hi only); one on the stable side not at all.
func TestNyquistClosedLoopRingSides(t *testing.T) {
	poles := []complex128{0, -20}
	bd := nyquistBoundary{
		continuous: true,
		clusters:   []boundaryCluster{{w0: 0}},
		cluster:    []int{0, -1},
		errs:       []float64{1, 1e-14},
		errCap:     1e3,
		grow:       true,
	}
	cl := closedLoopEigenvalues{vals: []complex128{1.2, complex(1e-3, 1), complex(1e-3, -1), -1.5}, errs: []float64{0.01, 0.01, 0.01, 0.01}, scale: 1, ok: true}
	if cr := bd.closedLoopRing(cl, poles); cr.lo != 1 || cr.hi != 3 || cr.outerAmb || !cr.inside {
		t.Fatalf("closedLoopRing %+v, want lo 1, hi 3", cr)
	}
	// Discrete, ring [1e-4, 0.2] around z = 1: |z| > 1 is the unstable side.
	dbd := nyquistBoundary{
		dt:       0.1,
		clusters: []boundaryCluster{{w0: 0}},
		cluster:  []int{0, -1},
		errs:     []float64{0.1, 1e-14},
		errCap:   1e3,
		grow:     true,
	}
	dpoles := []complex128{1, -0.5}
	dcl := closedLoopEigenvalues{vals: []complex128{1.15, 0.9, 1.0005, 0.3}, errs: []float64{0.001, 0.001, 0.001, 0.001}, scale: 1, ok: true}
	if cr := dbd.closedLoopRing(dcl, dpoles); cr.lo != 1 || cr.hi != 2 || cr.outerAmb {
		t.Fatalf("discrete closedLoopRing %+v, want lo 1 (1.15), hi 2 (1.0005)", cr)
	}
	dbd.clearClosedLoop(closedLoopEigenvalues{vals: []complex128{1.2, 0.795}, errs: []float64{0.01, 0.01}, scale: 1, ok: true}, dpoles)
	if r, _ := dbd.indentRadius(0, dpoles); !(r > 0.21 && r < 0.2101) {
		t.Fatalf("discrete widened radius %g, want just past the disk of 1.2 (0.21); 0.795 is stable", r)
	}
}

// planted/121 ovf (ONK6ZI census, arm64 draw): the contours disagree and a
// closed-loop pole stays within its rounding of the widened ring's outer
// edge, which the open-loop pole beside it keeps from moving past: the count
// comes with ErrAccuracyUnverified.
func TestNyquistWidenedIndentEdgePoleUnverified(t *testing.T) {
	a := mat.NewDense(5, 5, []float64{-0x1.930276930089cp+49, 0, 0, 0, 0, -0x1.28018ea1b1647p+05, -0x1.8bbfa03abb3dp-01, -0x1.4bba28e4b40dp+04, 0x1.ebb305d1d8bf4p-02, 0x1.39c29c4896fbep-02, 0x1.a3b313cd8000cp-02, 0, -0x1.9569521364aeep+00, -0x1.afc172e12f55p-10, 0x1.d64420526f974p-08, 0x1.1fd5023feec8p+04, 0, 0, -0x1.3752b9cbee58bp+00, 0, 0x1.34395a3b483f1p+04, 0, 0, -0x1.834c9bfa39e54p-02, -0x1.f6d322ba1e74bp+00})
	b := mat.NewDense(5, 1, []float64{0x1.0b2e5fda5e95p+379, 0x1.073e9b4e86472p+332, 0x1.c76d49f74ef28p+328, -0x1.acc6f03c7760ep+335, 0x1.2e28bc4197c1ap+334})
	c := mat.NewDense(1, 5, []float64{-0x1.08c7707cfca28p+651, 0, 0x1.2b7f375a6ebc1p+651, -0x1.2868ce3ed811ep+648, 0x1.2741f9b43380bp+647})
	sys, err := New(a, b, c, mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if !errors.Is(err, ErrAccuracyUnverified) || res == nil || res.RHPZerosCL != 2 {
		t.Fatalf("Nyquist: got %v, %v, want 2 closed-loop poles with ErrAccuracyUnverified", res, err)
	}
}
