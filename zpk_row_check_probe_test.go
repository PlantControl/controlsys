package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// zpkProbeRun is one row check of a frozen candidate with the points the
// probes were drawn from.
type zpkProbeRun struct {
	v                 zpkVerdict
	pts               []complex128
	verdicts          []zpkPointVerdict
	sampled           []complex128
	edges, grid, tops []complex128
	c                 *zpkRowCheck
	cand              *zpkCandidate
}

// refuting returns the point at which the check refuted, if any.
func (r zpkProbeRun) refuting() (complex128, bool) {
	k := slices.Index(r.verdicts, zpkPointRefuted)
	if k < 0 {
		return 0, false
	}
	return r.pts[k], true
}

// kind names the probe rule a point came from: sampled (structured or
// fill), edge, decade, top or walk.
func (r zpkProbeRun) kind(s complex128) string {
	switch {
	case slices.Contains(r.sampled, s):
		return "sampled"
	case slices.Contains(r.edges, s):
		return "edge"
	case slices.Contains(r.grid, s):
		return "decade"
	case slices.Contains(r.tops, s):
		return "top"
	}
	return "walk"
}

func zpkProbeCheck(t *testing.T, sys *System, z *ZPK, i int) zpkProbeRun {
	t.Helper()
	n, m, p := sys.Dims()
	row := sys
	if p > 1 {
		c, d := make([]float64, n), make([]float64, m)
		for l := range n {
			c[l] = sys.C.At(i, l)
		}
		for l := range m {
			d[l] = sys.D.At(i, l)
		}
		row = &System{A: sys.A, B: sys.B, C: mat.NewDense(1, n, c), D: mat.NewDense(1, m, d), Dt: sys.Dt}
	}
	ref, err := Sminreal(row)
	if err != nil {
		t.Fatal(err)
	}
	var r zpkProbeRun
	prev := zpkCheckHook
	defer func() { zpkCheckHook = prev }()
	zpkCheckHook = func(_ *System, _ *zpkCandidate, _ zpkVerdict, pts []complex128, verdicts []zpkPointVerdict) {
		r.pts, r.verdicts = slices.Clone(pts), slices.Clone(verdicts)
	}
	c, ok := newZPKRowCheck(ref)
	if !ok {
		t.Fatal("newZPKRowCheck failed")
	}
	r.c, r.cand = c, zpkRowCandidate(z, i, nil, nil, nil)
	r.v = c.check(r.cand)

	c2, _ := newZPKRowCheck(ref)
	cand2 := c2.normalised(zpkRowCandidate(z, i, nil, nil, nil))
	_, structured, sampled, _ := c2.checkPoints(cand2)
	r.sampled = sampled
	if c2.ensureBeta() {
		for _, e := range c2.zpkZoneEdges(cand2, structured) {
			r.edges = append(r.edges, e.s)
		}
		resolved := true
		for _, x := range c2.mp.resolved {
			resolved = resolved && x
		}
		r.grid = decadeAxisProbes(c2.evals, resolved, c2.discrete)
		if !c2.discrete && len(r.grid) > 0 {
			top := 0.0
			for _, e := range c2.evals {
				top = math.Max(top, cmplx.Abs(e))
			}
			for j := range cand2.poles {
				for _, x := range append(slices.Clone(cand2.zeros[j]), cand2.poles[j]...) {
					top = math.Max(top, cmplx.Abs(x))
				}
			}
			for w := imag(r.grid[len(r.grid)-1]); w <= top; {
				w *= 10
				r.tops = append(r.tops, complex(0, w))
			}
		}
	}
	return r
}

// The candidate ZPKModel returned with nil for nse-rot/489 (EQ4BCD) keeps
// one pole and one zero of two: the slow pole is unresolved from zero, its
// foot is dropped, and the row check judged only two points near 8e14,
// while the deviation is about 9 times the data rounding flat from 1e2 to
// 1e5 rad/s. A decade probe refutes it, and ZPKModel no longer returns it
// with nil.
func TestZPKRowCheckProbeDecadeRefutesDroppedSlowPair(t *testing.T) {
	sys := nseRot489Row()
	r := zpkProbeCheck(t, sys, nseRot489Cand(), 0)
	s, ok := r.refuting()
	if r.v != zpkRefuted || !ok {
		t.Fatalf("verdict %v, want refuted", r.v)
	}
	if k := r.kind(s); k != "decade" {
		t.Errorf("refuted at %v by a %s point, want a decade probe", s, k)
	}
	if _, err := sys.ZPKModel(nil); !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("ZPKModel err %v, want ErrAccuracyUnverified", err)
	}
}

// fz/8551 and fz/2575 (EQ4BCD): candidates with a pole misplaced beside a
// dropped or capped zone verified at every sampled point and are refuted
// at the first axis point outside the zone.
func TestZPKRowCheckProbeEdgeRefutesMisplacedPole(t *testing.T) {
	for _, tc := range []struct {
		name string
		sys  *System
		z    *ZPK
	}{
		{"fz/8551", fz8551Row(), fz8551Cand()},
		{"fz/2575", fz2575Row(), fz2575Cand()},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := zpkProbeCheck(t, tc.sys, tc.z, 0)
			s, ok := r.refuting()
			if r.v != zpkRefuted || !ok {
				t.Fatalf("verdict %v, want refuted", r.v)
			}
			if k := r.kind(s); k != "edge" {
				t.Errorf("refuted at %v by a %s point, want an edge probe", s, k)
			}
		})
	}
}

// axis-kept/188-unobs (EQ4BCD): the edge probe beside the axis eigenvalue
// at z = 1 is too close for double or double-double to bound; moved
// outward by half-decades of its distance it is judged and refutes.
func TestZPKRowCheckProbeWalkRefutes(t *testing.T) {
	r := zpkProbeCheck(t, axisKept188Row(), axisKept188Cand(), 0)
	s, ok := r.refuting()
	if r.v != zpkRefuted || !ok {
		t.Fatalf("verdict %v, want refuted", r.v)
	}
	if k := r.kind(s); k != "walk" {
		t.Errorf("refuted at %v by a %s point, want a walked edge probe", s, k)
	}
}

// fz/2266 on amd64 (EQ4BCD): output 0's candidate is over the bar only
// above every pole and zero, where the relative deviation is constant; the
// decade grid continued above them refutes it.
func TestZPKRowCheckProbeTopRefutes(t *testing.T) {
	r := zpkProbeCheck(t, fz2266Amd64Row(), fz2266Amd64Cand(), 0)
	s, ok := r.refuting()
	if r.v != zpkRefuted || !ok {
		t.Fatalf("verdict %v, want refuted", r.v)
	}
	if k := r.kind(s); k != "top" {
		t.Errorf("refuted at %v by a %s point, want the top probe", s, k)
	}
}

// axis-hid/88-unc (EQ4BCD): the refuting probe is undetermined in double
// (η ≥ 1) and refutes in double-double with that tier's data bound.
func TestZPKRowCheckProbeDoubleDoubleDataRefutes(t *testing.T) {
	r := zpkProbeCheck(t, axisHid88Row(), axisHid88Cand(), 0)
	s, ok := r.refuting()
	if r.v != zpkRefuted || !ok {
		t.Fatalf("verdict %v, want refuted", r.v)
	}
	c, _ := newZPKRowCheck(r.c.ref)
	cand := r.c.normalised(zpkRowCandidate(axisHid88Cand(), 0, nil, nil, nil))
	if vs, _ := c.judge(cand, []complex128{s}, false, true); vs[0] == zpkPointRefuted {
		t.Errorf("double refutes at %v, want only double-double", s)
	}
}

// axis-hid/52-unc (EQ4BCD): beside the hidden axis mode the stored model's
// response has a rounding-sized residue the candidate lacks. The probes
// there are left open by the data bound: they neither refute nor block,
// and the candidate stays verified, as ZPKModel's nil value.
func TestZPKRowCheckProbeRefuteOnly(t *testing.T) {
	sys := axisHid52Row()
	r := zpkProbeCheck(t, sys, axisHid52Cand(), 0)
	if r.v != zpkVerified {
		t.Fatalf("verdict %v, want verified", r.v)
	}
	open := 0
	for k, s := range r.pts {
		if r.kind(s) != "sampled" && (r.verdicts[k] == zpkPointOpen || r.verdicts[k] == zpkPointUndetermined) {
			open++
		}
	}
	if open == 0 {
		t.Error("no open or undetermined probe")
	}
	if _, err := sys.ZPKModel(nil); err != nil {
		t.Errorf("ZPKModel err %v, want nil", err)
	}
}

// fz/1617 (EQ4BCD): over the census bar only inside its shared-pole
// windows; no probe is placed there and the candidate stays verified.
func TestZPKRowCheckProbeKeepsWindowedRow(t *testing.T) {
	for i := range 3 {
		if r := zpkProbeCheck(t, fz1617Row(), fz1617Cand(), i); r.v != zpkVerified {
			t.Errorf("row %d: verdict %v, want verified", i, r.v)
		}
	}
}

// fz/169 (EQ4BCD): output 0's candidate is over the bar only from 2.4 to
// 3.2 times its window edge's distance to z = 1, narrower than a decade;
// the half-decade walk's first point, 3.16 times, refutes it.
func TestZPKRowCheckProbeWalkRefutesBesideWindow(t *testing.T) {
	r := zpkProbeCheck(t, fz169Row(), fz169Cand(), 0)
	s, ok := r.refuting()
	if r.v != zpkRefuted || !ok {
		t.Fatalf("verdict %v, want refuted", r.v)
	}
	if k := r.kind(s); k != "walk" {
		t.Errorf("refuted at %v by a %s point, want a walked edge probe", s, k)
	}
}

// axis-kept/197-unobs (EQ4BCD): beside z = −1 the edge of the drop disk is
// left open and the candidate is over the bar further out; the walk
// refutes it there in double-double, double alone being undetermined.
func TestZPKRowCheckProbeWalkRefutesBesideDropDisk(t *testing.T) {
	r := zpkProbeCheck(t, axisKept197Row(), axisKept197Cand(), 0)
	s, ok := r.refuting()
	if r.v != zpkRefuted || !ok {
		t.Fatalf("verdict %v, want refuted", r.v)
	}
	if k := r.kind(s); k != "walk" || real(s) > -0.5 {
		t.Errorf("refuted at %v by a %s point, want a walked edge probe beside −1", s, k)
	}
	c, _ := newZPKRowCheck(r.c.ref)
	cand := r.c.normalised(zpkRowCandidate(axisKept197Cand(), 0, nil, nil, nil))
	if vs, _ := c.judge(cand, []complex128{s}, false, true); vs[0] == zpkPointRefuted {
		t.Errorf("double refutes at %v, want only double-double", s)
	}
}

// axis-hid/100-unc on amd64 (EQ4BCD): the first walk point beyond the
// edge at z = 1 is undetermined in double and refuted in double-double.
func TestZPKRowCheckProbeWalkDoubleDoubleRefutes(t *testing.T) {
	r := zpkProbeCheck(t, axisHid100Amd64Row(), axisHid100Amd64Cand(), 0)
	s, ok := r.refuting()
	if r.v != zpkRefuted || !ok {
		t.Fatalf("verdict %v, want refuted", r.v)
	}
	if k := r.kind(s); k != "walk" {
		t.Errorf("refuted at %v by a %s point, want a walked edge probe", s, k)
	}
	c, _ := newZPKRowCheck(r.c.ref)
	cand := r.c.normalised(zpkRowCandidate(axisHid100Amd64Cand(), 0, nil, nil, nil))
	if vs, _ := c.judge(cand, []complex128{s}, false, true); vs[0] == zpkPointRefuted {
		t.Errorf("double refutes at %v, want only double-double", s)
	}
}

// axis-hid/100-unc on arm64 (EQ4BCD): the walk from the edge at z = 1
// passes points both tiers leave open and ends at the first one a tier
// verifies; the candidate stays verified.
func TestZPKRowCheckProbeWalkEndsVerified(t *testing.T) {
	r := zpkProbeCheck(t, axisHid100Row(), axisHid100Cand(), 0)
	if r.v != zpkVerified {
		t.Fatalf("verdict %v, want verified", r.v)
	}
	var walk []zpkPointVerdict
	for k, s := range r.pts {
		if r.kind(s) == "walk" {
			walk = append(walk, r.verdicts[k])
		}
	}
	if len(walk) < 2 {
		t.Fatalf("%d walk points, want an open one before the last", len(walk))
	}
	for k, v := range walk {
		if last := k == len(walk)-1; last != (v == zpkPointVerified) {
			t.Errorf("walk point %d of %d: verdict %v", k, len(walk), v)
		}
	}
}

// ddEtaD is η_d = ε·‖|M⁻¹||A|‖_∞ of the stored A, M = sI − A, though
// formed from the balanced inverse: on a non-symmetric A scaled by powers
// of two over many decades it matches the exact stored-frame value.
func TestZPKRowCheckStoredEtaBalanced(t *testing.T) {
	a0 := []float64{
		-1.5, 2, 0.25, -3,
		0.5, -2.25, 1, 0.75,
		-4, 1.25, -0.5, 2,
		0.125, -1, 3, -6,
	}
	dExp := []int{0, 24, -40, 60}
	const n = 4
	a := mat.NewDense(n, n, nil)
	b := mat.NewDense(n, 1, nil)
	c := mat.NewDense(1, n, nil)
	for i := range n {
		for j := range n {
			a.Set(i, j, math.Ldexp(a0[i*n+j], dExp[i]-dExp[j]))
		}
		b.Set(i, 0, math.Ldexp(float64(i+1), dExp[i]))
		c.Set(0, i, math.Ldexp(float64(n-i), -dExp[i]))
	}
	ref := &System{A: a, B: b, C: c, D: mat.NewDense(1, 1, nil)}
	chk, ok := newZPKRowCheck(ref)
	if !ok {
		t.Fatal("no row check")
	}
	if !slices.ContainsFunc(chk.dinv, func(x float64) bool { return x != 1 }) {
		t.Fatal("balancing left D = I; test needs a scaled frame")
	}
	inv := &System{A: a, E: eyeDense(n), B: eyeDense(n), C: mat.NewDense(1, n, nil), D: mat.NewDense(1, n, nil)}
	for _, s := range []complex128{0, 0.3i, 2.5i, 40i, complex(0, 1e3)} {
		if _, _, ok := zpkDDResponseWork(&chk.br, s, &chk.ddw); !ok {
			t.Fatalf("s=%v: double-double solve failed", s)
		}
		got := chk.ddEtaD()
		ur, ui := exactPencilAt(inv, s)
		if ur == nil {
			t.Fatalf("s=%v: singular", s)
		}
		want := 0.0
		for i := range n {
			x := 0.0
			for l := range n {
				re, _ := ur[i][l].Float64()
				im, _ := ui[i][l].Float64()
				w := 0.0
				for q := range n {
					w += math.Abs(a.At(l, q))
				}
				x += math.Hypot(re, im) * w
			}
			want = math.Max(want, x)
		}
		want *= eps()
		if math.Abs(got-want) > 1e-12*want {
			t.Errorf("s=%v: η_d %g, want %g", s, got, want)
		}
	}
}

// fz/235 ovf row 1 (EQ4BCD R3.7): at the edge probe the stored response
// is near 1e301, so ε/(1−η) applied after the sum left the double-double
// data bound +Inf, unset, and the probe open. Scaled inside the sum the
// bound is finite and double-double refutes.
func TestZPKRowCheckDoubleDoubleDataNoOverflow(t *testing.T) {
	sys, z := fz235OvfRow(), fz235OvfCand()
	r := zpkProbeCheck(t, sys, z, 1)
	if r.v != zpkRefuted {
		t.Errorf("verdict %v, want refuted", r.v)
	}
	s := complex(0, 0x1.2008a9770df56p-12)
	c, _ := newZPKRowCheck(r.c.ref)
	cand := r.c.normalised(zpkRowCandidate(z, 1, nil, nil, nil))
	v, ok := c.ddPoint(cand, s, false, true)
	if !ok || v != zpkPointRefuted {
		t.Errorf("double-double at %v: %v ok=%v, want refuted", s, v, ok)
	}
	for j, e := range c.ddMemo[zpkPointKey(s)].e {
		if !e.hasData || !isFinite(e.data) {
			t.Errorf("entry %d: data %g set %v, want finite", j, e.data, e.hasData)
		}
	}
}
