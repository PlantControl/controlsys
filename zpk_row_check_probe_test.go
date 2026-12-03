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
	cand2 := zpkRowCandidate(z, i, nil, nil, nil)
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
// outward by a decade of its distance it is judged and refutes.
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
	cand := zpkRowCandidate(axisHid88Cand(), 0, nil, nil, nil)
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
