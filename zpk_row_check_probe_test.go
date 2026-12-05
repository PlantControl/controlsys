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
// at z = 1 is too close for double to bound. With η_d in the stored frame
// double-double could not bound it either and the walk refuted further
// out; with η_d in the balanced frame (R3.9) double-double refutes at the
// edge itself.
func TestZPKRowCheckProbeEdgeRefutesBalancedEta(t *testing.T) {
	r := zpkProbeCheck(t, axisKept188Row(), axisKept188Cand(), 0)
	s, ok := r.refuting()
	if r.v != zpkRefuted || !ok {
		t.Fatalf("verdict %v, want refuted", r.v)
	}
	if k := r.kind(s); k != "edge" {
		t.Errorf("refuted at %v by a %s point, want the edge probe", s, k)
	}
	if vs, _ := r.c.judge(r.c.normalised(zpkRowCandidate(axisKept188Cand(), 0, nil, nil, nil)), []complex128{s}, false, true); vs[0] == zpkPointRefuted {
		t.Errorf("double refutes at %v, want only double-double", s)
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

// ddEtaD is η_d = ε·‖|M̂⁻¹||Â|‖_∞ in the balanced frame of the solve
// (R3.9): on a non-symmetric A scaled by powers of two over many decades it
// matches the exact balanced-frame value, not the stored-frame one.
func TestZPKRowCheckBalancedEta(t *testing.T) {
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
	ab := mat.NewDense(n, n, slices.Clone(chk.br.a))
	inv := &System{A: ab, E: eyeDense(n), B: eyeDense(n), C: mat.NewDense(1, n, nil), D: mat.NewDense(1, n, nil)}
	stored := &System{A: a, E: eyeDense(n), B: eyeDense(n), C: mat.NewDense(1, n, nil), D: mat.NewDense(1, n, nil)}
	for _, s := range []complex128{0, 0.3i, 2.5i, 40i, complex(0, 1e3)} {
		if _, _, ok := zpkDDResponseWork(&chk.br, s, &chk.ddw); !ok {
			t.Fatalf("s=%v: double-double solve failed", s)
		}
		got := chk.ddEtaD()
		eta := func(sys *System) float64 {
			ur, ui := exactPencilAt(sys, s)
			if ur == nil {
				t.Fatalf("s=%v: singular", s)
			}
			e := 0.0
			for i := range n {
				x := 0.0
				for l := range n {
					re, _ := ur[i][l].Float64()
					im, _ := ui[i][l].Float64()
					w := 0.0
					for q := range n {
						w += math.Abs(sys.A.At(l, q))
					}
					x += math.Hypot(re, im) * w
				}
				e = math.Max(e, x)
			}
			return eps() * e
		}
		want, st := eta(inv), eta(stored)
		if math.Abs(got-want) > 1e-12*want {
			t.Errorf("s=%v: η_d %g, want balanced-frame %g (stored frame %g)", s, got, want, st)
		}
		if math.Abs(st-want) <= 1e-6*want {
			t.Errorf("s=%v: stored and balanced η_d agree (%g); test needs frames that differ", s, st)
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

// fz18211GradRow is census row fz/18211 with its grad variant's state
// grading 2^r, B·2^−2, C·2^92; fz18211GradCand is the value C (d1bc5d06)
// returned for it on amd64, nil though row 2 is 1.034× over the bar
// (VYL6H5 Stop 2).
func fz18211GradRow() *System {
	a := mat.NewDense(6, 6, []float64{-0x1.53ad001b45defp-05, -0x1.22127425d3d15p-496, -0x1.1801387fc34a4p-265, -0x1.12a44679289d3p-508, -0x1.22c0e953f2e7fp-637, 0x1.b8641995a5fafp-671, 0x1.40b0fe7d51a15p+487, -0x1.25aab50ad6e42p-04, 0x1.131410e1c408p+230, 0x1.70facade11aa6p-18, 0x1.fd7d3f53a8d72p-147, -0x1.051ae52387eb8p-181, -0x1.daa7f91137bdp+253, -0x1.3b93351b0fcd2p-239, -0x1.25fd572e9f701p-05, -0x1.7e9cabe2deb84p-251, -0x1.429b16a915389p-379, -0x1.a64dc8366993p-417, -0x1.245c35d6cb946p+492, 0x1.fa1bf86ae272p-02, 0x1.2b1c9f791dd65p+234, 0x1.2f8a94097220ep-07, 0x1.45a510a84303cp-139, -0x1.3c979a4646369p-168, -0x1.70aa7340a648ep+617, 0x1.3f19ff6556776p+124, 0x1.792df9eb7b507p+359, 0x1.7de21b2a5740ap+118, 0x1.99c179d891b2p-14, -0x1.8e8b58d0c0154p-43, 0x1.0b6d504df42c8p+655, -0x1.cef2707588df9p+161, -0x1.119a52b57cee4p+397, -0x1.15a66ee2ad27dp+156, -0x1.29af73b376e15p+24, 0x1.2226414dd5dcp-05})
	b := mat.NewDense(6, 3, []float64{0x1.f1694d6a2f73p-351, -0x1.63ddfc00b7721p-351, -0x1.1430ad5311e4ap-352, 0x1.020eccb3d0456p+137, -0x1.c1e2e613523c3p+141, 0x1.b61e3bf48e5eep+141, -0x1.e8c856538b9b6p-93, 0x1.ccb74b245a455p-95, 0x1.747cbb26ee9a6p-93, -0x1.15a04ad041935p+150, 0x1.ff81bec302ffcp+150, -0x1.ddad368464fcfp+149, 0x1.5440d3ce6b1ebp+278, 0x1.3cf3afe04d6efp+277, -0x1.f443e1dd91232p+278, 0x1.cba92bbab13bcp+312, -0x1.aab8f9538feaep+312, -0x1.ccd69176ba413p+308})
	c := mat.NewDense(3, 6, []float64{0x1.094cde969aee6p+428, 0x1.1f82af969ff91p-66, -0x1.37c65c15baf18p+170, 0x1.036b41945c619p-74, 0x1.c7d09640fa8d9p-202, -0x1.1511d4b00b42fp-235, 0x1.363c10c6b4043p+428, -0x1.1ae88bd2107fap-65, -0x1.b58bee44dab0ap+169, 0x1.1ae88fc8e0efdp-73, 0x1.1ece0a4dbd07ep-204, -0x1.3216b4e0e294p-235, 0x1.a285870ef3954p+427, -0x1.204205106d1fcp-64, -0x1.6e11724875d33p+166, 0x1.2f0d179bb4818p-73, -0x1.5a2273332d43cp-202, -0x1.7e4c84355de08p-236})
	d := mat.NewDense(3, 3, []float64{0x1.d980ba528166dp+90, 0x1.9a4619ecb47ecp+90, 0x1.1a4587f7eff72p+90, -0x1.dba2401d4daaap+90, -0x1.c91a4947ad85cp+90, -0x1.6e67b528b9e9ep+90, 0x1.c2235feeb00bep+90, 0x1.dd619ea790dc2p+90, 0x1.ad41a7272533bp+90})
	return &System{A: a, B: b, C: c, D: d}
}

func fz18211GradCand() *ZPK {
	return &ZPK{Dt: 0x0p+00, Zeros: [][][]complex128{{{complex(-0x1.9119c381ae101p-24, 0x0p+00), complex(0x1.f02f264a72c8bp-17, 0x0p+00), complex(-0x1.562e257b9f482p-12, 0x0p+00), complex(0x1.773b4c3378bdp-05, 0x0p+00), complex(-0x1.331f5d74be06p-04, 0x1.47f427f5857b8p-04), complex(-0x1.331f5d74be06p-04, -0x1.47f427f5857b8p-04)}, {complex(-0x1.f875bd3f1e762p-24, 0x1.3f85a5d31e23ep-18), complex(-0x1.f875bd3f1e762p-24, -0x1.3f85a5d31e23ep-18), complex(0x1.62297316c8783p-15, 0x0p+00), complex(0x1.743c5dca2f0f6p-05, 0x0p+00), complex(-0x1.32d2f6bd3523ep-04, 0x1.47db33f3f3b51p-04), complex(-0x1.32d2f6bd3523ep-04, -0x1.47db33f3f3b51p-04)}, {complex(-0x1.0fab74c9fa835p-22, 0x0p+00), complex(0x1.0c8d8f9c3a1fap-16, 0x0p+00), complex(0x1.0c432c468b415p-11, 0x0p+00), complex(0x1.75ed934d22fb3p-05, 0x0p+00), complex(-0x1.3335a620dabfep-04, 0x1.48054f5815673p-04), complex(-0x1.3335a620dabfep-04, -0x1.48054f5815673p-04)}}, {{complex(-0x1.6a892e3b1d5a1p-21, 0x0p+00), complex(0x1.04664c37875bcp-16, 0x0p+00), complex(0x1.224cead7c7c7ep-12, 0x0p+00), complex(0x1.740fe9322938ap-05, 0x0p+00), complex(-0x1.330c1d2a94b14p-04, 0x1.47f7dbbc307bap-04), complex(-0x1.330c1d2a94b14p-04, -0x1.47f7dbbc307bap-04)}, {complex(0x1.3796d85fdd35ep-19, 0x0p+00), complex(0x1.016c60e93f228p-16, 0x0p+00), complex(-0x1.5c11638616fa1p-16, 0x0p+00), complex(0x1.77c19d6c56e97p-05, 0x0p+00), complex(-0x1.3306f3a5f45bep-04, 0x1.47dae2f43148dp-04), complex(-0x1.3306f3a5f45bep-04, -0x1.47dae2f43148dp-04)}, {complex(-0x1.ee47d9556e539p-21, 0x0p+00), complex(0x1.04bfd912a3316p-16, 0x0p+00), complex(-0x1.5c79a35ee77dp-12, 0x0p+00), complex(0x1.75cb9cf96df57p-05, 0x0p+00), complex(-0x1.330a4495a6c3ep-04, 0x1.47fe85f6f783dp-04), complex(-0x1.330a4495a6c3ep-04, -0x1.47fe85f6f783dp-04)}}, {{complex(-0x1.4bf4601f3b36cp-19, 0x0p+00), complex(0x1.265c21c1ceee3p-16, 0x0p+00), complex(-0x1.9aee6090d6333p-14, 0x0p+00), complex(0x1.774bfd64e6ecp-05, 0x0p+00), complex(-0x1.32ef3c3a431fdp-04, 0x1.47dce888ccbc2p-04), complex(-0x1.32ef3c3a431fdp-04, -0x1.47dce888ccbc2p-04)}, {complex(0x1.8205dd871cbep-21, 0x0p+00), complex(0x1.49082c6ef4cbbp-17, 0x1.43402a6dcf60fp-16), complex(0x1.49082c6ef4cbbp-17, -0x1.43402a6dcf60fp-16), complex(0x1.747b1a88184afp-05, 0x0p+00), complex(-0x1.333cff13b894p-04, 0x1.481f022b84112p-04), complex(-0x1.333cff13b894p-04, -0x1.481f022b84112p-04)}, {complex(-0x1.baf5cbf333c3ap-19, 0x0p+00), complex(0x1.d8b8ece9f6336p-17, 0x0p+00), complex(0x1.b0077b36bb594p-14, 0x0p+00), complex(0x1.75e7847720f1fp-05, 0x0p+00), complex(-0x1.32ec29f29100ap-04, 0x1.47cd7e4d6bbefp-04), complex(-0x1.32ec29f29100ap-04, -0x1.47cd7e4d6bbefp-04)}}}, Poles: [][][]complex128{{{complex(-0x1.76e7cec9ea3cp-34, 0x1.3051d95e00972p-20), complex(-0x1.76e7cec9ea3cp-34, -0x1.3051d95e00972p-20), complex(0x1.04a0f53c0f835p-16, 0x0p+00), complex(0x1.75dc75ffd9bf9p-05, 0x0p+00), complex(-0x1.3309c11661cbap-04, 0x1.47ef759b8e8a4p-04), complex(-0x1.3309c11661cbap-04, -0x1.47ef759b8e8a4p-04)}, {complex(-0x1.76e7cec9ea3cp-34, 0x1.3051d95e00972p-20), complex(-0x1.76e7cec9ea3cp-34, -0x1.3051d95e00972p-20), complex(0x1.04a0f53c0f835p-16, 0x0p+00), complex(0x1.75dc75ffd9bf9p-05, 0x0p+00), complex(-0x1.3309c11661cbap-04, 0x1.47ef759b8e8a4p-04), complex(-0x1.3309c11661cbap-04, -0x1.47ef759b8e8a4p-04)}, {complex(-0x1.76e7cec9ea3cp-34, 0x1.3051d95e00972p-20), complex(-0x1.76e7cec9ea3cp-34, -0x1.3051d95e00972p-20), complex(0x1.04a0f53c0f835p-16, 0x0p+00), complex(0x1.75dc75ffd9bf9p-05, 0x0p+00), complex(-0x1.3309c11661cbap-04, 0x1.47ef759b8e8a4p-04), complex(-0x1.3309c11661cbap-04, -0x1.47ef759b8e8a4p-04)}}, {{complex(-0x1.76e7d0dac7a8p-34, 0x1.3051d95dfbc4ap-20), complex(-0x1.76e7d0dac7a8p-34, -0x1.3051d95dfbc4ap-20), complex(0x1.04a0f53c0fa86p-16, 0x0p+00), complex(0x1.75dc75ffd9bf8p-05, 0x0p+00), complex(-0x1.3309c11661cbcp-04, 0x1.47ef759b8e89dp-04), complex(-0x1.3309c11661cbcp-04, -0x1.47ef759b8e89dp-04)}, {complex(-0x1.76e7d0dac7a8p-34, 0x1.3051d95dfbc4ap-20), complex(-0x1.76e7d0dac7a8p-34, -0x1.3051d95dfbc4ap-20), complex(0x1.04a0f53c0fa86p-16, 0x0p+00), complex(0x1.75dc75ffd9bf8p-05, 0x0p+00), complex(-0x1.3309c11661cbcp-04, 0x1.47ef759b8e89dp-04), complex(-0x1.3309c11661cbcp-04, -0x1.47ef759b8e89dp-04)}, {complex(-0x1.76e7d0dac7a8p-34, 0x1.3051d95dfbc4ap-20), complex(-0x1.76e7d0dac7a8p-34, -0x1.3051d95dfbc4ap-20), complex(0x1.04a0f53c0fa86p-16, 0x0p+00), complex(0x1.75dc75ffd9bf8p-05, 0x0p+00), complex(-0x1.3309c11661cbcp-04, 0x1.47ef759b8e89dp-04), complex(-0x1.3309c11661cbcp-04, -0x1.47ef759b8e89dp-04)}}, {{complex(-0x1.76e7ceb231f4p-34, 0x1.3051d95de6863p-20), complex(-0x1.76e7ceb231f4p-34, -0x1.3051d95de6863p-20), complex(0x1.04a0f53c10945p-16, 0x0p+00), complex(0x1.75dc75ffd9bf9p-05, 0x0p+00), complex(-0x1.3309c11661cb5p-04, 0x1.47ef759b8e8a1p-04), complex(-0x1.3309c11661cb5p-04, -0x1.47ef759b8e8a1p-04)}, {complex(-0x1.76e7ceb231f4p-34, 0x1.3051d95de6863p-20), complex(-0x1.76e7ceb231f4p-34, -0x1.3051d95de6863p-20), complex(0x1.04a0f53c10945p-16, 0x0p+00), complex(0x1.75dc75ffd9bf9p-05, 0x0p+00), complex(-0x1.3309c11661cb5p-04, 0x1.47ef759b8e8a1p-04), complex(-0x1.3309c11661cb5p-04, -0x1.47ef759b8e8a1p-04)}, {complex(-0x1.76e7ceb231f4p-34, 0x1.3051d95de6863p-20), complex(-0x1.76e7ceb231f4p-34, -0x1.3051d95de6863p-20), complex(0x1.04a0f53c10945p-16, 0x0p+00), complex(0x1.75dc75ffd9bf9p-05, 0x0p+00), complex(-0x1.3309c11661cb5p-04, 0x1.47ef759b8e8a1p-04), complex(-0x1.3309c11661cb5p-04, -0x1.47ef759b8e8a1p-04)}}}, Gain: [][]float64{{0x1.d980ba528166dp+90, 0x1.9a4619ecb47ecp+90, 0x1.1a4587f7eff72p+90}, {-0x1.dba2401d4daaap+90, -0x1.c91a4947ad85cp+90, -0x1.6e67b528b9e9ep+90}, {0x1.c2235feeb00bep+90, 0x1.dd619ea790dc2p+90, 0x1.ad41a7272533bp+90}}}
}

// TestZPKRowCheckProbeEdgeRefutesGradedRow: on fz/18211 grad the
// double-double tier formed η_d in the stored frame, ≥ 1 on the graded row,
// and left the edge probe undetermined; in the frame of its own solve
// (R3.9) it refutes row 2 there.
func TestZPKRowCheckProbeEdgeRefutesGradedRow(t *testing.T) {
	r := zpkProbeCheck(t, fz18211GradRow(), fz18211GradCand(), 2)
	s, ok := r.refuting()
	if r.v != zpkRefuted || !ok {
		t.Fatalf("verdict %v, want refuted", r.v)
	}
	if k := r.kind(s); k != "edge" {
		t.Errorf("refuted at %v by a %s point, want the edge probe", s, k)
	}
}
