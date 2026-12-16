package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func nyquistLoop(t *testing.T, a, b, c []float64, d float64, dt float64) *System {
	t.Helper()
	n := len(b)
	sys, err := New(mat.NewDense(n, n, a), mat.NewDense(n, 1, b), mat.NewDense(1, n, c), mat.NewDense(1, 1, []float64{d}), dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func wantClosedLoopCount(t *testing.T, name string, sys *System, want int, wantUnverified bool) {
	t.Helper()
	res, err := sys.Nyquist(nil, 0)
	if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("%s: Nyquist: %v", name, err)
	}
	if res.RHPZerosCL != want || errors.Is(err, ErrAccuracyUnverified) != wantUnverified {
		t.Fatalf("%s: RHPZerosCL=%d err=%v, want %d (unverified %v)", name, res.RHPZerosCL, err, want, wantUnverified)
	}
	if res.RHPZerosCL != res.Encirclements+res.RHPPoles {
		t.Fatalf("%s: RHPZerosCL %d != N %d + P %d", name, res.RHPZerosCL, res.Encirclements, res.RHPPoles)
	}
}

// L = −1e-5/s closes the loop at +1e-5, inside the absolute 1e-4
// indentation around the integrator (K5S6VG): main counted 0 with nil.
func TestNyquistIndentClosedLoopPoleNearIntegrator(t *testing.T) {
	wantClosedLoopCount(t, "-1e-5/s", nyquistLoop(t, []float64{0}, []float64{1}, []float64{-1e-5}, 0, 0), 1, false)
	wantClosedLoopCount(t, "+1e-5/s", nyquistLoop(t, []float64{0}, []float64{1}, []float64{1e-5}, 0, 0), 0, false)
}

// The counts of a loop and of its time scalings by 2^k agree (K5S6VG):
// L = −2^k·1e-5/s, and L = −0.1a²/(s(s+a)) with a = 2^k (closed-loop pole
// +0.0916a; main counted 0 below a ≈ 1e-3). Below a ≈ 2^-17 the pole −a
// joins the boundary band of the integrator (relative to max(1, |p|)); the
// cut indentation passes it outside its rounding.
func TestNyquistIndentTimeScalingInvariance(t *testing.T) {
	for k := -60; k <= 60; k += 2 {
		g := math.Ldexp(1, k)
		wantClosedLoopCount(t, "integrator", nyquistLoop(t, []float64{0}, []float64{g}, []float64{-1e-5}, 0, 0), 1, false)
	}
	for k := -40; k <= 40; k++ {
		a := math.Ldexp(1, k)
		sys := nyquistLoop(t, []float64{0, a, 0, -a}, []float64{0, a}, []float64{-0.1, 0}, 0, 0)
		wantClosedLoopCount(t, "lag", sys, 1, false)
	}
	for _, a := range []float64{1, 1e-2, 1e-3, 1e-4} {
		sys := nyquistLoop(t, []float64{0, 1, 0, -a}, []float64{0, 1}, []float64{-0.1 * a * a, 0}, 0, 0)
		wantClosedLoopCount(t, "lag decimal", sys, 1, false)
	}
}

// The discrete analogue: L = −1e-5/(z−1) closes the loop at 1 + 1e-5,
// inside the indentation around z = 1.
func TestNyquistIndentClosedLoopPoleDiscrete(t *testing.T) {
	wantClosedLoopCount(t, "-1e-5/(z-1)", nyquistLoop(t, []float64{1}, []float64{1}, []float64{-1e-5}, 0, 0.1), 1, false)
	wantClosedLoopCount(t, "+1e-5/(z-1)", nyquistLoop(t, []float64{1}, []float64{1}, []float64{1e-5}, 0, 0.1), 0, false)
	sys := nyquistLoop(t, []float64{1}, []float64{1}, []float64{-1e-5}, 0, 0.1)
	sys.InputDelay = []float64{2}
	wantClosedLoopCount(t, "-1e-5z^-2/(z-1)", sys, 1, false)
}

// A descriptor loop and a continuous delay loop have no closed-loop
// eigenvalues to test; their indentation is cleared by the argument
// principle on its half disk (clearBaseByModulus). −1e-5·e^{−s}/s closes
// the loop near +1e-5, and e^{−s}/s, 2e^{−s}/s keep the indentation.
func TestNyquistIndentClosedLoopPoleDescriptorAndDelay(t *testing.T) {
	desc, err := NewDescriptor(mat.NewDense(1, 1, []float64{0}), mat.NewDense(1, 1, []float64{3}), mat.NewDense(1, 1, []float64{-1e-5}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, []float64{3}), 0)
	if err != nil {
		t.Fatal(err)
	}
	wantClosedLoopCount(t, "descriptor -1e-5/s", desc, 1, false)
	for _, c := range []struct {
		k    float64
		want int
	}{{-1e-5, 1}, {1e-5, 0}, {1, 0}, {2, 2}} {
		sys := nyquistLoop(t, []float64{0}, []float64{1}, []float64{c.k}, 0, 0)
		sys.InputDelay = []float64{1}
		wantClosedLoopCount(t, "delay", sys, c.want, false)
	}
}

// indentClosedLoop returns a loop with open-loop poles ol (upper triangular
// A, B all ones) and closed-loop poles cl (conjugate pairs together), and
// the boundary Nyquist would build with ol[0] the boundary pole computed as
// 0 with rounding err0: base indent 1e-4.
func indentClosedLoop(t *testing.T, ol []float64, cl []complex128, err0 float64) (*System, []complex128, nyquistBoundary) {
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
		s := float64(k+1) * 1e-3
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
		want := complex(1, 0)
		for _, z := range cl {
			want *= complex(s, 0) - z
		}
		rhs.SetVec(k, real(want)-det)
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
	bd.cluster[0], bd.errs[0] = 0, err0
	return sys, poles, bd
}

func checkIndentCount(t *testing.T, name string, ol []float64, cl []complex128, err0 float64, want int, wantUnverified bool) {
	t.Helper()
	sys, poles, bd := indentClosedLoop(t, ol, cl, err0)
	enc, enclosed, _, unverified, err := nyquistCount(sys, poles, bd, 0)
	if err != nil {
		t.Fatalf("%s: nyquistCount: %v", name, err)
	}
	if enc+enclosed != want || errors.Is(unverified, ErrAccuracyUnverified) != wantUnverified {
		t.Fatalf("%s: count %d, unverified %v; want %d (unverified %v)", name, enc+enclosed, unverified, want, wantUnverified)
	}
}

// nyquistCount on placed loops with the boundary pole 0 computed with
// rounding err0 (K5S6VG gates).
func TestNyquistCountIndentClosedLoop(t *testing.T) {
	ol := []float64{0, -10, -30}
	// Closed-loop pole 5e-5 inside the base indent: the radius is cut
	// below it and the walk counts it.
	checkIndentCount(t, "hidden pole", ol, []complex128{5e-5, -1, -20}, 1e-14, 1, false)
	// A stable closed-loop pole inside the indent is not on the contour's
	// side and needs no cut.
	checkIndentCount(t, "stable pole", ol, []complex128{-5e-5, -1, -20}, 1e-14, 0, false)
	// The boundary pole's rounding 1e-4 reaches past the closed-loop pole
	// 5e-5: no cut covers it, so the count adds the hidden pole and is
	// flagged.
	checkIndentCount(t, "within rounding", ol, []complex128{5e-5, -1, -20}, 1e-4, 1, true)
	// The cut contour runs along the axis through the closed-loop pair
	// ±4e-5j, where 1+L vanishes: the uncut count plus the hidden pole 1e-5
	// is returned flagged.
	checkIndentCount(t, "cut walk fails", ol, []complex128{1e-5, 4e-5i, -4e-5i}, 1e-14, 1, true)
	// The boundary pole is computed at +2e-5 (+4e-5) clear of its rounding,
	// below (above) the closed-loop pole 5e-5 (3e-5): the cut covers it
	// (passes it, and the contour encloses it).
	for _, c := range []struct{ ol, cl, cutLo, cutHi float64 }{{2e-5, 5e-5, 2e-5, 5e-5}, {4e-5, 3e-5, 0, 3e-5}} {
		sys, poles, bd := indentClosedLoop(t, []float64{c.ol, -10, -30}, []complex128{complex(c.cl, 0), -1, -20}, 1e-14)
		poles[0], bd.clusters[0].spread = complex(c.ol, 0), c.ol
		enc, enclosed, final, unverified, err := nyquistCount(sys, poles, bd, 0)
		wantEnclosed := 0
		if c.ol > c.cl {
			wantEnclosed = 1
		}
		if err != nil || unverified != nil || enc+enclosed != 1 || enclosed != wantEnclosed || !(final.cut[0] > c.cutLo && final.cut[0] < c.cutHi) {
			t.Fatalf("member %g, closed-loop %g: N %d enclosed %d cut %v, %v %v", c.ol, c.cl, enc, enclosed, final.cut, unverified, err)
		}
	}
}

func clearBaseCase(t *testing.T, vals []complex128, errs []float64, err0 float64) (baseClearance, nyquistBoundary) {
	t.Helper()
	poles := []complex128{0, -10}
	bd := nyquistBoundary{
		continuous: true,
		clusters:   []boundaryCluster{{w0: 0}},
		cluster:    []int{0, -1},
		errs:       []float64{err0, 1e-14},
		errCap:     1e3,
	}
	cb := bd.clearBase(closedLoopEigenvalues{vals: vals, errs: errs, scale: 1, ok: true}, poles)
	return cb, bd
}

// clearBase's gates on injected closed-loop eigenvalues.
func TestNyquistClearBaseGates(t *testing.T) {
	cb, bd := clearBaseCase(t, []complex128{5e-5, -20}, []float64{1e-6, 1e-6}, 1e-6)
	e0, d0 := 1e-6, 5e-5
	if want := (2*e0 + (d0 - e0)) / 2; !cb.reached || !cb.cut || cb.uncleared || cb.hidden != 1 || bd.cut[0] != want {
		t.Fatalf("hidden pole: %+v cut %v, want cut at %g", cb, bd.cut, want)
	}
	if _, r0 := bd.indentRadius(0, []complex128{0, -10}); r0 != bd.cut[0] {
		t.Fatalf("indentRadius r0 %g, want the cut %g", r0, bd.cut[0])
	}
	if cb, _ := clearBaseCase(t, []complex128{9.95e-5, -20}, []float64{1e-6, 1e-6}, 1e-6); !cb.cut || cb.hidden != 0 {
		t.Fatalf("disk across the indent edge: %+v, want a cut and none certainly hidden", cb)
	}
	for _, c := range []struct {
		name string
		val  complex128
		e    float64
	}{
		{"stable", -5e-5, 1e-6},
		{"stable beyond its rounding near the axis", complex(-3e-6, 5e-5), 2e-6},
		{"outside the indent", 1.02e-4, 1e-6},
	} {
		if cb, bd := clearBaseCase(t, []complex128{c.val, -20}, []float64{c.e, 1e-6}, 1e-6); cb.reached || bd.cut != nil {
			t.Fatalf("%s: %+v, want the indent kept", c.name, cb)
		}
	}
	for _, c := range []struct {
		name string
		val  complex128
		e    float64
	}{
		{"disk straddling the axis", complex(1e-6, 5e-5), 2e-6},
	} {
		if cb, bd := clearBaseCase(t, []complex128{c.val, -20}, []float64{c.e, 1e-6}, 1e-6); !cb.cut || cb.hidden != 0 || !(bd.cut[0] < 5e-5-2e-6) {
			t.Fatalf("%s: %+v cut %v, want a cut below it, none certainly hidden", c.name, cb, bd.cut)
		}
	}
	if cb, _ := clearBaseCase(t, []complex128{5e-5, -20}, []float64{6e-5, 1e-6}, 1e-6); !cb.uncleared || cb.hiddenUncleared != 0 {
		t.Fatalf("disk over the boundary pole: %+v, want uncleared", cb)
	}
	if cb, bd := clearBaseCase(t, []complex128{5e-5, -20}, []float64{1e-6, 1e-6}, 3e-5); !cb.uncleared || cb.cut || bd.cut != nil || cb.hiddenUncleared != 1 {
		t.Fatalf("within open-loop rounding: %+v, want uncleared", cb)
	}
	poles := []complex128{0, -10}
	bd = nyquistBoundary{continuous: true, clusters: []boundaryCluster{{w0: 0}}, cluster: []int{0, -1}, errCap: 1e3}
	if cb := bd.clearBase(closedLoopEigenvalues{vals: []complex128{5e-5}, errs: []float64{1e-6}, scale: 1, ok: true}, poles); !cb.uncleared {
		t.Fatalf("no pole errors: %+v, want uncleared", cb)
	}
	if cb, _ := clearBaseCase(t, []complex128{0x1p-1010, -20}, []float64{0, 1e-6}, 0); !cb.uncleared {
		t.Fatalf("cut below the contour's resolution: %+v, want uncleared", cb)
	}
	member := func(p, e float64) nyquistBoundary {
		return nyquistBoundary{continuous: true, clusters: []boundaryCluster{{w0: 0, spread: math.Abs(p)}}, cluster: []int{0, -1}, errs: []float64{e, 0}, errCap: 1e3}
	}
	mp := []complex128{2e-5, -10}
	bd = member(2e-5, 3e-5)
	if cb := bd.clearBase(closedLoopEigenvalues{vals: []complex128{5e-5}, errs: []float64{1e-7}, scale: 1, ok: true}, mp); !cb.uncleared {
		t.Fatalf("member whose rounding reaches the axis covers the disk: %+v, want uncleared", cb)
	}
	bd = member(2e-5, 1e-7)
	if cb := bd.clearBase(closedLoopEigenvalues{vals: []complex128{5e-5}, errs: []float64{1e-7}, scale: 1, ok: true}, mp); !cb.cut || bd.cut[0] != ((2e-5+2*1e-7)+(5e-5-1e-7))/2 {
		t.Fatalf("member clear of the axis: %+v cut %v, want the cut between it and the disk", cb, bd.cut)
	}
	sp := []complex128{4.995e-5, -10}
	bd = member(4.995e-5, 1e-7)
	if cb := bd.clearBase(closedLoopEigenvalues{vals: []complex128{5e-5}, errs: []float64{1e-9}, scale: 1, ok: true}, sp); !cb.cut || bd.cut[0] != (4.995e-5-2*1e-7)/2 {
		t.Fatalf("member rounding across the disk: %+v cut %v, want the cut below the member", cb, bd.cut)
	}
	if bd.radiusClear(0, sp, 4.995e-5) || !bd.radiusClear(0, sp, 1e-5) || bd.radiusClear(0, mp, 1e-5) == member(2e-5, 3e-5).radiusClear(0, mp, 1e-5) {
		t.Fatal("radiusClear disagrees with the members' rounding")
	}
	e1, e2 := 1e-5, 1e-7
	bd = nyquistBoundary{continuous: true, clusters: []boundaryCluster{{w0: 0}}, cluster: []int{0, -1}, errs: []float64{1, 0}, errCap: e1}
	if cb := bd.clearBase(closedLoopEigenvalues{vals: []complex128{5e-5}, errs: []float64{1e-7}, scale: 1, ok: true}, poles); !cb.cut || bd.cut[0] != (2*e1+(d0-e2))/2 {
		t.Fatalf("error capped at errCap: %+v cut %v", cb, bd.cut)
	}
	zu := complex(1+5e-5, 0)
	dm := cmplx.Abs(zu-1) - 1e-9
	dbd := nyquistBoundary{dt: 0.1, clusters: []boundaryCluster{{w0: 0}}, cluster: []int{0}, errs: []float64{0}, errCap: 1e3}
	if cb := dbd.clearBase(closedLoopEigenvalues{vals: []complex128{zu, 1 - 5e-5}, errs: []float64{1e-9, 1e-9}, scale: 1, ok: true}, []complex128{1}); !cb.cut || cb.hidden != 1 || dbd.cut[0] != dm/2 {
		t.Fatalf("discrete: %+v cut %v", cb, dbd.cut)
	}
}

// Without closed-loop eigenvalues the indentation is kept only where a
// disk test passes; the modulus test cuts it to clear a closed-loop pole.
func TestNyquistClearBaseByModulus(t *testing.T) {
	sys := nyquistLoop(t, []float64{0}, []float64{1}, []float64{-1e-5}, 0, 0)
	sys.InputDelay = []float64{1}
	poles := []complex128{0}
	bd := classifyNyquistBoundary(poles, func() []float64 { return nyquistPoleErrors(sys, poles) }, true, 0)
	if nyquistClosedLoop(sys).ok {
		t.Fatal("closed-loop eigenvalues of a continuous delay loop")
	}
	cb := bd.clearBaseByModulus(sys, poles)
	if !cb.reached || !cb.cut || cb.uncleared || !(bd.cut[0] < 1e-5) {
		t.Fatalf("%+v cut %v, want a cut below the closed-loop pole 1e-5", cb, bd.cut)
	}
	path, err := newNyquistPath(sys)
	if err != nil {
		t.Fatal(err)
	}
	if _, pass := path.modulusDisk(0, 1e-4, false, 1); pass {
		t.Fatal("modulus test passes around a closed-loop pole")
	}
	if _, pass := path.modulusDisk(0, 1e-6, false, 1); !pass {
		t.Fatal("modulus test fails where |L| ≈ 10")
	}
	if _, pass := path.modulusDisk(0, 1e-6, false, 0); pass {
		t.Fatal("modulus test passes with the pole uncounted")
	}
	if _, ok := path.halfDiskZeros(0, 1e-4, 0); ok {
		t.Fatal("half-disk walk through the integrator succeeds")
	}
	stable := nyquistLoop(t, []float64{0}, []float64{1}, []float64{1e-5}, 0, 0)
	stable.InputDelay = []float64{1}
	sp, err := newNyquistPath(stable)
	if err != nil {
		t.Fatal(err)
	}
	if _, pass := sp.modulusDisk(0, 1e-4, false, 1); pass {
		t.Fatal("modulus test passes with a closed-loop pole at -1e-5 in the disk")
	}
	if z, ok := sp.halfDiskZeros(complex(0, 1), 1e-4, 1); !ok || z != 1 {
		t.Fatalf("half-disk count does not add the poles inside: %d", z)
	}
	// L = k·e^{−s}/(s + 2e-5): the axis passes the pole −2e-5 by its
	// distance, and k = −3e-5 closes the loop near +1e-5, k = 3e-5 near
	// −5e-5.
	hp := []complex128{-2e-5}
	hbd := nyquistBoundary{continuous: true, clusters: []boundaryCluster{{w0: 0, spread: 2e-5}}, cluster: []int{0}, errs: []float64{1e-20}, errCap: 1e3}
	for _, c := range []struct {
		k     float64
		zeros int
	}{{-3e-5, 1}, {3e-5, 0}} {
		h := nyquistLoop(t, []float64{-2e-5}, []float64{1}, []float64{c.k}, 0, 0)
		h.InputDelay = []float64{1}
		hpath, err := newNyquistPath(h)
		if err != nil {
			t.Fatal(err)
		}
		if z, ok := hpath.halfDiskZeros(0, 1e-4, 0); !ok || z != c.zeros {
			t.Fatalf("k=%g: half-disk zeros %d (%v), want %d", c.k, z, ok, c.zeros)
		}
		if hbd.halfDiskClear(hpath, 0, 0, 1e-4, hp) != (c.zeros == 0) {
			t.Fatalf("k=%g: halfDiskClear disagrees with %d zeros", c.k, c.zeros)
		}
	}
	rp := []complex128{2e-5}
	rbd := nyquistBoundary{continuous: true, clusters: []boundaryCluster{{w0: 0, spread: 2e-5}}, cluster: []int{0}, errs: []float64{1e-20}, errCap: 1e3}
	h := nyquistLoop(t, []float64{2e-5}, []float64{1}, []float64{5e-5}, 0, 0)
	h.InputDelay = []float64{1}
	hpath, err := newNyquistPath(h)
	if err != nil {
		t.Fatal(err)
	}
	if !rbd.halfDiskClear(hpath, 0, 0, 1e-4, rp) {
		t.Fatal("half disk around a right-side open-loop pole: closed-loop pole −3e-5 reported inside")
	}
	// The stored pole +2e-5 is computed at −2e-5 within its rounding 5e-5:
	// the half disk may hold it, so the closed-loop pole 5e-5 is not
	// cancelled out of the count.
	s2 := nyquistLoop(t, []float64{2e-5}, []float64{1}, []float64{-3e-5}, 0, 0)
	s2.InputDelay = []float64{1}
	p2, err := newNyquistPath(s2)
	if err != nil {
		t.Fatal(err)
	}
	wbd := nyquistBoundary{continuous: true, clusters: []boundaryCluster{{w0: 0, spread: 2e-5}}, cluster: []int{0}, errs: []float64{5e-5}, errCap: 1e3}
	if wbd.halfDiskClear(p2, 0, 0, 1e-4, []complex128{-2e-5}) {
		t.Fatal("pole computed on the wrong side within its rounding: half disk reported clear")
	}
}

// More clearance gates (K5S6VG): a disk whose center lies outside the
// indentation but reaches into it; a cut and an uncleared indentation on
// one contour; the closed-loop eigenvalues of a discrete delay loop.
func TestNyquistClearBaseMoreGates(t *testing.T) {
	if cb, bd := clearBaseCase(t, []complex128{1.005e-4, -20}, []float64{1e-6, 1e-6}, 1e-6); !cb.reached || !cb.cut || cb.hidden != 0 || !(bd.cut[0] < 1e-4) {
		t.Fatalf("disk reaching in from outside: %+v cut %v", cb, bd.cut)
	}
	sys := nyquistLoop(t, []float64{1}, []float64{1}, []float64{-1e-5}, 0, 0.1)
	sys.InputDelay = []float64{2}
	if cl := nyquistClosedLoop(sys); !cl.ok || len(cl.vals) != 3 {
		t.Fatalf("discrete delay loop: closed-loop eigenvalues %v (ok %v), want the 3 of the absorbed loop", cl.vals, cl.ok)
	}

	// Discrete open-loop poles 1 and −1 on the unit circle; closed-loop
	// poles 1 + 5e-5 and −1 − 5e-5 in their indentations. The rounding of
	// −1 (1e-4) covers its closed-loop pole, so that indentation stays and
	// the pole is added to the count, flagged; the one at 1 is cut.
	sys2, poles, bd := indentClosedLoop(t, []float64{1, -1, 0.5}, []complex128{1 + 5e-5, -1 - 5e-5, 0.3}, 1e-14)
	sys2.Dt = 0.1
	poles[0], poles[1] = 1, -1
	bd.continuous, bd.dt = false, 0.1
	bd.clusters = []boundaryCluster{{w0: 0}, {w0: math.Pi / 0.1}}
	bd.cluster = []int{0, 1, -1}
	bd.errs = []float64{1e-14, 1e-4, 1e-14}
	enc, enclosed, _, unverified, err := nyquistCount(sys2, poles, bd, 0)
	if err != nil || enc+enclosed != 2 || !errors.Is(unverified, ErrAccuracyUnverified) {
		t.Fatalf("cut and uncleared: count %d, %v, %v; want 2 unverified", enc+enclosed, unverified, err)
	}
	bd.errs[1] = 1e-14
	enc, enclosed, _, unverified, err = nyquistCount(sys2, poles, bd, 0)
	if err != nil || enc+enclosed != 2 || unverified != nil {
		t.Fatalf("both cut: count %d, %v, %v; want 2", enc+enclosed, unverified, err)
	}
}

// Modulus clearance cuts no deeper than the open-loop rounding, and reaches
// a closed-loop pole far below the base radius in a few steps.
func TestNyquistClearBaseByModulusDepth(t *testing.T) {
	sys := nyquistLoop(t, []float64{0}, []float64{1}, []float64{-1e-5}, 0, 0)
	sys.InputDelay = []float64{1}
	poles := []complex128{0}
	bd := nyquistBoundary{continuous: true, clusters: []boundaryCluster{{w0: 0}}, cluster: []int{0}, errs: []float64{1e-5}, errCap: 1e3}
	if cb := bd.clearBaseByModulus(sys, poles); !cb.uncleared || cb.cut {
		t.Fatalf("closed-loop pole within the open-loop rounding: %+v cut %v, want uncleared", cb, bd.cut)
	}
	tiny := nyquistLoop(t, []float64{0}, []float64{1}, []float64{-1e-30}, 0, 0)
	tiny.InputDelay = []float64{1}
	wantClosedLoopCount(t, "-1e-30e^-s/s", tiny, 1, false)
}

// A loop whose internal delay network is cyclic may have poles of its own
// near the boundary pole: its indentation is not tested, and the count is
// flagged.
func TestNyquistClearBaseCyclicDelay(t *testing.T) {
	g := nyquistLoop(t, []float64{-1}, []float64{1}, []float64{0.5}, 0, 0)
	g.InputDelay = []float64{1}
	one, err := newGain(mat.NewDense(1, 1, []float64{1}), 0)
	if err != nil {
		t.Fatal(err)
	}
	cl, err := Feedback(g, one, -1)
	if err != nil {
		t.Fatal(err)
	}
	integ := nyquistLoop(t, []float64{0}, []float64{1}, []float64{1}, 0, 0)
	loop, err := Series(cl, integ)
	if err != nil {
		t.Fatal(err)
	}
	if n, _, _ := loop.Dims(); !loop.HasInternalDelay() || lftDelayLoopAcyclic(loop, n) {
		t.Skip("loop has no cyclic internal delay")
	}
	poles, _, err := nyquistPoles(loop)
	if err != nil {
		t.Fatal(err)
	}
	bd := classifyNyquistBoundary(poles, func() []float64 { return nyquistPoleErrors(loop, poles) }, true, 0)
	if cb := bd.clearBaseByModulus(loop, poles); !cb.uncleared {
		t.Fatalf("cyclic delay network: %+v, want uncleared", cb)
	}
}

// A time-scaled loop (census fz/12945 time, K5S6VG) whose three closed-loop
// poles (1.76e-129 and a pair 3e-136 ± 1.475e-134j) sit in the base
// indentation, each within 1e-8 relative of an open-loop pole. The cut
// radius passes between the pair and its open-loop twin, and the cut walk
// steps over that dipole (1 instead of 3); the base walk does not
// corroborate the 3 uncovered poles, so the base count plus them comes back
// flagged.
func TestNyquistIndentCutWalkUncorroborated(t *testing.T) {
	sys, err := New(
		mat.NewDense(3, 3, []float64{0x1.3f9ed6d24ac99p-428, -0x1.097c048e9d6acp-428, -0x1.36345b21518dbp-430, -0x1.ea38414226117p-432, 0x1.97290a329a9e2p-432, 0x1.dbf9995bbb581p-434, 0x1.0c74a9589dc1cp-429, -0x1.bdfb3c69053b0p-430, -0x1.048b03a3e6c34p-431}),
		mat.NewDense(3, 1, []float64{0x1.a7d64eaa69781p-335, -0x1.46ca6205c70abp-336, -0x1.ff40d3a3d00e7p-335}),
		mat.NewDense(1, 3, []float64{-0x1.1b31412937b39p-133, 0x1.2007b81870bf3p-136, 0x1.03e9c1e265504p-133}),
		mat.NewDense(1, 1, []float64{0x1.e61aee1592eb9p-15}), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Nyquist error %v, want ErrAccuracyUnverified", err)
	}
	if res.RHPZerosCL != 3 {
		t.Fatalf("RHPZerosCL = %d, want 3", res.RHPZerosCL)
	}
}

// A graded loop (census axis-kept/249-unobs grad, K5S6VG) whose exact
// closed-loop pole 2.1e-7 lies inside the base indentation around the
// boundary pole. Formed from the stored A, scaling A − BC into range pushed
// A's entry 2^-1006 into the subnormal range, and the computed closed-loop
// pole came out at 0.0089 with a bound of 6e-8, so the indentation looked
// clear and the count was 0 with nil. Formed in A's balancing coordinates,
// the closed-loop pole is resolved and the cut indentation counts it.
func TestNyquistIndentClosedLoopSubnormalFormation(t *testing.T) {
	sys, err := New(
		mat.NewDense(3, 3, []float64{-0x1.1d2bdebf918c2p+0, 0x1.8d11eab00d839p-314, 0x1.65ea2911fadb1p+689, 0x1.65fad76eaf3a7p+310, -0x1.8b226d057edafp+1, 0x1.4639acb71c732p+1000, 0x1.9fe122ab0d260p-690, -0x1.a1f95272f8918p-1006, -0x1.1a81a8e7e47dap+0}),
		mat.NewDense(3, 1, []float64{0x1.35324154f1836p+20, 0x1.300fa0f7a58d2p+333, 0x1.56da13a0c8514p-672}),
		mat.NewDense(1, 3, []float64{-0x1.fab8e8cc4a0dap-44, -0x1.137e5ffce2bf0p-355, -0x1.2104fdda57185p+646}),
		mat.NewDense(1, 1, []float64{0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if err != nil {
		t.Fatalf("Nyquist: %v", err)
	}
	if res.RHPZerosCL != 1 {
		t.Fatalf("RHPZerosCL = %d, want 1", res.RHPZerosCL)
	}
}

// The formation bound of a loop near the top of the range (census
// nse-twin/8 time, ‖F‖ ≈ 1e209) has a finite norm: summing squares would
// overflow and turn every closed-loop error bound into +Inf (K5S6VG).
func TestNyquistFormationNormLarge(t *testing.T) {
	f := mat.NewDense(2, 2, []float64{1e209, 1e209, 1e209, 1e209})
	if got := formationNorm(f, []float64{1, 1}, 0, 1); !(math.Abs(got-2e209) < 1e195) {
		t.Fatalf("formationNorm %g, want 2e209", got)
	}
	if got := formationNorm(f, []float64{0x1p-10, 0x1p10}, 0, 1); !(math.Abs(got-math.Sqrt(2+0x1p40+0x1p-40)*1e209) < 1e200) {
		t.Fatalf("balanced formationNorm %g", got)
	}
}

func delayIntegratorLoop(t *testing.T, k float64) *System {
	t.Helper()
	sys := nyquistLoop(t, []float64{0}, []float64{1}, []float64{k}, 0, 0)
	sys.InputDelay = []float64{1}
	return sys
}

// clearBaseByModulus's radius walk on L = k·e^{−s}/s with injected pole
// rounding.
func TestNyquistClearBaseByModulusRadius(t *testing.T) {
	poles := []complex128{0}
	injected := func(e float64) nyquistBoundary {
		return nyquistBoundary{continuous: true, clusters: []boundaryCluster{{w0: 0}}, cluster: []int{0}, errs: []float64{e}, errCap: 1e3}
	}
	// |L| ≈ 10 on the base circle: the modulus test passes there, nothing to cut.
	bd := injected(1e-12)
	if cb := bd.clearBaseByModulus(delayIntegratorLoop(t, 1e-3), poles); cb.reached || bd.cut != nil {
		t.Fatalf("stable loop: %+v cut %v, want the base indentation kept", cb, bd.cut)
	}
	// The integrator's rounding 1e-5 must stay covered (radius above 2e-5),
	// but the closed-loop pole 1e-5 lies below that: uncleared.
	bd = injected(1e-5)
	if cb := bd.clearBaseByModulus(delayIntegratorLoop(t, -1e-5), poles); !cb.uncleared || cb.cut || bd.cut != nil {
		t.Fatalf("closed-loop pole below the covered rounding: %+v cut %v, want uncleared", cb, bd.cut)
	}
	// L = −8.8e-11·e^{−s}/(s(s+3e-6)), closed-loop poles near 8e-6 and
	// −1.1e-5: the modulus test passes at 4.7e-6, the radius its first step
	// reaches, but the stable member −3e-6 with rounding 1e-6 forbids radii
	// in [1e-6, 5e-6], so the cut lies outside that band.
	two := nyquistLoop(t, []float64{0, 1, 0, -3e-6}, []float64{0, 1}, []float64{-8.8e-11, 0}, 0, 0)
	two.InputDelay = []float64{1}
	tp := []complex128{0, -3e-6}
	tbd := nyquistBoundary{continuous: true, clusters: []boundaryCluster{{w0: 0, spread: 3e-6}}, cluster: []int{0, 0}, errs: []float64{1e-12, 1e-6}, errCap: 1e3}
	if cb := tbd.clearBaseByModulus(two, tp); !cb.cut || !(tbd.cut[0] < 1e-6 || tbd.cut[0] > 5e-6) {
		t.Fatalf("cut %v inside the member's rounding annulus [1e-6, 5e-6]", tbd.cut)
	}
	// Unavailable closed-loop eigenvalues leave an indentation uncleared.
	ebd := injected(1e-12)
	if cb := ebd.clearBase(closedLoopEigenvalues{}, poles); !cb.reached || !cb.uncleared || cb.cut {
		t.Fatalf("unavailable eigenvalues: %+v, want reached and uncleared", cb)
	}
}

// A cut walk that fails is never taken, even when the closed-loop poles
// that reached the indentation (±4e-5j on the axis, none certainly hidden)
// would let any count corroborate it: the uncut count comes back flagged.
func TestNyquistCountCutWalkFails(t *testing.T) {
	ol := []float64{0, -10, -30}
	checkIndentCount(t, "cut walk fails, none certainly hidden", ol, []complex128{4e-5i, -4e-5i, -20}, 1e-14, 0, true)
}

// The formation bound counts the subnormal rounding of every entry, zero
// data included.
func TestNyquistFormationBoundSubnormal(t *testing.T) {
	z := mat.NewDense(2, 2, nil)
	v := mat.NewVecDense(2, nil)
	f := closedLoopFormationBound(z, v, v, 1, 1)
	for i := range 2 {
		for j := range 2 {
			if !(f.At(i, j) > 0) {
				t.Fatalf("formation bound entry (%d,%d) = %g, want the subnormal rounding", i, j, f.At(i, j))
			}
		}
	}
}

// formationNorm replays DGEBAL's permutation (rows and columns below ilo and
// above ihi) before its scaling.
func TestNyquistFormationNormPermuted(t *testing.T) {
	f := mat.NewDense(3, 3, []float64{1, 2, 3, 4, 5, 6, 7, 8, 9})
	scale := []float64{4, 0.25, 0}
	perm := []int{2, 1, 0}
	d := []float64{4, 0.25, 1}
	var sum float64
	for i := range 3 {
		for j := range 3 {
			v := f.At(perm[i], perm[j]) * d[j] / d[i]
			sum += v * v
		}
	}
	if got, want := formationNorm(f, scale, 0, 1), math.Sqrt(sum); math.Abs(got-want) > 1e-12*want {
		t.Fatalf("formationNorm %g, want %g", got, want)
	}
}

// A member whose rounding reaches the stability boundary off the center
// (3e-5j with rounding 1e-5) must stay covered: the cut radius exceeds
// twice its distance plus rounding, with no annulus left to pass.
func TestNyquistCutLimitsTouchingMember(t *testing.T) {
	bd := nyquistBoundary{continuous: true, clusters: []boundaryCluster{{w0: 0}}, cluster: []int{0}, errs: []float64{1e-5}, errCap: 1e3}
	lo, bands, known := bd.cutLimits(0, []complex128{3e-5i})
	if !known || len(bands) != 0 || lo != 2*(3e-5+1e-5) {
		t.Fatalf("cutLimits lo %g bands %v known %v, want lo 8e-5 and no bands", lo, bands, known)
	}
}

// A descriptor double integrator (E = 2I) closes the loop at ±4e-5j, on
// the axis inside the base indentation. Without closed-loop eigenvalues the
// modulus test cuts the radius below 2.8e-5, where the cut contour runs
// through the closed-loop poles and fails: the uncut count is flagged.
func TestNyquistIndentDescriptorCutWalkFails(t *testing.T) {
	sys, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{0, 2, 0, 0}),
		mat.NewDense(2, 1, []float64{0, 1}),
		mat.NewDense(1, 2, []float64{4 * 0x1.b7cdfd9d7bdbbp-30, 0}),
		mat.NewDense(1, 1, []float64{0}),
		mat.NewDense(2, 2, []float64{2, 0, 0, 2}), 0)
	if err != nil {
		t.Fatal(err)
	}
	_, err = sys.Nyquist(nil, 0)
	if !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Nyquist error %v, want ErrAccuracyUnverified", err)
	}
}

// curveTurn must refine where neighbours differ by a whole turn (phase
// check) or pass close to the origin between samples with a small phase
// step (modulus-ratio check).
func TestNyquistCurveTurnRefines(t *testing.T) {
	const n = nyquistModulusSamples
	line := func(x float64) complex128 { return complex(x, 0) }
	id := func(v complex128) complex128 { return v }
	cases := []struct {
		name string
		v    func(x float64) complex128
		want float64
	}{
		{"whole-turn", func(x float64) complex128 {
			return 2 * cmplx.Exp(complex(0, 1.5*math.Pi*n*x))
		}, 1.5 * math.Pi * n},
		{"near-origin", func(x float64) complex128 {
			u := x * n
			i := math.Floor(u)
			tri := u - i
			if int(i)%2 == 1 {
				tri = 1 - tri
			}
			return 3 * complex(math.Pow(0.01, tri), 0) * cmplx.Exp(complex(0, (2*math.Pi+0.1)*u))
		}, (2*math.Pi + 0.1) * n},
	}
	for _, c := range cases {
		p := &nyquistPath{buf: make([]complex128, 1), eval: func(pt frequencyPoint, dst []complex128) error {
			dst[0] = c.v(real(pt.p))
			return nil
		}}
		turn, _, ok := p.curveTurn(line, 0, 1, id)
		if !ok || math.Abs(turn-c.want) > 1e-6*c.want {
			t.Errorf("%s: curveTurn = %g, %v; want %g", c.name, turn, ok, c.want)
		}
	}
}

// The cut walk may exceed the uncut count by at most the disks that reached
// the cut: with the closed-loop root 4e-5 missing from the eigenvalues, the
// cut 3e-5 below the listed root 6e-5 uncovers both, and the count is
// flagged rather than trusted.
func TestNyquistCountCutWalkOvercounts(t *testing.T) {
	sys, poles, bd := indentClosedLoop(t, []float64{0, -10, -30}, []complex128{4e-5, 6e-5, -20}, 1e-14)
	cl := closedLoopEigenvalues{vals: []complex128{6e-5, -20}, errs: []float64{1e-14, 1e-14}, scale: 1, ok: true}
	enc, enclosed, _, unverified, err := nyquistCountWith(sys, poles, bd, 0, cl)
	if err != nil {
		t.Fatal(err)
	}
	if !errors.Is(unverified, ErrAccuracyUnverified) {
		t.Fatalf("count %d unverified %v; want ErrAccuracyUnverified", enc+enclosed, unverified)
	}
}

// A walk whose N + P + enclosed is negative (here the unstable pole of
// L = 2/(s−1) left out of P) returns its winding with errNegativeWinding,
// and Nyquist clamps RHPZerosCL to 0 with ErrAccuracyUnverified instead of
// refusing the result (MV6EDX: a descriptor pole set disagreeing with the
// winding).
func TestNyquistNegativeWindingFlagged(t *testing.T) {
	sys := nyquistLoop(t, []float64{1}, []float64{1}, []float64{2}, 0, 0)
	poles := []complex128{1}
	bd := classifyNyquistBoundary(poles, func() []float64 { return nyquistPoleErrors(sys, poles) }, true, 0)
	enc, enclosed, _, unverified, err := nyquistCountWith(sys, poles, bd, 0, closedLoopEigenvalues{})
	if !errors.Is(err, errNegativeWinding) || enc != -1 {
		t.Fatalf("nyquistCountWith = %d, %v; want -1 with errNegativeWinding", enc, err)
	}
	z, flag, err := nyquistClosedLoopCount(enc, 0, enclosed, unverified, err)
	if err != nil || z != 0 || !errors.Is(flag, ErrAccuracyUnverified) {
		t.Fatalf("nyquistClosedLoopCount = %d, %v, %v; want 0 flagged", z, flag, err)
	}
	if _, _, err := nyquistClosedLoopCount(0, 0, 0, nil, ErrSingularTransform); !errors.Is(err, ErrSingularTransform) {
		t.Fatalf("other count errors must stay errors, got %v", err)
	}
	if z, flag, err := nyquistClosedLoopCount(-1, 2, 0, nil, nil); z != 1 || flag != nil || err != nil {
		t.Fatalf("plain count = %d, %v, %v; want 1", z, flag, err)
	}
}
