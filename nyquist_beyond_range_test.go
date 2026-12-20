package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// Nyquist counts RHP poles and indents its contour from the balance-first
// poles, so a graded A gets the count and winding of its unscaled twin
// (IHNWBO, PAOVL7).
func TestNyquistGradedBalancedPoles(t *testing.T) {
	// nse-rot/921 gradR: errored on main; exact RHP count 1, twin winding 0.
	t.Run("graded-2x2-no-wrong-count", func(t *testing.T) {
		sys, err := New(
			mat.NewDense(2, 2, []float64{-0x1.24e376a134affp+48, -0x1.7bcbd64bf3379p+864, -0x1.7bcbd64bf337dp-774, -0x1.ec7de30c3dd5p+42}),
			mat.NewDense(2, 1, []float64{-0x1.5be939ad3056fp+659, -0x1.c32536ccb1eb6p-163}),
			mat.NewDense(1, 2, []float64{0x1.cc6dbce4f789fp-610, -0x1.493572ca6e488p+211}),
			mat.NewDense(1, 1, []float64{-0x1.480271866bfe4p-01}), 0)
		if err != nil {
			t.Fatal(err)
		}
		res, err := sys.Nyquist(nil, 0)
		if err != nil {
			t.Fatalf("Nyquist: %v", err)
		}
		if res.RHPPoles != 1 || res.Encirclements != 0 {
			t.Fatalf("Nyquist RHPPoles=%d Encirclements=%d, want 1 and 0 as the unscaled twin", res.RHPPoles, res.Encirclements)
		}
	})
	t.Run("time-scaled-5x5-kept", func(t *testing.T) {
		sys, err := New(
			mat.NewDense(5, 5, []float64{
				-0x1.13dd23382cd15p+654, -0x1.e14314649e11p+654, 0x1.2be77ca55dc3ap+650, -0x1.1469a81722265p+654, -0x1.8bb0fd9ae2232p+652,
				0x1.b2a07cd03d2ddp+651, -0x1.214344a817bd5p+653, 0x1.0dedb01a8a1d4p+652, -0x1.de022bdeaf49fp+654, 0x1.292ecc4dcab15p+651,
				0x1.008753d573385p+654, -0x1.71981b4a6b8a9p+654, -0x1.0faae90cfe47ep+654, -0x1.197e5f4578482p+656, -0x1.0f4faceabe485p+654,
				-0x1.1a0a62ac82869p+652, -0x1.687d6d3b0686ep+654, -0x1.1c7fa6b581e17p+651, -0x1.8d22410dd61b7p+655, 0x1.a4bec012ea49ap+651,
				0x1.46ca4a47ba7e4p+653, -0x1.776b8bca2b842p+653, -0x1.c39a32370ab02p+653, -0x1.4f6749e20d487p+653, -0x1.aa3e1bfadaf92p+654,
			}),
			mat.NewDense(5, 1, []float64{-0x1.4ba30dbc02389p+548, -0x1.8348e393d4835p+548, -0x1.a8afd87d1e844p+548, 0x1.7425f28b907ccp+549, -0x1.e6463962de072p+549}),
			mat.NewDense(1, 5, []float64{0x1.6d9d9c2087d02p+105, 0x1.758f6a875aa95p+107, 0x1.d0135d18f7831p+107, -0x1.47ac9e6d76d49p+109, 0x1.fdd50ce3a25b9p+106}),
			mat.NewDense(1, 1, []float64{0}), 0)
		if err != nil {
			t.Fatal(err)
		}
		res, err := sys.Nyquist(nil, 0)
		if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("Nyquist: %v", err)
		}
		if res.RHPPoles != 0 || res.Encirclements != 1 {
			t.Fatalf("Nyquist RHPPoles=%d Encirclements=%d, want 0 and 1 as the unscaled twin", res.RHPPoles, res.Encirclements)
		}
	})
}

// A graded A (diagonal similarity 2^r of fz/28) has the RHP count of its
// unscaled twin, exactly 2; mat.Eigen on the stored A flushed entries and
// counted 3 (PAOVL7).
func TestNyquistGradedRHPPoles(t *testing.T) {
	twin, err := New(
		mat.NewDense(3, 3, []float64{0x1.cfd1babcb7c4bp+07, -0x1.a97be88f5e5b5p+07, 0x1.476cd77fb89bbp+10, -0x1.ca1dfeb34b70fp+07, 0x1.5ea1d6b6f4c2fp+08, -0x1.b65e362bd4c1fp+10, 0x1.5f34527a04ff3p+10, -0x1.b98114b42b123p+10, 0x1.2823308a9771dp+13}),
		mat.NewDense(3, 1, []float64{0x1.ce9320c1682dap-01, -0x1.5ef303e7c559ap-03, -0x1.fd8394208b984p-01}),
		mat.NewDense(1, 3, []float64{-0x1.a9a87bdca5ca6p-08, -0x1.93ebc084621e5p-13, 0x1.b1d1d18776258p-08}),
		mat.NewDense(1, 1, []float64{-0x1.aa69ccb76d4f2p+00}), 0)
	if err != nil {
		t.Fatal(err)
	}
	graded, err := New(
		mat.NewDense(3, 3, []float64{0x1.cfd1babcb7c4bp+07, -0x1.a97be88f5e5b5p-13, 0x1.476cd77fb89bbp-816, -0x1.ca1dfeb34b70fp+27, 0x1.5ea1d6b6f4c2fp+08, -0x1.b65e362bd4c1fp-796, 0x1.5f34527a04ff3p+836, -0x1.b98114b42b123p+816, 0x1.2823308a9771dp+13}),
		mat.NewDense(3, 1, []float64{0x1.ce9320c1682dap-461, -0x1.5ef303e7c559ap-443, -0x1.fd8394208b984p+365}),
		mat.NewDense(1, 3, []float64{-0x1.a9a87bdca5ca6p+576, -0x1.93ebc084621e5p+551, 0x1.b1d1d18776258p-250}),
		mat.NewDense(1, 1, []float64{-0x1.aa69ccb76d4f2p+124}), 0)
	if err != nil {
		t.Fatal(err)
	}
	for name, sys := range map[string]*System{"twin": twin, "graded": graded} {
		res, err := sys.Nyquist(nil, 0)
		if err != nil {
			t.Fatalf("%s: Nyquist: %v", name, err)
		}
		if res.RHPPoles != 2 || res.Encirclements != 0 {
			t.Errorf("%s: Nyquist RHPPoles=%d Encirclements=%d, want 2 and 0", name, res.RHPPoles, res.Encirclements)
		}
	}
}

// nyquistPoleErrors is invariant under an exact diagonal similarity: the
// graded A gets its balanced form's bounds, not ε times its largest entry.
func TestNyquistPoleErrorsGradedSimilarity(t *testing.T) {
	a := []float64{
		-1, 2, 0.5,
		0.3, -4, 1,
		2, -1, 0.001,
	}
	r := []int{0, 300, -500}
	g := make([]float64, 9)
	for i := range 3 {
		for j := range 3 {
			g[i*3+j] = math.Ldexp(a[i*3+j], r[i]-r[j])
		}
	}
	b := mat.NewDense(3, 1, []float64{1, 1, 1})
	c := mat.NewDense(1, 3, []float64{1, 1, 1})
	d := mat.NewDense(1, 1, nil)
	twin, err := New(mat.NewDense(3, 3, a), b, c, d, 0)
	if err != nil {
		t.Fatal(err)
	}
	graded, err := New(mat.NewDense(3, 3, g), b, c, d, 0)
	if err != nil {
		t.Fatal(err)
	}
	tp, _, err := nyquistPoles(twin)
	if err != nil {
		t.Fatal(err)
	}
	gp, _, err := nyquistPoles(graded)
	if err != nil {
		t.Fatal(err)
	}
	te, ge := nyquistPoleErrors(twin, tp), nyquistPoleErrors(graded, gp)
	if te == nil || ge == nil {
		t.Fatalf("nyquistPoleErrors nil: twin %v graded %v", te, ge)
	}
	tmax, gmax := 0.0, 0.0
	for i := range te {
		tmax, gmax = max(tmax, te[i]), max(gmax, ge[i])
	}
	if !(gmax <= 16*tmax) {
		t.Fatalf("graded pole error bound %g, twin %g", gmax, tmax)
	}
}

// A pole beside a huge one sits within the rounding of the stored data from
// the axis (nse-twin/71): the indentation covers that rounding, so the
// contour never evaluates the singular resolvent (PAOVL7). The closed-loop
// pole near 0.81 lies in the widened part only within its own rounding
// (about 3.5). That disk straddles the axis inside the base indentation, so
// the walk reports only one. Exact counting recovers both unstable
// roots but the band count excludes the smaller open-loop pole.
func TestNyquistIndentCoversPoleRounding(t *testing.T) {
	sys, err := New(
		mat.NewDense(2, 2, []float64{0x1.0f7503fac882dp-06, 0x1.c823a209228d1p-03, 0x0p+00, 0x1.b30c48a4e1762p+51}),
		mat.NewDense(2, 1, []float64{0x1.840533c4b38d5p+00, -0x1.3b1a84e52f20ap+47}),
		mat.NewDense(1, 2, []float64{-0x1.7097f43b5f832p-01, 0x1.f36e20e6cb3fp-01}),
		mat.NewDense(1, 1, []float64{0x1.50bb26b15d0b5p-02}), 0)
	if err != nil {
		t.Fatal(err)
	}
	checkNyquistRawIndent(t, sys, 1)
	res, err := sys.Nyquist(nil, 0)
	if !errors.Is(err, ErrAccuracyUnverified) || res == nil || res.RHPPoles != 1 || res.RHPZerosCL != 2 {
		t.Fatalf("want band P=1, strict Z=2 and warning, got %+v, %v", res, err)
	}
}

// The indentation around a double integrator keeps the band radius, even
// widened: the first-order error of a defective pole is capped, so the
// detour does not swallow the closed-loop pair near ±0.1j of
// 0.01/(s²(s+1)), whose s³ + s² + 0.01 has two RHP roots.
func TestNyquistDoubleIntegratorIndent(t *testing.T) {
	sys, err := New(
		mat.NewDense(3, 3, []float64{0, 1, 0, 0, 0, 1, 0, 0, -1}),
		mat.NewDense(3, 1, []float64{0, 0, 1}),
		mat.NewDense(1, 3, []float64{0.01, 0, 0}),
		mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if err != nil {
		t.Fatalf("Nyquist: %v", err)
	}
	if res.RHPPoles != 0 || res.RHPZerosCL != 2 {
		t.Fatalf("Nyquist RHPPoles=%d RHPZerosCL=%d, want 0 and 2", res.RHPPoles, res.RHPZerosCL)
	}
	poles, _, err := nyquistPoles(sys)
	if err != nil {
		t.Fatal(err)
	}
	bd := classifyNyquistBoundary(poles, func() []float64 { return nyquistPoleErrors(sys, poles) }, true, 0)
	bd.grow = true
	for k := range bd.clusters {
		if r, _ := bd.indentRadius(k, poles); !(r < 0.05) {
			t.Fatalf("widened indent radius %g reaches the closed-loop pair near ±0.1j", r)
		}
	}
}

// Where even the balanced A spans more than the eigensolver keeps (a
// diagonal entry 2^-1500 below the largest, which no similarity moves), the
// counts come with ErrAccuracyUnverified.
func TestNyquistLossyBalancedPolesUnverified(t *testing.T) {
	sys, err := New(
		mat.NewDense(2, 2, []float64{-0x1p+600, 0x1p+599, 0x1.8p+599, -0x1p-900}),
		mat.NewDense(2, 1, []float64{1, 1}),
		mat.NewDense(1, 2, []float64{1, 1}),
		mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Nyquist error %v, want ErrAccuracyUnverified", err)
	}
	if res == nil {
		t.Fatal("Nyquist returned no result with ErrAccuracyUnverified")
	}
}

// TestNyquistUncoveredBandPolesClosedLoop (PAOVL7, fz/1335): a lightly
// unstable pair at 2.6e-6±0.0314j joins the boundary band of a stiff
// model, and the indentation around it cannot widen past the pole at
// -2.2e-5. The contour encloses the pair, so the closed loop, with two
// poles near 4.5e-5±0.0314j, must still count them.
func TestNyquistUncoveredBandPolesClosedLoop(t *testing.T) {
	a := mat.NewDense(5, 5, []float64{-0x1.d6327ac6b6d8ap+05, -0x1.1bd580d5e5672p+05, 0x1.21410e168a9a1p+05, 0x1.a9a84156083f6p+09, 0x1.4b94217755b8bp+10, -0x1.04d6a34299ec5p+06, -0x1.3adcb6de7e4f8p+05, 0x1.41508bd7f1da9p+05, 0x1.245c0ec8d7792p+10, 0x1.c6c2450f3935ap+10, 0x1.ef986d9d2da97p+03, 0x1.2a024daf23518p+03, -0x1.30afc5ce68332p+03, -0x1.0f34d1a9cc46dp+06, -0x1.ae981b9b46fep+06, 0x1.ec4c57395fe0ap+08, 0x1.290ea1d505faap+08, -0x1.2ef7e16aab6fap+08, -0x1.5f1f62c2dd766p+13, -0x1.10b072a5f29acp+14, 0x1.69f320e8c21dp+09, 0x1.b4ceb3302359cp+08, -0x1.bd7fdac9118e3p+08, -0x1.014b95d2369adp+14, -0x1.8fa6200709de8p+14})
	b := mat.NewDense(5, 1, []float64{0x1.9f53469d01552p-01, -0x1.62cedcf6b771dp-02, -0x1.fe3c6ce22a5dfp-01, -0x1.7e48c2871ad4p-03, 0x1.cb1b122dc7a8cp-01})
	c := mat.NewDense(1, 5, []float64{0x1.0ac1c79f0c403p-13, -0x1.4c1495033ec88p-16, -0x1.dfd5b8185e5dbp-14, 0x1.894573980f2adp-14, 0x1.c31b8f3772cadp-15})
	d := mat.NewDense(1, 1, []float64{-0x1.1366d80dddd6ap+01})
	sys, err := New(a, b, c, d, 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	if res.RHPPoles != 0 || res.RHPZerosCL != 2 {
		t.Fatalf("RHPPoles=%d RHPZerosCL=%d, want 0 and 2", res.RHPPoles, res.RHPZerosCL)
	}
}

// The closed-loop check on a widened indent takes the eigenvalues of a
// graded A − BC/(1+D) balanced first (PAOVL7): [[1, 2^800], [2^-800, -5]]
// is similar to [[1, 1], [1, -5]], with eigenvalues -2±√10, but xGEEV on
// the stored matrix flushes 2^-800 and returns 1 and -5. The pole near
// 1.162 lies in the ring [1.1, 1.29] by far more than its rounding; 1 does
// not.
func TestNyquistClosedLoopGrownIndentGraded(t *testing.T) {
	s := math.Ldexp(1, 800)
	sys, err := New(
		mat.NewDense(2, 2, []float64{1, s, 1 / s, -5}),
		mat.NewDense(2, 1, nil),
		mat.NewDense(1, 2, nil),
		mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	poles := []complex128{0, complex(-2-math.Sqrt(10), 0)}
	bd := nyquistBoundary{
		continuous: true,
		clusters:   []boundaryCluster{{w0: 0, spread: 0.275}},
		cluster:    []int{0, -1},
		errs:       []float64{0.65, 0},
		errCap:     1,
		grow:       true,
	}
	if r, r0 := bd.indentRadius(0, poles); !(r0 > 1.05 && r0 < 1.15 && r > 1.25 && r < 1.3) {
		t.Fatalf("ring [%g, %g], want about [1.1, 1.29]", r0, r)
	}
	if !bd.closedLoopInGrownIndent(newClosedLoopEigenvalues(sys), poles) {
		t.Fatal("closed-loop pole near 1.162 inside the widened ring not reported")
	}
}

// A time-scaled loop (axis-hid/85-unobs timeABC, PAOVL7) whose B·C reaches
// 2^1119: the closed-loop check scales A − BC/(1+D) by a power of two
// instead of giving up on the overflow, and no exact closed-loop pole
// (-5.2e152, the rest near 1e168) lies in the widened ring. A closed-loop
// disk straddles the axis inside the base indentation, so the count comes
// back with ErrAccuracyUnverified (K5S6VG).
func TestNyquistClosedLoopCheckScalesOverflow(t *testing.T) {
	sys, err := New(
		mat.NewDense(6, 6, []float64{-0x1.1883c545f5306p+561, 0x1.9e7771098bca7p+559, 0x1.b436f286371b1p+558, -0x1.a34e72dd0b0d7p+559, 0x1.f6e5c201fd5ffp+558, 0x1.6b2386afa266fp+559, 0x1.745dee26f4e39p+556, -0x1.a8674e9a7b27ap+557, -0x1.41b11bce36f17p+556, -0x1.cc37e501c788fp+557, -0x1.2712b5a3567a7p+559, -0x1.97a89ab1d387fp+555, -0x1.cfebcde6d93ep+558, -0x1.7d78113e0b4c3p+557, -0x1.400989ab83544p+560, 0x1.52636f7f0c8f8p+561, 0x1.959bb25925feap+559, 0x1.54a9510758423p+560, -0x1.b1683b133ddb8p+559, 0x1.aac162c06266p+554, 0x1.2bfcb88d05b6p+555, -0x1.3d2133e98347ap+557, -0x1.047450b8cbfbep+558, -0x1.8f3ae3a83150bp+558, 0x1.d2224350b56ffp+558, 0x1.4299c5d36c0f1p+558, 0x1.50a65663ca607p+556, -0x1.ea35d5eec77ebp+559, -0x1.6f600fa15b6f5p+560, -0x1.f89175c288d81p+558, 0x1.7c9f05589ab93p+557, 0x1.fc7ec9b72fdb5p+558, 0x1.e03b4cd93d6f7p+556, -0x1.ebf4a1eba21efp+558, -0x1.61f68e8381ad7p+560, -0x1.07aaf3b5dc76ep+561}),
		mat.NewDense(6, 1, []float64{0x1.0151fe028d5c2p+559, 0x1.f5cdd10f77b7ap+558, 0x1.37385f83154fep+559, 0x1.2890286685662p+560, 0x1.820f2d011bb3cp+560, 0x1.05863a6159c9dp+560}),
		mat.NewDense(1, 6, []float64{0x1.eed0afc1a9d34p+559, 0x1.3e498bb801fb9p+559, 0x1.6f2ba23227958p+558, -0x1.832cccf42bf5ep+560, -0x1.3d34c5d95870fp+560, -0x1.4991074145a6ep+553}),
		mat.NewDense(1, 1, []float64{0x0p+00}), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Nyquist: %v", err)
	}
	if res.RHPPoles != 0 || res.RHPZerosCL != 1 {
		t.Fatalf("Nyquist RHPPoles=%d RHPZerosCL=%d, want 0 and 1", res.RHPPoles, res.RHPZerosCL)
	}
}

// A pole beside one near -2.6e15 (nse-twin/1752, PAOVL7) makes the
// narrow contour singular, and the widened indentation [2.3, 27.2] around
// the boundary cluster holds two exact closed-loop poles (at 2.8 and 7.0
// from its centre) beyond their rounding: the closed-loop count is not
// resolved, so the result comes with ErrAccuracyUnverified.
func TestNyquistClosedLoopInGrownIndentUnverified(t *testing.T) {
	sys, err := New(
		mat.NewDense(4, 4, []float64{-0x1.273583958f4afp-01, -0x1.17b4b76439ad3p+00, -0x1.8c60d0d58e53p-02, 0x1.2965809cda12fp-01, 0x0p+00, 0x1.58a60419358dep-03, 0x1.069ef85ca36bep-02, 0x1.674fd1e37caa2p+01, 0x0p+00, 0x0p+00, -0x1.844ac047a2a3dp-06, -0x1.621ce1ab80da4p+01, 0x0p+00, 0x0p+00, 0x0p+00, -0x1.25ef231eaf941p+51}),
		mat.NewDense(4, 1, []float64{-0x1.dd9c365e7192ap-01, 0x1.49ef4692cd4f7p+02, -0x1.425236c9eead8p-01, 0x1.420efea6aae1ap+51}),
		mat.NewDense(1, 4, []float64{0x1.84082848c55ebp+00, 0x1.f9e8a5e7e5a26p-03, -0x1.90d936b86272cp-04, -0x1.2aad3682222e9p+00}),
		mat.NewDense(1, 1, []float64{0x1.9b3cd050c991bp-01}), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if !errors.Is(err, ErrAccuracyUnverified) || res == nil {
		t.Fatalf("Nyquist: %v, want result with ErrAccuracyUnverified", err)
	}
	if res.RHPPoles != 0 {
		t.Fatalf("Nyquist RHPPoles = %d, want 0", res.RHPPoles)
	}
}

// A closed-loop pole within rounding of the axis (nse-rot/1460 ovf, PAOVL7;
// exact closed loop −4.6 against a stored-data rounding near 2^49) makes the
// winding come out as −1 with no RHP pole: a negative closed-loop count is
// never a count of anything, so Nyquist must not return it.
func TestNyquistNegativeClosedLoopCountRefused(t *testing.T) {
	sys, err := New(
		mat.NewDense(2, 2, []float64{-0x1.e1c574543f309p+46, -0x1.cde649301d76dp+48, -0x1.cde649301d767p+48, -0x1.bad8f2fe5297p+50}),
		mat.NewDense(2, 1, []float64{-0x1.bdf1727d5e49bp+600, -0x1.ab8c9956b0138p+602}),
		mat.NewDense(1, 2, []float64{-0x1.e06d3a0b9a666p+391, 0x1.85b19382abe6ep+391}),
		mat.NewDense(1, 1, []float64{-0x1.205b039087018p+942}), 0)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if err != nil {
		if !errors.Is(err, ErrSingularTransform) && !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("Nyquist: %v, want ErrSingularTransform", err)
		}
		return
	}
	if res.RHPZerosCL < 0 {
		t.Fatalf("Nyquist RHPZerosCL = %d (Encirclements %d, RHPPoles %d) with nil error", res.RHPZerosCL, res.Encirclements, res.RHPPoles)
	}
}
