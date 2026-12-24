package controlsys

import (
	"errors"
	"math"
	"testing"
)

func descriptorFromTriplets(t *testing.T, n int, anz, enz [][3]float64, b, c []float64, d, dt float64) *System {
	t.Helper()
	a, e := make([]float64, n*n), make([]float64, n*n)
	for _, v := range anz {
		a[int(v[0])*n+int(v[1])] = v[2]
	}
	for _, v := range enz {
		e[int(v[0])*n+int(v[1])] = v[2]
	}
	return descriptorFromSlices(t, n, 1, 1, a, b, c, []float64{d}, e, dt)
}

// KQVXXL: a descriptor whose pencil −A is ill-conditioned at DC fell
// through to the evaluation route and returned −22587.738920778414 with a
// nil error (OECG2I census band-series2/er 20.1, E = I + U/2 non-diagonal,
// A non-symmetric). The exact solve of the pencil decides it.
func TestDCGainDescriptorIllConditionedPencilExactGain(t *testing.T) {
	a := []float64{-0.062321557222830004, -33.040195914735044, 0.14584494763772893, -0.8645644279475685, 0.7856601555390705, -2.3836271301680236, 0.01052212111673384, -0.06237248809154187, 0.1469909311031274, 7.260349861110233, -0.032072380384298604, 0.18998193111713915, -0.07093960360766827, -222.716468841552, 0.9831418977233473, -5.827832769981412}
	b := []float64{1.1730845187417032, -0.10282942573771142, -0.06918628559469314, -0.06616129741221433}
	c := []float64{0, 38.21600200828384, 0, 1}
	e := []float64{1.1730845187417032, -0.062321557222830004, 0.18487822970748397, 0.14584494763772893, -0.10282942573771142, 0.7856601555390705, -0.0022196380548205608, 0.01052212111673384, -0.06918628559469314, 0.1469909311031274, 0.9098939661850487, -0.032072380384298604, -0.06616129741221433, -0.07093960360766827, -0.10829997596135021, 0.9831418977233473}
	sys := descriptorFromSlices(t, 4, 1, 1, a, b, c, []float64{0}, e, 0)
	if r := solveDCRegular(nil, sys.A, sys.B, sys.C, sys.D, 0, false); r.solveErr == nil {
		t.Fatal("−A is not ill-conditioned in double; the case misses the fall-through")
	}
	const want = -6577.782959800696
	if exact := dcGainExactFloat(t, sys); exact != want {
		t.Fatalf("exact gain %v, literal %v", exact, want)
	}
	g, err := sys.DCGain()
	if err != nil || math.Abs(g.At(0, 0)-want) > 1e-14*math.Abs(want) {
		t.Fatalf("DCGain = %v, %v; want %v, nil", g, err, want)
	}
}

// kqUnprovenPastExactCheck is an order-17 continuous descriptor, A
// non-symmetric and E non-diagonal: a nearly singular 2×2 block (cond ≈
// 2e14) coupled into a well-conditioned 15-state band. delta is the
// block's distance from singularity, 2⁻⁴⁴.
func kqUnprovenPastExactCheck(t *testing.T, delta float64) *System {
	anz := [][3]float64{{0, 0, -0.7}, {0, 1, -0.3}, {0, 2, 0.125}, {1, 0, -0.91}, {1, 1, -0.39 - delta}, {1, 3, 0.125}, {2, 2, -2}, {2, 3, 0.14116061834875884}, {3, 3, -3}, {3, 4, -0.19319112188899693}, {4, 2, 0.031113605876765864}, {4, 4, -4}, {4, 5, -0.17496867189838558}, {5, 3, 0.2498273471869794}, {5, 5, -2}, {5, 6, 0.16257196003927923}, {6, 4, 0.012605671951702806}, {6, 6, -3}, {6, 7, 0.20341843437677634}, {7, 5, -0.24762138022428912}, {7, 7, -4}, {7, 8, -0.1269741475976563}, {8, 6, -0.055938910046699104}, {8, 8, -2}, {8, 9, -0.22563865205254635}, {9, 7, 0.23783218469669568}, {9, 9, -3}, {9, 10, 0.0874878422391672}, {10, 8, 0.09755905882698654}, {10, 10, -4}, {10, 11, 0.24094884657102195}, {11, 9, -0.2207595477513547}, {11, 11, -2}, {11, 12, -0.0453222839674237}, {12, 10, -0.13619153085257626}, {12, 12, -3}, {12, 13, -0.24888015411962885}, {13, 11, 0.19692630674602946}, {13, 13, -4}, {13, 14, 0.0017687629999827343}, {14, 12, 0.17065323415810107}, {14, 14, -2}, {14, 15, 0.24918968404851644}, {15, 13, -0.1670623377270551}, {15, 15, -3}, {15, 16, 0.041838925075701736}, {16, 14, -0.19988880360236977}, {16, 16, -4}}
	enz := [][3]float64{{0, 0, 1}, {0, 1, 0.25}, {1, 0, -0.125}, {1, 1, 1}, {2, 2, 1}, {2, 3, 0.03529015458718971}, {3, 3, 1}, {3, 4, -0.04829778047224923}, {4, 2, 0.007778401469191466}, {4, 4, 1}, {4, 5, -0.043742167974596395}, {5, 3, 0.06245683679674485}, {5, 5, 1}, {5, 6, 0.04064299000981981}, {6, 4, 0.0031514179879257014}, {6, 6, 1}, {6, 7, 0.050854608594194085}, {7, 5, -0.06190534505607228}, {7, 7, 1}, {7, 8, -0.031743536899414074}, {8, 6, -0.013984727511674776}, {8, 8, 1}, {8, 9, -0.05640966301313659}, {9, 7, 0.05945804617417392}, {9, 9, 1}, {9, 10, 0.0218719605597918}, {10, 8, 0.024389764706746635}, {10, 10, 1}, {10, 11, 0.06023721164275549}, {11, 9, -0.055189886937838675}, {11, 11, 1}, {11, 12, -0.011330570991855925}, {12, 10, -0.034047882713144066}, {12, 12, 1}, {12, 13, -0.062220038529907214}, {13, 11, 0.049231576686507364}, {13, 13, 1}, {13, 14, 0.0004421907499956836}, {14, 12, 0.04266330853952527}, {14, 14, 1}, {14, 15, 0.06229742101212911}, {15, 13, -0.04176558443176377}, {15, 15, 1}, {15, 16, 0.010459731268925434}, {16, 14, -0.04997220090059244}, {16, 16, 1}}
	b := []float64{1, 0.3, 0.955336489125606, 0.8253356149096783, 0.6216099682706646, 0.3623577544766736, 0.0707372016677029, -0.2272020946930869, -0.5048461045998575, -0.7373937155412454, -0.904072142017061, -0.9899924966004454, -0.987479769908865, -0.8967584163341471, -0.7259323042001402, -0.4902608213406995, -0.21079579943077972}
	c := []float64{0.6, -0.9, 0.7833269096274833, 0.9320390859672264, 0.9974949866040544, 0.9738476308781953, 0.8632093666488737, 0.675463180551151, 0.42737988023383017, 0.1411200080598672, -0.1577456941432482, -0.4425204432948521, -0.6877661591839738, -0.8715757724135882, -0.977530117665097, -0.9961646088358407, -0.9258146823277323}
	return descriptorFromTriplets(t, 17, anz, enz, b, c, 0.05, 0)
}

// KQVXXL (OECG2I departure 4): above the exact check a descriptor solve
// the bound leaves unproven fell through to the evaluation route, which
// returned a gain off the exact one by more than its own rounding with a
// nil error. It is certified, by the exact solve up to order 20, or keeps
// the refined gain with ErrAccuracyUnverified.
func TestDCGainDescriptorUnprovenSolvePastExactCheck(t *testing.T) {
	sys := kqUnprovenPastExactCheck(t, 0x1p-44)
	r := solveDCRegular(nil, sys.A, sys.B, sys.C, sys.D, 0, true)
	if r.solveErr != nil || r.overflow || r.certified {
		t.Fatalf("solve %v, overflow %v, certified %v; want an unproven solve", r.solveErr, r.overflow, r.certified)
	}
	g, err := sys.DCGain()
	if g == nil {
		t.Fatalf("DCGain error %v without a value", err)
	}
	ex, _ := dcGainOwnRoundingExcess(sys, g)
	switch {
	case err == nil && ex > 0:
		t.Fatalf("DCGain = %v, nil; exceeds its own rounding of the exact %v by %g", g.At(0, 0), dcGainExactFloat(t, sys), ex)
	case err != nil && !errors.Is(err, ErrAccuracyUnverified):
		t.Fatalf("DCGain error %v; want nil or ErrAccuracyUnverified", err)
	case err != nil && !(math.Abs(g.At(0, 0)-dcGainExactFloat(t, sys)) <= 1e-6*math.Abs(g.At(0, 0))):
		t.Fatalf("DCGain = %v unverified; want the refined gain near %v", g.At(0, 0), dcGainExactFloat(t, sys))
	}
}

// Controls: the same order-17 model well away from singularity, and an
// order-4 pencil with the same non-diagonal E, keep a certified gain with
// a nil error.
func TestDCGainDescriptorCertifiedPastExactCheckStaysNil(t *testing.T) {
	sys := kqUnprovenPastExactCheck(t, 0.25)
	g, err := sys.DCGain()
	if err != nil {
		t.Fatalf("DCGain error %v; want a certified gain", err)
	}
	if ex, _ := dcGainOwnRoundingExcess(sys, g); ex > 0 {
		t.Fatalf("DCGain = %v exceeds its own rounding of %v by %g", g.At(0, 0), dcGainExactFloat(t, sys), ex)
	}
	for _, dt := range []float64{0, 0.1} {
		a := []float64{-0.7, -0.3, 0.2, -0.91, -1.4, 0.1, 0.05, 0.3, -2}
		e := []float64{1, 0.25, 0, -0.125, 1, 0.0625, 0, 0.5, 1}
		sys := descriptorFromSlices(t, 3, 1, 1, a, []float64{1, 0.3, -0.5}, []float64{0.6, -0.9, 0.4}, []float64{0.05}, e, dt)
		g, err := sys.DCGain()
		if err != nil {
			t.Fatalf("dt=%v: DCGain error %v; want a certified gain", dt, err)
		}
		if ex, _ := dcGainOwnRoundingExcess(sys, g); ex > 0 {
			t.Fatalf("dt=%v: DCGain = %v exceeds its own rounding by %g", dt, g.At(0, 0), ex)
		}
	}
}

// Control: an exact integrator of a continuous descriptor (A singular, E
// non-diagonal, A non-symmetric) keeps its infinite gain with a nil error.
func TestDCGainDescriptorExactIntegratorStaysInf(t *testing.T) {
	a := []float64{0, 0.5, 0, -1}
	e := []float64{1, 0.25, -0.125, 1}
	sys := descriptorFromSlices(t, 2, 1, 1, a, []float64{1, 1}, []float64{1, 0.5}, []float64{0}, e, 0)
	g, err := sys.DCGain()
	if err != nil || !math.IsInf(g.At(0, 0), 0) {
		t.Fatalf("DCGain = %v, %v; want Inf, nil", g, err)
	}
}

// KQVXXL: exactDCGainAtNonsingular proves x0·E − A singular at once where
// a row or column of it is exactly zero, as the descriptor route's
// integrator beside a regular block (OECG2I census F1intBesideRegular,
// dpar0) has; A non-symmetric, E non-diagonal, and A alone has no zero line.
func TestExactDCGainPencilZeroLine(t *testing.T) {
	e := []float64{1, 0.25, 0.5, -0.125, 1, 0.375, 0.0625, -0.5, 1}
	tests := []struct {
		name string
		a    []float64
		zero bool
	}{
		{"zero column", []float64{-0.7, 0.25, 0.3, 0.2, 1, -0.4, -0.6, -0.5, 0.9}, true},
		{"zero row", []float64{-0.7, 0.4, 0.3, -0.125, 1, 0.375, -0.6, 0.8, 0.9}, true},
		{"none", []float64{-0.7, 0.4, 0.3, 0.2, -1.4, -0.4, -0.6, 0.8, -0.9}, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			sys := descriptorFromSlices(t, 3, 1, 1, tc.a, []float64{1, 0.3, -0.5}, []float64{0.6, -0.9, 0.4}, []float64{0.05}, e, 0.1)
			if hasZeroLine(sys.A, 0) {
				t.Fatal("A alone has a zero line")
			}
			if got := pencilHasZeroLine(sys.E, sys.A, 1); got != tc.zero {
				t.Fatalf("pencilHasZeroLine = %v, want %v", got, tc.zero)
			}
			if _, _, ok := exactDCGainAtNonsingular(sys.E, sys.A, sys.B, sys.C, sys.D, 1); ok == tc.zero {
				t.Fatalf("exactDCGainAtNonsingular ok = %v; want %v", ok, !tc.zero)
			}
		})
	}
}
