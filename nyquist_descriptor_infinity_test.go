package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// singularE is I with its last row zeroed; chain moves the last 1 one
// column right (a nilpotent block, so the loop is improper).
func singularE(n int, chain bool) []string {
	e := make([]string, n*n)
	for i := range e {
		e[i] = "0x0p+00"
	}
	for i := range n - 1 {
		e[i*n+i] = "0x1p+00"
	}
	if chain {
		e[(n-2)*n+n-2], e[(n-2)*n+n-1] = "0x0p+00", "0x1p+00"
	}
	return e
}

func nyquistInfinityPlant(t *testing.T, n int, dt float64, chain bool, a, b, c []string) *System {
	t.Helper()
	sys, err := NewDescriptor(hexDense(t, n, n, a...), hexDense(t, n, 1, b...), hexDense(t, 1, n, c...), hexDense(t, 1, 1, "0x0p+00"), hexDense(t, n, n, singularE(n, chain)...), dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func assertNyquistClosedLoop(t *testing.T, sys *System, want int) {
	t.Helper()
	res, err := sys.Nyquist(nil, 0)
	if err != nil {
		t.Fatalf("Nyquist: %v", err)
	}
	if res.RHPZerosCL != want {
		t.Fatalf("RHPZerosCL = %d (N %d, P %d), want %d", res.RHPZerosCL, res.Encirclements, res.RHPPoles, want)
	}
	if res.Encirclements+res.RHPPoles != res.RHPZerosCL {
		t.Fatalf("N %d + P %d != Z %d", res.Encirclements, res.RHPPoles, res.RHPZerosCL)
	}
}

// Census sing/twin/5-true (73XYKT): L grows like s; the closed loop has the
// unstable root 58.63 that a chord closure at D misses.
func TestNyquistImproperContinuousClosedAtInfinity(t *testing.T) {
	sys := nyquistInfinityPlant(t, 5, 0, true, []string{
		"-0x1.a8c536fe1a8c6p+00", "0x1.901e573ac901dp-01", "-0x1.7b425ed097b4p-03", "0x0p+00", "0x0p+00",
		"0x1.ceb240795ceb2p-01", "-0x1.9203cae759203p-02", "-0x1.a8c536fe1a8d3p-06", "0x0p+00", "0x0p+00",
		"0x1.2f684bda12f68p-01", "-0x1.e573ac901e59cp-07", "-0x1.e573ac901e573p-01", "0x1.895da895da896p-02", "0x0p+00",
		"0x0p+00", "0x0p+00", "-0x1p-02", "0x1p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x1.4p-01", "0x0p+00", "0x1p+00",
	}, []string{"0x1.5555555555556p-02", "-0x1.5555555555555p-02", "-0x1.5555555555555p+00", "-0x1.4p+00", "-0x1.8p-02"},
		[]string{"0x1.c71c71c71c72p-04", "-0x1.238e38e38e38ep+01", "0x1.c71c71c71c71cp-03", "-0x1.ep-06", "-0x1.8p+00"})
	assertNyquistClosedLoop(t, sys, 1)
}

// Census sing/planted/32 (73XYKT): proper with singular E, L(∞) = −1.31
// while D = 0, so closing the contour at D crosses −1; exact closed loop
// stable.
func TestNyquistSingularProperClosedAtLimit(t *testing.T) {
	sys := nyquistInfinityPlant(t, 4, 0, false, []string{
		"-0x1.3fb64ecd11c46p+35", "0x0p+00", "0x0p+00", "0x0p+00",
		"-0x1.93e6ebf6221d8p-03", "-0x1.377ff00494dccp+00", "0x0p+00", "0x1.b0c99fb02120cp-46",
		"-0x1.b23844f9840eap-04", "0x1.81c070826be27p-05", "-0x1.f8c2f007c5e92p+45", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x1.cp+00", "-0x1p+00",
	}, []string{"-0x1.425826b2f8be4p+35", "-0x1.b7707e3b8585ep+01", "-0x1.c6486bb6757d9p+44", "-0x1.cp-01"},
		[]string{"-0x1.b4c60da2bdfa7p-01", "0x1.254c735df637dp-03", "-0x1.4c9e253165208p+00", "0x1.8p+00"})
	assertNyquistClosedLoop(t, sys, 0)
}

// Census sing/twin/0-false (73XYKT): discrete L with a pole at z = ∞, which
// lies outside the unit circle; the exact closed loop has one unstable root.
func TestNyquistImproperDiscreteCountsPoleAtInfinity(t *testing.T) {
	sys := nyquistInfinityPlant(t, 5, 0.1, true, []string{
		"0x1p+00", "0x1.6666666666666p-01", "0x1.999999999999ap-03", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x1.3333333333333p-01", "0x1.3333333333333p-02", "-0x1.8p-01", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x1p-01", "0x0p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x1p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x0p+00", "0x0p+00", "0x1p+00",
	}, []string{"0x1p+00", "0x1p+00", "0x0p+00", "-0x1p+00", "0x1p-03"},
		[]string{"0x1p+00", "-0x1p-01", "0x1p+01", "0x1.6p+00", "-0x1.2p+00"})
	assertNyquistClosedLoop(t, sys, 1)
}

// Census sing/kalman-d8/9/3.2.0 (73XYKT): L(∞) = −1, so the closed loop has
// one finite root fewer than the loop and a root near infinity may fall on
// either side of the unit circle.
func TestNyquistIllPosedAtInfinity(t *testing.T) {
	sys := nyquistInfinityPlant(t, 6, 0.1, false, []string{
		"-0x1.314a73101b0ecp-01", "0x1.9c4cbd4253436p-19", "-0x1.3112d8e27f64bp-04", "0x0p+00", "0x0p+00", "0x0p+00",
		"-0x1.65153e93f02f3p+13", "-0x1.abc4b1d929c5fp-04", "-0x1.f37c4b1193dd5p+11", "0x0p+00", "0x0p+00", "0x1.3fcb7870c2d6ep-32",
		"0x1.bd645fb308c6dp-01", "0x1.372d31ff848e1p-18", "0x1.8776d7b00e4c8p-04", "0x0p+00", "0x0p+00", "0x0p+00",
		"-0x1.fa9fe87a2afd5p+17", "-0x1.1e86ac1ef041ep-02", "0x1.360601ace23b1p+16", "0x1.9c4f99e5ce73dp+00", "-0x1.1267fdf99d61dp+27", "0x0p+00",
		"-0x1.00a60a73f35b6p-16", "0x1.07914c6fe6fcbp-27", "0x1.39d1fe0bb5634p-15", "-0x1.c9398108259bbp-28", "-0x1.c1d969d817771p+00", "0x0p+00",
		"0x0p+00", "0x0p+00", "0x1.4p-01", "0x0p+00", "0x0p+00", "-0x1p+00",
	}, []string{"0x1.0b465cb5fb7b3p+13", "0x1.492b5c9b73e65p+29", "-0x1.b9b2f74a8340dp+11", "0x1.3365a923f8954p+32", "-0x1.40ec20e1a6de8p+01", "-0x1p-01"},
		[]string{"-0x1.7eafada88c5fdp+25", "0x1.8fdd51c22fd46p+09", "0x1.be02ea124a3b2p+24", "0x0p+00", "0x0p+00", "0x1p+01"})
	if res, err := sys.Nyquist(nil, 0); !errors.Is(err, ErrSingularTransform) {
		t.Fatalf("Nyquist = %v, %v; want ErrSingularTransform", res, err)
	}
}

func nyquistImproperRamp(t *testing.T, c string) *System {
	t.Helper()
	sys, err := NewDescriptor(hexDense(t, 2, 2, "0x1p+00", "0x0p+00", "0x0p+00", "0x1p+00"), hexDense(t, 2, 1, "0x0p+00", "0x1p+00"),
		hexDense(t, 1, 2, c, "0x0p+00"), hexDense(t, 1, 1, "-0x1p+01"), hexDense(t, 2, 2, "0x0p+00", "0x1p+00", "0x0p+00", "0x0p+00"), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

// L(s) = −2 − c·s with c = −2^-20: no finite open-loop pole, closed-loop
// root 2^20, beyond every open-loop pole, so the closing arc must clear the
// closed-loop poles too.
func TestNyquistImproperClosedLoopRootBeyondLoopPoles(t *testing.T) {
	assertNyquistClosedLoop(t, nyquistImproperRamp(t, "-0x1p-20"), 1)
}

// L = 1/(s−1) − 1 + d (A = I, E = diag(1, 0), B = Cᵀ = [1; 1]) under
// rotations of angle 1.1 and 1.87, rounded: E is within rounding of the
// singular E, index 1. The closed-loop root is 1 − 1/d, and 1 + L tends to
// d. For d = −2^-10 the drift between the stored and singular-E models on
// the arc 10·2^10 stays far below |1+L|; for d = −2^-36 it does not.
func nyquistRotatedIndexOne(t *testing.T, d string) *System {
	t.Helper()
	sys, err := NewDescriptor(
		hexDense(t, 2, 2, "0x1.6f91fcbedb5f8p-01", "0x1.646bd686fecc7p-01", "-0x1.646bd686fecc7p-01", "0x1.6f91fcbedb5f8p-01"),
		hexDense(t, 2, 1, "-0x1.c01d29193655fp-02", "0x1.58450a7c889ep+00"),
		hexDense(t, 1, 2, "-0x1.4015af132f94bp+00", "0x1.5255f8d11e492p-01"),
		hexDense(t, 1, 1, d),
		hexDense(t, 2, 2, "-0x1.11d2324e64b95p-03", "0x1.bbd89f2926678p-02", "-0x1.0cff0de4d7316p-02", "0x1.b4068952748ddp-01"), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func TestNyquistNearSingularEArcWithinResolution(t *testing.T) {
	assertNyquistClosedLoop(t, nyquistRotatedIndexOne(t, "-0x1p-10"), 1)
}

// Census nsd/10 (73XYKT): stored E nonsingular, within rounding of a
// singular E; Poles drops the pole near 2e15 and closed-loop Poles the
// unstable root 7.3e15. The count is that of the singular-E model, which
// has both at infinity: the stored model's exact count is 2.
func TestNyquistNearSingularECountsSingularModel(t *testing.T) {
	sys, err := NewDescriptor(hexDense(t, 4, 4,
		"0x1.668a1ededf562p-04", "-0x1.6feedc1cb3195p-03", "0x1.df17f10c3611cp-02", "-0x1.7030fa5e73897p-01",
		"-0x1.bed4b7e68e436p-01", "-0x1.008c4ca97ae2fp-02", "0x1.a35a7f1097dcp-01", "-0x1.0eae266273353p+00",
		"-0x1.712268575d909p+00", "-0x1.6a579ea216713p-01", "-0x1.81d6e14c0d34p+00", "0x1.6c77bdadd4cdep-04",
		"-0x1.f530f26833dacp-01", "0x1.0abfab30de264p-06", "-0x1.ab5127fff8545p-02", "-0x1.50c7a7195f074p+01"),
		hexDense(t, 4, 1, "-0x1.4f08120e37bf8p+00", "-0x1.f2d5c281eae6ap-02", "-0x1.3eb55b0bd7f27p-01", "-0x1.5d9543bcc1f15p-02"),
		hexDense(t, 1, 4, "-0x1.77d2cb44dd74cp-01", "-0x1.055b4c391788p+00", "0x1.4ac51e987343bp+00", "0x1.236bb005bb994p-07"),
		hexDense(t, 1, 1, "-0x1.1c951d8cc2108p+00"),
		hexDense(t, 4, 4,
			"-0x1.5e2e9f5d73328p-08", "0x1.550c5f2589732p-03", "-0x1.559f18b86aed8p-03", "0x1.7337a660f8804p-03",
			"-0x1.d57b6c39fabc8p-02", "0x1.681f3a98537cfp-01", "0x1.2ec4689b71d0cp-01", "0x1.91bd8a3d11b09p-02",
			"0x1.3a9c7ac0de08fp-01", "0x1.eef50e0a7151dp-03", "-0x1.798350c4ea39ap-05", "-0x1.ef0ccff913035p-02",
			"0x1.a337c3ac64079p-02", "0x1.035502acc0af7p-03", "-0x1.95532804d1f47p-01", "0x1.1c9af22f28221p-03"), 0)
	if err != nil {
		t.Fatal(err)
	}
	assertNyquistClosedLoop(t, sys, 1)
}

// A = I, E = diag(1, 0, 0), B = Cᵀ = [1; 1; 1], d = 1 − 2^-20 under random
// rotations, rounded: two poles dropped, E within rounding of a singular E of
// nullity 2, so the infinite eigenvalue is semisimple (index 1) and the
// closed-loop root 1 + 2^20 is resolved.
func TestNyquistNearSingularESemisimpleInfinityResolved(t *testing.T) {
	sys, err := NewDescriptor(
		hexDense(t, 3, 3, "0x1.6f42a10f289b5p-01", "-0x1.5cd8df5d83928p-02", "0x1.373116ed9d25p-01", "0x1.6348dd5d2ab45p-01", "0x1.b64a5e43c6a36p-02", "-0x1.28775732d1e65p-01", "-0x1.0196043558c43p-04", "0x1.ac98f27dc3938p-01", "0x1.163aae1c777d6p-01"),
		hexDense(t, 3, 1, "0x1.1b46dff46da0cp+00", "-0x1.2e68fac89586ep-02", "0x1.4ca2baa5ac365p+00"),
		hexDense(t, 1, 3, "0x1.03a1a294f6096p-01", "0x1.2b2cb33489b5fp-01", "0x1.8cb5fc5e96514p+00"),
		hexDense(t, 1, 1, "0x1.ffffep-01"),
		hexDense(t, 3, 3, "0x1.f47f8f0999672p-04", "-0x1.40ae135011ddbp-03", "-0x1.176d8ab79e12dp-03", "0x1.a114f732aa809p-03", "-0x1.0b3bbac2b98e1p-02", "-0x1.d1b691dcb21f5p-03", "-0x1.caca431e21f3fp-02", "0x1.25f4e70965b5fp-01", "0x1.002469d2fb914p-01"), 0)
	if err != nil {
		t.Fatal(err)
	}
	assertNyquistClosedLoop(t, sys, 1)
}

// Discrete: A = I/2, E = diag(1, 0), B = Cᵀ = [1; 1] under the rotations
// above, dt 0.1: 1 + L tends to d − 1 and the closed-loop root is 0.5 +
// 1/(1 − d).
func nyquistRotatedIndexOneDiscrete(t *testing.T, d string) *System {
	t.Helper()
	sys, err := NewDescriptor(
		hexDense(t, 2, 2, "0x1.6f91fcbedb5f8p-02", "0x1.646bd686fecc7p-02", "-0x1.646bd686fecc7p-02", "0x1.6f91fcbedb5f8p-02"),
		hexDense(t, 2, 1, "-0x1.c01d29193655fp-02", "0x1.58450a7c889ep+00"),
		hexDense(t, 1, 2, "-0x1.4015af132f94bp+00", "0x1.5255f8d11e492p-01"),
		hexDense(t, 1, 1, d),
		hexDense(t, 2, 2, "-0x1.11d2324e64b95p-03", "0x1.bbd89f2926678p-02", "-0x1.0cff0de4d7316p-02", "0x1.b4068952748ddp-01"), 0.1)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func TestNyquistNearSingularEDiscreteOuterCircle(t *testing.T) {
	assertNyquistClosedLoop(t, nyquistRotatedIndexOneDiscrete(t, "0x1.ep-01"), 1)
}

// L = 1/(s−a0) + D − c·s with E = blkdiag(1, [0 1; 0 0]) exactly singular
// (index 2), c = −2^-k. The closed loop has an unstable root near
// 2^(k+1).
func nyquistImproperHugeRoot(t *testing.T, k int, dt float64) *System {
	t.Helper()
	a0, d := -1.0, -3.0
	if dt > 0 {
		a0, d = 0.5, -4
	}
	sys, err := NewDescriptor(
		mat.NewDense(3, 3, []float64{a0, 0, 0, 0, 1, 0, 0, 0, 1}),
		mat.NewDense(3, 1, []float64{1, 0, 1}),
		mat.NewDense(1, 3, []float64{1, -math.Ldexp(1, -k), 0}),
		mat.NewDense(1, 1, []float64{d}),
		mat.NewDense(3, 3, []float64{1, 0, 0, 0, 0, 1, 0, 0, 0}), dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func TestNyquistImproperHugeClosedLoopRoot(t *testing.T) {
	for _, dt := range []float64{0, 0.1} {
		assertNyquistClosedLoop(t, nyquistImproperHugeRoot(t, 30, dt), 1)
	}
}

func TestNyquistDescriptorClosedLoopCount(t *testing.T) {
	for _, tc := range []struct {
		dt, a, c float64
		want     int
		ok       bool
	}{
		{0, -1, -1, 0, false},
		{0.1, 0, 1, 0, false},
		{0.1, 0, -1, 0, false},
		{0.1, 0, 2, 1, true},
		{0.1, 0, -0.5, 0, true},
	} {
		sys, err := NewDescriptor(
			mat.NewDense(2, 2, []float64{tc.a, 1, 0, 1}),
			mat.NewDense(2, 1, []float64{1, 0}),
			mat.NewDense(1, 2, []float64{tc.c, 0}),
			mat.NewDense(1, 1, nil),
			mat.NewDense(2, 2, []float64{1, 0, 0, 0}), tc.dt)
		if err != nil {
			t.Fatal(err)
		}
		if !tc.ok {
			if res, err := sys.Nyquist(nil, 0); res != nil || !errors.Is(err, ErrSingularTransform) {
				t.Errorf("%+v: boundary root: Nyquist = %v, %v; want nil, ErrSingularTransform", tc, res, err)
			}
			continue
		}
		if res, err := sys.Nyquist(nil, 0); err != nil || res.RHPZerosCL != tc.want {
			t.Errorf("%+v: Nyquist = %+v, %v", tc, res, err)
		}
	}
}

// A near-defective pair lies just outside the unit circle. Its computed
// poles can both fall inside. The exact closed-loop polynomial has four
// roots outside, while the walk alone gave two on arm64.
func TestNyquistDiscreteNearDefectiveCluster(t *testing.T) {
	e := eyeDense(10)
	e.Set(8, 8, 0)
	sys, err := NewDescriptor(
		mat.NewDense(10, 10, []float64{
			0x1.dcdab57de502ep+03, -0x1.56a9adeb9d9cap+05, -0x1.92d2e3b9f9d58p+02, 0x1.0d35a7e6b3985p+03,
			-0x1.ebc6a85951091p+05, 0x1.83ce8f95ecca4p+02, -0x1.8fa5f5d571131p+03, -0x1.326ba253a9fefp+03,
			0x1.5ab5aaaa83f1cp-09, -0x1.7f36c714b57b4p-09, 0x1.35587afd9066ap+04, -0x1.cb3a76c99be0bp+05,
			-0x1.20211b5ab7d61p+03, 0x1.6247a2a14a7bbp+03, -0x1.452d31f096d65p+06, 0x1.23e2aadcc82dp+03,
			-0x1.048a1d3e117b6p+04, -0x1.94b5ce93c4a6cp+03, 0x1.154e75f1c0e95p-09, -0x1.3280e63dbe113p-09,
			0x1.74975572e310ap+01, -0x1.0079b46b6e5d6p+04, 0x1.eab8c5f46032bp-02, 0x1.4825cd679eefep+02,
			-0x1.3f3200a6acd17p+04, 0x1.c07b2a3ab427ep+00, -0x1.294c7a597c877p+02, -0x1.57e98b86ecd5cp+01,
			0x1.d2626f6d7d2c7p-09, -0x1.01be9d35e9f5ap-08, 0x1.d746588aecd38p+01, -0x1.920788ab58ad2p+03,
			-0x1.489ec5f4fa247p+01, 0x1.6570ed5834793p+01, -0x1.074875593267ap+04, 0x1.331af7f4071b6p+01,
			-0x1.cfdeb0439d9ffp+01, -0x1.257dae2537a5bp+01, -0x1.67d25fb782a09p-14, 0x1.8db4e7d85bc21p-14,
			-0x1.eb6393b11cfabp+03, 0x1.7e468f1e7a672p+05, 0x1.af12680a9aa09p+02, -0x1.314a416e778fbp+03,
			0x1.0a886101bb5f1p+06, -0x1.cd9f88b68ded9p+02, 0x1.aeb00fc2c2f21p+03, 0x1.495fa45606806p+03,
			-0x1.c25fad1947054p-11, 0x1.f1caeb53ed79fp-11, 0x1.ffb55f74a6c6fp+02, -0x1.29ab4076f91e1p+04,
			-0x1.062deb066e0dfp+02, 0x1.280ea5abfed8fp+01, -0x1.b63f6d6641ff2p+04, 0x1.ec739e39c4e6ap+01,
			-0x1.5dd6e8ac93646p+02, -0x1.2520a20d03a3ep+02, 0x1.0721f2b5cb151p-08, -0x1.22d6592120b16p-08,
			0x1.e8fa1bd121476p+04, -0x1.77ae21fb75cb4p+06, -0x1.c147c89dae68bp+03, 0x1.17ba8696e66c2p+04,
			-0x1.04fe91f1e2765p+07, 0x1.bdd90c24905b9p+03, -0x1.a95e6574ce751p+04, -0x1.4cab710fd6aa8p+04,
			-0x1.f30cc461967acp-09, 0x1.13cc019f1a8d7p-08, -0x1.c2ab817c1921fp+01, 0x1.4739586315119p+03,
			0x1.570a0456bbb8ep+01, -0x1.71eb28043db9ep-01, 0x1.dfdfd9d82ce83p+03, -0x1.2e179888e8525p+01,
			0x1.6b9b4c0b52c73p+01, 0x1.9f147c1bf893bp+01, 0x1.46d9c9a94a67cp-08, -0x1.6943a0ad6f0acp-08,
			-0x1.bf75114c0ee07p-08, -0x1.d34149f73def1p-08, 0x1.d2bd80c22af7p-07, 0x1.6c77ab963dd84p-08,
			0x1.fefb3ab5b2932p-11, -0x1.2abb720a4b89ap-07, 0x1.c5f3fae31363fp-12, 0x1.2176f21e72175p-08,
			-0x1.fdb8fe09aa0b3p-01, -0x1.4232174623b8ap-08, 0x1.b81d37a1a7603p-07, 0x1.cb9643c58831ep-07,
			-0x1.cb14a438a9158p-06, -0x1.667c79bc7c1ep-07, -0x1.f69880b771048p-10, 0x1.25d46aa6df7a3p-06,
			-0x1.be80d70552a1fp-11, -0x1.1cb6da099293ep-07, -0x1.1eb851eb851ecp-07, 0x1p+00,
		}),
		mat.NewDense(10, 1, []float64{
			-0x1.7c9a3c85826e2p-02, -0x1.306a2f36dde79p-02, -0x1.fff9eca79f1a1p-02, 0x1.8aff14bb09e3cp-07,
			0x1.ee667cf98249p-04, -0x1.20daf6c3e52c4p-01, 0x1.11eadc6ca9ea8p-01, -0x1.66cd611586157p-01,
			-0x1.4p-01, 0x0p+00,
		}),
		mat.NewDense(1, 10, []float64{
			0x1.57d6d3764ac32p+00, 0x1.670d64f25266fp+00, -0x1.66a8204c4418dp+01, -0x1.18113f1b40f77p+00,
			-0x1.88a7248f504b8p-03, 0x1.cb1be6a4bd2efp+00, -0x1.5cd4a7fc288e8p-04, -0x1.bcddb4aef507p-01,
			-0x1.cp-01, -0x0p+00,
		}), mat.NewDense(1, 1, nil), e, 0.01)
	if err != nil {
		t.Fatal(err)
	}
	res, err := sys.Nyquist(nil, 0)
	if res == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Nyquist: %v", err)
	}
	if err == nil && (res.RHPZerosCL != 4 || res.RHPPoles != 2) {
		t.Fatalf("P=%d, Z=%d, err=%v; want Z=4, P=2 or an accuracy warning", res.RHPPoles, res.RHPZerosCL, err)
	}
}
