package controlsys

import (
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// keptAxisRepro is a stored model and a Reduce cut of it (unscaled), frozen
// from the census (W2CJG5; hash the census cut hash, arm64 except 44-unobs,
// amd64), whose kept-axis window the exact gate judges on the exact model
// eigenvalue and on three balancings of the model and the cut, and an
// oscillator whose uncontrollable mode is cut exactly. axis is whether the
// window must stay.
type keptAxisRepro struct {
	name, hash string
	axis       bool
	a, b, c    *mat.Dense
	dt         float64
	ra, rb, rc *mat.Dense
}

var keptAxisRepros = []keptAxisRepro{
	{
		name: "37-unobs ovf eq", hash: "6a261bfd", axis: false,
		a:  mat.NewDense(4, 4, []float64{-0x1.32e43f05d2b28p-02, 0x1.5696641b6405dp-02, 0x1.439aa4785a00cp-03, -0x1.41e1741271e37p-01, 0x1.f59dfc24add21p+00, -0x1.21cfd8f7056ccp+00, 0x1.ab2beb5925f12p-01, 0x1.a92810f51569fp-02, -0x1.f191526dbd456p-01, 0x1.e3b58cc763a4fp-02, -0x1.090803641476ap-01, 0x1.2eedeb0844fe5p-04, -0x1.1c91d2ebf704dp-02, 0x1.29c18768447b3p-01, 0x1.3a7aed3299702p-01, -0x1.aed1a7c64506ap+00}),
		b:  mat.NewDense(4, 1, []float64{0x1.042df84832437p-01, -0x1.21bb66fc13331p-03, -0x1.cb61b5f5111d9p-02, -0x1.c54a5e69ed15cp-01}),
		c:  mat.NewDense(1, 4, []float64{0x1.610f43e61ba8ap-01, -0x1.77bb000cae905p-02, -0x1.84be570a5c37fp-03, 0x1.ab42f52238c31p-02}),
		dt: 0,
		ra: mat.NewDense(3, 3, []float64{0x1.b2c24f1f1e6c2p-07, 0x1.0966f3b79cc38p-03, -0x1.74ff45d6c565dp-02, 0x1.22d5dbc19f924p-05, -0x1.75c6f8683b90dp-03, 0x1.7b1f0e09988dap-02, -0x1.8b6f3883d35p-56, 0x1.f5d1dfbece70ep-01, -0x1.186f2d3d280c5p+01}),
		rb: mat.NewDense(3, 1, []float64{-0x1.a8213661a95d6p-11, -0x1.643e7164aaa2fp-08, -0x1.a04ba2d358dadp-11}),
		rc: mat.NewDense(1, 3, []float64{-0x1.dee6dddf9e472p-49, -0x1.94e31051069c4p-49, -0x1.2968932f75dfp+07}),
	},
	{
		name: "37-unc none eq", hash: "aed8c76d", axis: false,
		a:  mat.NewDense(4, 4, []float64{-0x1.32e43f05d2b27p-02, 0x1.df073fd683183p+00, -0x1.8c3cfcc1346e9p-01, 0x1.0eec90aaa2072p-03, 0x1.b0f155540eedap-02, -0x1.21cfd8f7056ccp+00, 0x1.4a519c46034a3p-02, 0x1.92660a8d17761p-02, -0x1.46dac8e7256a9p-05, 0x1.f7dde399d61e8p-01, -0x1.090803641476ap-01, 0x1.5d090f6c03ba2p-02, -0x1.09f2c0d98af3cp+00, 0x1.35228a9c43751p-01, 0x1.63a845bb4065cp-02, -0x1.aed1a7c64506bp+00}),
		b:  mat.NewDense(4, 1, []float64{0x1.0ab093d7dae31p-01, 0x1.2aeccf08e70cp-05, -0x1.1ac7e0b29c811p-01, -0x1.9813340d877efp-01}),
		c:  mat.NewDense(1, 4, []float64{0x1.5a8ca8567309p-01, -0x1.16fb26b5ea85bp-01, -0x1.60c4805418ddap-04, 0x1.50d4a0696d958p-02}),
		dt: 0,
		ra: mat.NewDense(3, 3, []float64{-0x1.7427c44dfae05p-02, -0x1.ee20be7caa08cp-01, 0x1.ab4e2a1e96f2ep-02, -0x1.7f871e07b36efp-01, -0x1.f5a8c7458d155p+00, 0x1.931de30046b5bp-01, -0x1.15d5e11352f79p-54, 0x1.83c1155f18322p-04, -0x1.2fdf9201b010ep-05}),
		rb: mat.NewDense(3, 1, []float64{-0x1.1a679e75b6be4p+00, 0x1.6c3d1ea3bfa69p-54, -0x1.ba2cd4230eee6p-54}),
		rc: mat.NewDense(1, 3, []float64{-0x1.b6699fdf2e947p-04, 0x1.6530bc2df64adp-01, -0x1.72ba2a3b7f789p-02}),
	},
	{
		name: "37-unc gradR eq", hash: "c2ae7cbc", axis: false,
		a:  mat.NewDense(4, 4, []float64{-0x1.32e43f05d2b27p-02, 0x1.df073fd683183p+00, -0x1.8c3cfcc1346e9p-01, 0x1.0eec90aaa2072p-03, 0x1.b0f155540eedap-02, -0x1.21cfd8f7056ccp+00, 0x1.4a519c46034a3p-02, 0x1.92660a8d17761p-02, -0x1.46dac8e7256a9p-05, 0x1.f7dde399d61e8p-01, -0x1.090803641476ap-01, 0x1.5d090f6c03ba2p-02, -0x1.09f2c0d98af3cp+00, 0x1.35228a9c43751p-01, 0x1.63a845bb4065cp-02, -0x1.aed1a7c64506bp+00}),
		b:  mat.NewDense(4, 1, []float64{0x1.0ab093d7dae31p-01, 0x1.2aeccf08e70cp-05, -0x1.1ac7e0b29c811p-01, -0x1.9813340d877efp-01}),
		c:  mat.NewDense(1, 4, []float64{0x1.5a8ca8567309p-01, -0x1.16fb26b5ea85bp-01, -0x1.60c4805418ddap-04, 0x1.50d4a0696d958p-02}),
		dt: 0,
		ra: mat.NewDense(3, 3, []float64{-0x1.7427c44dfae05p-02, -0x1.ee20be7caa08cp-01, 0x1.ab4e2a1e96f2ep-02, -0x1.7f871e07b36efp-01, -0x1.f5a8c7458d155p+00, 0x1.931de30046b5bp-01, -0x1.15d5e11352f79p-54, 0x1.83c1155f18322p-04, -0x1.2fdf9201b010ep-05}),
		rb: mat.NewDense(3, 1, []float64{-0x1.1a679e75b6be4p+01, 0x1.6c3d1ea3bfa69p-53, -0x1.ba2cd4230eee6p-53}),
		rc: mat.NewDense(1, 3, []float64{-0x1.b6699fdf2e947p-05, 0x1.6530bc2df64adp-02, -0x1.72ba2a3b7f789p-03}),
	},
	{
		name: "44-unobs B·2⁴ eq", hash: "c28ecb6b", axis: false,
		a:  mat.NewDense(4, 4, []float64{0x1.139bb5999e028p-04, 0x1.1d773bf224c42p-02, -0x1.21cbc2def6ea6p-04, 0x1.3187220e61af5p-01, 0x1.f9631b35f2e4dp-02, 0x1.6bda3e48b3efep-02, 0x1.eb65b46d97862p-02, 0x1.3ac5191cd79dp-01, 0x1.9d5c61104d3bdp-01, -0x1.04faf5b04e556p+00, 0x1.14733c0a181cbp+00, 0x1.c64a4cc42266cp-03, 0x1.3e254c2c087dp-02, 0x1.6eb95521372cdp-03, 0x1.38875298cc39cp-02, 0x1.b3590d527c639p-01}),
		b:  mat.NewDense(4, 1, []float64{0x1.28a94ab4f8a0ap-02, -0x1.a944b62c9fea8p-01, -0x1.7b0e4d1a23e6p-08, 0x1.2f0e580518fd4p-01}),
		c:  mat.NewDense(1, 4, []float64{0x1.5f7f6739d3448p-01, 0x1.21c4e8e93192ap-01, 0x1.35f443a0b823dp-01, -0x1.a5b29f60f114cp-01}),
		dt: 0x1.999999999999ap-04,
		ra: mat.NewDense(3, 3, []float64{0x1.24edf6ab9fdacp+00, -0x1.5e436741eb564p-01, -0x1.69be2e3765cc5p-01, 0x1.cb91be6a16491p-05, 0x1.3f3762de6e77ep+00, 0x1.b88afd6b39af1p-01, -0x1.7946eea2f4a5ap-57, -0x1.097101948f1c4p-01, -0x1.2d9f8b6a390fp-03}),
		rb: mat.NewDense(3, 1, []float64{0x1.93d8d3694a37ap-07, 0x1.a4db7230fcec6p-03, 0x1.630c6f74349cfp-03}),
		rc: mat.NewDense(1, 3, []float64{0x1.528629ad7837bp-52, -0x1.f4dba2127e206p-52, -0x1.19617ed7eea82p+02}),
	},
	{
		name: "oscillator", hash: "-", axis: true,
		a:  mat.NewDense(3, 3, []float64{0, 2, 0, -0.5, 0, 0.3, 0, 0, -2}),
		b:  mat.NewDense(3, 1, []float64{1, 0.5, 0}),
		c:  mat.NewDense(1, 3, []float64{1, -1, 0.7}),
		ra: mat.NewDense(2, 2, []float64{0, 2, -0.5, 0}),
		rb: mat.NewDense(2, 1, []float64{1, 0.5}),
		rc: mat.NewDense(1, 2, []float64{1, -1}),
	},
}

// keptAxisRadii returns ρ₀ = n·ε·‖Â‖_F of sys under the balancings the
// census judges by: B and C at their stored scale, Reduce's weights, and A
// alone.
func keptAxisRadii(sys *System) []float64 {
	n, m, p := sys.Dims()
	fro := func(br balancedRealization) float64 {
		x := 0.0
		for _, v := range br.a {
			x = math.Hypot(x, v)
		}
		return float64(n) * eps() * x
	}
	std := newRealizationCopy(sys, n, m, p)
	std.balance(nil)
	alone := newRealizationCopy(sys, n, m, p)
	clear(alone.b)
	clear(alone.c)
	alone.balance(nil)
	return []float64{fro(std), fro(newReduceBalancedRealization(sys, n, m, p)), fro(alone)}
}

// TestReduceKeptAxisExemptionExactEigenvalue checks that sharedPoleWindows
// grants an axis window only where it holds on the exact eigenvalue of the
// stored A under every balancing radius (W2CJG5, user ruling U2): a cut
// pole within β_R + β_G + ρ_G + ρ_R of the exact model pole, carried to its
// resolution (β_R ≤ ρ_G), for ρ from each balancing of the model and of the
// cut. The four wrong census cuts lose the window (exact share ratio 1.016,
// 1.0027 on two radii, β_R > ρ_G on the A-alone radius); the exact cut of
// an oscillator keeps it.
func TestReduceKeptAxisExemptionExactEigenvalue(t *testing.T) {
	tol := math.Sqrt(eps())
	for _, r := range keptAxisRepros {
		sys := newTestSystem(t, r.a, r.b, r.c)
		sys.Dt = r.dt
		red := newTestSystem(t, r.ra, r.rb, r.rc)
		red.Dt = r.dt
		n, _, _ := sys.Dims()
		nr, _, _ := red.Dims()
		_, mp, ok := axisProbes(sys, nil)
		if !ok {
			t.Fatalf("%s: eigenvalues did not converge", r.name)
		}
		win, ok := sharedPoleWindows(mp, red, tol)
		if !ok {
			t.Fatalf("%s: cut eigenvalues did not converge", r.name)
		}
		evR, betaR, _ := eigenRoundingBounds(red.A)
		var x zpkExactRoots
		if !x.locate(sys.A, nil, mp.evals) {
			t.Fatalf("%s: exact polynomial denied", r.name)
		}
		rhoG, rhoR := keptAxisRadii(sys), keptAxisRadii(red)
		axis := false
		for i, c := range win.centre {
			if !win.axisPole[i] {
				continue
			}
			axis = true
			k := -1
			for q, lr := range evR {
				if lr == c {
					k = q
				}
			}
			j, d := -1, math.Inf(1)
			for q := range mp.evals {
				if _, hi := x.distance(c, q); hi < d {
					j, d = q, hi
				}
			}
			bG := mp.beta[j]
			for mode := range rhoG {
				rG := rhoG[mode]
				if mp.resolved[j] {
					rG = math.Min(rG, 2*float64(n)*bG)
				}
				rR := math.Min(rhoR[mode], 2*float64(nr)*betaR[k])
				if thr := betaR[k] + bG + rG + rR; d > thr || betaR[k] > rG {
					t.Errorf("%s: axis window at %v: exact distance %.4g·threshold, β_R/ρ_G %.4g, radius mode %d", r.name, c, d/thr, betaR[k]/rG, mode)
				}
			}
			if cmplx.Abs(c) == 0 {
				t.Errorf("%s: window at 0", r.name)
			}
		}
		if axis != r.axis {
			t.Errorf("%s (cut %s): axis window %v, want %v", r.name, r.hash, axis, r.axis)
		}
	}
}

// TestReduceKeptAxisCertificateRefusals checks each test of
// certifyAxisWindow (W2CJG5) on an oscillator whose exact eigenvalues
// ±j and −2 the stored A carries exactly, and on a double integrator, with
// β, the cut's resolution and tol set to put one test at a time on its
// boundary.
func TestReduceKeptAxisCertificateRefusals(t *testing.T) {
	osc := func() modelPoles {
		sys := newTestSystem(t,
			mat.NewDense(3, 3, []float64{0, 2, 0, -0.5, 0, 0.3, 0, 0, -2}),
			mat.NewDense(3, 1, []float64{1, 0.5, 0}),
			mat.NewDense(1, 3, []float64{1, -1, 0.7}))
		_, mp, ok := axisProbes(sys, nil)
		if !ok || cmplx.Abs(mp.evals[0]-1i) != 0 {
			t.Fatalf("oscillator poles %v", mp.evals)
		}
		return mp
	}
	b := osc().beta[0]
	rLo := math.Min(osc().exact.rho0Lo, 6*b)
	for _, tc := range []struct {
		name   string
		mp     func() modelPoles
		lr     complex128
		betaR  float64
		rho0R  float64
		tol    float64
		want   axisRefusal
		radius float64
	}{
		{"granted", osc, 1i, b, 1e-15, math.Sqrt(eps()), axisGranted, 0},
		{"radius capped at the nearest other exact pole", osc, 1i, 5 * b, 1e-15, 2 * b, axisGranted, 2},
		{"shared at the largest resolution only", osc, complex(-(2*b + rLo + 2*b), 1), b, 0, math.Sqrt(eps()), axisMaybeShared, 0},
		{"resolved pole that may share at 2n·β_G", func() modelPoles {
			mp := osc()
			mp.beta[2] = 0.33
			return mp
		}, 1i, b, 1e-15, math.Sqrt(eps()), axisMaybeShared, 0},
		{"β_R above the least ρ_G", osc, 1i, 1.5e-15, 1e-15, math.Sqrt(eps()), axisUncarried, 0},
		{"undetermined at tol", osc, 1i, b, 1e-15, b / 10, axisUndetermined, 0},
		{"shared pole off the axis", osc, -2, osc().beta[2], 1e-15, math.Sqrt(eps()), axisFootOff, 0},
		{"unshared exact pole as near", func() modelPoles {
			mp := osc()
			mp.beta[0] = 1
			return mp
		}, 0, b, 1e-15, 2, axisNearerRoot, 0},
		{"computed eigenvalue off its disk", func() modelPoles {
			mp := osc()
			mp.evals[0] += 1e-10
			return mp
		}, 1i, b, 1e-15, math.Sqrt(eps()), axisEigenRefuted, 0},
		{"double integrator", func() modelPoles {
			sys := newTestSystem(t,
				mat.NewDense(3, 3, []float64{0, 1, 0, 0, 0, 0.5, 0, 0, -1}),
				mat.NewDense(3, 1, []float64{0, 1, 1}),
				mat.NewDense(1, 3, []float64{1, 0, 0}))
			_, mp, _ := axisProbes(sys, nil)
			return mp
		}, 0, b, 1e-15, math.Sqrt(eps()), axisDiskOverlap, 0},
		{"no exact polynomial", func() modelPoles {
			mp := osc()
			mp.exact = nil
			return mp
		}, 1i, b, 1e-15, math.Sqrt(eps()), axisDenied, 0},
	} {
		radius, shared, why := tc.mp().certifyAxisWindow(tc.lr, tc.betaR, tc.rho0R, 2, tc.tol, false, nil, 0)
		if why != tc.want {
			t.Errorf("%s: refusal %d, want %d", tc.name, why, tc.want)
			continue
		}
		if why == axisGranted && (len(shared) != 1 || shared[0] != 0) {
			t.Errorf("%s: axis-shared poles %v, want [0]", tc.name, shared)
		}
		if tc.radius > 0 && !(radius <= tc.radius && radius >= tc.radius*(1-1e-12)) {
			t.Errorf("%s: radius %.17g, want %g", tc.name, radius, tc.radius)
		}
	}
}
