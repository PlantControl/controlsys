package controlsys

import (
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// The anchor-margin rule: a disk whose centre is nearer anchor 0 but whose
// points reach nearer anchor 1 certifies nothing about anchor 0.
func TestZPKDDDecideNearestAnchorMargin(t *testing.T) {
	evals := []complex128{0, 1}
	wide := []zpkDDDisk{{s: 0.45, r: 0.06, ok: true}}
	if v := zpkDDDecide(evals, wide, 0, 0.45, 1); v != 0 {
		t.Errorf("disk straddling the bisector: decide %d, want 0", v)
	}
	narrow := []zpkDDDisk{{s: 0.45, r: 0.01, ok: true}}
	if v := zpkDDDecide(evals, narrow, 0, 0.45, 1); v != 1 {
		t.Errorf("disk inside anchor 0's half: decide %d, want 1", v)
	}
	if v := zpkDDDecide(evals, narrow, 0, 0.45, 0.005); v != 0 {
		t.Errorf("disk beyond the radius: decide %d, want 0", v)
	}
	excl := []zpkDDDisk{{s: 0.45, excl: 0.1}}
	if v := zpkDDDecide(evals, excl, 0, 0.45, 0.05); v != -1 {
		t.Errorf("radius inside the exclusion: decide %d, want -1", v)
	}
}

func TestZPKGeometricMiss(t *testing.T) {
	evals := []complex128{0, 1}
	if !zpkGeometricMiss(evals, 0, 0.9, 0.01) {
		t.Error("disk at 0.9 of radius 0.01 not ruled out for anchor 0")
	}
	if zpkGeometricMiss(evals, 1, 0.9, 0.01) {
		t.Error("disk at 0.9 ruled out for its own nearest anchor")
	}
	if zpkGeometricMiss(evals, 0, 0.6, 0.2) {
		t.Error("disk reaching anchor 0's half ruled out")
	}
}

func TestZPKExclusionEta(t *testing.T) {
	if e := zpkExclusion(2, 0.5); !(e < 0.25 && e > 0.2499) {
		t.Errorf("exclusion %v, want just under (1 − η)/‖M̂⁻¹‖ = 0.25", e)
	}
}

// The trace's error term: |t̂| = 10³ with ‖M̂⁻¹‖_∞ = 10³ and η = 1/2 bounds
// |tr M⁻¹| below by nothing, so no disk.
func TestZPKTraceRadiusError(t *testing.T) {
	if _, ok := zpkTraceRadius(2, 1e3, 0.5, 0, 1e3); ok {
		t.Error("disk formed where the trace error exceeds |t̂|")
	}
	r, ok := zpkTraceRadius(2, 1e3, 0, 0, 1e3)
	if !ok || math.Abs(r-2e-3) > 1e-15 {
		t.Errorf("r = %v, %v; want 2e-3", r, ok)
	}
}

// An exact pole: the double-double factorization pivots exactly zero at
// s = 0, which certifies nothing; the disk is formed at a shifted centre
// and grants the window without the exact polynomial.
func TestZPKRowCheckDDShareExactPole(t *testing.T) {
	A := mat.NewDense(3, 3, []float64{0, 1, 0, 0, -1, 1, 0, 0.5, -2})
	sys, err := New(A, mat.NewDense(3, 1, []float64{1, 1, 1}), mat.NewDense(1, 3, []float64{1, 0.5, 0.25}), mat.NewDense(1, 1, nil), 0)
	if err != nil {
		t.Fatal(err)
	}
	c, ok := newZPKRowCheck(sys)
	if !ok || !c.ensureBeta() {
		t.Fatal("no row check")
	}
	x := c.ddCentre(0)
	if !x.newton {
		c.ddNewton(x)
	}
	disks := x.disks
	if len(disks) == 0 {
		t.Fatal("no disk at the exact pole")
	}
	for _, d := range disks {
		if d.s == 0 {
			t.Errorf("disk centred on the zero pivot: %+v", d)
		}
	}
	k := zpkNearest(c.evals, 0)
	formed := 0
	zpkExactPolyHook = func(int, zpkExactDenial) { formed++ }
	defer func() { zpkExactPolyHook = nil }()
	if !c.shares(k, 0, c.mp.beta[k]+c.mp.rho[k]) {
		t.Error("exact pole not shared")
	}
	if formed != 0 {
		t.Errorf("exact polynomial formed %d times", formed)
	}
}

// The fixer's axis ladder at n = 8 (4DA4FO): an eigenvalue at 1 to
// rounding, rotated by a random orthogonal Q. Its window is granted by two
// double-double points without the exact polynomial.
func TestZPKRowCheckDDShareAxisPole(t *testing.T) {
	A := mat.NewDense(8, 8, []float64{
		0x1.a10299f5de1aep-06, 0x1.ccc86c5203fc8p-04, 0x1.116cc5f914fa3p-02, 0x1.923b0540a7a04p-02, -0x1.d49a89f5be18cp-03, 0x1.ff6a7f71778p-03, 0x1.32a4311310458p-04, -0x1.2feda9bce6281p-03,
		0x1.02b30b07a7affp-04, 0x1.079606232ae21p-02, 0x1.218deb235aeap-03, -0x1.031cc8b890bc6p-03, -0x1.01b62ff3f6592p-03, -0x1.7bd765aacac9bp-04, -0x1.a4e71cb7c66a2p-02, 0x1.e2226465ede84p-03,
		-0x1.2c24bf436ef32p-06, 0x1.7e7b2528aec7ap-03, 0x1.0092802b9e1e9p-04, -0x1.78b2bb1e02792p-02, -0x1.19d02f07015b4p-05, 0x1.6455b16f84e94p-04, -0x1.93cf8fd423877p-02, 0x1.0baba4335b1f2p-06,
		-0x1.07838b41e15edp-03, -0x1.42184a551de17p-05, -0x1.cd9960d8d0c9p-03, 0x1.a4776bb091b9bp-04, 0x1.e7aaaf2b727a8p-03, -0x1.86df960904c99p-03, -0x1.297b4b8c26bedp-02, 0x1.67b208ce0bcf1p-05,
		-0x1.81038810bb91fp-03, -0x1.1090d0da3ac24p-02, -0x1.80b85a853d97cp-02, -0x1.2bea0572b3cecp-02, 0x1.87c6af9f926bap-03, -0x1.ab59f16c8443bp-04, 0x1.d74ff9efdc87bp-03, -0x1.472cf556a8415p-04,
		0x1.06f35919b495ap-05, 0x1.b6cb3503a473ap-03, -0x1.240c80443ef8cp-03, -0x1.5d86562e85f77p-04, 0x1.6e84e4a29faa2p-04, 0x1.a8c5f2c683091p-03, -0x1.9a212110e906dp-03, -0x1.28e2e80e9ea54p-05,
		-0x1.330de22f1e129p-03, -0x1.bef6051d0417bp-03, 0x1.8794ec0276e1p-08, 0x1.3ad36b607e3a9p-03, 0x1.ec87c62e14ee3p-02, 0x1.367ec89da5078p-05, 0x1.3e5ea86fd49c7p-04, -0x1.6f6d8f5cb1718p-03,
		-0x1.0e0f1c9683663p-03, 0x1.f150f22a98c1bp-06, 0x1.ac863f5dde70dp-03, -0x1.7b8ed843f406fp-02, -0x1.b2ded2d782869p-03, 0x1.28f762a91e71p-04, 0x1.3cd845a1c4fe7p-04, -0x1.b4fe5adfdc652p-04,
	})
	B := mat.NewDense(8, 1, []float64{
		-0x1.59a5babf083cp-02,
		0x1.2607f1ffa0bd3p-01,
		0x1.a3c3b756a290ap-02,
		-0x1.7d1f64266bc81p-01,
		-0x1.c83c135d3c3p-02,
		0x1.39e2eba1ba427p+00,
		-0x1.3bee0e559e84p-03,
		0x1.35c999a795fb3p-01,
	})
	C := mat.NewDense(1, 8, []float64{
		-0x1.85029b7e981c3p-01, 0x1.0c78a9ad584cfp-01, -0x1.2a157ee1319p-02, 0x1.208a2a001c14cp+01, -0x1.e664f102883f6p+00, -0x1.1e61e21742386p-01, -0x1.8c50718dadb9p-05, 0x1.d5c3b04f8bc7p-03,
	})
	sys, err := New(A, B, C, mat.NewDense(1, 1, nil), 0.1)
	if err != nil {
		t.Fatal(err)
	}
	c, ok := newZPKRowCheck(sys)
	if !ok || !c.ensureBeta() {
		t.Fatal("no row check")
	}
	k := zpkNearest(c.evals, 1)
	if math.Abs(cmplx.Abs(c.evals[k])-1) > 1e-12 {
		t.Fatalf("anchor %v not at 1", c.evals[k])
	}
	formed := 0
	zpkExactPolyHook = func(int, zpkExactDenial) { formed++ }
	defer func() { zpkExactPolyHook = nil }()
	if !c.shares(k, c.evals[k], c.mp.beta[k]+c.mp.rho[k]) {
		t.Error("axis pole not shared")
	}
	if formed != 0 {
		t.Errorf("exact polynomial formed %d times", formed)
	}
}
