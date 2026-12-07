package controlsys

import (
	"errors"
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// zpkInfinityPair is G = [(s+2)/(s+1), 1e8/(s+1)]: at every finite axis
// point the row's scale is the second channel's, so a gain error of the
// first only shows at s = ∞, where the second channel is 0.
func zpkInfinityPair(t *testing.T) *System {
	t.Helper()
	sys, err := New(mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 2, []float64{1, 1e8}),
		mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 2, []float64{1, 0}), 0)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func TestZPKRowCheckInfinityGain(t *testing.T) {
	c, ok := newZPKRowCheck(zpkInfinityPair(t))
	if !ok {
		t.Fatal("no row check")
	}
	cand := func(k float64) *zpkCandidate {
		return &zpkCandidate{
			zeros: [][]complex128{{-2}, nil},
			poles: [][]complex128{{-1}, {-1}},
			gains: []float64{k, 1e8},
		}
	}
	if v := c.check(cand(1)); v != zpkVerified {
		t.Fatalf("exact candidate: verdict %v, want verified", v)
	}
	if c.infinityRefutes(cand(1 + 0.9*c.tol)) {
		t.Error("K = D(1 + 0.9√ε) refuted at ∞")
	}
	if v := c.check(cand(1 + 1.1*c.tol)); v == zpkVerified {
		t.Error("K = D(1 + 1.1√ε) verified")
	}
}

func TestZPKRowCheckInfinityStrictlyProper(t *testing.T) {
	c, ok := newZPKRowCheck(zpkInfinityPair(t))
	if !ok {
		t.Fatal("no row check")
	}
	sp := &zpkCandidate{zeros: [][]complex128{nil, nil}, poles: [][]complex128{{-1}, {-1}}, gains: []float64{1, 1e8}}
	if !c.infinityRefutes(sp) {
		t.Error("strictly proper channel against D = 1 not refuted at ∞")
	}
	if v := c.check(sp); v == zpkVerified {
		t.Error("strictly proper candidate against D = 1 verified")
	}
	more := &zpkCandidate{zeros: [][]complex128{{-2, -3}, nil}, poles: [][]complex128{{-1}, {-1}}, gains: []float64{1, 1e8}}
	if !c.infinityRefutes(more) {
		t.Error("more zeros than poles not refuted at ∞")
	}
}

// Census cell fz/6795, grad variant (4DA4FO), amd64 draw: the I/O-graded
// model whose ZPKModel value had K = D·(1 ± 1.64e-8) on two channels, over
// the contract only above ω ≈ 7.5e3, beyond the row check's grid. It bites
// on amd64 (Rosetta); on arm64 the value has K = D to within the bar.
func TestZPKModelGainAtInfinity(t *testing.T) {
	A := mat.NewDense(6, 6, []float64{
		0x1.aef2d3d97335fp+09, -0x1.4071372aa1b14p-312, -0x1.5036ddfa2a4p+225, 0x1.788fdd636899ep-252, -0x1.7d2480639fdaep-570, 0x1.c14ef0865e89dp-350,
		0x1.b8bfe6389924bp+329, -0x1.478d7e9ad6dccp+08, -0x1.58c40d7f18859p+545, 0x1.81b62af4e70fcp+68, -0x1.86cccd78a467ap-250, 0x1.ccd0b0bd6387cp-30,
		0x1.b074caad109bfp-210, -0x1.41ab8e0826acap-531, -0x1.525ab7d068f6ap+06, 0x1.809d88f640ea8p-471, -0x1.88117981b94c3p-789, 0x1.d2169e7bf8229p-569,
		-0x1.ffe5e3c046ad7p+258, 0x1.7cc2b891fceeep-63, 0x1.3c58d9a0a84c8p+477, -0x1.c5169cab6be17p+01, 0x1.42ef336062ab4p-316, -0x1.c435a1cb677f8p-96,
		-0x1.5a11d667aa1bfp+578, 0x1.0169fb39dafcfp+257, 0x1.abbbf120b94fbp+796, -0x1.3b4821ba2e0b3p+319, 0x1.fa132e417ad07p+01, -0x1.154f801273a0fp+222,
		-0x1.151615be072eap+350, 0x1.9c349031efa8fp+28, 0x1.5678e504842cp+568, 0x1.9b8296d1e2e4cp+90, -0x1.154698e93974cp-230, -0x1.171f74585984cp-04,
	})
	B := mat.NewDense(6, 2, []float64{
		-0x1.5a15737e61dd5p-156, -0x1.4898c70450e14p-155,
		-0x1.fe999fa4b1a94p+165, 0x1.226f460a8ef4ap+165,
		-0x1.908306fd8c372p-375, 0x1.e3fa88db700f1p-373,
		0x1.c90828a437069p+106, -0x1.f81d90cd22f8bp+102,
		0x1.58a3915214355p+424, -0x1.f4d5be8aa1843p+424,
		-0x1.10a69de38f4f2p+203, -0x1.d8e068f2c838fp+202,
	})
	C := mat.NewDense(3, 6, []float64{
		0x1.347c70e9876b4p+84, -0x1.5c0723487e3dfp-235, 0x1.1b23589417f4ap+301, 0x1.2e42954335232p-176, -0x1.0a3836b55314bp-494, -0x1.04419148c321p-274,
		-0x1.540a73e00dc97p+83, -0x1.26983b85f7acfp-235, 0x1.137d2cea10ae4p+303, 0x1.d1e080aec934ep-178, -0x1.5ecba8ffac3c6p-494, 0x1.b96430400ea4ap-275,
		-0x1.1c48265b5983fp+85, -0x1.9a6f941c3df6bp-237, 0x1.5ea06c21e0043p+303, -0x1.f065493b005dep-178, -0x1.0e630ac10c72p-494, 0x1.2aece8e44672p-273,
	})
	D := mat.NewDense(3, 2, []float64{
		0x1.405006537ceedp-78, 0x1.8d371115cdfbfp-77,
		-0x1.0c188249d7b1bp-84, -0x1.034cdacadfefap-77,
		-0x1.382d8bf76e93dp-78, 0x1.a94bfeea5a8bp-79,
	})
	sys, err := New(A, B, C, D, 0)
	if err != nil {
		t.Fatal(err)
	}
	zr, err := sys.ZPKModel(nil)
	if err != nil {
		if !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("ZPKModel: %v", err)
		}
		return
	}
	tol := math.Sqrt(eps())
	for i := range 3 {
		scale := 0.0
		for j := range 2 {
			scale = math.Max(scale, math.Max(math.Abs(D.At(i, j)), math.Abs(zr.ZPK.Gain[i][j])))
		}
		for j := range 2 {
			if len(zr.ZPK.Zeros[i][j]) != len(zr.ZPK.Poles[i][j]) {
				continue
			}
			if d := math.Abs(zr.ZPK.Gain[i][j] - D.At(i, j)); d > tol*scale {
				t.Errorf("[%d,%d]: |K − D| = %.3g > √ε·scale = %.3g with nil error", i, j, d, tol*scale)
			}
		}
	}
}
