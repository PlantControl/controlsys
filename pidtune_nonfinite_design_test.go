package controlsys

import (
	"errors"
	"math"
	"testing"
)

// TestPidtuneNonFiniteDesignFallsBack: axis-kept/17-unc (ovf variant) has
// a genuine gain crossing at ω ≈ 1.2e291 (6KWGJ3); a PI design there
// overflows the closed-loop A. That crossing is no crossover to design
// at, and Pidtune falls back as when AllMargin missed it: the design is
// stable with PM 60° at ω = 0.173 by an exact Routh check
// (census/6kwgj3/pidexact/verify.py).
func TestPidtuneNonFiniteDesignFallsBack(t *testing.T) {
	c := exactMarginCase{
		a: []float64{-0x1.43aeb35a1bb91p+00, 0x1.f356150beacc7p-03, 0x1.647c1c74f6d38p-02, 0x1.34fdb82836f77p-01, 0x1.c6e6ec00eb29p-03, 0x1.bbc43b6e42d36p-02, -0x1.ac1fa6665f95bp-03, -0x1.5f941a5da2b7bp-02, 0x1.add476aec35dcp-04, 0x1.419d5c08fcae4p-05, 0x1.956a4e8b48bbep-03, 0x1.134ca63eb82d5p-03, -0x1.74e1348ab370fp-01, 0x1.2853bdd27816cp-01, 0x1.10a4431998c9ap+00, -0x1.77328d6ac1703p-03, -0x1.00ac9deafdc4bp-06, 0x1.2bb9b61b63572p+00, -0x1.6f26da218a3e3p-03, 0x1.9fd006637f3e6p+00, -0x1.5f79884415522p-03, 0x1.d3c69f17ef3e3p-06, -0x1.6cf98d85d6729p-03, -0x1.f76464172266bp-03, -0x1.8e58c2239db32p+00},
		b: []float64{-0x1.397e16448c5ccp+358, 0x1.819f4e5dd89acp+358, 0x1.de65f59b9e2b5p+357, 0x1.43cd98e05148fp+357, -0x1.5872483054c41p+357},
		c: []float64{-0x1.a54eee4757a79p+645, 0x1.4833e7d9ee849p+640, -0x1.b04620802506fp+642, 0x1.0159e67646da7p+645, 0x1.1e2651c028505p+647},
	}
	sys := c.system(t)
	res, err := AllMargin(sys)
	if err != nil || len(res.GainCrossFreqs) == 0 || !(res.GainCrossFreqs[len(res.GainCrossFreqs)-1] > 1e290) {
		t.Fatalf("AllMargin = %v, %v; want a gain crossing above 1e290", res, err)
	}
	pid, err := Pidtune(sys, PidtunePI, 0, nil)
	if err != nil {
		t.Fatalf("Pidtune: %v", err)
	}
	if kp, ki := -0x1.ed048878f48ecp-1007, -0x1.85a678fb92441p-1011; math.Abs(pid.Kp-kp) > 1e-9*math.Abs(kp) || math.Abs(pid.Ki-ki) > 1e-9*math.Abs(ki) {
		t.Errorf("Kp, Ki = %g, %g; want %g, %g", pid.Kp, pid.Ki, kp, ki)
	}
}

// TestPidtuneNonFiniteClosedLoopUnverified: for axis-kept/7-unc (edge
// variant) every PI design overflows the closed-loop A, which Poles
// rejected as ErrInvalidArgument (DT5PL6) though the plant is finite. No
// realisation decides the design, so the rejection is unverified
// (6KWGJ3).
func TestPidtuneNonFiniteClosedLoopUnverified(t *testing.T) {
	c := exactMarginCase{
		a: []float64{-0x1.0eb7faa6d9b58p-01, 0x1.6090118ceb64dp-02, 0x1.806e5b0169d82p-02, -0x1.94f1ad320dd0cp-01, 0x1.5a13ea32571cdp-01, -0x1.8919baa23ef37p-02, -0x1.6e50731f32bd8p-01, -0x1.ec99f4ff752f1p-02, -0x1.6cc893843e935p-03, -0x1.056400380e55cp-01, 0x1.bc4a73cf3de73p-05, -0x1.751e5f9e4b112p-02, -0x1.8befe2ded9b68p-04, 0x1.995a7b904b9f2p-02, 0x1.5972d9169d1efp-03, -0x1.eb6b3787e7ccap-02, 0x1.8ec21fecca0cap-02, 0x1.8245e69661614p-02, -0x1.9cf6d57be9d6bp-01, 0x1.1a0273f211696p-01, 0x1.11a8a368ebb34p-02, -0x1.8c9774ebd4d3dp-02, -0x1.744343a4a6c6bp-01, 0x1.ea3a8832c7648p-04, -0x1.8fc35881a0e8ep+00},
		b: []float64{0x1.ffdea8cb34f01p+513, 0x1.7fe2f19e9836fp+513, -0x1.dc91d5145cdp+513, 0x1.f497cf5aa32b3p+514, 0x1.bd56a414525a3p+513},
		c: []float64{0x1.059a5b2c25e29p+494, -0x1.539bcaf47e7cdp+494, 0x1.f886a0b44c7c6p+494, -0x1.cfca02ec37c9bp+492, 0x1.6973dd2defc8ap+495},
	}
	_, err := Pidtune(c.system(t), PidtunePI, 0, nil)
	if !errors.Is(err, ErrAccuracyUnverified) || errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Pidtune err %v, want ErrAccuracyUnverified", err)
	}
}
