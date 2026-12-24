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

// TestPidtuneNonFiniteClosedLoopUnattainable: for axis-kept/7-unc (edge
// variant) every PI design overflows the closed-loop A, which Poles
// rejected as ErrInvalidArgument (DT5PL6) though the plant is finite. No
// realisation decides the design, so the rejection is unverified
// (6KWGJ3).
func TestPidtuneNonFiniteClosedLoopUnattainable(t *testing.T) {
	c := exactMarginCase{
		a: []float64{-0x1.0eb7faa6d9b58p-01, 0x1.6090118ceb64dp-02, 0x1.806e5b0169d82p-02, -0x1.94f1ad320dd0cp-01, 0x1.5a13ea32571cdp-01, -0x1.8919baa23ef37p-02, -0x1.6e50731f32bd8p-01, -0x1.ec99f4ff752f1p-02, -0x1.6cc893843e935p-03, -0x1.056400380e55cp-01, 0x1.bc4a73cf3de73p-05, -0x1.751e5f9e4b112p-02, -0x1.8befe2ded9b68p-04, 0x1.995a7b904b9f2p-02, 0x1.5972d9169d1efp-03, -0x1.eb6b3787e7ccap-02, 0x1.8ec21fecca0cap-02, 0x1.8245e69661614p-02, -0x1.9cf6d57be9d6bp-01, 0x1.1a0273f211696p-01, 0x1.11a8a368ebb34p-02, -0x1.8c9774ebd4d3dp-02, -0x1.744343a4a6c6bp-01, 0x1.ea3a8832c7648p-04, -0x1.8fc35881a0e8ep+00},
		b: []float64{0x1.ffdea8cb34f01p+513, 0x1.7fe2f19e9836fp+513, -0x1.dc91d5145cdp+513, 0x1.f497cf5aa32b3p+514, 0x1.bd56a414525a3p+513},
		c: []float64{0x1.059a5b2c25e29p+494, -0x1.539bcaf47e7cdp+494, 0x1.f886a0b44c7c6p+494, -0x1.cfca02ec37c9bp+492, 0x1.6973dd2defc8ap+495},
	}
	_, err := Pidtune(c.system(t), PidtunePI, 0, nil)
	if !errors.Is(err, ErrPIDTuningTargetUnattainable) || errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("Pidtune err %v, want ErrPIDTuningTargetUnattainable", err)
	}
}

// TestPidtuneNonFiniteDesignNoIntegrator: kalman-d4/37/2.0.0 (timeABC
// variant) has no integrator, and its PI designs at the gain crossing
// ω ≈ 1e307 have non-finite closed-loop A; Pidtune falls back to the
// no-crossover choice, a stable design with PM 60° at ω ≈ 9.1e151 by an
// exact Routh check (census/6kwgj3/pidexact/verify.py; 6KWGJ3).
func TestPidtuneNonFiniteDesignNoIntegrator(t *testing.T) {
	c := exactMarginCase{
		a: []float64{-0x1.4d07b38829031p+505, 0x1.fa71418253abfp+518, -0x1.b076c2326576fp+481, -0x1.712d8ce6f11f7p+504},
		b: []float64{0x1.6f0770723e7b6p+513, 0x1.34179b5160501p+494},
		c: []float64{0x1.88bd8b1e1721ep+464, 0x1.b6bb6bab96d3fp+483},
	}
	pid, err := Pidtune(c.system(t), PidtunePI, 0, nil)
	if err != nil {
		t.Fatalf("Pidtune: %v", err)
	}
	if kp, ki := 0x1.1c943a53d2edp-476, 0x1.13c5e608563d3p+31; math.Abs(pid.Kp-kp) > 1e-9*kp || math.Abs(pid.Ki-ki) > 1e-9*ki {
		t.Errorf("Kp, Ki = %g, %g; want %g, %g", pid.Kp, pid.Ki, kp, ki)
	}
}

// TestPidtuneNonFiniteTrialUnattainable: fz/28 (unf variant) rejects its
// final PI design as unstable, but an earlier trial's gains left float64
// range, so no design was decided there: the unattainable verdict is
// unverified (6KWGJ3).
func TestPidtuneNonFiniteTrialUnattainable(t *testing.T) {
	c := exactMarginCase{
		a: []float64{0x1.cfd1babcb7c4bp+07, -0x1.a97be88f5e5b5p+07, 0x1.476cd77fb89bbp+10, -0x1.ca1dfeb34b70fp+07, 0x1.5ea1d6b6f4c2fp+08, -0x1.b65e362bd4c1fp+10, 0x1.5f34527a04ff3p+10, -0x1.b98114b42b123p+10, 0x1.2823308a9771dp+13},
		b: []float64{0x1.ce9320c1682dap-392, -0x1.5ef303e7c559ap-394, -0x1.fd8394208b984p-392},
		c: []float64{-0x1.a9a87bdca5ca6p-635, -0x1.93ebc084621e5p-640, 0x1.b1d1d18776258p-635},
		d: -0x1.aa69ccb76d4f2p-1018,
	}
	_, err := Pidtune(c.system(t), PidtunePI, 0, nil)
	if !errors.Is(err, ErrPIDTuningTargetUnattainable) {
		t.Fatalf("Pidtune err %v, want ErrPIDTuningTargetUnattainable", err)
	}
}

// TestPidStabilityScreenNonFiniteLoop: a design whose gains or
// Feedback state matrix leave float64 range is no realisation to decide:
// errPidtuneNonFiniteLoop, recorded as uncertified and non-finite, not
// Poles' ErrInvalidArgument (DT5PL6, 6KWGJ3).
func TestPidStabilityScreenNonFiniteLoop(t *testing.T) {
	plant, err := NewFromSlices(2, 1, 1, []float64{-1, 0.5, 0, -2}, []float64{1, 1e200}, []float64{1e200, 1}, []float64{0}, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []PID2{{Kp: 1e300, Ki: 1}, {Kp: math.Inf(1), Ki: 1}, {Kp: 1, Ki: math.NaN()}} {
		s := &pidStabilityScreen{plant: plant, model: plant}
		ok, err := s.closedLoopPoles(&c)
		if ok || !errors.Is(err, errPidtuneNonFiniteLoop) || !s.uncertified || !s.nonFinite {
			t.Errorf("Kp %g Ki %g: closedLoopPoles = %v, %v, uncertified %v, nonFinite %v", c.Kp, c.Ki, ok, err, s.uncertified, s.nonFinite)
		}
	}
}

// TestPidtuneNonFiniteGainCrossingUnattainable: axis-hid/1-unc (ovf
// variant) has its only gain crossing at ω ≈ 5.4e285 (6KWGJ3), where every
// PI design's closed-loop A overflows and the fallback crossover fails
// too: no design was decided, so the error is unverified, not
// unattainable alone.
func TestPidtuneNonFiniteGainCrossingUnattainable(t *testing.T) {
	c := exactMarginCase{
		a: []float64{-0x1.2050ff686e042p+00, 0x1.3067ca853000bp+01, 0x1.9fd50896202c1p+03, 0x1.421260df197f9p+01, -0x1.d4e90964f7857p+00, 0x1.a3823b77ef445p-03, -0x1.9ed2ec0bfbe95p+03, -0x1.21e62c8a06ddbp+02, -0x1.8166753d4b068p+03, 0x1.a95689af1358bp+03, 0x1.5e42e8f9048a3p-02, -0x1.b1cde415311d4p+02, -0x1.1de00a996f5bbp+00, 0x1.6adbe268476b6p+01, 0x1.5e8d4d401dc13p+02, -0x1.687584ce91369p+00},
		b: []float64{-0x1.b7dfbda19ac41p+445, -0x1.948580b02155dp+447, 0x1.5b0a5a51cd344p+446, -0x1.175d8b54840cap+448},
		c: []float64{0x1.19c14e8d5ed9dp+500, -0x1.229744638cfd9p+498, -0x1.3d5a94b51e65ep+501, 0x1.4c7b700733db7p+500},
	}
	_, err := Pidtune(c.system(t), PidtunePI, 0, nil)
	if !errors.Is(err, ErrPIDTuningTargetUnattainable) {
		t.Fatalf("Pidtune err %v, want ErrPIDTuningTargetUnattainable", err)
	}
}
