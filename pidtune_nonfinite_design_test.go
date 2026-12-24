package controlsys

import (
	"errors"
	"math"
	"testing"
)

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
