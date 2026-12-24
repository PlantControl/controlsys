package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"testing"
	"time"
)

// pidtuneCheckDelayRobust checks pid on num/den·e^{−delay·s} by the
// independent oracle: Nyquist winding of the directly evaluated loop, and on
// it the classical margin 180° − |∠L| ≥ 58.5° at every crossover and
// |S| ≤ 4.5.
func pidtuneCheckDelayRobust(t *testing.T, name string, pid *PID, num, den Poly, delay float64) {
	t.Helper()
	if stable, ok := pidtuneOracleStable(t, pid, num, den, 0, delay); !ok || !stable {
		t.Errorf("%s: %+v unstable (oracle ok %v)", name, pid, ok)
		return
	}
	pms, ms := pidtuneSignedMargins(pidtuneOracleLoop(pid, num, den, 0, delay), 1e-6, 1e4)
	if len(pms) == 0 || ms > 4.5 {
		t.Errorf("%s: %+v crossovers %v, |S| %.3g", name, pid, pms, ms)
	}
	for _, m := range pms {
		if math.Abs(m) < 58.5 {
			t.Errorf("%s: %+v classical margin %.3g°", name, pid, math.Abs(m))
		}
	}
}

// TFSAJU: a continuous-delay loop is gated on its signed margin 180° + ∠L
// before its Nyquist test; a design failing only at reflected crossings,
// signed margin ≤ −(pm − tol), keeps the classical margin, so with |S| ≤ 4
// it passes once the Nyquist test certifies it. Before, PD on this plant
// returned ErrPIDTuningTargetUnattainable. Oracle: Nyquist winding, classical
// margins and |S| of the directly evaluated loop.
func TestPidtuneDelayReflectedCrossingClassical(t *testing.T) {
	num, den, delay := Poly{0.7396645755398772, 0}, Poly{1, 1.819525996177783, 0.34428288351830255}, 0.5934124697362396
	p := pidtuneBackoffPlant(t, num, den, 0, delay)
	pid, err := Pidtune(p, PidtunePD, 0, nil)
	if err != nil {
		t.Fatalf("PD: %v", err)
	}
	for _, g := range []struct {
		name      string
		got, want float64
	}{{"Kp", pid.Kp, 0.294}, {"Kd", pid.Kd, 69.0}, {"Tf", pid.Tf, 23.5}} {
		if math.Abs(g.got-g.want) > 0.05*g.want {
			t.Errorf("PD %s %g, want about %g", g.name, g.got, g.want)
		}
	}
	pidtuneCheckDelayRobust(t, "PD", pid, num, den, delay)
	pms, _ := pidtuneSignedMargins(pidtuneOracleLoop(pid, num, den, 0, delay), 1e-6, 1e4)
	reflected := false
	for _, m := range pms {
		reflected = reflected || m <= -58.5
	}
	if !reflected {
		t.Errorf("PD %+v: signed margins %v, want a reflected crossing", pid, pms)
	}
}

// BIAA3G: on stable zero-DC plants with a continuous delay, the back-off
// gate passes designs whose loop is unstable, each costing a Nyquist test
// that grew to over a second at low crossovers (4–10 s per call). The
// gate's sampled winding rejects them first (agreement with the Nyquist
// test: TestPidtuneGateWindsAgreesWithNyquist); the results are unchanged.
func TestPidtuneZeroDCDelayBackoffCost(t *testing.T) {
	if raceEnabled {
		t.Skip("timing under race")
	}
	for _, c := range []struct {
		f        PidtuneType
		num, den Poly
		delay    float64
		ok       bool
	}{
		{PidtunePDF, Poly{0.012075199185333292, 0, 0}, Poly{1, 3.9182743506554067, 0.27016515117488543, 0.047907185397301336}, 0.11879022516031652, false},
		{PidtunePDF, Poly{0.1043562311628774, 0}, Poly{1, 2.157756223719102, 12.93308866944033}, 0.06098188011777296, false},
		{PidtunePD, Poly{-0.014478772994582018, 0}, Poly{1, 17.775626209671092, 25.212313873525357}, 0.08062746075097056, true},
	} {
		name := fmt.Sprintf("%s %v/%v delay %g", c.f, c.num, c.den, c.delay)
		p := pidtuneBackoffPlant(t, c.num, c.den, 0, c.delay)
		start := time.Now()
		pid, err := Pidtune(p, c.f, 0, nil)
		if d := time.Since(start); d > 2*time.Second {
			t.Errorf("%s: %v", name, d)
		}
		if !c.ok {
			if !errors.Is(err, ErrPIDTuningTargetUnattainable) {
				t.Errorf("%s: %+v, %v; want ErrPIDTuningTargetUnattainable", name, pid, err)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		pidtuneCheckDelayRobust(t, name, pid, c.num, c.den, c.delay)
	}
}

// pidtuneOracleTopCrossing returns the highest ω in [1e-9, 1e9] where the
// directly evaluated |L| crosses 1, or 0 when it never does.
func pidtuneOracleTopCrossing(pid *PID, num, den Poly) float64 {
	L := pidtuneOracleLoop(pid, num, den, 0, 0)
	top, prev := 0.0, cmplx.Abs(L(1e-9))-1
	for w := 1e-9 * 1.005; w <= 1e9; w *= 1.005 {
		v := cmplx.Abs(L(w)) - 1
		if v*prev <= 0 && v != prev {
			top = w
		}
		prev = v
	}
	return top
}

// On the zero-DC stable G = −s(0.5712s² + 0.1279s + 0.07166)/(s⁴ + …), its
// relative degree 1 makes |L| ≈ |Kp|·0.5712/ω at high ω, so a back-off P or
// PD crosses over again at about |Kp|·0.57, three decades above the first
// wc 0.526, with phase margin 90°. Rejecting every back-off design crossing
// over above the first wc's band (4G4ABV, reverted) made both error; they
// return the base designs. Oracle: closed-loop roots, margins at every
// crossover over [1e-6, 1e6] and |S|. The PD is MATLAB's ideal Kp + Kd·s
// (G6APMO), whose level Kd·CB ≈ 0.09 at high ω leaves no high crossover.
func TestPidtuneZeroDCBackoffCrossesAboveBand(t *testing.T) {
	num := Poly{-0.5711694594945204, -0.12792302726028815, -0.07166383720659307, 0}
	den := Poly{1, 6.286397495546808, 16.55207466253316, 23.123442417235935, 12.100970259959752}
	p := pidtuneBackoffPlant(t, num, den, 0, 0)
	for _, c := range []struct {
		f      PidtuneType
		kp, kd float64
	}{{PidtuneP, -975.13, 0}, {PidtunePD, -7.6715, -0.16342}} {
		pid, err := Pidtune(p, c.f, 0, nil)
		if err != nil {
			t.Errorf("%s: %v", c.f, err)
			continue
		}
		if math.Abs(pid.Kp/c.kp-1) > 1e-3 || c.kd != 0 && math.Abs(pid.Kd/c.kd-1) > 1e-3 || pid.Tf != 0 {
			t.Errorf("%s: %+v; want Kp %g, Kd %g", c.f, pid, c.kp, c.kd)
		}
		pidtuneCheckRobust(t, string(c.f), pid, num, den, 0, 4.5)
		if top := pidtuneOracleTopCrossing(pid, num, den); c.f == PidtuneP && !(top > 300) {
			t.Errorf("%s: %+v crosses over up to %g; want the high crossover", c.f, pid, top)
		}
	}
}
