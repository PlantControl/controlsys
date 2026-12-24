package controlsys

import (
	"math"
	"math/cmplx"
	"testing"
)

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
