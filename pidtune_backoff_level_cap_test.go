package controlsys

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

func pidtuneLevelOracle(pid *PID, num, den Poly) float64 {
	k := pid.Kp
	if pid.Kd != 0 {
		if !(pid.Tf > 0) {
			return math.Inf(1)
		}
		k += pid.Kd / pid.Tf
	}
	return math.Abs(k * num[0] / den[0])
}

func pidtuneAutoPDPlant(rng *rand.Rand, trial int) (num, den Poly, dt, delay float64) {
	n := 1 + trial%4
	if trial%3 == 0 {
		dt = 0.05 + 0.2*rng.Float64()
	}
	den = Poly{1}
	for range n {
		if dt == 0 {
			p := 0.05 + 4*rng.Float64()
			if rng.Float64() < 0.1 {
				p = -p
			}
			den = den.Mul(Poly{1, p})
		} else {
			den = den.Mul(Poly{1, 0.95 - 1.9*rng.Float64()})
		}
	}
	num = Poly{2*rng.Float64() - 1}
	if trial%2 == 0 {
		zero := Poly{1, 0}
		if dt > 0 {
			zero = Poly{1, -1}
		}
		for range 1 + rng.IntN(n) {
			num = num.Mul(zero)
		}
	} else {
		for range rng.IntN(n) {
			num = num.Mul(Poly{1, 2*rng.Float64() - 1})
		}
	}
	if trial%5 == 1 {
		delay = rng.Float64()
		if dt > 0 {
			delay = float64(1 + rng.IntN(3))
		}
	}
	return num, den, dt, delay
}

// PBXZCH review: on zero-DC continuous plants a placed PD short of the
// margin at wc passed the |S|-only rule tuned for the legacy PD, whose
// |L(wc)| ≠ 1, and returned margins of 19–39.5° at its crossover wc (|S| up
// to 3.6); on k·s/(s−a) the LegacyTd alternative did, with back-off never
// run. A placed PD now takes the full gate, so these return the legacy
// rerun's 60–104° or a back-off step's 59.6°; the legacy rerun's fragile
// designs are TestPidtuneZeroDCLegacyPDGated's. Oracles: closed-loop roots,
// signed margins at every crossover and |S| of the directly evaluated loop.
func TestPidtuneAutoPDZeroDCMargin(t *testing.T) {
	for _, c := range []struct{ num, den Poly }{
		{Poly{0.31438023460704856, 0, 0}, Poly{1, 9.984259695481352, 33.150754545001654, 36.61131418704969}},
		{Poly{-0.6942399140572066, 0, 0}, Poly{1, 6.1766223847865165, 11.121704195381426, 6.210344922964713}},
		{Poly{-0.448151330130774, 0, 0}, Poly{1, 7.846196339809167, 15.390522905362952}},
		{Poly{0.024440635267234168, 0}, Poly{1, -0.07706021384803848}},
		{Poly{0.5885531621061186, 0}, Poly{1, -0.6431887393348312}},
	} {
		name := fmt.Sprintf("%v/%v", c.num, c.den)
		p := pidtuneBackoffPlant(t, c.num, c.den, 0, 0)
		pid, err := Pidtune(p, PidtunePD, 0, nil)
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		pidtuneCheckRobust(t, name, pid, c.num, c.den, 0, pidTuningMaxSensitivity+0.05)
	}
}
