package controlsys

import (
	"errors"
	"fmt"
	"math/big"
	"testing"
)

// pidtuneExactHurwitz reports whether the continuous loop of pid on num/den
// has every closed-loop root in Re s < 0, by the Routh array in exact
// rationals: a closed-loop root near a zero at 1e-7 defeats floating-point
// root finding.
func pidtuneExactHurwitz(pid *PID, num, den Poly) bool {
	r := func(v float64) *big.Rat { return new(big.Rat).SetFloat64(v) }
	poly := func(p Poly) []*big.Rat {
		out := make([]*big.Rat, len(p))
		for i, v := range p {
			out[i] = r(v)
		}
		return out
	}
	mul := func(a, b []*big.Rat) []*big.Rat {
		out := make([]*big.Rat, len(a)+len(b)-1)
		for i := range out {
			out[i] = new(big.Rat)
		}
		for i, x := range a {
			for j, y := range b {
				out[i+j].Add(out[i+j], new(big.Rat).Mul(x, y))
			}
		}
		return out
	}
	add := func(a, b []*big.Rat) []*big.Rat {
		if len(a) < len(b) {
			a, b = b, a
		}
		out := make([]*big.Rat, len(a))
		for i := range a {
			out[i] = new(big.Rat).Set(a[i])
			if k := i - (len(a) - len(b)); k >= 0 {
				out[i].Add(out[i], b[k])
			}
		}
		return out
	}
	s := []*big.Rat{r(1), r(0)}
	kp, ki, kd := []*big.Rat{r(pid.Kp)}, []*big.Rat{r(pid.Ki)}, []*big.Rat{r(pid.Kd)}
	dd := []*big.Rat{r(pid.Tf), r(1)}
	if pid.Tf == 0 {
		dd = dd[1:]
	}
	numC, denC := kp, []*big.Rat{r(1)}
	switch {
	case pid.Ki != 0 && pid.Kd != 0:
		numC = add(add(mul(mul(kp, s), dd), mul(ki, dd)), mul(mul(kd, s), s))
		denC = mul(s, dd)
	case pid.Ki != 0:
		numC, denC = add(mul(kp, s), ki), s
	case pid.Kd != 0:
		numC, denC = add(mul(kp, dd), mul(kd, s)), dd
	}
	c := add(mul(poly(den), denC), mul(poly(num), numC))
	for len(c) > 1 && c[0].Sign() == 0 {
		c = c[1:]
	}
	if c[0].Sign() < 0 {
		for _, v := range c {
			v.Neg(v)
		}
	}
	row := func(k int) []*big.Rat {
		var out []*big.Rat
		for i := k; i < len(c); i += 2 {
			out = append(out, c[i])
		}
		return out
	}
	prev, cur := row(0), row(1)
	for n := len(c) - 1; n > 0; n-- {
		if len(cur) == 0 || cur[0].Sign() <= 0 {
			return false
		}
		next := make([]*big.Rat, max(len(prev)-1, 0))
		for i := range next {
			b := new(big.Rat)
			if i+1 < len(cur) {
				b.Set(cur[i+1])
			}
			v := new(big.Rat).Mul(cur[0], prev[i+1])
			v.Sub(v, new(big.Rat).Mul(prev[0], b))
			next[i] = v.Quo(v, cur[0])
		}
		prev, cur = cur, next
	}
	return true
}

// pidtuneRolloffRobust checks a design by the exact Routh test and a dense
// sweep of the directly evaluated loop on [1e-10, 1e7]: |S| ≤ 4 and, but for
// P and PD, which the pole fallback gates by |S| alone, the classical margin
// 180° − |∠L| ≥ 60° at every crossover (sampling slack only).
func pidtuneRolloffRobust(t *testing.T, name string, f PidtuneType, pid *PID, num, den Poly) {
	t.Helper()
	if !pidtuneExactHurwitz(pid, num, den) {
		t.Errorf("%s: %+v closed loop not Hurwitz", name, pid)
		return
	}
	pm, ms := pidtuneLoopMarginBand(pidtuneOracleLoop(pid, num, den, 0, 0), 1e-10, 1e7, 1.001)
	if ms > 4.05 || f != PidtuneP && f != PidtunePD && pm < 58.5 {
		t.Errorf("%s: %+v phase margin %.3g, |S| %.3g", name, pid, pm, ms)
	}
}

// FPLHR5 review: the back-off gate's band ends at 1e3 times the automatic
// crossover, and a design backed off below it can cross 0 dB again above
// it: PDF Kp −479, Kd −6.4e5, Tf 2639 crossed at 36.4 rad/s, above the band
// end 21.3, with PM 1.2° and |S| 49.6. Above the band the gate scans up to
// where the loop's Markov tail bound keeps |L| ≤ 3/4. Oracle: exact Routh
// test, dense margins and |S| up to 1e7 rad/s.
func TestPidtuneGateScansAboveBand(t *testing.T) {
	num, den := Poly{-1.8326830463596728, -4.165603628320087e-05}, Poly{1, 0.7334709862442443, 0.25518924748370436, 0.03900616993539339}
	p := pidtuneBackoffPlant(t, num, den, 0, 0)
	for _, f := range []PidtuneType{PidtunePDF, PidtunePIDF} {
		name := fmt.Sprintf("%s %v/%v", f, num, den)
		pid, err := Pidtune(p, f, 0, nil)
		if err != nil {
			if !errors.Is(err, ErrPIDTuningTargetUnattainable) {
				t.Errorf("%s: %v", name, err)
			}
			continue
		}
		pidtuneRolloffRobust(t, name, f, pid, num, den)
	}
}

// pidtuneExactHurwitz against roots: s² + 3s + 2 + K under P is Hurwitz for
// K > −2; a PI's integrator with Ki < 0 adds a root in Re s > 0.
func TestPidtuneExactHurwitzOracle(t *testing.T) {
	for _, c := range []struct {
		pid  PID
		want bool
	}{
		{PID{Kp: 1}, true}, {PID{Kp: -1.9}, true}, {PID{Kp: -2}, false}, {PID{Kp: -3}, false},
		{PID{Kp: 1, Ki: 1}, true}, {PID{Kp: 1, Ki: -1}, false}, {PID{Kp: 1, Ki: 100}, false},
		{PID{Kp: 1, Kd: 1, Tf: 0.1}, true}, {PID{Kp: 1, Ki: 1, Kd: -4}, false}, {PID{Kp: 1, Ki: 1, Kd: -0.5}, true},
	} {
		if got := pidtuneExactHurwitz(&c.pid, Poly{1}, Poly{1, 3, 2}); got != c.want {
			t.Errorf("%+v: Hurwitz %v, want %v", c.pid, got, c.want)
		}
	}
}
