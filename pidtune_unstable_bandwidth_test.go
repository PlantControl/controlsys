package controlsys

import (
	"errors"
	"fmt"
	"math/big"
	"testing"
)

var pidtuneAllTypes = []PidtuneType{PidtuneP, PidtuneI, PidtunePI, PidtunePD, PidtunePDF, PidtunePID, PidtunePIDF}

func pidtuneRat(v float64) *big.Rat { return new(big.Rat).SetFloat64(v) }

func pidtuneRatPoly(p ...*big.Rat) []*big.Rat { return p }

func pidtuneRatMul(a, b []*big.Rat) []*big.Rat {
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

func pidtuneRatAdd(a, b []*big.Rat) []*big.Rat {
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

// pidtuneExactSchur reports whether the discrete loop of pid on num/den
// (in z, highest power first) has every closed-loop root in |z| < 1, by
// the Schur–Cohn recursion on the exact characteristic polynomial in
// 2048-bit floats: an integrator among poles within 1e-3 of z = 1 defeats
// float64 root finding.
func pidtuneExactSchur(pid *PID, num, den Poly, dt float64) bool {
	r := pidtuneRat
	rdt := r(dt)
	poly := func(p Poly) []*big.Rat {
		out := make([]*big.Rat, len(p))
		for i, v := range p {
			out[i] = r(v)
		}
		return out
	}
	x := pidtuneRatPoly(r(1), r(-1))
	wi, wd := r(pidFormulaWeight(pid.IFormula)), r(pidFormulaWeight(pid.DFormula))
	one := r(1)
	iNum := pidtuneRatMul(pidtuneRatPoly(new(big.Rat).Mul(r(pid.Ki), rdt)), pidtuneRatPoly(wi, new(big.Rat).Sub(one, wi)))
	lead := new(big.Rat).Add(r(pid.Tf), new(big.Rat).Mul(wd, rdt))
	dd := pidtuneRatPoly(lead, new(big.Rat).Sub(rdt, lead))
	if dd[0].Sign() == 0 {
		dd = dd[1:]
	}
	kp, kd := pidtuneRatPoly(r(pid.Kp)), pidtuneRatPoly(r(pid.Kd))
	numC, denC := kp, pidtuneRatPoly(r(1))
	switch {
	case pid.Ki != 0 && pid.Kd != 0:
		numC = pidtuneRatAdd(pidtuneRatAdd(pidtuneRatMul(pidtuneRatMul(kp, x), dd), pidtuneRatMul(iNum, dd)), pidtuneRatMul(pidtuneRatMul(kd, x), x))
		denC = pidtuneRatMul(x, dd)
	case pid.Ki != 0:
		numC, denC = pidtuneRatAdd(pidtuneRatMul(kp, x), iNum), x
	case pid.Kd != 0:
		numC, denC = pidtuneRatAdd(pidtuneRatMul(kp, dd), pidtuneRatMul(kd, x)), dd
	}
	c := pidtuneRatAdd(pidtuneRatMul(poly(den), denC), pidtuneRatMul(poly(num), numC))
	for len(c) > 1 && c[0].Sign() == 0 {
		c = c[1:]
	}
	const prec = 2048
	f := make([]*big.Float, len(c))
	for i, v := range c {
		f[i] = new(big.Float).SetPrec(prec).SetRat(v)
	}
	for n := len(f) - 1; n > 0; n-- {
		k := new(big.Float).SetPrec(prec).Quo(f[n], f[0])
		if new(big.Float).Abs(k).Cmp(big.NewFloat(1)) >= 0 {
			return false
		}
		q := make([]*big.Float, n)
		for i := range q {
			q[i] = new(big.Float).SetPrec(prec).Mul(k, f[n-i])
			q[i].Sub(f[i], q[i])
		}
		f = q
	}
	return true
}

// pidtuneCheckDesigns runs every family at wc = 0: an error must be
// ErrPIDTuningTargetUnattainable, a design stable by pidtuneExactSchur.
// want lists families that must return a design.
func pidtuneCheckDesigns(t *testing.T, name string, p *System, num, den Poly, dt float64, want []PidtuneType) {
	t.Helper()
	for _, f := range pidtuneAllTypes {
		pid, err := Pidtune(p, f, 0, nil)
		if err != nil {
			if !errors.Is(err, ErrPIDTuningTargetUnattainable) {
				t.Errorf("%s %s: %v", name, f, err)
			}
			for _, w := range want {
				if w == f {
					t.Errorf("%s %s: %v", name, f, err)
				}
			}
			continue
		}
		if !pidtuneExactSchur(pid, num, den, dt) {
			t.Errorf("%s %s: %+v unstable", name, f, pid)
		}
	}
}

// Wave 11 merge: next to an integrator displaced 1.3e-7 inside z = 1 (case
// 0) FreqResponse and DCGain at DC are finite (0.2084, exact for the
// stored coefficients), so a pidTuningDCSign taking that DC sign sampled 3
// decades below wc, where the loop response fails, and every family
// errored; Pidtune now recognises the integrator itself. Case 1's computed
// pole lies 3.4e-5 outside z = 1 (the exact root of the stored denominator
// is 3.6e-7 inside).
// Oracle: exact Schur–Cohn test of every design.
func TestPidtuneDisplacedIntegratorDCSign(t *testing.T) {
	skipSlowUnderRace(t)
	for _, c := range []struct {
		num, den Poly
		dt       float64
		want     []PidtuneType
	}{
		{Poly{2.761969998249568e-16, 2.6332895798497864e-16, 6.196985260193668e-17}, Poly{1, -5.388323209156541, 12.045405202918547, -14.292531743733242, 9.488502158799133, -3.339413745774066, 0.486361336946173}, 0.01, []PidtuneType{PidtuneP, PidtunePI, PidtunePD, PidtunePDF, PidtunePID, PidtunePIDF}},
		{Poly{1.8748015424080903e-16}, Poly{1, -6.656527066165689, 18.974082402962605, -30.020939359334676, 28.473509438245436, -16.187809823253666, 5.1075991528389695, -0.6899147452929796}, 0.1, []PidtuneType{PidtuneP, PidtunePI, PidtunePD, PidtunePID, PidtunePIDF}},
	} {
		p := pidtuneBackoffPlant(t, c.num, c.den, c.dt, 0)
		pidtuneCheckDesigns(t, fmt.Sprintf("%v/%v", c.num, c.den), p, c.num, c.den, c.dt, c.want)
	}
}

// Pidtune's alternate crossover (A2OX65 ruling (c)): a displaced
// integrator 1e-15 below z = 1 whose AllMargin crossing 1.249e-9 rad/s
// lies above pidtuneMinCrossover, where the PI, PID and PIDF designs give
// unstable closed loops. The selection's alternate, the ½·slowest-pole
// fallback 0.1987 rad/s, has designs that pass the same checks, so Pidtune
// returns them, as before the gain crossing was resolved (sweep plant
// dd0472, amd64 generation). Oracle: exact Schur–Cohn of the closed loop.
func TestPidtuneAlternateCrossoverDisplacedIntegrator(t *testing.T) {
	num := Poly{4.487968497711598e-16}
	den := Poly{1, -5.4760546862420005, 12.558088121781791, -15.528701070525319, 11.063947095302435, -4.459408034277239, 0.9076768549507704, -0.06555496861936155, 6.687628922587585e-06}
	p := pidtuneBackoffPlant(t, num, den, 0.1, 0)
	for _, f := range []PidtuneType{PidtunePI, PidtunePID, PidtunePIDF} {
		pid, err := Pidtune(p, f, 0, nil)
		if err != nil {
			t.Errorf("%s: %v", f, err)
			continue
		}
		if !pidtuneExactSchur(pid, num, den, 0.1) {
			t.Errorf("%s: %+v unstable", f, pid)
		}
	}
}
