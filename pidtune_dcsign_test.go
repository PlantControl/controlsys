package controlsys

import (
	"math"
	"math/big"
	"testing"
)

const pidDCSignPrec = 400

func pidDCSignBig(p Poly) []*big.Float {
	out := make([]*big.Float, len(p))
	for i, c := range p {
		out[i] = new(big.Float).SetPrec(pidDCSignPrec).SetFloat64(c)
	}
	return out
}

func pidDCSignBigMulAdd(a, b, c, d Poly) []*big.Float {
	ab, cd := pidDCSignBigMul(a, b), pidDCSignBigMul(c, d)
	if len(ab) < len(cd) {
		ab, cd = cd, ab
	}
	off := len(ab) - len(cd)
	for i, v := range cd {
		ab[off+i].Add(ab[off+i], v)
	}
	return ab
}

func pidDCSignBigMul(a, b Poly) []*big.Float {
	x, y := pidDCSignBig(a), pidDCSignBig(b)
	out := pidDCSignBig(make(Poly, len(a)+len(b)-1))
	t := new(big.Float).SetPrec(pidDCSignPrec)
	for i := range x {
		for j := range y {
			out[i+j].Add(out[i+j], t.Mul(x[i], y[j]))
		}
	}
	return out
}

// pidDCSignSchurCohn reports whether every root of p (descending powers)
// lies strictly inside the unit circle, by the Schur–Cohn recursion in
// extended precision.
func pidDCSignSchurCohn(p []*big.Float) bool {
	for len(p) > 1 && p[0].Sign() == 0 {
		p = p[1:]
	}
	for len(p) > 1 {
		n := len(p) - 1
		a, b := p[0], p[n]
		if new(big.Float).Abs(b).Cmp(new(big.Float).Abs(a)) >= 0 {
			return false
		}
		q := make([]*big.Float, n)
		t := new(big.Float).SetPrec(pidDCSignPrec)
		for k := range n {
			q[k] = new(big.Float).SetPrec(pidDCSignPrec).Mul(a, p[k])
			q[k].Sub(q[k], t.Mul(b, p[n-k]))
		}
		p = q
	}
	return true
}

// pidDCSignEval evaluates p at e^{jθ} in extended precision, with z − 1
// formed as −2sin²(θ/2) + j·sin θ so samples beside z = 1 keep their
// relative accuracy.
func pidDCSignEval(p Poly, th float64) complex128 {
	nf := func(x float64) *big.Float { return new(big.Float).SetPrec(pidDCSignPrec).SetFloat64(x) }
	sh := math.Sin(th / 2)
	zr := nf(1)
	zr.Sub(zr, nf(2*sh*sh))
	zi := nf(math.Sin(th))
	re, im, t1, t2 := nf(0), nf(0), nf(0), nf(0)
	for _, c := range p {
		nr := nf(0).Sub(t1.Mul(re, zr), t2.Mul(im, zi))
		im.Add(t1.Mul(re, zi), t2.Mul(im, zr))
		re.Add(nr, nf(c))
	}
	r, _ := re.Float64()
	i, _ := im.Float64()
	return complex(r, i)
}

// pidDCSignCheckRobust checks pid on the discrete num/den by extended
// precision oracles: Schur–Cohn on the closed-loop polynomial, a gain
// crossover with every signed margin at least minPM, and |S| ≤ 4.
func pidDCSignCheckRobust(t *testing.T, name string, pid *PID, num, den Poly, dt, minPM float64) {
	t.Helper()
	numC, denC := pidtuneOracleController(pid, dt)
	if !pidDCSignSchurCohn(pidDCSignBigMulAdd(den, denC, num, numC)) {
		t.Errorf("%s: %+v unstable", name, pid)
	}
	L := func(w float64) complex128 {
		th := w * dt
		return pidDCSignEval(num, th) * pidDCSignEval(numC, th) / (pidDCSignEval(den, th) * pidDCSignEval(denC, th))
	}
	pms, ms := pidtuneSignedMargins(L, 1e-10, math.Pi/dt)
	if len(pms) == 0 || ms > pidTuningMaxSensitivity {
		t.Errorf("%s: %+v crossovers %v, |S| %.3g", name, pid, pms, ms)
	}
	for _, m := range pms {
		if math.Abs(m) < minPM {
			t.Errorf("%s: %+v margin %.3g°", name, pid, m)
		}
	}
}
