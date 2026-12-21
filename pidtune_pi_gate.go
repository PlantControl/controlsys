package controlsys

import (
	"fmt"
	"math"
	"math/big"
	"slices"
)

// Near a lightly damped pole a peak and both adjacent gain crossings
// can fit between successive representable frequencies.
func (g *pidtuneGate) checkResonantPI(pid *PID, floor float64) error {
	if len(g.p.modes) == 0 || g.plant.HasDelay() || g.plant.IsDescriptor() || g.plant.n() > exactDetMaxOrder {
		return nil
	}
	if g.polys == nil {
		g.polys = exactLoopPolys(g.plant, false)
	}
	if g.polys == nil {
		return nil
	}
	n, d := g.polys.piLoop(pid)
	den := absSqIm(d)
	closed := absSqIm(ipolyAxpy(big.NewInt(1), d, big.NewInt(1), n))
	sens := ipolyAxpy(big.NewInt(pidTuningMaxSensitivity*pidTuningMaxSensitivity), closed, big.NewInt(-1), den)
	if len(sens) > 0 && (sens[0].Sign() < 0 || sens[len(sens)-1].Sign() < 0 || pidNegativeAtRoot(ipolyDeriv(sens), sens)) {
		return fmt.Errorf("PI sensitivity exceeds %g near a resonance: %w", float64(pidTuningMaxSensitivity), ErrPIDTuningTargetUnattainable)
	}
	if floor <= 0 {
		return nil
	}
	// At unit gain |1+L|² = 4 sin²(PM/2). Round the rejection threshold down.
	v := 2 * math.Sin(floor*(math.Pi/360))
	t := newDyadic(v * v * (1 - 0x1p-47))
	c := xpDyadicInts([]dyadic{newDyadic(1), t})
	gap := ipolyAxpy(c[0], closed, c[1].Neg(c[1]), den)
	gain := ipolyAxpy(big.NewInt(1), absSqIm(n), big.NewInt(-1), den)
	if pidNegativeAtRoot(gain, gap) {
		return fmt.Errorf("PI phase margin below %g° near a resonance: %w", floor, ErrPIDTuningTargetUnattainable)
	}
	return nil
}

func (p *loopPolys) piLoop(pid *PID) (num, den ipoly) {
	kp, ki := newDyadic(pid.Kp), newDyadic(pid.Ki)
	if p.dt == 0 {
		ki.e += p.k
	} else {
		// In v=(z−1)/(z+1), the three integrators are dt/2 · (1/v + σ).
		ki = ki.mul(newDyadic(p.dt))
		ki.e--
		switch pid.IFormula {
		case BackwardEuler:
			kp = kp.add(ki)
		case ForwardEuler:
			kp = kp.sub(ki)
		}
	}
	c := xpDyadicInts([]dyadic{ki, kp, newDyadic(1)})
	return ipolyMul(p.num, c[:2]), ipolyShift(ipolyMul(p.den, c[2:]))
}

func pidNegativeAtRoot(p, q ipoly) bool {
	if len(p) < 2 || len(q) == 0 {
		return false
	}
	if signVariations(q) == 0 && q[len(q)-1].Sign() >= 0 {
		return false
	}
	sum := pidRootSigns(p, q)
	if sum < 0 {
		return true
	}
	if sum == pidRootSigns(p, nil) {
		return false
	}
	// A zero of both polynomials does not violate a non-strict bound.
	return sum < pidRootSigns(p, ipolyMul(q, q))
}

// The Sturm–Tarski query sums sign(q) at the distinct positive roots
// of p. A nil q counts those roots. sturmRem uses descending powers.
func pidRootSigns(p, q ipoly) int {
	p = ipolyPrimitive(p)
	a := ipolyReverse(p)
	u := ipolyDeriv(p)
	if q != nil {
		u = ipolyMul(u, ipolyPrimitive(q))
	}
	b := ipolyReverse(ipolyPrimitive(u))
	if len(b) >= len(a) {
		b = sturmRem(b, a)
		for _, x := range b {
			x.Neg(x)
		}
	}
	atZero := func(p ipoly) int {
		for _, v := range slices.Backward(p) {
			if s := v.Sign(); s != 0 {
				return s
			}
		}
		return 0
	}
	sum := 0
	for len(b) > 0 {
		if atZero(a) != atZero(b) {
			sum++
		}
		if a[0].Sign() != b[0].Sign() {
			sum--
		}
		a, b = b, sturmRem(a, b)
	}
	return sum
}
