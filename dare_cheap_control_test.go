package controlsys

import (
	"math/big"
)

// dareDoublingHB is dareDoublingBig on 320-bit matrices (s.r == 0 for no
// cross term), at most steps doublings; it reports convergence.
func dareDoublingHB(a, b, h, r, s hbMat, steps int) (hbMat, bool) {
	n := a.r
	if s.r > 0 {
		rs := hbSolve(r, s.t())
		a = hbAdd(a, hbMul(b, rs), -1)
		h = hbAdd(h, hbMul(s, rs), -1)
	}
	g := hbMul(b, hbSolve(r, b.t()))
	eye := newHbMat(n, n)
	for i := range n {
		eye.at(i, i).SetInt64(1)
	}
	tol := new(big.Float).SetPrec(hbPrec).SetFloat64(1e-80)
	for range steps {
		w := hbAdd(eye, hbMul(g, h), 1)
		wa, wg := hbSolve(w, a), hbSolve(w, g)
		hn := hbAdd(h, hbMul(hbMul(a.t(), h), wa), 1)
		gn := hbAdd(g, hbMul(hbMul(a, wg), a.t()), 1)
		an := hbMul(a, wa)
		d := hbAdd(hn, h, -1)
		a, g, h = an, gn, hn
		dm, hm := new(big.Float), new(big.Float)
		for i := range d.d {
			if v := new(big.Float).Abs(d.d[i]); v.Cmp(dm) > 0 {
				dm = v
			}
			if v := new(big.Float).Abs(h.d[i]); v.Cmp(hm) > 0 {
				hm = v
			}
		}
		if dm.Cmp(new(big.Float).Mul(hm, tol)) <= 0 {
			return h, true
		}
	}
	return h, false
}
