package controlsys

import (
	"math"
	"math/cmplx"
	"testing"
)

// padeClosedLoopStable reports whether 1 + C·num/den·e^{−τs} has all roots
// in the open LHP with the delay replaced by Padé approximants of orders
// 6..10, failing the test when they disagree.
func padeClosedLoopStable(t *testing.T, num, den Poly, c PID2, tau float64) bool {
	t.Helper()
	// C = (Kp·s(Tf·s+1) + Ki(Tf·s+1) + Kd·s²) / (s(Tf·s+1))
	cn := Poly{c.Kp*c.Tf + c.Kd, c.Kp + c.Ki*c.Tf, c.Ki}
	cd := Poly{c.Tf, 1, 0}
	var verdict []bool
	for order := 6; order <= 10; order++ {
		qk := make([]float64, order+1)
		qk[0] = 1
		for k := 1; k <= order; k++ {
			qk[k] = qk[k-1] * float64(order-k+1) / float64(k*(2*order-k+1))
		}
		pn, pd := make(Poly, order+1), make(Poly, order+1)
		for k := range order + 1 {
			v := qk[k] * math.Pow(tau, float64(k))
			pd[order-k] = v
			pn[order-k] = v * math.Pow(-1, float64(k))
		}
		chi := den.Mul(cd).Mul(pd).Add(num.Mul(cn).Mul(pn))
		roots, err := chi.Roots()
		if err != nil {
			t.Fatal(err)
		}
		ok := true
		for _, r := range roots {
			if c.Ki == 0 && cmplx.Abs(r) < 1e-12 {
				continue
			}
			if real(r) >= -1e-9 {
				ok = false
			}
		}
		verdict = append(verdict, ok)
	}
	for _, v := range verdict[1:] {
		if v != verdict[0] {
			t.Fatalf("%+v: Padé verdicts disagree: %v", c, verdict)
		}
	}
	return verdict[0]
}
