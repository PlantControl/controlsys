package controlsys

import "plantcontrol.org/v1/gonum/mat"

func (sys *System) discretizeImpulseParity(dt float64, trans *impulseTransition) (*System, error) {
	n, m, p := sys.Dims()
	out := &System{A: newDense(n, n), B: denseCopy(sys.B), C: denseCopy(sys.C), D: newDense(p, m), Dt: dt}
	if n > 0 {
		if trans != nil {
			out.A = trans.ad
		} else if ad, ok := stiffExp(sys.A, dt); ok {
			out.A = ad
		} else {
			out.A = expmScaled(sys.A, dt)
		}
		if m > 0 {
			out.B.Mul(out.A, sys.B)
			out.B.Scale(dt, out.B)
			if p > 0 {
				out.D.Mul(sys.C, sys.B)
				out.D.Scale(dt, out.D)
			}
		}
	}
	if sys.Delay != nil {
		var err error
		out.Delay, err = convertDelayToDiscrete(sys.Delay, dt)
		if err != nil {
			return nil, err
		}
	}
	propagateNames(out, sys)
	return out, nil
}

// A slow pole of a stiff pencil can be lost even in a correctly rounded
// E⁻¹A. Keep the low words through exp, including any fractional shift.
// The state coordinates and therefore the impulse map stay unchanged.
type impulseTransition struct {
	a    encDD
	norm float64
	ad   *mat.Dense
}

func newImpulseTransition(src, fold *System, dt float64) *impulseTransition {
	n, _, _ := fold.Dims()
	if n < 2 || n > zohWideLimit || src.LFT != nil || !src.IsDescriptor() {
		return nil
	}
	norm := mat.Norm(fold.A, 1)
	// Leave Schur blocks to stiffExp. Scaling to 1/8 needs at most
	// 67 squarings here, each of which can double the error near one.
	if !(norm*dt*qzLargeRatio >= 1 && norm*dt <= 0x1p64) || upperQuasiTriangular(fold.A) {
		return nil
	}
	ar := encArenas.Get().(*encArena)
	ar.reset()
	defer encArenas.Put(ar)
	a, ok := encBigOf(ar, src.E).solve(encBigOf(ar, src.A))
	if !ok || !allFiniteDense(a.round()) {
		return nil
	}
	x := &impulseTransition{a: a.dd(), norm: norm}
	x.ad = x.exp(dt)
	if x.ad == nil {
		return nil
	}
	return x
}

func (t *impulseTransition) exp(h float64) *mat.Dense {
	ws := encWSs.Get().(*encWS)
	ws.reset()
	defer encWSs.Put(ws)
	a := t.a
	a.ws = ws
	s, x, _, _ := smallHoldPhi(a.scale(h), t.norm*h)
	for range s {
		x = x.mul(x, false)
	}
	x.ws = nil
	ad := x.round()
	if !allFiniteDense(ad) {
		return nil
	}
	return ad
}
