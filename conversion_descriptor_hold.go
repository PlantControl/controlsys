package controlsys

import (
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

func canRefineLFT(src *System, dt float64, method C2DMethod) bool {
	if !src.HasInternalDelay() || src.Delay != nil || src.InputDelay != nil || src.OutputDelay != nil ||
		(method != "" && method != C2DMethodZOH && method != C2DMethodFOH) {
		return false
	}
	n, m, p := src.Dims()
	if n < 2 || n > exactDetMaxOrder || max(m, p)+len(src.LFT.Tau) > 4*exactDetMaxOrder {
		return false
	}
	for _, d := range src.LFT.Tau {
		if z := d / dt; !isFinite(z) || math.Round(z) < 1 || !isIntegerSampleDelay(z) {
			return false
		}
	}
	return true
}

// The split fixes the state map T, but rounding its continuous parts
// independently can lose both the slow poles and C T⁻¹. Project the original
// pencil into those same coordinates before rounding the sampled model.
func (p c2dPlan) refinedLFT(src *System) (*System, *mat.Dense) {
	n, m, k := src.Dims()
	tr := p.rec.t
	if r, c := tr.Dims(); r != n || c != n || !allFiniteDense(tr) {
		return nil, nil
	}
	aug := conversionAugmentedRational(src)
	ar := encArenas.Get().(*encArena)
	ar.reset()
	defer encArenas.Put(ar)
	t := encBigOf(ar, tr)
	id := newEncBig(ar, n, n)
	for i := range n {
		id.d[i*(n+1)].SetInt64(1)
	}
	right, ok := t.solve(id)
	if !ok {
		return nil, nil
	}
	left, ok := encBigOf(ar, src.E).t().solve(t.t())
	if !ok {
		return nil, nil
	}
	h := left.mul(encBigOf(ar, src.A), true).mul(right, false).scale(p.dt)
	b := left.mul(encBigOf(ar, aug.B), true).scale(p.dt)
	c := encBigOf(ar, aug.C).mul(right, false)
	bound := mat.Norm(h.round(), 1)
	if !(bound > 0 && bound <= 0x1p48) || !allFiniteDense(b.round()) || !allFiniteDense(c.round()) {
		return nil, nil
	}

	ws := encWSs.Get().(*encWS)
	ws.reset()
	defer encWSs.Put(ws)
	a := h.dd()
	a.ws = ws
	foh := p.method == C2DMethodFOH
	ad, phi1, phi2 := scaledHoldPhi(a, bound, foh)
	u := b.dd()
	cc := c.dd()
	bd := phi1.mul(u, false)
	d := encDDOf(aug.D)
	var g1 *mat.Dense
	if foh {
		one := phi2.mul(u, false)
		one.ws = nil
		g1 = one.round()
		if !allFiniteDense(g1) {
			return nil, nil
		}
		bd = bd.add(ad.mul(one, false), 1).add(one, -1)
		d = d.add(cc.mul(one, false), 1)
	}
	disc := &System{A: ad.round(), B: bd.round(), C: cc.round(), D: d.round(), Dt: p.dt}
	if finiteSystemMatrices("C2D", disc, ErrOverflow) != nil {
		return nil, nil
	}
	tau := make([]float64, len(src.LFT.Tau))
	for i, z := range src.LFT.Tau {
		tau[i] = math.Round(z / p.dt)
	}
	out := splitConversionRational(disc, m, k, tau)
	propagateNames(out, p.sys)
	return out, g1
}

// At ‖x‖₁ ≤ 1/8 the omitted tail of φ₂ after x¹⁸/20! is below 2⁻¹²⁰.
// Form φ₁ = I + x φ₂ and exp(x) = I + x φ₁ without an inverse or subtraction.
func smallHoldPhi(a encDD, bound float64) (s int, ad, phi1, phi2 encDD) {
	n := a.r
	s = max(0, int(math.Ceil(math.Log2(8*bound))))
	x := a.scale(math.Ldexp(1, -s))
	var coef [21]dd
	coef[2] = dd{hi: .5}
	for j := 3; j <= 20; j++ {
		coef[j] = coef[j-1].div(dd{hi: float64(j)})
	}
	phi2 = newEncDD(a.ws, n, n)
	for j := 20; j >= 2; j-- {
		if j < 20 {
			phi2 = x.mul(phi2, false)
		}
		for i := range n {
			k := i * (n + 1)
			phi2.h[k], phi2.l[k] = ddPlus(phi2.h[k], phi2.l[k], coef[j].hi, coef[j].lo)
		}
	}
	id := newEncDD(a.ws, n, n)
	for i := range n {
		id.h[i*(n+1)] = 1
	}
	phi1 = id.add(x.mul(phi2, false), 1)
	ad = id.add(x.mul(phi1, false), 1)
	return s, ad, phi1, phi2
}

func scaledHoldPhi(a encDD, bound float64, foh bool) (ad, phi1, phi2 encDD) {
	s, ad, phi1, phi2 := smallHoldPhi(a, bound)
	for range s {
		if foh {
			phi2 = phi2.add(phi1.mul(phi1, false), .5).scale(.5)
		}
		phi1 = phi1.add(ad.mul(phi1, false), 1).scale(.5)
		ad = ad.mul(ad, false)
	}
	return ad, phi1, phi2
}
