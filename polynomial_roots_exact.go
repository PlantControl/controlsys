package controlsys

import (
	"math"
	"math/big"
	"math/cmplx"
)

// bigC is a complex number of big.Float parts with an inclusion radius.
type bigC struct {
	re, im *big.Float
}

func (z bigC) complex() complex128 {
	re, _ := z.re.Float64()
	im, _ := z.im.Float64()
	return complex(re, im)
}

// In descending powers, q/gcd(q,q') contains each root once.
func rootFactor(q []*big.Int) (f, g []*big.Int, ok bool) {
	g = xpGcd(q, xpDeriv(q))
	if len(g) <= 1 {
		return q, g, true
	}
	f, ok = xpDivExact(q, g)
	return f, g, ok
}

func aberthFactor(f []*big.Int) ([]bigC, bool) {
	d := len(f) - 1
	if d == 1 {
		x := new(big.Rat).SetFrac(new(big.Int).Neg(f[1]), f[0])
		return []bigC{{re: new(big.Float).SetPrec(256).SetRat(x), im: new(big.Float)}}, true
	}
	if f[d].Sign() == 0 {
		z, ok := aberthFactor(f[:d])
		if !ok {
			return nil, false
		}
		return append(z, bigC{re: new(big.Float), im: new(big.Float)}), true
	}
	p := make([]*big.Rat, len(f))
	for i, c := range f {
		p[d-i] = new(big.Rat).SetInt(c)
	}
	if z, ok := aberth(p, 256); ok {
		return z, true
	}
	q, c := centerRootCluster(f)
	if c == nil {
		return aberth(p, 512)
	}
	lo := 0
	if q[0].Sign() == 0 {
		lo++
	}
	z, ok := aberth(q[lo:], 512)
	if !ok {
		return nil, false
	}
	if lo > 0 {
		z = append(z, bigC{re: new(big.Float).SetPrec(512), im: new(big.Float).SetPrec(512)})
	}
	for _, w := range z {
		w.re.Add(w.re, c)
	}
	return z, true
}

// Tight clusters can lose most of the working precision in Horner's
// rule. Translate the polynomial exactly, but only if its leading term
// dominates on a disk excluding the origin, so adding the center back
// cannot cancel a small root.
func centerRootCluster(f []*big.Int) ([]*big.Rat, *big.Float) {
	d := len(f) - 1
	if d < 2 || f[1].Sign() == 0 {
		return nil, nil
	}
	c := new(big.Rat).SetFrac(new(big.Int).Neg(f[1]), new(big.Int).Mul(f[0], big.NewInt(int64(d))))
	mid := new(big.Float).SetPrec(96).SetRat(c)
	c, _ = mid.Rat(nil)
	a, b := c.Num(), c.Denom()
	k := b.BitLen() - 1
	p := make(ipoly, d+1)
	for j, x := range f {
		p[d-j] = new(big.Int).Lsh(x, uint(j*k))
	}
	h := taylorShiftBy(p, a)
	u := new(big.Int).Abs(a)
	bound := new(big.Int).Abs(h[d])
	var t big.Int
	for i := d - 1; i >= 0; i-- {
		bound.Mul(bound, u).Sub(bound, t.Lsh(t.Abs(h[i]), uint(d-i)))
		if bound.Sign() <= 0 {
			return nil, nil
		}
	}
	q := make([]*big.Rat, len(h))
	for i, x := range h {
		q[i] = new(big.Rat).SetFrac(x, new(big.Int).Lsh(big.NewInt(1), uint((d-i)*k)))
	}
	return q, mid
}

func aberth(p []*big.Rat, prec uint) ([]bigC, bool) {
	d := len(p) - 1
	nf := func() *big.Float { return new(big.Float).SetPrec(prec) }
	a := make([]*big.Float, d+1)
	la := make([]float64, d+1)
	for i, c := range p {
		a[i] = nf().SetRat(c)
		la[i] = math.Inf(-1)
		if a[i].Sign() != 0 {
			la[i] = bigLog2(a[i])
		}
	}
	var hull []int
	for i := 0; i <= d; i++ {
		if math.IsInf(la[i], -1) {
			continue
		}
		for len(hull) >= 2 {
			u, v := hull[len(hull)-2], hull[len(hull)-1]
			if (la[v]-la[u])*float64(i-u) <= (la[i]-la[u])*float64(v-u) {
				hull = hull[:len(hull)-1]
			} else {
				break
			}
		}
		hull = append(hull, i)
	}
	zr, zi := make([]*big.Float, 0, d), make([]*big.Float, 0, d)
	for h := 0; h+1 < len(hull); h++ {
		u, v := hull[h], hull[h+1]
		lr := (la[u] - la[v]) / float64(v-u)
		for t := range v - u {
			th := 2*math.Pi*float64(t)/float64(v-u) + 2*math.Pi*float64(u)/float64(d) + 0.4
			e := math.Floor(lr)
			mag := nf().SetMantExp(nf().SetFloat64(math.Exp2(lr-e)), int(e))
			zr = append(zr, nf().Mul(mag, nf().SetFloat64(math.Cos(th))))
			zi = append(zi, nf().Mul(mag, nf().SetFloat64(math.Sin(th))))
		}
	}
	if len(zr) != d {
		return nil, false
	}
	done := make([]bool, d)
	// Extra precision pays for cancellation in tight clusters. Keep the 216-bit correction target.
	lim := math.Max(40-float64(prec), -216)
	pr, pi, dr, di := nf(), nf(), nf(), nf()
	for range 300 {
		all := true
		for i := range d {
			if done[i] {
				continue
			}
			zeroPolyHorner(a, zr[i], zi[i], pr, pi, dr, di, prec)
			if pr.Sign() == 0 && pi.Sign() == 0 {
				done[i] = true
				continue
			}
			if dr.Sign() == 0 && di.Sign() == 0 {
				return nil, false
			}
			wr, wi := bigCDiv(pr, pi, dr, di, prec)
			sr, si := nf(), nf()
			for j := range d {
				if j == i {
					continue
				}
				xr, xi := nf().Sub(zr[i], zr[j]), nf().Sub(zi[i], zi[j])
				if xr.Sign() == 0 && xi.Sign() == 0 {
					return nil, false
				}
				ur, ui := bigCDiv(nf().SetInt64(1), nf(), xr, xi, prec)
				sr.Add(sr, ur)
				si.Add(si, ui)
			}
			mr := nf().Sub(nf().Mul(wr, sr), nf().Mul(wi, si))
			mi := nf().Add(nf().Mul(wr, si), nf().Mul(wi, sr))
			mr.Sub(nf().SetInt64(1), mr)
			if mr.Sign() == 0 && mi.Sign() == 0 {
				return nil, false
			}
			stR, stI := bigCDiv(wr, wi, mr, nf().Neg(mi), prec)
			zr[i].Sub(zr[i], stR)
			zi[i].Sub(zi[i], stI)
			if bigLog2Abs(stR, stI)-bigLog2Abs(zr[i], zi[i]) < lim {
				done[i] = true
			} else {
				all = false
			}
		}
		if all {
			out := make([]bigC, d)
			for i := range out {
				out[i] = bigC{re: zr[i], im: zi[i]}
			}
			return out, true
		}
	}
	return nil, false
}

func bigLog2(x *big.Float) float64 {
	m := new(big.Float)
	e := x.MantExp(m)
	f, _ := m.Float64()
	return float64(e) + math.Log2(math.Abs(f))
}

func bigLog2Abs(re, im *big.Float) float64 {
	switch {
	case re.Sign() == 0 && im.Sign() == 0:
		return math.Inf(-1)
	case re.Sign() == 0:
		return bigLog2(im)
	case im.Sign() == 0:
		return bigLog2(re)
	}
	a, b := bigLog2(re), bigLog2(im)
	hi := math.Max(a, b)
	return hi + 0.5*math.Log2(math.Exp2(2*(a-hi))+math.Exp2(2*(b-hi)))
}

// zeroPolyHorner sets p and dp to the values at z of the polynomial with
// ascending coefficients a and of its derivative.
func zeroPolyHorner(a []*big.Float, zr, zi, pr, pi, dr, di *big.Float, prec uint) {
	nf := func() *big.Float { return new(big.Float).SetPrec(prec) }
	d := len(a) - 1
	pr.SetPrec(prec).Set(a[d])
	pi.SetPrec(prec).SetInt64(0)
	dr.SetPrec(prec).SetInt64(0)
	di.SetPrec(prec).SetInt64(0)
	t1, t2 := nf(), nf()
	for k := d - 1; k >= 0; k-- {
		nr := nf().Sub(t1.Mul(dr, zr), t2.Mul(di, zi))
		ni := nf().Add(t1.Mul(dr, zi), t2.Mul(di, zr))
		dr.Add(nr, pr)
		di.Add(ni, pi)
		qr := nf().Sub(t1.Mul(pr, zr), t2.Mul(pi, zi))
		qi := nf().Add(t1.Mul(pr, zi), t2.Mul(pi, zr))
		pr.Add(qr, a[k])
		pi.Set(qi)
	}
}

func bigCDiv(ar, ai, br, bi *big.Float, prec uint) (*big.Float, *big.Float) {
	nf := func() *big.Float { return new(big.Float).SetPrec(prec) }
	d := nf().Add(nf().Mul(br, br), nf().Mul(bi, bi))
	x := nf().Add(nf().Mul(ar, br), nf().Mul(ai, bi))
	y := nf().Sub(nf().Mul(ai, br), nf().Mul(ar, bi))
	return x.Quo(x, d), y.Quo(y, d)
}

func roundedPolyRoots(roots []bigC) ([]complex128, bool) {
	out := make([]complex128, 0, len(roots))
	for _, r := range roots {
		z := r.complex()
		if cmplx.IsNaN(z) || cmplx.IsInf(z) {
			return nil, false
		}
		if math.Abs(imag(z)) < math.Abs(real(z))*eps()*100 {
			z = complex(real(z), 0)
		}
		out = append(out, z)
	}
	return out, true
}

// zpkRootPrec is the precision of the Newton refinement of zpkExactRoots.
const zpkRootPrec = 256

// zpkExactRoots locates the exact eigenvalues of a row check's stored A
// for its shared-pole windows. The polynomial is formed in the balanced
// frame, exactly: N = 2^−e·D⁻¹AD, D the power-of-two scale of balance,
// every entry of A shifted by its exponents, so cp, the integer
// coefficients of det(wI − N), highest first (Faddeev–LeVerrier), are those
// of A's polynomial up to the scaling w = 2^−e·λ. It is formed once, and
// refused (denied) before any exact work when its entries can exceed
// zpkExactCapBits bits or its cost exceeds zerosWorkCap. Per computed
// eigenvalue k, disk[k] is a point z_k = 2^e·w_k, w_k refined from it by
// Newton's method on cp, and a radius r_k with an exact eigenvalue of A
// within r_k of z_k: for p of degree n, p′/p = Σ 1/(z − λ_i), so some root
// lies within n·|p(z)/p′(z)| of z, which is evaluated exactly at the
// dyadic z_k; it is shared through the computed eigenvalues nearest z_k.
type zpkExactRoots struct {
	cp []*big.Int
	e  int
}

// zpkBigInt is v = m·2^e exactly.
func zpkBigInt(v *big.Float) (*big.Int, int) {
	if v.Sign() == 0 {
		return new(big.Int), math.MaxInt
	}
	exp := v.MantExp(nil)
	prec := int(v.MinPrec())
	m, _ := new(big.Float).SetMantExp(v, prec-exp).Int(nil)
	return m, exp - prec
}

// bound is n·|p(s)/p′(s)| for p = det(sI − A) at s = w·2^e, w dyadic,
// evaluated exactly and rounded up; +Inf where p′(s) = 0 ≠ p(s).
func (x *zpkExactRoots) bound(w zpkBigC) float64 {
	n := len(x.cp) - 1
	if n == 0 {
		return math.Inf(1)
	}
	ur, er := zpkBigInt(w.re)
	ui, ei := zpkBigInt(w.im)
	sh := min(er, ei)
	if sh == math.MaxInt {
		sh = 0
	}
	if er != math.MaxInt {
		ur.Lsh(ur, uint(er-sh))
	}
	if ei != math.MaxInt {
		ui.Lsh(ui, uint(ei-sh))
	}
	// w = u·2^sh; with t = 2^−sh, w = u/t.
	tk := big.NewInt(1)
	if sh >= 0 {
		ur.Lsh(ur, uint(sh))
		ui.Lsh(ui, uint(sh))
	} else {
		tk.Lsh(tk, uint(-sh))
	}
	pr, pi := new(big.Int).Set(x.cp[0]), new(big.Int)
	dr, di := new(big.Int), new(big.Int)
	tp := big.NewInt(1)
	var a, b, c big.Int
	for k := 1; k <= n; k++ {
		a.Mul(dr, ur)
		b.Mul(di, ui)
		c.Mul(dr, ui)
		di.Mul(di, ur).Add(di, &c).Add(di, pi)
		dr.Sub(&a, &b).Add(dr, pr)
		a.Mul(pr, ur)
		b.Mul(pi, ui)
		c.Mul(pr, ui)
		pi.Mul(pi, ur).Add(pi, &c)
		pr.Sub(&a, &b)
		tp.Mul(tp, tk)
		pr.Add(pr, c.Mul(x.cp[k], tp))
	}
	if pr.Sign() == 0 && pi.Sign() == 0 {
		return 0
	}
	if dr.Sign() == 0 && di.Sign() == 0 {
		return math.Inf(1)
	}
	// p/p′ = 2^e·P/(t·dP), the homogeneous P = t^n·p_N(u/t), dP = ∂P/∂u.
	num := new(big.Int).Add(a.Mul(pr, pr), b.Mul(pi, pi))
	den := new(big.Int).Add(a.Mul(dr, dr), b.Mul(di, di))
	den.Mul(den, c.Mul(tk, tk))
	f := new(big.Float).SetPrec(128).SetInt(num)
	f.Quo(f, new(big.Float).SetPrec(128).SetInt(den))
	f.Sqrt(f)
	mant := new(big.Float)
	exp := f.MantExp(mant)
	m, _ := mant.Float64()
	return float64(n) * math.Ldexp(m, exp+x.e) * (1 + 4*eps())
}

type zpkBigC struct{ re, im *big.Float }

func zpkBigF() *big.Float { return new(big.Float).SetPrec(zpkRootPrec) }

func zpkBigCOf(z complex128) zpkBigC {
	return zpkBigC{zpkBigF().SetFloat64(real(z)), zpkBigF().SetFloat64(imag(z))}
}

func (a zpkBigC) sub(b zpkBigC) zpkBigC {
	return zpkBigC{zpkBigF().Sub(a.re, b.re), zpkBigF().Sub(a.im, b.im)}
}

func (a zpkBigC) abs() float64 {
	r, _ := a.re.Float64()
	i, _ := a.im.Float64()
	return math.Hypot(r, i)
}
