package controlsys

import (
	"math"
	"math/big"
	"slices"
)

// intScaleRoots scales p, leading coefficient first, in place so that its
// roots are those of p times den/num.
func intScaleRoots(p []*big.Int, num, den *big.Int) {
	scale := big.NewInt(1)
	for _, v := range slices.Backward(p) {
		v.Mul(v, scale)
		scale.Mul(scale, num)
	}
	scale.SetInt64(1)
	for _, v := range p {
		v.Mul(v, scale)
		scale.Mul(scale, den)
	}
}

// dyadic is the exact value m·2^e.
type dyadic struct {
	m *big.Int
	e int
}

func newDyadic(x float64) dyadic {
	f, e := math.Frexp(x)
	return dyadic{big.NewInt(int64(math.Ldexp(f, 53))), e - 53}
}

func (d dyadic) mul(o dyadic) dyadic { return dyadic{new(big.Int).Mul(d.m, o.m), d.e + o.e} }

// sub returns d − o.
func (d dyadic) add(o dyadic) dyadic { return d.sub(dyadic{new(big.Int).Neg(o.m), o.e}) }

func (d dyadic) sub(o dyadic) dyadic {
	if d.e <= o.e {
		t := new(big.Int).Lsh(o.m, uint(o.e-d.e))
		return dyadic{t.Sub(d.m, t), d.e}
	}
	t := new(big.Int).Lsh(d.m, uint(d.e-o.e))
	return dyadic{t.Sub(t, o.m), o.e}
}

// intCharPoly returns det(λI−m), leading coefficient first, by Berkowitz's
// division-free recursion: the polynomial of the leading (r+1)×(r+1) block
// is the lower-triangular Toeplitz matrix with first column
// (1, −m_rr, −R·C, −R·M·C, …, −R·M^(r−1)·C) times that of the leading r×r
// block M, with R and C the rest of row and column r.
func intCharPoly(m [][]*big.Int) []*big.Int {
	n := len(m)
	c := []*big.Int{big.NewInt(1), new(big.Int).Neg(m[0][0])}
	t := new(big.Int)
	for r := 1; r < n; r++ {
		col := make([]*big.Int, r+2)
		col[0], col[1] = big.NewInt(1), new(big.Int).Neg(m[r][r])
		v, w := make([]*big.Int, r), make([]*big.Int, r)
		for i := range v {
			v[i], w[i] = new(big.Int).Set(m[i][r]), new(big.Int)
		}
		for k := range r {
			s := new(big.Int)
			for j := range r {
				s.Add(s, t.Mul(m[r][j], v[j]))
			}
			col[k+2] = s.Neg(s)
			if k == r-1 {
				break
			}
			for i := range r {
				w[i].SetInt64(0)
				for j := range r {
					w[i].Add(w[i], t.Mul(m[i][j], v[j]))
				}
			}
			v, w = w, v
		}
		next := make([]*big.Int, r+2)
		for i := range next {
			s := new(big.Int)
			for j := max(0, i-r-1); j <= min(i, r); j++ {
				s.Add(s, t.Mul(col[i-j], c[j]))
			}
			next[i] = s
		}
		c = next
	}
	return c
}

// intShift returns the coefficients of p(x+h), leading first.
func intShift(p []*big.Int, h *big.Int) []*big.Int {
	q := make([]*big.Int, len(p))
	for i, v := range p {
		q[i] = new(big.Int).Set(v)
	}
	t := new(big.Int)
	for i := 1; i < len(q); i++ {
		for j := 1; j <= len(q)-i; j++ {
			q[j].Add(q[j], t.Mul(q[j-1], h))
		}
	}
	return q
}

// intContent divides p by the gcd of its coefficients.
func intContent(p []*big.Int) {
	stripCommonTwos(p)
	var g, rem big.Int
	for _, v := range p {
		if v.Sign() == 0 {
			continue
		}
		g.GCD(nil, nil, &g, v)
		if g.BitLen() == 1 {
			return
		}
	}
	if g.Sign() == 0 {
		return
	}
	for _, v := range p {
		v.QuoRem(v, &g, &rem)
	}
}

// intHurwitz reports whether every root of p, leading coefficient first,
// has negative real part, by the fraction-free Routh array: strict
// stability needs every first-column entry nonzero and of one sign, and
// rows scaled by positive factors keep their signs.
func intHurwitz(p []*big.Int) bool {
	if len(p) == 0 || p[0].Sign() == 0 {
		return false
	}
	neg := p[0].Sign() < 0
	row := func(off int) []*big.Int {
		var out []*big.Int
		for i := off; i < len(p); i += 2 {
			v := new(big.Int).Set(p[i])
			if neg {
				v.Neg(v)
			}
			out = append(out, v)
		}
		return out
	}
	prev, cur := row(0), row(1)
	t := new(big.Int)
	for range len(p) - 1 {
		if len(cur) == 0 || cur[0].Sign() <= 0 {
			return false
		}
		next := make([]*big.Int, len(prev)-1)
		for j := range next {
			v := new(big.Int).Mul(cur[0], prev[j+1])
			if j+1 < len(cur) {
				v.Sub(v, t.Mul(prev[0], cur[j+1]))
			}
			next[j] = v
		}
		intContent(next)
		prev, cur = cur, next
	}
	return true
}

// intSchur reports whether every root of p, leading coefficient first,
// lies strictly inside the unit circle, by the fraction-free Schur–Cohn
// recursion.
func intSchur(p []*big.Int) bool {
	c := p
	var t, rem big.Int
	var prev *big.Int
	for n := len(p) - 1; n > 0; n-- {
		if c[n].CmpAbs(c[0]) >= 0 {
			return false
		}
		if n == 1 {
			return true
		}
		if n == 2 {
			// Cancel the common |c₀−c₂| from the last inequality.
			return c[1].CmpAbs(t.Add(c[0], c[2])) < 0
		}

		// Once c is the first row of the Schur–Cohn matrix, each
		// reduction is a Bareiss step. For Hᵢⱼ = Hᵢ₋₁,ⱼ₋₁ + pᵢpⱼ − pₙ₋ᵢpₙ₋ⱼ
		// (zero outside the matrix), cⱼ = H₀ⱼ. The first row after
		// eliminating H₀₀ is c₀cᵢ − cₙcₙ₋ᵢ up to the previous pivot.
		// Dividing by it is exact and keeps the entries at minor size.
		q := make([]*big.Int, n)
		for i := range q {
			v := new(big.Int).Mul(c[0], c[i])
			v.Sub(v, t.Mul(c[n], c[n-i]))
			if prev != nil {
				v.QuoRem(v, prev, &rem)
			}
			q[i] = v
		}
		if n < len(p)-1 {
			prev = c[0]
		}
		c = q
	}
	return true
}

// dyadicPolyFloat returns p divided by its leading coefficient, rounded to
// float64, with ok false when a coefficient overflows. Each coefficient
// keeps its own relative accuracy, as tiny roots of p ask.
func dyadicPolyFloat(p []dyadic) (Poly, bool) {
	if len(p) == 0 {
		return Poly{0}, true
	}
	shift := p[0].m.BitLen() + p[0].e
	out := make(Poly, len(p))
	for i, v := range p {
		f := new(big.Float).SetInt(v.m)
		out[i], _ = f.SetMantExp(f, v.e-shift).Float64()
		if math.IsInf(out[i], 0) {
			return nil, false
		}
	}
	return out, true
}

// dyadicCharPoly returns det(λI−a), leading coefficient first: with
// a = m·2^e for an integer m, its λ^(n−k) coefficient is 2^(k·e) times m's.
func dyadicCharPoly(a [][]dyadic) []dyadic {
	if len(a) == 0 {
		return []dyadic{newDyadic(1)}
	}
	e := a[0][0].e
	for _, row := range a {
		for _, v := range row {
			e = min(e, v.e)
		}
	}
	m := make([][]*big.Int, len(a))
	for i, row := range a {
		m[i] = make([]*big.Int, len(row))
		for j, v := range row {
			m[i][j] = new(big.Int).Lsh(v.m, uint(v.e-e))
		}
	}
	c := intCharPoly(m)
	out := make([]dyadic, len(c))
	for k, v := range c {
		out[k] = dyadic{v, k * e}
	}
	return out
}
