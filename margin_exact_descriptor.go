package controlsys

import "math/big"

// descriptorBitBudget caps n times the widest scaled entry of E′ and A′,
// which bounds the determinants' width: Bareiss's cost grows with it, about
// 0.4 s at the cap for n = 24 (wide binary exponent spreads), seconds beyond.
const descriptorBitBudget = 1 << 13

// newDescriptorLoopPolys is newLoopPolys for the descriptor SISO loop
// (e, a, b, c, d), E singular or not: with E′ = 2^ke·E, A′ = 2^ka·A and
// t = 2^ka·s (z, discrete), M(t) = t·E′ − 2^ke·A′ = 2^(ke+ka)·(sE − A), so
// D(t) = det M(t) and R(t) = det[M(t) B′; −C′ 0] = D(t)·C′M(t)⁻¹B′, both
// integer polynomials of degree at most n, interpolated exactly from their
// values at t = 0, …, n. A singular pencil, det(sE − A) ≡ 0, or data
// beyond descriptorBitBudget is outside the scope (ok false).
func newDescriptorLoopPolys(n int, e, a, b, c []float64, d, dt float64) (*loopPolys, bool) {
	if n == 0 || n > marginCountMaxOrder {
		return nil, false
	}
	ka, ke := floatScale(a), floatScale(e)
	kb, kc, kd := floatScale(b), floatScale(c), floatScale([]float64{d})
	if ka > 4000 || ke > 4000 || kb > 4000 || kc > 4000 || kd > 4000 {
		return nil, false
	}
	E, A := make([]*big.Int, n*n), make([]*big.Int, n*n)
	for i := range a {
		E[i] = scaledInt(e[i], ke)
		A[i] = scaledInt(a[i], ke+ka)
	}
	width := 0
	for i := range a {
		width = max(width, E[i].BitLen(), A[i].BitLen())
	}
	if n*width > descriptorBitBudget {
		return nil, false
	}
	B, C := make([]*big.Int, n), make([]*big.Int, n)
	for i := range n {
		B[i], C[i] = scaledInt(b[i], kb), scaledInt(c[i], kc)
	}
	vd, vr := newIpoly(n+1), newIpoly(n+1)
	N1 := n + 1
	M, Mb := make([]*big.Int, n*n), make([]*big.Int, N1*N1)
	for i := range M {
		M[i] = new(big.Int)
	}
	for i := range Mb {
		Mb[i] = new(big.Int)
	}
	for t := range n + 1 {
		ti := big.NewInt(int64(t))
		for i := range n {
			for j := range n {
				M[i*n+j].Mul(ti, E[i*n+j]).Sub(M[i*n+j], A[i*n+j])
				Mb[i*N1+j].Set(M[i*n+j])
			}
			Mb[i*N1+n].Set(B[i])
			Mb[n*N1+i].Neg(C[i])
		}
		Mb[n*N1+n].SetInt64(0)
		vd[t] = detBareiss(n, M)
		vr[t] = detBareiss(N1, Mb)
	}
	q1, R := interpolateInt(vd), interpolateInt(vr)
	if len(q1) == 0 {
		return nil, false
	}
	for len(q1) < N1 {
		q1 = append(q1, new(big.Int))
	}
	for len(R) < N1 {
		R = append(R, new(big.Int))
	}
	if dt > 0 {
		for i := range q1 {
			q1[i].Lsh(q1[i], uint(ka*i))
			R[i].Lsh(R[i], uint(ka*i))
		}
	}
	p2kd := new(big.Int).Lsh(big.NewInt(1), uint(kd))
	dh := scaledInt(d, kd)
	if s := ke + ka - kb - kc; s >= 0 {
		R = ipolyAxpy(new(big.Int).Lsh(p2kd, uint(s)), R, new(big.Int), nil)
	} else {
		sh := new(big.Int).Lsh(big.NewInt(1), uint(-s))
		dh.Mul(dh, sh)
		p2kd.Mul(p2kd, sh)
		R = ipolyAxpy(new(big.Int).Lsh(big.NewInt(1), uint(kd)), R, new(big.Int), nil)
	}
	lp := &loopPolys{k: ka, dt: dt}
	lp.num = ipolyAxpy(big.NewInt(1), R, dh, q1)
	lp.den = ipolyAxpy(p2kd, q1, new(big.Int), nil)
	lp.numZ, lp.denZ = lp.num, lp.den
	if dt > 0 {
		lp.num, lp.den = ipolyBilinear(lp.num, n), ipolyBilinear(lp.den, n)
	}
	lp.num2, lp.den2 = absSqIm(lp.num), absSqIm(lp.den)
	return lp, true
}

// detBareiss is det M of the integer n×n matrix M by fraction-free
// elimination with row pivoting; M is overwritten.
func detBareiss(n int, M []*big.Int) *big.Int {
	neg := false
	prev := big.NewInt(1)
	t := new(big.Int)
	for k := range n - 1 {
		if M[k*n+k].Sign() == 0 {
			p := k + 1
			for p < n && M[p*n+k].Sign() == 0 {
				p++
			}
			if p == n {
				return new(big.Int)
			}
			for j := k; j < n; j++ {
				M[k*n+j], M[p*n+j] = M[p*n+j], M[k*n+j]
			}
			neg = !neg
		}
		pk := M[k*n+k]
		for i := k + 1; i < n; i++ {
			for j := k + 1; j < n; j++ {
				x := M[i*n+j]
				x.Mul(x, pk)
				x.Sub(x, t.Mul(M[i*n+k], M[k*n+j]))
				x.Quo(x, prev)
			}
		}
		prev = pk
	}
	det := new(big.Int).Set(M[n*n-1])
	if neg {
		det.Neg(det)
	}
	return det
}

// interpolateInt is the integer polynomial p, deg p < len(v), with
// p(i) = v[i], from Newton's forward differences: p = Σ Δᵏv₀·C(t, k),
// formed as Σ Δᵏv₀·(m!/k!)·t(t−1)⋯(t−k+1) and divided by m!, m = len(v)−1.
// Trimmed; empty where p ≡ 0.
func interpolateInt(v ipoly) ipoly {
	m := len(v) - 1
	dif := v.clone()
	for k := 1; k <= m; k++ {
		for i := m; i >= k; i-- {
			dif[i].Sub(dif[i], dif[i-1])
		}
	}
	fact := big.NewInt(1)
	for k := 2; k <= m; k++ {
		fact.Mul(fact, big.NewInt(int64(k)))
	}
	out := newIpoly(m + 1)
	fall := ipoly{big.NewInt(1)}
	w, t := new(big.Int).Set(fact), new(big.Int)
	for k := 0; k <= m; k++ {
		if k > 0 {
			fall = ipolyMul(fall, ipoly{big.NewInt(int64(1 - k)), big.NewInt(1)})
			w.Quo(w, big.NewInt(int64(k)))
		}
		if dif[k].Sign() == 0 {
			continue
		}
		t.Mul(dif[k], w)
		for i, c := range fall {
			out[i].Add(out[i], new(big.Int).Mul(t, c))
		}
	}
	for _, c := range out {
		c.Quo(c, fact)
	}
	return out.trim()
}
