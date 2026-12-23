package controlsys

import (
	"math/big"
	"slices"
)

// boundedPoly is a polynomial in s, ascending, exact in the units of the
// stored data, with per coefficient its first-order data-rounding bound:
// the largest change of that coefficient, to first order, when every
// stored entry it is formed from moves by ε relative.
type boundedPoly struct {
	coef  []*big.Rat
	bound []float64
}

// pencilDetBounded returns det(sL − M) for the N×N row-major float pencil
// as a boundedPoly of N + 1 coefficients, the bound of coefficient k being
// ε·Σ_rc (|cof_rc,k−1|·|L_rc| + |cof_rc,k|·|M_rc|), cof_rc(s) the cofactor
// of entry (r, c) of sL − M: ∂det/∂(sL − M)_rc = cof_rc. Exact in integer
// arithmetic on the power-of-two scaled pencil (integerPencil, exactDetPoly);
// false when the pencil is outside exactPencilWithinBudget.
func pencilDetBounded(L, M []float64, N int) (boundedPoly, bool) {
	li, mi, ok := integerPencil(L, M)
	if !ok || !exactPencilWithinBudget(li, mi, N) {
		return boundedPoly{}, false
	}
	unit := pencilUnit(L, M, li, mi, N)
	det := exactDetPoly(li, mi, N, N)
	bp := boundedPoly{coef: make([]*big.Rat, N+1), bound: make([]float64, N+1)}
	for k := range bp.coef {
		bp.coef[k] = new(big.Rat)
		if k < len(det) {
			bp.coef[k].Mul(det[k], unit)
		}
	}
	bound := make([]*big.Rat, N+1)
	for k := range bound {
		bound[k] = new(big.Rat)
	}
	if minors, ok := pencilMinorPolysIf(li, mi, N); ok {
		var t, a, el, em big.Int
		acc := make([]*big.Int, N+1)
		for k := range acc {
			acc[k] = new(big.Int)
		}
		for r := range N {
			for c := range N {
				if li[r*N+c].Sign() == 0 && mi[r*N+c].Sign() == 0 {
					continue
				}
				el.Abs(li[r*N+c])
				em.Abs(mi[r*N+c])
				for k, cf := range minors[r*N+c] {
					a.Abs(cf)
					acc[k+1].Add(acc[k+1], t.Mul(&a, &el))
					acc[k].Add(acc[k], t.Mul(&a, &em))
				}
			}
		}
		for k := range acc {
			bound[k].SetInt(acc[k])
		}
	} else if N > 1 {
		ls, ms := make([]*big.Int, (N-1)*(N-1)), make([]*big.Int, (N-1)*(N-1))
		var t big.Rat
		el, em := new(big.Rat), new(big.Rat)
		for r := range N {
			for c := range N {
				if li[r*N+c].Sign() == 0 && mi[r*N+c].Sign() == 0 {
					continue
				}
				q := 0
				for i := range N {
					if i == r {
						continue
					}
					for j := range N {
						if j != c {
							ls[q], ms[q] = li[i*N+j], mi[i*N+j]
							q++
						}
					}
				}
				el.SetInt(new(big.Int).Abs(li[r*N+c]))
				em.SetInt(new(big.Int).Abs(mi[r*N+c]))
				for k, cf := range exactDetPoly(ls, ms, N-1, N-1) {
					a := new(big.Rat).Abs(cf)
					bound[k+1].Add(bound[k+1], t.Mul(a, el))
					bound[k].Add(bound[k], t.Mul(a, em))
				}
			}
		}
	} else if N == 1 {
		bound[1].SetInt(new(big.Int).Abs(li[0]))
		bound[0].SetInt(new(big.Int).Abs(mi[0]))
	}
	for k, b := range bound {
		f, _ := b.Mul(b, unit).Float64()
		bp.bound[k] = eps() * f
	}
	return bp, true
}

// pencilMinorPolys returns, per entry (r, c) of the N×N integer pencil sL −
// M (N > 1), the ascending coefficients of ±its minor, the adjugate's entry
// (c, r), exactly, as integers: the adjugate det(P)·P⁻¹ at N integer points s where P =
// sL − M is nonsingular, found among s = 0, 1, …, 2N, by fraction-free
// Gauss–Jordan elimination of [P | I] (Bareiss's exact divisions; the right
// block ends as ±adj P, the sign of the row swaps), and Newton
// interpolation of each entry, of degree at most N − 1, in integers: the
// divided differences of an integer polynomial at integer points are
// integers, so every division is exact. False when fewer than N such points exist (det(sL − M) ≡ 0).
func pencilMinorPolys(L, M []*big.Int, N int) ([][]*big.Int, bool) {
	if N < 2 {
		return nil, false
	}
	var xs []int64
	var vals [][]*big.Int
	aug := make([][]*big.Int, N)
	for i := range aug {
		aug[i] = make([]*big.Int, 2*N)
		for j := range aug[i] {
			aug[i][j] = new(big.Int)
		}
	}
	var u, w big.Int
	prev := new(big.Int)
	for x := int64(0); x <= int64(2*N) && len(xs) < N; x++ {
		sx := big.NewInt(x)
		for i := range N {
			for j := range N {
				aug[i][j].Sub(u.Mul(sx, L[i*N+j]), M[i*N+j])
				aug[i][N+j].SetInt64(0)
			}
			aug[i][N+i].SetInt64(1)
		}
		prev.SetInt64(1)
		singular := false
		for k := range N {
			piv := -1
			for r := k; r < N; r++ {
				if aug[r][k].Sign() != 0 {
					piv = r
					break
				}
			}
			if piv < 0 {
				singular = true
				break
			}
			aug[k], aug[piv] = aug[piv], aug[k]
			pk := aug[k][k]
			for r := range N {
				if r == k {
					continue
				}
				ark := new(big.Int).Set(aug[r][k])
				for j := range 2 * N {
					if j == k {
						continue
					}
					u.Mul(pk, aug[r][j])
					w.Mul(ark, aug[k][j])
					aug[r][j].Quo(u.Sub(&u, &w), prev)
				}
				aug[r][k].SetInt64(0)
			}
			prev.Set(pk)
		}
		if singular {
			continue
		}
		v := make([]*big.Int, N*N)
		for r := range N {
			for c := range N {
				v[r*N+c] = new(big.Int).Set(aug[c][N+r])
			}
		}
		xs = append(xs, x)
		vals = append(vals, v)
	}
	if len(xs) < N {
		return nil, false
	}
	out := make([][]*big.Int, N*N)
	var d, q big.Int
	for e := range out {
		y := make([]*big.Int, N)
		for k := range N {
			y[k] = new(big.Int).Set(vals[k][e])
		}
		for j := 1; j < N; j++ {
			for k := N - 1; k >= j; k-- {
				y[k].Sub(y[k], y[k-1])
				d.SetInt64(xs[k] - xs[k-j])
				y[k].Quo(y[k], &d)
			}
		}
		poly := make([]*big.Int, N)
		for i := range poly {
			poly[i] = new(big.Int)
		}
		poly[0].Set(y[N-1])
		deg := 0
		for k := N - 2; k >= 0; k-- {
			d.SetInt64(xs[k])
			for i := deg; i >= 0; i-- {
				poly[i+1].Add(poly[i+1], poly[i])
				poly[i].Neg(q.Mul(&d, poly[i]))
			}
			poly[0].Add(poly[0], y[k])
			deg++
		}
		out[e] = poly
	}
	return out, true
}

func pencilMinorPolysIf(L, M []*big.Int, N int) ([][]*big.Int, bool) {
	if !pencilMinorsByAdjugate {
		return nil, false
	}
	return pencilMinorPolys(L, M, N)
}

// pencilMinorsByAdjugate is a test seam: false forces the minors of
// pencilDetBounded through one exactDetPoly per entry.
var pencilMinorsByAdjugate = true

// pencilUnit is the factor 2^(N·lo) that takes det of the integer pencil
// (li, mi) of integerPencil back to the units of the float pencil (L, M).
func pencilUnit(L, M []float64, li, mi []*big.Int, N int) *big.Rat {
	unit := big.NewRat(1, 1)
	for _, pair := range [...]struct {
		f []float64
		z []*big.Int
	}{{L, li}, {M, mi}} {
		for i, x := range pair.f {
			if x == 0 {
				continue
			}
			step := new(big.Rat).SetFloat64(x)
			step.Quo(step, new(big.Rat).SetInt(pair.z[i]))
			for range N {
				unit.Mul(unit, step)
			}
			return unit
		}
	}
	return unit
}

// exactPencilMaxStates and exactPencilBitBudget cap the exact pencil
// tier's cost: a descriptor of order n gives (n + 1)×(n + 1) bordered
// pencils, each with N² cofactor determinants, so the tier takes n at most
// exactPencilMaxStates and N·(s + 64) at most exactPencilBitBudget, s the
// largest scaled entry's bit length, which bounds the integer size of the
// determinants. Beyond either the float path decides alone.
const (
	exactPencilMaxStates = 11
	exactPencilBitBudget = 4800
)

// exactPencilWithinBudget applies exactWithinBudget-style gates to an N×N
// integer pencil: N at most exactPencilMaxStates + 1 and N·(s+64) at most
// exactPencilBitBudget, s the largest entry's bit length.
func exactPencilWithinBudget(li, mi []*big.Int, N int) bool {
	if N > exactPencilMaxStates+1 {
		return false
	}
	s := 0
	for _, v := range [][]*big.Int{li, mi} {
		for _, x := range v {
			s = max(s, x.BitLen())
		}
	}
	return N*(s+64) <= exactPencilBitBudget
}

// exactPencilData holds, for a descriptor model (no internal delays), den =
// det(sE − A) and the numerators num_ij = det([sE − A, −b_j; c_i, d_ij]) =
// den·G_ij exactly on the stored data, with their first-order
// data-rounding bounds (pencilDetBounded).
type exactPencilData struct {
	n, m, p int
	den     boundedPoly
	num     [][]boundedPoly
}

// newExactPencilData computes exactPencilData for sys; false when a pencil
// is outside exactPencilWithinBudget.
func newExactPencilData(sys *System) (*exactPencilData, bool) {
	n, m, p := sys.Dims()
	if n == 0 || m == 0 || p == 0 || sys.E == nil || sys.internalDelayCount() > 0 {
		return nil, false
	}
	if exactPencilShared {
		if x, ok, done := newExactPencilDataShared(sys); done {
			return x, ok
		}
	}
	den, ok := pencilDetBounded(denseData(sys.E), denseData(sys.A), n)
	if !ok {
		return nil, false
	}
	x := &exactPencilData{n: n, m: m, p: p, den: den, num: make([][]boundedPoly, p)}
	N := n + 1
	L, M := make([]float64, N*N), make([]float64, N*N)
	for i := range p {
		x.num[i] = make([]boundedPoly, m)
		for j := range m {
			for r := range n {
				for c := range n {
					L[r*N+c] = sys.E.At(r, c)
					M[r*N+c] = sys.A.At(r, c)
				}
				M[r*N+n] = sys.B.At(r, j)
				M[n*N+r] = -sys.C.At(i, r)
			}
			M[n*N+n] = -sys.D.At(i, j)
			if x.num[i][j], ok = pencilDetBounded(L, M, N); !ok {
				return nil, false
			}
		}
	}
	return x, true
}

// exactPencilShared is a test seam: false computes every pencil of
// newExactPencilData on its own (pencilDetBounded).
var exactPencilShared = true

// newExactPencilDataShared is newExactPencilData computing every
// determinant and minor from one exact inverse of K = sE − A per point:
// with Q = d·K⁻¹ and d = ±det K from fraction-free Gauss–Jordan elimination
// of [K | I], the bordered pencil P = [K, u; v, w] (u = −b_j, v = c_i, w =
// d_ij) has σ = d·w − v·Q·u = ±det P and σ·P⁻¹ = [(σQ + Qu·vQ)/d, −Qu; −vQ,
// d] (the division exact), so its minors are the moduli of those entries.
// Evaluated in integers at n + 1 points where K is nonsingular, on the
// data scaled to integers by one common power of two, and interpolated
// (Newton, in integers), the determinants and minors are the same
// polynomials, up to that scaling, as pencilDetBounded's, and every
// coefficient and bound is the same rational: bound_k = ε·Σ|minor||entry|
// at that scaling times its unit. done is false where the common scaling
// or the points are not available, and the caller computes each pencil on
// its own; ok false as pencilDetBounded's for a pencil outside its gates.
func newExactPencilDataShared(sys *System) (x *exactPencilData, ok, done bool) {
	n, m, p := sys.Dims()
	N := n + 1
	e, a, b, c, d := denseData(sys.E), denseData(sys.A), denseData(sys.B), denseData(sys.C), denseData(sys.D)
	if li, mi, ok := integerPencil(e, a); !ok || !exactPencilWithinBudget(li, mi, n) {
		return nil, false, true
	}
	L, M := make([]float64, N*N), make([]float64, N*N)
	for i := range p {
		for j := range m {
			for r := range n {
				for cc := range n {
					L[r*N+cc] = e[r*n+cc]
					M[r*N+cc] = a[r*n+cc]
				}
				M[r*N+n] = b[r*m+j]
				M[n*N+r] = -c[i*n+r]
			}
			M[n*N+n] = -d[i*m+j]
			if li, mi, ok := integerPencil(L, M); !ok || !exactPencilWithinBudget(li, mi, N) {
				return nil, false, true
			}
		}
	}
	rest := slices.Concat(a, b, c, d)
	ei, ri, ok := integerPencil(e, rest)
	if !ok {
		return nil, false, false
	}
	step := new(big.Rat)
	found := false
	for k, v := range slices.Concat(e, rest) {
		if v != 0 {
			z := ei
			idx := k
			if k >= len(e) {
				z, idx = ri, k-len(e)
			}
			step.SetFloat64(v)
			step.Quo(step, new(big.Rat).SetInt(z[idx]))
			found = true
			break
		}
	}
	if !found {
		return nil, false, false
	}
	ai := ri[:n*n]
	bi := ri[n*n : n*n+n*m]
	ci := ri[n*n+n*m : n*n+n*m+p*n]
	di := ri[n*n+n*m+p*n:]
	var xs []int64
	var dets [][]*big.Int
	var qs [][]*big.Int
	type border struct{ sigma, adj []*big.Int }
	var nums [][]border
	aug := make([][]*big.Int, n)
	for i := range aug {
		aug[i] = make([]*big.Int, 2*n)
		for j := range aug[i] {
			aug[i][j] = new(big.Int)
		}
	}
	var u, w big.Int
	prev := new(big.Int)
	for xv := int64(0); xv <= int64(2*N+1) && len(xs) < N; xv++ {
		sx := big.NewInt(xv)
		for i := range n {
			for j := range n {
				aug[i][j].Sub(u.Mul(sx, ei[i*n+j]), ai[i*n+j])
				aug[i][n+j].SetInt64(0)
			}
			aug[i][n+i].SetInt64(1)
		}
		prev.SetInt64(1)
		swaps := 0
		singular := false
		for k := range n {
			piv := -1
			for r := k; r < n; r++ {
				if aug[r][k].Sign() != 0 {
					piv = r
					break
				}
			}
			if piv < 0 {
				singular = true
				break
			}
			if piv != k {
				aug[k], aug[piv] = aug[piv], aug[k]
				swaps++
			}
			pk := aug[k][k]
			for r := range n {
				if r == k {
					continue
				}
				ark := new(big.Int).Set(aug[r][k])
				for j := range 2 * n {
					if j == k {
						continue
					}
					u.Mul(pk, aug[r][j])
					w.Mul(ark, aug[k][j])
					aug[r][j].Quo(u.Sub(&u, &w), prev)
				}
				aug[r][k].SetInt64(0)
			}
			prev.Set(pk)
		}
		if singular {
			continue
		}
		dd := new(big.Int).Set(aug[0][0])
		Q := make([]*big.Int, n*n)
		for r := range n {
			for cc := range n {
				Q[r*n+cc] = new(big.Int).Set(aug[r][n+cc])
			}
		}
		sgn := int64(1)
		if swaps%2 == 1 {
			sgn = -1
		}
		detK := new(big.Int).Mul(dd, big.NewInt(sgn))
		pt := make([]border, p*m)
		qu, vq := make([]*big.Int, n), make([]*big.Int, n)
		for i := range n {
			qu[i], vq[i] = new(big.Int), new(big.Int)
		}
		var t big.Int
		for i := range p {
			for j := range m {
				for r := range n {
					qu[r].SetInt64(0)
					vq[r].SetInt64(0)
				}
				for r := range n {
					for l := range n {
						qu[r].Sub(qu[r], t.Mul(Q[r*n+l], bi[l*m+j]))
						vq[r].Add(vq[r], t.Mul(ci[i*n+l], Q[l*n+r]))
					}
				}
				sigma := new(big.Int).Mul(dd, di[i*m+j])
				for l := range n {
					sigma.Sub(sigma, t.Mul(ci[i*n+l], qu[l]))
				}
				adj := make([]*big.Int, N*N)
				for r := range n {
					for cc := range n {
						z := new(big.Int).Mul(sigma, Q[r*n+cc])
						z.Add(z, t.Mul(qu[r], vq[cc]))
						adj[r*N+cc] = z.Quo(z, dd)
					}
					adj[r*N+n] = new(big.Int).Neg(qu[r])
					adj[n*N+r] = new(big.Int).Neg(vq[r])
				}
				adj[n*N+n] = new(big.Int).Set(dd)
				pt[i*m+j] = border{sigma: []*big.Int{new(big.Int).Mul(sigma, big.NewInt(sgn))}, adj: adj}
			}
		}
		xs = append(xs, xv)
		dets = append(dets, []*big.Int{detK})
		qs = append(qs, Q)
		nums = append(nums, pt)
	}
	if len(xs) < N {
		return nil, false, false
	}
	interp := func(y []*big.Int, pts int) []*big.Int {
		y = y[:pts]
		var dv, q big.Int
		for j := 1; j < pts; j++ {
			for k := pts - 1; k >= j; k-- {
				y[k].Sub(y[k], y[k-1])
				dv.SetInt64(xs[k] - xs[k-j])
				y[k].Quo(y[k], &dv)
			}
		}
		poly := make([]*big.Int, pts)
		for i := range poly {
			poly[i] = new(big.Int)
		}
		poly[0].Set(y[pts-1])
		deg := 0
		for k := pts - 2; k >= 0; k-- {
			dv.SetInt64(xs[k])
			for i := deg; i >= 0; i-- {
				poly[i+1].Add(poly[i+1], poly[i])
				poly[i].Neg(q.Mul(&dv, poly[i]))
			}
			poly[0].Add(poly[0], y[k])
			deg++
		}
		return poly
	}
	series := func(get func(k int) *big.Int, pts int) []*big.Int {
		y := make([]*big.Int, pts)
		for k := range pts {
			y[k] = new(big.Int).Set(get(k))
		}
		return interp(y, pts)
	}
	unit := func(size int) *big.Rat {
		u := big.NewRat(1, 1)
		for range size {
			u.Mul(u, step)
		}
		return u
	}
	bounded := func(det []*big.Int, minor func(r, cc int) []*big.Int, lent, ment func(r, cc int) *big.Int, size int) boundedPoly {
		un := unit(size)
		bp := boundedPoly{coef: make([]*big.Rat, size+1), bound: make([]float64, size+1)}
		for k := range bp.coef {
			bp.coef[k] = new(big.Rat)
			if k < len(det) {
				bp.coef[k].Mul(new(big.Rat).SetInt(det[k]), un)
			}
		}
		acc := make([]*big.Int, size+1)
		for k := range acc {
			acc[k] = new(big.Int)
		}
		var t, av, el, em big.Int
		for r := range size {
			for cc := range size {
				le, me := lent(r, cc), ment(r, cc)
				if le.Sign() == 0 && me.Sign() == 0 {
					continue
				}
				el.Abs(le)
				em.Abs(me)
				for k, cf := range minor(r, cc) {
					av.Abs(cf)
					acc[k+1].Add(acc[k+1], t.Mul(&av, &el))
					acc[k].Add(acc[k], t.Mul(&av, &em))
				}
			}
		}
		for k, v := range acc {
			f, _ := new(big.Rat).Mul(new(big.Rat).SetInt(v), un).Float64()
			bp.bound[k] = eps() * f
		}
		return bp
	}
	zero := new(big.Int)
	x = &exactPencilData{n: n, m: m, p: p, num: make([][]boundedPoly, p)}
	denDet := series(func(k int) *big.Int { return dets[k][0] }, N)
	denMinors := make([][]*big.Int, n*n)
	if n > 1 {
		for r := range n {
			for cc := range n {
				denMinors[r*n+cc] = series(func(k int) *big.Int { return qs[k][cc*n+r] }, n)
			}
		}
	}
	if n == 1 {
		x.den = bounded(denDet, func(r, cc int) []*big.Int { return []*big.Int{big.NewInt(1)} },
			func(r, cc int) *big.Int { return ei[0] }, func(r, cc int) *big.Int { return ai[0] }, 1)
	} else {
		x.den = bounded(denDet, func(r, cc int) []*big.Int { return denMinors[r*n+cc] },
			func(r, cc int) *big.Int { return ei[r*n+cc] }, func(r, cc int) *big.Int { return ai[r*n+cc] }, n)
	}
	for i := range p {
		x.num[i] = make([]boundedPoly, m)
		for j := range m {
			e2 := i*m + j
			det := series(func(k int) *big.Int { return nums[k][e2].sigma[0] }, N)
			minors := make([][]*big.Int, N*N)
			for r := range N {
				for cc := range N {
					minors[r*N+cc] = series(func(k int) *big.Int { return nums[k][e2].adj[cc*N+r] }, N)
				}
			}
			lent := func(r, cc int) *big.Int {
				if r < n && cc < n {
					return ei[r*n+cc]
				}
				return zero
			}
			ment := func(r, cc int) *big.Int {
				switch {
				case r < n && cc < n:
					return ai[r*n+cc]
				case r < n:
					return bi[r*m+j]
				case cc < n:
					return ci[i*n+cc]
				}
				return di[i*m+j]
			}
			x.num[i][j] = bounded(det, func(r, cc int) []*big.Int { return minors[r*N+cc] }, lent, ment, N)
		}
	}
	return x, true, true
}
