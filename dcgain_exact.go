package controlsys

import (
	"math"
	"math/big"

	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/mat"
)

// dcGainBalancedCertified runs solveDCRegular on the radix-2 balanced
// realization Â = S⁻¹AS, B̂ = S⁻¹B, Ĉ = CS, and Ê = S⁻¹ES for a discrete
// descriptor model. With every nonzero scaled entry finite and normal the
// scaling is exact, so x0·Ê − Â = S⁻¹(x0·E − A)S, D + Ĉ·X̂ = D + C·X, and
// each term |Ĉ_il||X̂_lj| = |C_il||X_lj|: a certificate there is the
// original gain's, to within its own rounding.
func (sys *System) dcGainBalancedCertified(x0 float64) (*mat.Dense, bool) {
	n, m, p := sys.Dims()
	br := newBalancedRealization(sys, n, m, p)
	scaled := [][]float64{br.a, br.b, br.c}
	var e *mat.Dense
	if br.e != nil && x0 != 0 {
		scaled = append(scaled, br.e)
		e = mat.NewDense(n, n, br.e)
	}
	for _, s := range scaled {
		for _, v := range s {
			if v != 0 && !(math.Abs(v) >= 0x1p-1022 && math.Abs(v) <= math.MaxFloat64) {
				return nil, false
			}
		}
	}
	r := solveDCRegular(e, mat.NewDense(n, n, br.a), mat.NewDense(n, m, br.b), mat.NewDense(p, n, br.c), sys.D, x0, true)
	return r.g, r.certified && r.solveErr == nil && !r.overflow
}

// exactBlockSingularAt reports whether A_KK − x0·I, K = blk, is exactly
// singular.
func exactBlockSingularAt(a blas64.General, blk []int, x0 float64) bool {
	r := len(blk)
	ak := blas64.General{Rows: r, Cols: r, Stride: r, Data: make([]float64, r*r)}
	for ii, k := range blk {
		for jj, l := range blk {
			ak.Data[ii*r+jj] = a.Data[k*a.Stride+l]
		}
	}
	return exactShiftedDetIsZero(ak, x0)
}

// exactDetMaxOrder caps the blocks whose determinant exactDetIsZero
// computes; larger ones keep the LU condition estimate alone.
const exactDetMaxOrder = 16

// exactShiftedDetIsZero reports whether a − x0·I is exactly singular, with
// the shift applied in exact arithmetic.
func exactShiftedDetIsZero(a blas64.General, x0 float64) bool {
	r := a.Rows
	emin := math.MaxInt
	if x0 != 0 {
		_, emin = math.Frexp(x0)
	}
	for i := range r {
		for _, v := range a.Data[i*a.Stride : i*a.Stride+r] {
			if v != 0 {
				_, e := math.Frexp(v)
				emin = min(emin, e)
			}
		}
	}
	if emin == math.MaxInt {
		return true
	}
	scaled := func(v float64) *big.Int {
		f, e := math.Frexp(v)
		x := big.NewInt(int64(math.Ldexp(f, 53)))
		return x.Lsh(x, uint(e-emin))
	}
	m := make([]*big.Int, r*r)
	for i := range r {
		for j, v := range a.Data[i*a.Stride : i*a.Stride+r] {
			m[i*r+j] = scaled(v)
			if i == j && x0 != 0 {
				m[i*r+j].Sub(m[i*r+j], scaled(x0))
			}
		}
	}
	return bareissDet(m, r).Sign() == 0
}

// bareissDet returns the determinant of the r×r integer matrix m by
// fraction-free (Bareiss) elimination, overwriting m.
func bareissDet(m []*big.Int, r int) *big.Int {
	prev := big.NewInt(1)
	t := new(big.Int)
	neg := false
	for k := range r - 1 {
		if m[k*r+k].Sign() == 0 {
			piv := -1
			for i := k + 1; i < r; i++ {
				if m[i*r+k].Sign() != 0 {
					piv = i
					break
				}
			}
			if piv < 0 {
				return new(big.Int)
			}
			for j := range r {
				m[k*r+j], m[piv*r+j] = m[piv*r+j], m[k*r+j]
			}
			neg = !neg
		}
		for i := k + 1; i < r; i++ {
			for j := k + 1; j < r; j++ {
				x := m[i*r+j]
				x.Mul(x, m[k*r+k])
				x.Sub(x, t.Mul(m[i*r+k], m[k*r+j]))
				x.Quo(x, prev)
			}
		}
		prev = m[k*r+k]
	}
	d := new(big.Int).Set(m[r*r-1])
	if neg {
		d.Neg(d)
	}
	return d
}

// exactDCGainAtNonsingular is exactDCGainLimitChecked where x0·E − A (E nil
// for the identity) is exactly nonsingular, by one fraction-free solve; ok
// is false where it is exactly singular, at once where a row or column of
// x0·E − A is exactly zero.
func exactDCGainAtNonsingular(E, A, B, C, D *mat.Dense, x0 float64) (gain *mat.Dense, overflow, ok bool) {
	if pencilHasZeroLine(E, A, x0) {
		return nil, false, false
	}
	n, m := B.Dims()
	p, _ := C.Dims()
	pHat, bHat, cHat, shift := exactScaledModel(E, A, B, C, x0)
	w := n + m
	work := make([]*big.Int, n*w)
	y := make([]*big.Int, n*m)
	for i := range n {
		for j := range n {
			work[i*w+j] = pHat[i*n+j]
		}
		for j := range m {
			work[i*w+n+j] = bHat[i*m+j]
		}
	}
	for i := range y {
		y[i] = new(big.Int)
	}
	t := new(big.Int)
	det, ok := bareissSolve(work, y, n, m, t)
	if !ok {
		return nil, false, false
	}
	gain = mat.NewDense(p, m, nil)
	v := new(big.Int)
	for i := range p {
		for j := range m {
			v.SetInt64(0)
			for l, c := range cHat[i*n : i*n+n] {
				if c.Sign() != 0 {
					v.Add(v, t.Mul(c, y[l*m+j]))
				}
			}
			dij := 0.0
			if D != nil {
				dij = D.At(i, j)
			}
			f := dyadicQuoFloat64(v, det, shift, dij)
			overflow = overflow || math.IsInf(f, 0)
			gain.Set(i, j, f)
		}
	}
	return gain, overflow, true
}

// dyadicQuoFloat64 returns the float64 nearest num/den·2^shift + d, den ≠ 0,
// rounding as big.Rat.Float64 without reducing the fraction.
func dyadicQuoFloat64(num, den *big.Int, shift int, d float64) float64 {
	f, _ := dyadicQuo(num, den, shift, d)
	return f
}

// dyadicQuo is dyadicQuoFloat64, zero reporting whether the exact value is
// 0: a nonzero one below half the smallest subnormal rounds to 0 too.
func dyadicQuo(num, den *big.Int, shift int, d float64) (f float64, zero bool) {
	x := new(big.Int).Set(num)
	q := new(big.Int).Set(den)
	if q.Sign() < 0 {
		x.Neg(x)
		q.Neg(q)
	}
	e0 := shift
	if d != 0 {
		f, e := math.Frexp(d)
		de := e - 53
		e0 = min(shift, de)
		x.Lsh(x, uint(shift-e0))
		dm := new(big.Int).Mul(big.NewInt(int64(math.Ldexp(f, 53))), q)
		x.Add(x, dm.Lsh(dm, uint(de-e0)))
	}
	if x.Sign() == 0 {
		return 0, true
	}
	neg := x.Sign() < 0
	x.Abs(x)
	k := max(0, 66+q.BitLen()-x.BitLen())
	r := new(big.Int)
	x.QuoRem(x.Lsh(x, uint(k)), q, r)
	if r.Sign() != 0 {
		x.Lsh(x, 1).SetBit(x, 0, 1)
		k++
	}
	f, _ = new(big.Float).SetMantExp(new(big.Float).SetInt(x), e0-k).Float64()
	if neg {
		return -f, false
	}
	return f, false
}

// exactScaledModel returns P̂ = s·(x0·E − A), E nil for the identity, B̂
// and Ĉ as integers, each scaled by a power of two, and the shift with
// G = D + 2^shift·Ĉ(σ̂I + P̂)⁻¹B̂ (at σ̂ = 0 for E ≠ I, where x0 must be 1).
func exactScaledModel(E, A, B, C *mat.Dense, x0 float64) (pHat, bHat, cHat []*big.Int, shift int) {
	n, m := B.Dims()
	p, _ := C.Dims()
	aRaw, bRaw, cRaw := A.RawMatrix(), B.RawMatrix(), C.RawMatrix()
	minExp := func(r blas64.General, e0 int) int {
		for i := range r.Rows {
			for _, v := range r.Data[i*r.Stride : i*r.Stride+r.Cols] {
				if v != 0 {
					_, e := math.Frexp(v)
					e0 = min(e0, e)
				}
			}
		}
		if e0 == math.MaxInt {
			return 0
		}
		return e0
	}
	seedA := math.MaxInt
	full := E != nil && x0 != 0
	var eRaw blas64.General
	switch {
	case full:
		eRaw = E.RawMatrix()
		seedA = minExp(eRaw, math.MaxInt)
	case x0 != 0:
		_, seedA = math.Frexp(x0)
	}
	ea, eb, ec := minExp(aRaw, seedA), minExp(bRaw, math.MaxInt), minExp(cRaw, math.MaxInt)
	nx := n
	if full {
		nx = n * n
	}
	slab := make([]big.Int, n*n+n*m+p*n+nx)
	scaled := func(v float64, e0 int) *big.Int {
		f, e := math.Frexp(v)
		x := &slab[0]
		slab = slab[1:]
		x.SetInt64(int64(math.Ldexp(f, 53)))
		return x.Lsh(x, uint(e-e0))
	}
	pHat = make([]*big.Int, n*n)
	for i := range n {
		for j := range n {
			v := scaled(aRaw.Data[i*aRaw.Stride+j], ea)
			v.Neg(v)
			switch {
			case full:
				if e := x0 * eRaw.Data[i*eRaw.Stride+j]; e != 0 {
					v.Add(v, scaled(e, ea))
				}
			case i == j && x0 != 0:
				v.Add(v, scaled(x0, ea))
			}
			pHat[i*n+j] = v
		}
	}
	bHat = make([]*big.Int, n*m)
	for i := range n {
		for j := range m {
			bHat[i*m+j] = scaled(bRaw.Data[i*bRaw.Stride+j], eb)
		}
	}
	cHat = make([]*big.Int, p*n)
	for i := range p {
		for j := range n {
			cHat[i*n+j] = scaled(cRaw.Data[i*cRaw.Stride+j], ec)
		}
	}
	return pHat, bHat, cHat, 53 - ea - (53 - eb) - (53 - ec)
}

// bareissSolve takes the n×(n+m) integer matrix a = [M | R], overwriting
// it, and when M is nonsingular returns det M and y = adj(M)·R = det M·M⁻¹R
// (n×m) by fraction-free elimination and back-substitution, every division
// exact; ok is false when M is singular. t is scratch.
func bareissSolve(a, y []*big.Int, n, m int, t *big.Int) (det *big.Int, ok bool) {
	w := n + m
	prev := big.NewInt(1)
	var u, rem big.Int
	neg := false
	for k := range n {
		if a[k*w+k].Sign() == 0 {
			piv := -1
			for i := k + 1; i < n; i++ {
				if a[i*w+k].Sign() != 0 {
					piv = i
					break
				}
			}
			if piv < 0 {
				return nil, false
			}
			for j := range w {
				a[k*w+j], a[piv*w+j] = a[piv*w+j], a[k*w+j]
			}
			neg = !neg
		}
		for i := k + 1; i < n; i++ {
			for j := k + 1; j < w; j++ {
				x := a[i*w+j]
				if x.Sign() == 0 && (a[i*w+k].Sign() == 0 || a[k*w+j].Sign() == 0) {
					continue
				}
				u.Mul(x, a[k*w+k])
				u.Sub(&u, t.Mul(a[i*w+k], a[k*w+j]))
				x.QuoRem(&u, prev, &rem)
			}
		}
		prev = a[k*w+k]
	}
	dn := prev
	for i := n - 1; i >= 0; i-- {
		for j := range m {
			v := y[i*m+j]
			v.Mul(dn, a[i*w+n+j])
			for l := i + 1; l < n; l++ {
				if c := a[i*w+l]; c.Sign() != 0 {
					v.Sub(v, t.Mul(c, y[l*m+j]))
				}
			}
			v.QuoRem(v, a[i*w+i], &rem)
		}
	}
	det = new(big.Int).Set(dn)
	if neg {
		det.Neg(det)
		for _, v := range y {
			v.Neg(v)
		}
	}
	return det, true
}

func stripCommonTwos(p []*big.Int) {
	shift := ^uint(0)
	for _, v := range p {
		if v.Sign() != 0 {
			shift = min(shift, v.TrailingZeroBits())
		}
		if shift == 0 {
			return
		}
	}
	if shift != ^uint(0) {
		for _, v := range p {
			v.Rsh(v, shift)
		}
	}
}

// tarjanBlocks returns the strongly connected components of the graph with
// an edge k → l when A[k,l] ≠ 0 (x_l drives x_k), each emitted after every
// component it depends on.
func tarjanBlocks(a blas64.General, n int) [][]int {
	index := make([]int, n)
	low := make([]int, n)
	onStack := make([]bool, n)
	for i := range index {
		index[i] = -1
	}
	var stack []int
	var blocks [][]int
	next := 0
	type frame struct{ v, l int }
	for root := range n {
		if index[root] >= 0 {
			continue
		}
		call := []frame{{root, 0}}
		index[root], low[root] = next, next
		next++
		stack = append(stack, root)
		onStack[root] = true
		for len(call) > 0 {
			f := &call[len(call)-1]
			v := f.v
			if f.l < n {
				l := f.l
				f.l++
				if l == v || a.Data[v*a.Stride+l] == 0 {
					continue
				}
				if index[l] < 0 {
					index[l], low[l] = next, next
					next++
					stack = append(stack, l)
					onStack[l] = true
					call = append(call, frame{l, 0})
				} else if onStack[l] {
					low[v] = min(low[v], index[l])
				}
				continue
			}
			call = call[:len(call)-1]
			if len(call) > 0 {
				u := call[len(call)-1].v
				low[u] = min(low[u], low[v])
			}
			if low[v] == index[v] {
				var blk []int
				for {
					x := stack[len(stack)-1]
					stack = stack[:len(stack)-1]
					onStack[x] = false
					blk = append(blk, x)
					if x == v {
						break
					}
				}
				blocks = append(blocks, blk)
			}
		}
	}
	return blocks
}

// structuralClosure grows set to every state driven by a member through a
// nonzero A entry (A[i,k] ≠ 0: x_k drives x_i), or with reverse to every
// state driving a member.
func structuralClosure(a blas64.General, set []bool, reverse bool) {
	n := len(set)
	for changed := true; changed; {
		changed = false
		for i := range n {
			if set[i] {
				continue
			}
			for k := range n {
				v := a.Data[i*a.Stride+k]
				if reverse {
					v = a.Data[k*a.Stride+i]
				}
				if set[k] && v != 0 {
					set[i] = true
					changed = true
					break
				}
			}
		}
	}
}

// hasZeroLine reports whether a − shift·I has an exactly zero row or column.
// pencilHasZeroLine reports a row or column of x0·E − A, E nil for the
// identity, that is exactly zero.
func pencilHasZeroLine(E, A *mat.Dense, x0 float64) bool {
	if E == nil || x0 == 0 {
		return hasZeroLine(A, x0)
	}
	ar, er := A.RawMatrix(), E.RawMatrix()
	n := ar.Rows
	for k := range n {
		row, col := true, true
		for j := 0; j < n && (row || col); j++ {
			row = row && x0*er.Data[k*er.Stride+j] == ar.Data[k*ar.Stride+j]
			col = col && x0*er.Data[j*er.Stride+k] == ar.Data[j*ar.Stride+k]
		}
		if row || col {
			return true
		}
	}
	return false
}

func hasZeroLine(a *mat.Dense, shift float64) bool {
	raw := a.RawMatrix()
	n := raw.Rows
	for k := range n {
		row, col := true, true
		for j := 0; j < n && (row || col); j++ {
			r, c := raw.Data[k*raw.Stride+j], raw.Data[j*raw.Stride+k]
			if j == k {
				r -= shift
				c = r
			}
			row = row && r == 0
			col = col && c == 0
		}
		if row || col {
			return true
		}
	}
	return false
}
