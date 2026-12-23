package controlsys

import (
	"math"
	"math/big"
	"math/cmplx"

	"plantcontrol.org/v1/gonum/mat"
)

// exactPointResponse is the memoized exact response of a model at one
// frequency point (exactResponseAt).
type exactPointResponse struct {
	g []complex128
	// zero marks the entries whose exact value is 0, apart from those g
	// rounds to 0 from below the subnormal range.
	zero     []bool
	overflow bool
	ok       bool
}

// exactResponseAt is the stored model's response G(z̃) = D − q·C(pI + qA)⁻¹B
// at the exact point z̃ = −p/q of pt (p, q exact doubles; for a plain point
// q = −1, D + C(pI − A)⁻¹B), solved exactly: pI + qA is Gaussian-dyadic, so
// with A, B, C scaled to integers by exactScaledModel and p, q by a common
// power of two, the product with the conjugate pencil is solved
// fraction-free by exactConjugateSolve, −q·Cx formed in
// integers and each component rounded to nearest by dyadicQuoFloat64, as
// exactDCGainAtNonsingular does at DC. An entry is ±Inf only where its exact
// value lies beyond float64's range, which overflow reports. ok is false
// where pI + qA is exactly singular. ps memoizes it per point (the model
// is ps's).
func exactResponseAt(ps *poleSchurData, pt frequencyPoint) (g []complex128, overflow, ok bool) {
	r := exactPointAt(ps, pt)
	return r.g, r.overflow, r.ok
}

// exactPointAt is exactResponseAt's memoized solve, with its exact zeros.
func exactPointAt(ps *poleSchurData, pt frequencyPoint) exactPointResponse {
	ps.mu.Lock()
	if r, hit := ps.exactAt[pt]; hit {
		ps.mu.Unlock()
		return r
	}
	ps.mu.Unlock()
	r := solveExactPoint(ps, pt)
	ps.mu.Lock()
	if ps.exactAt == nil {
		ps.exactAt = make(map[frequencyPoint]exactPointResponse)
	}
	ps.exactAt[pt] = r
	ps.mu.Unlock()
	return r
}

func solveExactAt(ps *poleSchurData, pt frequencyPoint) (g []complex128, overflow, ok bool) {
	r := solveExactPoint(ps, pt)
	return r.g, r.overflow, r.ok
}

func solveExactPoint(ps *poleSchurData, pt frequencyPoint) exactPointResponse {
	n, m, p := ps.n, ps.m, ps.p
	a, cHat, qr, qi, exp := exactPencilRows(ps, pt, false)
	t := new(big.Int)
	y, den, ok := exactConjugateSolve(a, n, m)
	if !ok {
		return exactPointResponse{}
	}
	g := make([]complex128, p*m)
	zero := make([]bool, p*m)
	overflow := false
	cyr, cyi, vr, vi := new(big.Int), new(big.Int), new(big.Int), new(big.Int)
	for i := range p {
		for j := range m {
			cyr.SetInt64(0)
			cyi.SetInt64(0)
			for l, c := range cHat[i*n : i*n+n] {
				if c.Sign() != 0 {
					cyr.Add(cyr, t.Mul(c, y[l*m+j]))
					cyi.Add(cyi, t.Mul(c, y[(n+l)*m+j]))
				}
			}
			vr.Mul(qr, cyr)
			vr.Sub(vr, t.Mul(qi, cyi))
			vr.Neg(vr)
			vi.Mul(qr, cyi)
			vi.Add(vi, t.Mul(qi, cyr))
			vi.Neg(vi)
			re, zr := dyadicQuo(vr, den, exp, ps.d[i*m+j])
			im, zi := dyadicQuo(vi, den, exp, 0)
			h := complex(re, im)
			overflow = overflow || cmplx.IsInf(h)
			g[i*m+j], zero[i*m+j] = h, zr && zi
		}
	}
	return exactPointResponse{g: g, zero: zero, overflow: overflow, ok: true}
}

// P and Q are affine in the same real matrix and commute. For the top
// block [P −Q | B] of the real embedding, solve (P² + Q²)Z = B, then
// X = (P − iQ)Z. det(P² + Q²) = |det(P + iQ)|², so the smaller solve
// detects exactly the same singularities. Return X as [Re; Im] over den.
func exactConjugateSolve(a []*big.Int, n, m int) (y []*big.Int, den *big.Int, ok bool) {
	w := 2*n + m
	h := n + m
	s := make([]*big.Int, n*h)
	var t big.Int
	for i := range n {
		row := s[i*h : (i+1)*h]
		for j := range n {
			row[j] = new(big.Int)
		}
		for _, off := range [...]int{0, n} {
			for k, v := range a[i*w+off : i*w+off+n] {
				if v.Sign() == 0 {
					continue
				}
				for j, b := range a[k*w+off : k*w+off+n] {
					if b.Sign() != 0 {
						row[j].Add(row[j], t.Mul(v, b))
					}
				}
			}
		}
		copy(row[n:], a[i*w+2*n:(i+1)*w])
		stripCommonTwos(row)
	}
	z := make([]*big.Int, n*m)
	for i := range z {
		z[i] = new(big.Int)
	}
	den, ok = bareissSolve(s, z, n, m, &t)
	if !ok {
		return nil, nil, false
	}
	y = make([]*big.Int, 2*n*m)
	for i := range y {
		y[i] = new(big.Int)
	}
	for _, off := range [...]int{0, n} {
		for i := range n {
			row := y[(i+off)*m : (i+off+1)*m]
			for k, v := range a[i*w+off : i*w+off+n] {
				if v.Sign() == 0 {
					continue
				}
				for j, x := range z[k*m : (k+1)*m] {
					row[j].Add(row[j], t.Mul(v, x))
				}
			}
		}
	}
	return y, den, true
}

// exactPencilSystem is solveExactAt's integer system at pt: the real 2n×2n
// embedding of pI + qA scaled to integers, with right side [B̂; 0], row-major
// 2n×(2n+m), and the scaled Ĉ, q and the exponent that undoes the scaling.
func exactPencilSystem(ps *poleSchurData, pt frequencyPoint) (a, cHat []*big.Int, qr, qi *big.Int, exp int) {
	return exactPencilRows(ps, pt, true)
}

func exactPencilRows(ps *poleSchurData, pt frequencyPoint, full bool) (a, cHat []*big.Int, qr, qi *big.Int, exp int) {
	n, m, p := ps.n, ps.m, ps.p
	A := mat.NewDense(n, n, ps.a)
	B := mat.NewDense(n, m, ps.b)
	C := mat.NewDense(p, n, ps.c)
	pHat, bHat, cHat, shift := exactScaledModel(nil, A, B, C, 0)
	ea := math.MaxInt
	for _, v := range ps.a {
		if v != 0 {
			_, e := math.Frexp(v)
			ea = min(ea, e)
		}
	}
	if ea == math.MaxInt {
		ea = 0
	}
	k := ea - 53
	comps := [4]float64{real(pt.p), imag(pt.p), real(pt.q), imag(pt.q)}
	ep := math.MaxInt
	for _, v := range comps {
		if v != 0 {
			_, e := math.Frexp(v)
			ep = min(ep, e)
		}
	}
	var pq [4]*big.Int
	for i, v := range comps {
		x := new(big.Int)
		if v != 0 {
			f, e := math.Frexp(v)
			x.SetInt64(int64(math.Ldexp(f, 53)))
			x.Lsh(x, uint(e-ep))
		}
		pq[i] = x
	}
	pr, pi := pq[0], pq[1]
	qr, qi = pq[2], pq[3]
	if k < 0 {
		pr.Lsh(pr, uint(-k))
		pi.Lsh(pi, uint(-k))
	}
	n2, w := 2*n, 2*n+m
	rows := n
	if full {
		rows = n2
	}
	a = make([]*big.Int, rows*w)
	for i := range a {
		a[i] = new(big.Int)
	}
	for i := range n {
		for j := range n {
			ah := new(big.Int).Neg(pHat[i*n+j])
			if k > 0 {
				ah.Lsh(ah, uint(k))
			}
			re, im := a[i*w+j], a[i*w+n+j]
			re.Mul(qr, ah)
			im.Mul(qi, ah)
			if i == j {
				re.Add(re, pr)
				im.Add(im, pi)
			}
			if full {
				a[(n+i)*w+n+j].Set(re)
				a[(n+i)*w+j].Set(im)
			}
			a[i*w+n+j].Neg(im)
		}
		for j := range m {
			a[i*w+n2+j].Set(bHat[i*m+j])
		}
	}
	return a, cHat, qr, qi, shift + max(k, 0)
}

// exactDiskPole fills channel limits at a singular pencil. Adding xI to
// both diagonal blocks of the real embedding shifts the complex pencil
// by the same real x. A pole in either component is a pole of the channel.
func exactDiskPole(ps *poleSchurData, pt frequencyPoint, dst []complex128) {
	n, m, p := ps.n, ps.m, ps.p
	a, c, qr, qi, shift := exactPencilSystem(ps, pt)
	h, w := 2*n, 2*n+m
	pencil := exactLimitPencil{
		n: h, m: m, p: 2 * p, shift: shift,
		matrix: make([]*big.Int, h*h),
		input:  make([]*big.Int, h*m),
		output: make([]*big.Int, 2*p*h),
	}
	for i := range h {
		copy(pencil.matrix[i*h:], a[i*w:i*w+h])
		copy(pencil.input[i*m:], a[i*w+h:(i+1)*w])
	}
	// Multiplication by −qC in real and imaginary blocks.
	for i := range p {
		for j, v := range c[i*n : i*n+n] {
			r := new(big.Int).Mul(qr, v)
			r.Neg(r)
			s := new(big.Int).Mul(qi, v)
			pencil.output[i*h+j] = r
			pencil.output[i*h+n+j] = s
			pencil.output[(i+p)*h+j] = new(big.Int).Neg(s)
			pencil.output[(i+p)*h+n+j] = r
		}
	}
	d := mat.NewDense(2*p, m, nil)
	copy(d.RawMatrix().Data, ps.d)
	poles := make([]bool, 2*p*m)
	values, _ := pencil.limit(d, poles)
	for i := range p {
		re, im := values.RawRowView(i), values.RawRowView(i+p)
		for j := range m {
			k := i*m + j
			dst[k] = complex(re[j], im[j])
			if poles[k] || poles[k+p*m] {
				dst[k] = poleResponse
			}
		}
	}
}

// exactNonsingularModP reports whether the leading n×n block of the
// integer matrix a (row stride w) is nonsingular modulo the prime
// modPPrime: its determinant is then a nonzero integer. false decides
// nothing. det mod P is the image of det under the ring map ℤ → ℤ/P, so a
// nonzero image proves det ≠ 0.
func exactNonsingularModP(a []*big.Int, n, w int) bool {
	pb := new(big.Int).SetUint64(modPPrime)
	r := new(big.Int)
	f := make([]uint64, n*n)
	for i := range n {
		for j := range n {
			f[i*n+j] = r.Mod(a[i*w+j], pb).Uint64()
		}
	}
	for k := range n {
		piv := -1
		for i := k; i < n; i++ {
			if f[i*n+k] != 0 {
				piv = i
				break
			}
		}
		if piv < 0 {
			return false
		}
		if piv != k {
			for j := k; j < n; j++ {
				f[k*n+j], f[piv*n+j] = f[piv*n+j], f[k*n+j]
			}
		}
		inv := modPInverse(f[k*n+k])
		for i := k + 1; i < n; i++ {
			c := f[i*n+k] * inv % modPPrime
			if c == 0 {
				continue
			}
			for j := k + 1; j < n; j++ {
				f[i*n+j] = (f[i*n+j] + (modPPrime-c)*f[k*n+j]) % modPPrime
			}
		}
	}
	return true
}

// modPPrime is the largest prime below 2³², so a product of two residues
// fits in a uint64.
const modPPrime = 4294967291

// modPInverse is x⁻¹ mod modPPrime, x ≠ 0, by Fermat.
func modPInverse(x uint64) uint64 {
	r, b := uint64(1), x
	for e := uint64(modPPrime - 2); e > 0; e >>= 1 {
		if e&1 != 0 {
			r = r * b % modPPrime
		}
		b = b * b % modPPrime
	}
	return r
}

// inExactDiskScope reports whether s, off DC, lies within the dc rounding
// disk of the cluster of the explicit delay-free sys of order up to
// exactDetMaxOrder: there the response is exactResponseAt's (Q1 ruling (c),
// A2OX65), superseding the double-double response and its ddAtPole veto.
func inExactDiskScope(sys *System, s complex128) (*poleSchurData, bool) {
	ps, ok := cachedPoleSchur(sys)
	if !ok || ps.n > exactDetMaxOrder {
		return nil, false
	}
	dc := dcPoint(sys)
	cl, ok := ps.dcCluster(dc)
	return ps, ok && s != dc && cmplx.Abs(s-dc) <= cl.disk
}
