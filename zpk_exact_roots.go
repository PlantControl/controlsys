package controlsys

import (
	"math"
	"math/big"
	"math/cmplx"

	"plantcontrol.org/v1/gonum/mat"
)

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
	done, ok bool
	denied   zpkExactDenial
	cp       []*big.Int
	e        int
	disk     []zpkRootDisk
}

// zpkExactDenial is why the exact polynomial was not formed.
type zpkExactDenial int

const (
	zpkExactAdmitted zpkExactDenial = iota
	zpkExactBitCap
	zpkExactWorkCap
)

// zpkExactPolyHook is a test-only seam, nil outside tests: it sees the order
// and the outcome of every exact polynomial a row check asks for.
var zpkExactPolyHook func(n int, denied zpkExactDenial)

type zpkRootDisk struct {
	w    zpkBigC
	r    float64
	z    complex128
	near float64
}

// zpkExactWork is the charge of the polynomial of an n×n integer matrix
// with entries of at most b0 bits, in zerosBudget's units (ratSubCost: the
// word product of each multiplication plus 40 per exact operation), and the
// bound n·(b0 + log₂ n) on the bits of its entries: step k multiplies n³
// entries of w₀ = ⌈b0/64⌉ words by entries of W_k = ⌈k·(b0 + log₂ n)/64⌉.
func zpkExactWork(n, b0 int) (work, bits float64) {
	lg := math.Log2(float64(n))
	w0 := math.Ceil(float64(b0) / 64)
	nf := float64(n)
	for k := 1; k <= n; k++ {
		wk := math.Ceil(float64(k) * (float64(b0) + lg) / 64)
		work += wk*w0 + 40
	}
	return nf * nf * nf * work, nf * (float64(b0) + lg)
}

// poly forms cp from A and the scale vector of balance (nil for none).
func (x *zpkExactRoots) poly(A *mat.Dense, scale []float64) bool {
	if x.done {
		return x.ok
	}
	x.done = true
	n, _ := A.Dims()
	sh := make([]int, n)
	for i, d := range scale {
		f, ev := math.Frexp(d)
		if f != 0.5 {
			clear(sh)
			break
		}
		sh[i] = ev - 1
	}
	raw := A.RawMatrix()
	mant := make([]int64, n*n)
	xp := make([]int, n*n)
	e := math.MaxInt
	for i := range n {
		for j := range n {
			if v := raw.Data[i*raw.Stride+j]; v != 0 {
				f, ev := math.Frexp(v)
				mant[i*n+j] = int64(f * (1 << 53))
				xp[i*n+j] = ev - 53 + sh[j] - sh[i]
				e = min(e, xp[i*n+j])
			}
		}
	}
	if e == math.MaxInt {
		e = 0
	}
	N := make([]*big.Int, n*n)
	b0 := 0
	for k := range N {
		N[k] = big.NewInt(mant[k])
		if mant[k] != 0 {
			N[k].Lsh(N[k], uint(xp[k]-e))
		}
		b0 = max(b0, N[k].BitLen())
	}
	work, bits := zpkExactWork(n, b0)
	switch {
	case bits > zpkExactCapBits:
		x.denied = zpkExactBitCap
	case work > zerosWorkCap:
		x.denied = zpkExactWorkCap
	}
	if zpkExactPolyHook != nil {
		zpkExactPolyHook(n, x.denied)
	}
	if x.denied != zpkExactAdmitted {
		return false
	}
	cp := make([]*big.Int, n+1)
	cp[0] = big.NewInt(1)
	M := make([]*big.Int, n*n)
	for i := range M {
		M[i] = new(big.Int)
	}
	for i := range n {
		M[i*n+i].SetInt64(1)
	}
	var t big.Int
	for k := 1; k <= n; k++ {
		NM := make([]*big.Int, n*n)
		for i := range n {
			for j := range n {
				s := new(big.Int)
				for l := range n {
					if N[i*n+l].Sign() != 0 && M[l*n+j].Sign() != 0 {
						s.Add(s, t.Mul(N[i*n+l], M[l*n+j]))
					}
				}
				NM[i*n+j] = s
			}
		}
		tr := new(big.Int)
		for i := range n {
			tr.Add(tr, NM[i*n+i])
		}
		cp[k] = tr.Neg(tr.Quo(tr, big.NewInt(int64(k))))
		for i := range n {
			NM[i*n+i].Add(NM[i*n+i], cp[k])
		}
		M = NM
	}
	x.cp, x.e, x.ok = cp, e, true
	return true
}

// shares reports whether a certified exact eigenvalue of A lies within
// radius of s and has computed eigenvalue k as its nearest; false when
// none is certified.
func (x *zpkExactRoots) shares(A *mat.Dense, scale []float64, evals []complex128, k int, s complex128, radius float64) bool {
	if !x.locate(A, scale, evals) {
		return false
	}
	slack := 1 + 8*eps()
	ws := x.scaled(s)
	for _, d := range x.disk {
		if cmplx.Abs(d.z-evals[k]) > d.near {
			continue
		}
		dist := ws.sub(d.w)
		dr, _ := zpkBigF().SetMantExp(dist.re, x.e).Float64()
		di, _ := zpkBigF().SetMantExp(dist.im, x.e).Float64()
		if (math.Hypot(dr, di)+d.r)*slack+4*math.SmallestNonzeroFloat64 <= radius {
			return true
		}
	}
	return false
}

// locate forms cp and, once, the disk of every computed eigenvalue; false
// when cp is denied.
func (x *zpkExactRoots) locate(A *mat.Dense, scale []float64, evals []complex128) bool {
	if !x.poly(A, scale) {
		return false
	}
	if x.disk == nil {
		x.disk = make([]zpkRootDisk, len(evals))
		for j, ev := range evals {
			w := x.refine(ev)
			zr, _ := zpkBigF().SetMantExp(w.re, x.e).Float64()
			zi, _ := zpkBigF().SetMantExp(w.im, x.e).Float64()
			z := complex(zr, zi)
			x.disk[j] = zpkRootDisk{w: w, r: x.bound(w), z: z, near: cmplx.Abs(z - evals[zpkNearest(evals, z)])}
		}
	}
	return true
}

// distance returns lo ≤ |s − λ| ≤ hi for the exact eigenvalue λ of disk k
// (locate): the distance to its dyadic centre, formed in zpkRootPrec bits
// and rounded, widened by the disk's radius and that rounding.
func (x *zpkExactRoots) distance(s complex128, k int) (lo, hi float64) {
	d := x.scaled(s).sub(x.disk[k].w)
	dr, _ := zpkBigF().SetMantExp(d.re, x.e).Float64()
	di, _ := zpkBigF().SetMantExp(d.im, x.e).Float64()
	c := math.Hypot(dr, di)
	return max(0, (c*(1-4*eps())-x.disk[k].r)*(1-2*eps())), (c+x.disk[k].r)*(1+4*eps()) + 4*math.SmallestNonzeroFloat64
}

// footDistance bounds |foot(λ) − λ| from above for the exact eigenvalue λ
// of disk k: |Re λ| on the imaginary axis, ||λ| − 1| on the unit circle.
func (x *zpkExactRoots) footDistance(k int, discrete bool) float64 {
	w := x.disk[k].w
	var f *big.Float
	if discrete {
		m := zpkBigF().Add(zpkBigF().Mul(w.re, w.re), zpkBigF().Mul(w.im, w.im))
		m.Sqrt(m)
		m.SetMantExp(m, x.e)
		f = m.Sub(m, zpkBigF().SetInt64(1))
	} else {
		f = zpkBigF().SetMantExp(w.re, x.e)
	}
	v, _ := f.Float64()
	return (math.Abs(v)+x.disk[k].r)*(1+4*eps()) + 4*math.SmallestNonzeroFloat64
}

// scaled is s·2^−e, exact.
func (x *zpkExactRoots) scaled(s complex128) zpkBigC {
	w := zpkBigCOf(s)
	w.re.SetMantExp(w.re, -x.e)
	w.im.SetMantExp(w.im, -x.e)
	return w
}

// refine returns Newton's method on cp from z0·2^−e.
func (x *zpkExactRoots) refine(z0 complex128) zpkBigC {
	n := len(x.cp) - 1
	cf := make([]zpkBigC, n+1)
	for k, c := range x.cp {
		cf[k] = zpkBigC{zpkBigF().SetInt(c), zpkBigF()}
	}
	w := x.scaled(z0)
	for range 100 {
		p, dp := cf[0], zpkBigCOf(0)
		for k := 1; k <= n; k++ {
			dp = dp.mul(w).add(p)
			p = p.mul(w).add(cf[k])
		}
		if dp.isZero() {
			break
		}
		st := p.quo(dp)
		w = w.sub(st)
		if w.isZero() || st.quo(w).abs() <= 0x1p-200 {
			break
		}
	}
	return w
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

func (a zpkBigC) add(b zpkBigC) zpkBigC {
	return zpkBigC{zpkBigF().Add(a.re, b.re), zpkBigF().Add(a.im, b.im)}
}

func (a zpkBigC) sub(b zpkBigC) zpkBigC {
	return zpkBigC{zpkBigF().Sub(a.re, b.re), zpkBigF().Sub(a.im, b.im)}
}

func (a zpkBigC) mul(b zpkBigC) zpkBigC {
	return zpkBigC{
		zpkBigF().Sub(zpkBigF().Mul(a.re, b.re), zpkBigF().Mul(a.im, b.im)),
		zpkBigF().Add(zpkBigF().Mul(a.re, b.im), zpkBigF().Mul(a.im, b.re)),
	}
}

func (a zpkBigC) quo(b zpkBigC) zpkBigC {
	den := zpkBigF().Add(zpkBigF().Mul(b.re, b.re), zpkBigF().Mul(b.im, b.im))
	n := a.mul(zpkBigC{b.re, zpkBigF().Neg(b.im)})
	return zpkBigC{zpkBigF().Quo(n.re, den), zpkBigF().Quo(n.im, den)}
}

func (a zpkBigC) abs() float64 {
	r, _ := a.re.Float64()
	i, _ := a.im.Float64()
	return math.Hypot(r, i)
}

func (a zpkBigC) isZero() bool { return a.re.Sign() == 0 && a.im.Sign() == 0 }
