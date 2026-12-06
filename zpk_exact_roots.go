package controlsys

import (
	"math"
	"math/big"
	"math/cmplx"

	"plantcontrol.org/v1/gonum/mat"
)

// zpkRootPrec is the precision of the Newton refinement of zpkExactRoots.
const zpkRootPrec = 256

// zpkExactRoots locates the exact eigenvalues of a row check's A for its
// shared-pole windows. A = 2^e·N with N integer; cp are the integer
// coefficients of det(wI − N), highest first, formed once (Faddeev–
// LeVerrier, exact) and refused past zpkExactCapBits bits. Per computed
// eigenvalue k, disk[k] is a point z_k, refined from it by Newton's method
// on cp, and a radius r_k with an exact eigenvalue of A within r_k of z_k:
// for p of degree n, p′/p = Σ 1/(z − λ_i), so some root lies within
// n·|p(z)/p′(z)| of z, which is evaluated exactly at the dyadic z_k.
type zpkExactRoots struct {
	done, ok bool
	cp       []*big.Int
	e        int
	disk     []zpkRootDisk
}

type zpkRootDisk struct {
	done bool
	z    complex128
	r    float64
}

func (x *zpkExactRoots) poly(A *mat.Dense) bool {
	if x.done {
		return x.ok
	}
	x.done = true
	n, _ := A.Dims()
	raw := A.RawMatrix()
	e := math.MaxInt
	for i := range n {
		for _, v := range raw.Data[i*raw.Stride : i*raw.Stride+n] {
			if v != 0 {
				_, ev := math.Frexp(v)
				e = min(e, ev-53)
			}
		}
	}
	if e == math.MaxInt {
		e = 0
	}
	N := make([]*big.Int, n*n)
	for i := range n {
		for j := range n {
			N[i*n+j] = zpkDyadicInt(raw.Data[i*raw.Stride+j], e)
		}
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
				if s.BitLen() > zpkExactCapBits {
					return false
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

// zpkDyadicInt is v·2^−e, an integer for e at most v's last bit.
func zpkDyadicInt(v float64, e int) *big.Int {
	if v == 0 {
		return new(big.Int)
	}
	f, ev := math.Frexp(v)
	m := big.NewInt(int64(f * (1 << 53)))
	return m.Lsh(m, uint(ev-53-e))
}

// shares reports whether an exact eigenvalue of A lies within radius of s,
// anchored on computed eigenvalue k; false when that is not certified.
func (x *zpkExactRoots) shares(A *mat.Dense, evals []complex128, k int, s complex128, radius float64) bool {
	if !x.poly(A) {
		return false
	}
	if x.disk == nil {
		x.disk = make([]zpkRootDisk, len(evals))
	}
	d := &x.disk[k]
	if !d.done {
		d.done = true
		d.z, d.r = x.refine(evals[k])
	}
	slack := 1 + 8*eps()
	if (cmplx.Abs(s-d.z)+d.r)*slack <= radius {
		return true
	}
	return !(d.r <= radius/2) && x.bound(s)*slack <= radius
}

// refine returns z, Newton's method on cp from z0, rounded, and the
// certified n·|p(z)/p′(z)|.
func (x *zpkExactRoots) refine(z0 complex128) (complex128, float64) {
	n := len(x.cp) - 1
	cf := make([]zpkBigC, n+1)
	for k, c := range x.cp {
		cf[k] = zpkBigC{new(big.Float).SetPrec(zpkRootPrec).SetInt(c), new(big.Float).SetPrec(zpkRootPrec)}
	}
	w := zpkBigCOf(z0)
	w.re.SetMantExp(w.re, -x.e)
	w.im.SetMantExp(w.im, -x.e)
	prev := math.Inf(1)
	for range 100 {
		p, dp := cf[0], zpkBigCOf(0)
		for k := 1; k <= n; k++ {
			dp = dp.mul(w).add(p)
			p = p.mul(w).add(cf[k])
		}
		if p.isZero() || dp.isZero() {
			break
		}
		st := p.quo(dp)
		w = w.sub(st)
		if w.isZero() {
			break
		}
		m := st.quo(w).abs()
		if m <= 0x1p-200 || !(m < prev) {
			break
		}
		prev = m
	}
	zr, _ := zpkBigF().SetMantExp(w.re, x.e).Float64()
	zi, _ := zpkBigF().SetMantExp(w.im, x.e).Float64()
	z := complex(zr, zi)
	if cmplx.IsInf(z) || cmplx.IsNaN(z) {
		return z, math.Inf(1)
	}
	return z, x.bound(z)
}

// bound is n·|p(s)/p′(s)| for p = det(sI − A), evaluated exactly at s and
// rounded up; +Inf where p′(s) = 0 ≠ p(s).
func (x *zpkExactRoots) bound(s complex128) float64 {
	n := len(x.cp) - 1
	if n == 0 {
		return math.Inf(1)
	}
	re, im := real(s), imag(s)
	sh := math.MaxInt
	for _, v := range []float64{re, im} {
		if v != 0 {
			_, ev := math.Frexp(v)
			sh = min(sh, ev-53)
		}
	}
	if sh == math.MaxInt {
		sh = 0
	}
	// s·2^−e = u/2^(e−sh), u = (re + i·im)·2^−sh integer.
	ur, ui := zpkDyadicInt(re, sh), zpkDyadicInt(im, sh)
	q := x.e - sh
	var tk *big.Int
	if q >= 0 {
		tk = new(big.Int).Lsh(big.NewInt(1), uint(q))
	} else {
		// Scale u instead: s·2^−e = u·2^(−q), t = 1.
		ur.Lsh(ur, uint(-q))
		ui.Lsh(ui, uint(-q))
		tk = big.NewInt(1)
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
		if pr.BitLen() > zpkExactCapBits || dr.BitLen() > zpkExactCapBits {
			return math.Inf(1)
		}
	}
	if pr.Sign() == 0 && pi.Sign() == 0 {
		return 0
	}
	if dr.Sign() == 0 && di.Sign() == 0 {
		return math.Inf(1)
	}
	// p/p′ = 2^e·P/(t·dP), |·|² = 2^2e·|P|²/(t²·|dP|²).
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
