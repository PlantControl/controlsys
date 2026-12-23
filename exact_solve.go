package controlsys

import (
	"math"
	"math/big"

	"plantcontrol.org/v1/gonum/mat"
)

// zpkGEPPConstant is the constant γ_{3n+20}, at unit roundoff u, of the
// backward error of complex GEPP and the two triangular solves as
// cgeppFactor and cgeppSolve form them: (M + ΔM)x̂ = b with |ΔM| ≤
// γ·Pᵀ|L_f||U_f|. Following Higham (Accuracy and Stability, Thms 9.3 and
// 9.4) with complex arithmetic: a complex sum errs by u componentwise, a
// product by √2·γ₂ ≤ γ₃ relative (Lemma 3.5), and crecip, the reciprocal
// the multipliers and the back substitution use, by γ₄. An entry of U is
// formed by at most n − 1 updates of a product and a difference, γ_{n+2};
// a multiplier adds its reciprocal and product, γ₇, so LU has γ_{n+9};
// the forward solve with unit L has γ_{n+2}, the back solve γ_{n+9}; and
// (L + ΔL)(U + ΔU) = M + ΔM_LU + ΔL·U + L·ΔU + ΔL·ΔU gives γ_{3n+20}.
func zpkGEPPConstant(n int, u float64) float64 {
	k := float64(3*n+20) * u
	return k / (1 - k)
}

// zpkExactCapBits caps the size of the rationals zpkExactResponse forms.
const zpkExactCapBits = 1 << 15

// ratC is a complex rational.
type ratC struct{ re, im *big.Rat }

func newRatC(re, im float64) ratC {
	return ratC{new(big.Rat).SetFloat64(re), new(big.Rat).SetFloat64(im)}
}

func (x ratC) mul(y ratC) ratC {
	var t big.Rat
	re := new(big.Rat).Mul(x.re, y.re)
	re.Sub(re, t.Mul(x.im, y.im))
	im := new(big.Rat).Mul(x.re, y.im)
	im.Add(im, t.Mul(x.im, y.re))
	return ratC{re, im}
}

func (x ratC) inv() ratC {
	var t big.Rat
	d := new(big.Rat).Mul(x.re, x.re)
	d.Add(d, t.Mul(x.im, x.im))
	return ratC{new(big.Rat).Quo(x.re, d), new(big.Rat).Quo(new(big.Rat).Neg(x.im), d)}
}

func (x ratC) isZero() bool { return x.re.Sign() == 0 && x.im.Sign() == 0 }

// ratCWords is the size of x in 64-bit words, numerators and denominators.
func ratCWords(x ratC) int64 {
	return int64(x.re.Num().BitLen()+x.re.Denom().BitLen()+x.im.Num().BitLen()+x.im.Denom().BitLen())/64 + 1
}

// ratSubCost is the work charged for v − f·a with operands of wf, wa and
// wv words: the product, the quadratic gcd that normalizes the result and
// a fixed cost per rational operation.
func ratSubCost(wf, wa, wv int64) int64 {
	w := wf + wa + wv
	return wf*wa + w*w + 40
}

// exactSolveAtSpend is exactSolveAt charging spend, when non-nil,
// ratSubCost for every update of the elimination and the back
// substitution, and stopping (ok false) once spend refuses.
func exactSolveAtSpend(A, B *mat.Dense, s complex128, spend func(int64) bool) (x []ratC, chi ratC, zero, ok bool) {
	n, m := B.Dims()
	big1 := func(x *big.Rat) bool {
		return x.Num().BitLen() > zpkExactCapBits || x.Denom().BitLen() > zpkExactCapBits
	}
	aRaw, bRaw := A.RawMatrix(), B.RawMatrix()
	w := n + m
	a := make([]ratC, n*w)
	for i := range n {
		for j := range n {
			v := -aRaw.Data[i*aRaw.Stride+j]
			if i == j {
				a[i*w+j] = ratC{new(big.Rat).SetFloat64(v), new(big.Rat).SetFloat64(imag(s))}
				a[i*w+j].re.Add(a[i*w+j].re, new(big.Rat).SetFloat64(real(s)))
			} else {
				a[i*w+j] = newRatC(v, 0)
			}
		}
		for j := range m {
			a[i*w+n+j] = newRatC(bRaw.Data[i*bRaw.Stride+j], 0)
		}
	}
	chi = newRatC(1, 0)
	for k := range n {
		p := -1
		for i := k; i < n; i++ {
			if !a[i*w+k].isZero() {
				p = i
				break
			}
		}
		if p < 0 {
			return nil, ratC{}, true, false
		}
		if p != k {
			for j := range w {
				a[k*w+j], a[p*w+j] = a[p*w+j], a[k*w+j]
			}
			chi = ratC{new(big.Rat).Neg(chi.re), new(big.Rat).Neg(chi.im)}
		}
		if spend != nil {
			wp := ratCWords(a[k*w+k])
			if !spend(ratSubCost(ratCWords(chi), wp, 0) + ratSubCost(wp, wp, 0)) {
				return nil, ratC{}, false, false
			}
		}
		chi = chi.mul(a[k*w+k])
		ip := a[k*w+k].inv()
		for i := k + 1; i < n; i++ {
			if a[i*w+k].isZero() {
				continue
			}
			if spend != nil && !spend(ratSubCost(ratCWords(a[i*w+k]), ratCWords(ip), 0)) {
				return nil, ratC{}, false, false
			}
			f := a[i*w+k].mul(ip)
			if spend != nil {
				fw, u := ratCWords(f), int64(0)
				for j := k + 1; j < w; j++ {
					if !a[k*w+j].isZero() {
						u += ratSubCost(fw, ratCWords(a[k*w+j]), ratCWords(a[i*w+j]))
					}
				}
				if !spend(u) {
					return nil, ratC{}, false, false
				}
			}
			for j := k + 1; j < w; j++ {
				if a[k*w+j].isZero() {
					continue
				}
				d := f.mul(a[k*w+j])
				a[i*w+j].re.Sub(a[i*w+j].re, d.re)
				a[i*w+j].im.Sub(a[i*w+j].im, d.im)
				if big1(a[i*w+j].re) || big1(a[i*w+j].im) {
					return nil, ratC{}, false, false
				}
			}
		}
	}
	x = make([]ratC, n*m)
	for j := range m {
		for i := n - 1; i >= 0; i-- {
			v := ratC{new(big.Rat).Set(a[i*w+n+j].re), new(big.Rat).Set(a[i*w+n+j].im)}
			for l := i + 1; l < n; l++ {
				if a[i*w+l].isZero() || x[l*m+j].isZero() {
					continue
				}
				if spend != nil && !spend(ratSubCost(ratCWords(a[i*w+l]), ratCWords(x[l*m+j]), ratCWords(v))) {
					return nil, ratC{}, false, false
				}
				d := a[i*w+l].mul(x[l*m+j])
				v.re.Sub(v.re, d.re)
				v.im.Sub(v.im, d.im)
			}
			if spend != nil {
				wp := ratCWords(a[i*w+i])
				if !spend(ratSubCost(wp, wp, 0) + ratSubCost(ratCWords(v), wp, 0)) {
					return nil, ratC{}, false, false
				}
			}
			x[i*m+j] = v.mul(a[i*w+i].inv())
			if big1(x[i*m+j].re) || big1(x[i*m+j].im) {
				return nil, ratC{}, false, false
			}
		}
	}
	return x, chi, false, true
}

// gammaDD is γ_k at the double-double unit ddOpErr.
func gammaDD(k int) float64 {
	ku := float64(k) * ddOpErr
	return ku / (1 - ku)
}

// frexpExp is the exponent math.Frexp returns for the finite x > 0.
func frexpExp(x float64) int {
	if be := int(math.Float64bits(x) >> 52 & 0x7ff); be != 0 {
		return be - 1022
	}
	_, e := math.Frexp(x)
	return e
}

// exactBudget bounds the rational arithmetic of one exact solve, in units of
// about 4 ns (ratSubCost); the default cap is about 1 s.
type exactBudget struct{ used, cap int64 }

func newExactBudget() *exactBudget { return &exactBudget{cap: 260_000_000} }

func (b *exactBudget) spend(u int64) bool {
	b.used += u
	return b.used <= b.cap
}
