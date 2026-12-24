package controlsys

import (
	"math"
	"math/big"
	"math/cmplx"
	"math/rand/v2"
)

type mimoCompanionCase struct {
	den, b, c []float64
	n, m, p   int
	a         []float64
}

func newObservableMIMO(den, b, c []float64, m, p int) mimoCompanionCase {
	n := len(den) - 1
	return mimoCompanionCase{den, b, c, n, m, p, observableCompanion(den)}
}

// ratObservableNum returns the exact num (descending, len n+1, num[0] = 0)
// of c(sI − A)⁻¹b for A = observableCompanion(den): with y = N/D,
// N = Σ bₖsᵏ, the state equations s·xₖ = xₖ₋₁ − den[n−k]·y + bₖ give
// xₖ = Pₖ/D with Pₖ = (Pₖ₋₁ − den[n−k]·N + bₖ·D)/s, an exact division.
func ratObservableNum(den, b, c []float64) []float64 {
	n := len(den) - 1
	rat := func(v float64) *big.Rat { return new(big.Rat).SetFloat64(v) }
	D, N := make([]*big.Rat, n+1), make([]*big.Rat, n+1)
	for k := range n + 1 {
		D[k], N[k] = rat(den[n-k]), new(big.Rat)
	}
	for k := range n {
		N[k] = rat(b[k])
	}
	P := make([]*big.Rat, n+1)
	acc := make([]*big.Rat, n+1)
	for k := range n + 1 {
		P[k], acc[k] = new(big.Rat), new(big.Rat)
	}
	t := new(big.Rat)
	for k := range n {
		dk, bk, ck := rat(den[n-k]), rat(b[k]), rat(c[k])
		T := make([]*big.Rat, n+1)
		for l := range n + 1 {
			T[l] = new(big.Rat).Set(P[l])
			T[l].Sub(T[l], t.Mul(dk, N[l]))
			T[l].Add(T[l], t.Mul(bk, D[l]))
		}
		if T[0].Sign() != 0 {
			panic("ratObservableNum: inexact division")
		}
		for l := range n {
			P[l] = T[l+1]
			acc[l].Add(acc[l], t.Mul(ck, P[l]))
		}
		P[n] = new(big.Rat)
	}
	num := make([]float64, n+1)
	for l := range n + 1 {
		num[n-l], _ = acc[l].Float64()
	}
	return num
}

// mimoExact holds the exact entries of a case at its check points.
type mimoExact struct {
	w    []float64
	want [][]complex128
}

// bigEvalJ returns p(jω) for real descending p, in big.Float wide enough
// that the sums of the float products are exact here.
func bigEvalJ(p []float64, w float64) (re, im *big.Float) {
	const prec = 4096
	nf := func() *big.Float { return new(big.Float).SetPrec(prec) }
	wb := nf().SetFloat64(w)
	re, im = nf(), nf()
	for _, c := range p {
		nr := nf().Mul(im, wb)
		nr.Sub(nf().SetFloat64(c), nr)
		im = nf().Mul(re, wb)
		re = nr
	}
	return re, im
}

// newMIMOExact samples each exact entry at jω, ω = ρ·10^(k/2), k = −6..6,
// ρ from the exact den.
func newMIMOExact(cs mimoCompanionCase) mimoExact {
	var ex mimoExact
	rho := 0.0
	for k := 1; k <= cs.n; k++ {
		rho = max(rho, math.Pow(math.Abs(cs.den[k]), 1/float64(k)))
	}
	if rho == 0 {
		rho = 1
	}
	var dre, dim []*big.Float
	var q []*big.Float
	for k := range 13 {
		w := rho * math.Pow(10, float64(k-6)/2) * 1.003
		r, i := bigEvalJ(cs.den, w)
		m2 := new(big.Float).SetPrec(r.Prec()).Mul(r, r)
		m2.Add(m2, new(big.Float).SetPrec(r.Prec()).Mul(i, i))
		ex.w, dre, dim, q = append(ex.w, w), append(dre, r), append(dim, i), append(q, m2)
	}
	bcol := make([]float64, cs.n)
	for i := range cs.p {
		crow := cs.c[i*cs.n : (i+1)*cs.n]
		for j := range cs.m {
			for k := range cs.n {
				bcol[k] = cs.b[k*cs.m+j]
			}
			num := ratObservableNum(cs.den, bcol, crow)
			wants := make([]complex128, len(ex.w))
			for k, w := range ex.w {
				if q[k].Sign() == 0 {
					wants[k] = cmplx.Inf()
					continue
				}
				nr, ni := bigEvalJ(num, w)
				pr := nr.Prec()
				re := new(big.Float).SetPrec(pr).Mul(nr, dre[k])
				re.Add(re, new(big.Float).SetPrec(pr).Mul(ni, dim[k]))
				im := new(big.Float).SetPrec(pr).Mul(ni, dre[k])
				im.Sub(im, new(big.Float).SetPrec(pr).Mul(nr, dim[k]))
				fr, _ := re.Quo(re, q[k]).Float64()
				fi, _ := im.Quo(im, q[k]).Float64()
				wants[k] = complex(fr, fi)
			}
			ex.want = append(ex.want, wants)
		}
	}
	return ex
}

// respErr is the worst relative response error of tf over the entries.
func (ex mimoExact) respErr(tf *TransferFunc, m int) float64 {
	worst := 0.0
	for e, wants := range ex.want {
		i, j := e/m, e%m
		for k, want := range wants {
			if want == 0 || cmplx.IsInf(want) || cmplx.IsNaN(want) {
				continue
			}
			r := cmplx.Abs(tf.eval(complex(0, ex.w[k]))[i][j]-want) / cmplx.Abs(want)
			if math.IsNaN(r) {
				r = math.Inf(1)
			}
			worst = max(worst, r)
		}
	}
	return worst
}

// newMIMOCompanionCase draws an observable companion with p outputs, one
// row eₙᵀ (at a random position) and the others dense, and graded B.
func newMIMOCompanionCase(r *rand.Rand) mimoCompanionCase {
	n := 2 + r.IntN(9)
	m := 1 + r.IntN(3)
	p := 2 + r.IntN(2)
	scale := math.Ldexp(1, -20+r.IntN(28))
	den := ratPolyFromRoots(hessenbergSweepRoots(r, n, scale))
	b := make([]float64, n*m)
	for k := range b {
		if r.IntN(3) > 0 {
			b[k] = math.Ldexp(float64(r.IntN(129)-64), r.IntN(41)-25)
		}
	}
	c := make([]float64, p*n)
	unit := r.IntN(p)
	for i := range p {
		if i == unit {
			c[i*n+n-1] = 1
			continue
		}
		for k := range n {
			c[i*n+k] = float64(r.IntN(17)-8) / 4
		}
	}
	return newObservableMIMO(den, b, c, m, p)
}
