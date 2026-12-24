package controlsys

import (
	"math/big"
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
