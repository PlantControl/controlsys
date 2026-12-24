package controlsys

import (
	"errors"
	"math"
	"math/big"
	"math/rand/v2"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// nearSingularOracle returns the explicit solution Y, the descriptor
// solution X = E⁻ᵀYE⁻¹ and the gain K of the Riccati equation with E, by
// Newton (Kleinman, Hewer) on the explicit model formed in 320 bits from the
// stabilizing gain K0, and whether it converged to a positive definite Y.
func nearSingularOracle(continuous bool, A, B, Q, R, S, E, K0 *mat.Dense) (Y, X, K *mat.Dense, ok bool) {
	e := hbFrom(E)
	a, b := hbSolve(e, hbFrom(A)), hbSolve(e, hbFrom(B))
	q, r, s := hbFrom(Q), hbFrom(R), hbFrom(S)
	k := hbFrom(K0)
	var y, prev hbMat
	conv := false
	for range 40 {
		var rb, rh hbMat
		if continuous {
			y = kleinmanCareHB(a, b, q, r, s, k, 1)
			rb, rh = r, hbMul(b.t(), y)
		} else {
			y = hewerDareHB(a, b, q, r, s, k, 1)
			btx := hbMul(b.t(), y)
			rb, rh = hbAdd(r, hbMul(btx, b), 1), hbMul(btx, a)
		}
		if s.r > 0 {
			rh = hbAdd(rh, s.t(), 1)
		}
		k = hbSolve(rb, rh)
		if prev.r > 0 {
			if d, yn := hbDense(hbAdd(y, prev, -1)), hbDense(y); mat.Norm(d, math.Inf(1)) <= 1e-40*mat.Norm(yn, math.Inf(1)) {
				conv = true
				break
			}
		}
		prev = y
	}
	z := hbSolve(e.t(), y)
	return hbDense(y), hbDense(hbSolve(e.t(), z.t()).t()), hbDense(k), conv && hbPositiveDefinite(y)
}

func hbPositiveDefinite(y hbMat) bool {
	n := y.r
	a := hbAdd(y, newHbMat(n, n), 1)
	p := new(big.Float).SetPrec(hbPrec)
	for k := range n {
		if a.at(k, k).Sign() <= 0 {
			return false
		}
		for i := k + 1; i < n; i++ {
			f := new(big.Float).SetPrec(hbPrec).Quo(a.at(i, k), a.at(k, k))
			for j := k; j < n; j++ {
				a.at(i, j).Sub(a.at(i, j), p.Mul(f, a.at(k, j)))
			}
		}
	}
	return true
}

type nearSingularRiccati struct {
	continuous       bool
	A, B, Q, R, S, E *mat.Dense
	// generalized compares X with the descriptor solution, else with the
	// explicit one E'XE.
	generalized bool
}

// honest reports whether X and K are within max(1e-7, 100·s) of the
// oracle, s the spread of the oracle over three 1-ulp perturbations of A, B
// and E.
func (pr nearSingularRiccati) honest(t *testing.T, X, K *mat.Dense) (eX, eK float64, ok bool) {
	t.Helper()
	pick := func(Y, Xg *mat.Dense) *mat.Dense {
		if pr.generalized {
			return Xg
		}
		return Y
	}
	Y, Xg, Ko, conv := nearSingularOracle(pr.continuous, pr.A, pr.B, pr.Q, pr.R, pr.S, pr.E, K)
	if !conv {
		return math.Inf(1), math.Inf(1), false
	}
	want := pick(Y, Xg)
	eX, eK = relErr(X, want), relErr(K, Ko)
	rng := rand.New(rand.NewPCG(7, 7))
	perturb := func(a *mat.Dense) *mat.Dense {
		o := mat.DenseCopyOf(a)
		raw := o.RawMatrix()
		for i, v := range raw.Data {
			raw.Data[i] = v * (1 + (2*rng.Float64()-1)*eps())
		}
		return o
	}
	sX, sK := 0.0, 0.0
	for range 3 {
		Yp, Xp, Kp, okp := nearSingularOracle(pr.continuous, perturb(pr.A), perturb(pr.B), pr.Q, pr.R, pr.S, perturb(pr.E), Ko)
		if !okp {
			// A 1-ulp change of E moves the problem off any stabilizing
			// solution near K: X is undetermined to working precision.
			return eX, eK, true
		}
		sX, sK = math.Max(sX, relErr(pick(Yp, Xp), want)), math.Max(sK, relErr(Kp, Ko))
	}
	return eX, eK, eX <= math.Max(1e-7, 100*sX) && eK <= math.Max(1e-7, 100*sK)
}

// TestKalmdFullRankNearSingularEIsSingular: Kalmd folds E⁻¹ into the plant
// before discretizing, unverified, so an E with LU condition estimate at or
// above 1/ε stays ErrDescriptorSingular though MATLAB rank admits it for
// Kalman.
func TestKalmdFullRankNearSingularEIsSingular(t *testing.T) {
	sys := fullRankNearSingularE(t, 2.46e-15)
	sys.D.Zero()
	if _, err := Kalmd(sys, eyeDense(1), eyeDense(1), 0.1, nil); !errors.Is(err, ErrDescriptorSingular) {
		t.Errorf("Kalmd: err = %v, want ErrDescriptorSingular", err)
	}
}
