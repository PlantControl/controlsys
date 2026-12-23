package controlsys

import (
	"math"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/mat"
)

// The first step from a rounded X can be smaller than the error in the
// float64 Lyapunov solve. Compare the same step in the original coordinates
// for every finite candidate. This never certifies a solution.
func careRetry(A, B, Q, R, S *mat.Dense, fallback *RiccatiResult, tries [3]*RiccatiResult) *RiccatiResult {
	count := 0
	for _, r := range tries {
		if r != nil && r.X != nil && isFinite(r.step) {
			count++
		}
	}
	if count < 2 {
		return fallback
	}
	if !canRefineRiccati(B, Q, R) {
		return fallback
	}
	best := fallback
	minStep := math.Inf(1)
	for _, r := range tries {
		if r == nil || r.X == nil || !isFinite(r.step) {
			continue
		}
		if !finiteSlice(r.X.RawMatrix().Data) {
			return fallback
		}
		step, ok := careRetryStep(A, B, Q, R, S, r.X)
		if !ok {
			return fallback
		}
		if step < minStep {
			best, minStep = r, step
		}
	}
	return best
}

type extendedCare struct {
	a, b, q, r, s, eye xMat
}

func newExtendedCare(A, B, Q, R, S *mat.Dense) extendedCare {
	const p = extendedPrecMin
	n, _ := A.Dims()
	return extendedCare{a: xFrom(A, p), b: xFrom(B, p), q: xFrom(Q, p), r: xFrom(R, p), s: xFrom(S, p), eye: xEye(n, p)}
}

func (d extendedCare) gain(x xMat) (xMat, bool) {
	rhs := xMul(d.b.t(), x)
	if d.s.r != 0 {
		rhs = xAdd(rhs, d.s.t(), 1)
	}
	return xSolve(d.r, rhs)
}

// For L = A−BK and J = (I−L)⁻¹ the Cayley transform F = 2J−I
// reduces LᵀY+YL+W = 0 to Y = FᵀYF + 2JᵀWJ.
func (d extendedCare) cayley(k xMat) (j, f xMat, ok bool) {
	l := xAdd(d.a, xMul(d.b, k), -1)
	j, ok = xSolve(xAdd(d.eye, l, -1), d.eye)
	if !ok {
		return j, f, false
	}
	f = xAdd(xAdd(j, j, 1), d.eye, -1)
	return j, f, stableLoop(f)
}

func (d extendedCare) kleinman(k xMat) (xMat, bool) {
	j, f, ok := d.cayley(k)
	if !ok {
		return xMat{}, false
	}
	w := xAdd(d.q, xMul(k.t(), xMul(d.r, k)), 1)
	if d.s.r != 0 {
		sk := xMul(d.s, k)
		w = xAdd(xAdd(w, sk, -1), sk.t(), -1)
	}
	z := xMul(j.t(), xMul(w, j))
	return smithStein(f, xAdd(z, z.t(), 1))
}

func careRetryStep(A, B, Q, R, S, X *mat.Dense) (float64, bool) {
	d := newExtendedCare(A, B, Q, R, S)
	x := xFrom(X, d.a.prec)
	k, ok := d.gain(x)
	if !ok {
		return 0, false
	}
	y, ok := d.kleinman(k)
	if !ok {
		return 0, false
	}
	step := careDistance(x, y)
	return step, isFinite(step)
}

// Include the gain residual G left by riccatiResidual. Even with B=0
// an ill-conditioned R can spoil K. The correction in the original
// coordinates is R⁻¹(G+BᵀΔX)T before ΔX rounds away in X+ΔX.
func (problem *riccatiProblem) careGainMoves(K *mat.Dense, delta []float64, tol float64) bool {
	n, m, ws := problem.n, problem.m, problem.ws
	g := ws.gainRes[:m*n]
	blas64.Gemm(blas.Trans, blas.NoTrans, 1, problem.B.RawMatrix(),
		blas64.General{Rows: n, Cols: n, Stride: n, Data: delta}, 1,
		blas64.General{Rows: m, Cols: n, Stride: n, Data: g})
	impl.Dpotrs(blas.Upper, m, n, ws.rChol[:m*m], m, g, n)
	k := K.RawMatrix()
	var dn, kn float64
	for j := range n {
		var dc, kc float64
		for i := range m {
			dc += math.Abs(g[i*n+j])
			kc += math.Abs(k.Data[i*k.Stride+j])
		}
		if problem.t != nil {
			dc *= problem.t[j]
			kc *= problem.t[j]
		}
		dn, kn = max(dn, dc), max(kn, kc)
	}
	return !isFinite(kn) || !(dn <= tol*kn)
}

func careDistance(x, y xMat) float64 {
	for i := range y.d {
		if y.d[i].Sign() != 0 || x.d[i].Sign() != 0 {
			return xRel(x, y)
		}
	}
	return 0
}

// Recomputing the initial gain from rounded X can lose the very
// digits the iteration must recover. Start from the stabilizing K.
func (d extendedCare) solve(k xMat) (xMat, xMat, bool) {
	var x xMat
	for it := range newtonSteps {
		y, ok := d.kleinman(k)
		if !ok {
			break
		}
		next, ok := d.gain(y)
		if !ok {
			break
		}
		if it > 0 && careDistance(x, y) <= newtonRefineTol && careDistance(k, next) <= newtonRefineTol {
			return y, next, true
		}
		x, k = y, next
	}
	return xMat{}, xMat{}, false
}

// Check the gain after rounding. An uncertified X keeps its warning,
// even if the iteration recovered an accurate gain.
func refineCareGain(A, B, Q, R, S *mat.Dense, res *RiccatiResult) bool {
	if !canRefineRiccati(B, Q, R) || !finiteSlice(res.X.RawMatrix().Data) || !finiteSlice(res.K.RawMatrix().Data) {
		return false
	}
	d := newExtendedCare(A, B, Q, R, S)
	y, k, ok := d.solve(xFrom(res.K, d.a.prec))
	if !ok || res.accuracy == 0 && !(careDistance(xFrom(res.X, d.a.prec), y) <= newtonTol) {
		return false
	}
	x, gain := y.dense(), k.dense()
	if !finiteSlice(x.RawMatrix().Data) || !finiteSlice(gain.RawMatrix().Data) {
		return false
	}
	rounded := xFrom(gain, d.a.prec)
	cost, ok := d.kleinman(rounded)
	if !ok || !(careDistance(cost, y) <= newtonTol) {
		return false
	}
	checked, ok := d.gain(cost)
	if !ok || !(careDistance(rounded, checked) <= gainTol) {
		return false
	}
	problem := riccatiProblem{A: A, B: B, n: d.a.r}
	vals, ok := problem.stableGain(true, gain)
	if !ok {
		return false
	}
	// Mixing the old X with the new K breaks RK = BᵀX + Sᵀ under cancellation.
	res.X.Copy(x)
	res.K.Copy(gain)
	copy(res.Eig, vals)
	return true
}

// The next Lyapunov solve overwrites x1. Stage both X and K outside
// its workspace so a failed correction leaves the certified pair intact.
func (problem *riccatiProblem) refineCareStep(x, x1 []float64, K *mat.Dense, eig []complex128) {
	if !canRefineRiccati(problem.B, problem.Q, problem.R) {
		return
	}
	ws := problem.ws
	trial := ws.u11[:len(x1)]
	copy(trial, x1)
	k1 := problem.careGainTo(ws.rinvSt[:problem.m*problem.n], trial)
	delta, err := problem.newtonSolve(true, k1, trial, nil)
	if err != nil || problem.careGainMoves(k1, delta, newtonRefineTol) {
		return
	}
	for i, v := range trial {
		delta[i] += v
	}
	if step := problem.newtonStep(delta, trial); step <= newtonRefineTol {
		copy(x, trial)
		K.Copy(k1)
		problem.closedLoopEig(eig)
		problem.certStep = step
	}
}
