package controlsys

import (
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

// If cheap control loses every candidate, try a nearby positive stage cost.
// Its gain must stabilize the original model. Even a tiny residual there
// cannot certify an ill-conditioned gain, so this is only a warning.
func regularizedDare(A, B, Q, R *mat.Dense, opts *RiccatiOpts, err error) *RiccatiResult {
	if !candidateLost(err) || !canRefineRiccati(B, Q, R) {
		return nil
	}
	n, _ := B.Dims()
	var o RiccatiOpts
	if opts != nil {
		o = *opts
	}
	if o.augmentedE {
		return nil
	}
	if !isIdentityDescriptor(o.E) {
		if c, ok := extendedDareCond(B, &o); !ok || c*eps() > newtonTol {
			return nil
		}
	}
	d := extendedDare{A: A, B: B, Q: Q, R: R, S: o.S, E: o.E}
	if d.E == nil {
		d.E = eyeDense(n)
	}
	sol, ok := d.model(extendedPrecMax, nil)
	if !ok {
		return nil
	}
	ws, pooled := encWSOf(opts)
	data := newEncData(ws, pooled, A, B, Q, R, o.S, d.E)
	defer data.release()
	adj, ok := d.shiftCost(data, sol.be.dense())
	if !ok {
		return nil
	}
	s, _, ok := adj.solve(extendedPrecMax)
	if !ok {
		return nil
	}
	x, ok := s.xOf(s.y)
	if !ok {
		return nil
	}
	r := d.warning(data, sol, x.dense(), s.y, s.k.dense())
	if r == nil || boundaryEigenvalueProved(false, A, B, Q, R, opts) {
		return nil
	}
	return r
}

func (d extendedDare) roundedWarning(opts *RiccatiOpts, sol extendedSol, K *mat.Dense) *RiccatiResult {
	x, ok := sol.xOf(sol.y)
	if !ok {
		return nil
	}
	X := x.dense()
	if !allFiniteDense(X) || !allFiniteDense(K) || !rLost(d.B, d.R, X) {
		return nil
	}
	c := xAdd(sol.ae, xMul(sol.be, sol.k), -1)
	if !stableLoop(c) || !sol.roundGain(c, K) {
		return nil
	}
	ws, pooled := encWSOf(opts)
	data := newEncData(ws, pooled, d.A, d.B, d.Q, d.R, d.S, d.E)
	defer data.release()
	if !data.exactPD(data.dd.r) {
		return nil
	}
	r := d.warning(data, sol, X, sol.y, K)
	if r == nil || unresolvedDareBoundary(d.A, d.B, d.Q, d.R, opts, r, nil) {
		return nil
	}
	return r
}

// Rounding K entrywise can destabilize a nonnormal loop C = Ae − Be K.
// The first variation of tr(C²) is −2 tr(C Be ΔK). Limit that change by
// rounding up to two entries together within four float64 steps. This
// only selects a candidate. Both stability checks and the equations below
// must still pass on the original model.
func (s extendedSol) roundGain(c xMat, K *mat.Dense) bool {
	gradient := xMul(c, s.be).t().dense().RawMatrix().Data
	diff := xAdd(xFrom(K, s.k.prec), s.k, -1).dense().RawMatrix().Data
	var shift float64
	for i, v := range diff {
		shift += gradient[i] * v
	}
	if shift == 0 || !isFinite(shift) {
		return false
	}
	type move struct {
		i    int
		v, d float64
	}
	k := K.RawMatrix().Data
	moves := make([]move, 1, 1+8*len(k))
	moves[0].i = -1
	for i, v := range k {
		for _, sign := range []int{-1, 1} {
			y := v
			for range 4 {
				y = math.Nextafter(y, math.Inf(sign))
				moves = append(moves, move{i, y, gradient[i] * (y - v)})
			}
		}
	}
	best := math.Abs(shift)
	var a, b move
	for j, v := range moves {
		for _, u := range moves[:j] {
			if v.i == u.i {
				continue
			}
			if score := math.Abs(shift + u.d + v.d); score < best {
				best, a, b = score, u, v
			}
		}
	}
	if !(best < math.Abs(shift)) {
		return false
	}
	if a.i >= 0 {
		k[a.i] = a.v
	}
	k[b.i] = b.v
	return true
}

func (d extendedDare) warning(data *encData, sol extendedSol, X *mat.Dense, y0 xMat, K *mat.Dense) *RiccatiResult {
	A, B := d.A, d.B
	n, _ := B.Dims()
	if !allFiniteDense(X) || !allFiniteDense(K) {
		return nil
	}
	eig := make([]complex128, n)
	if !closedLoopStable(A, B, K, d.E, eig) || !stableLoop(d.closedLoop(sol, K)) {
		return nil
	}
	xr, k := xFrom(X, extendedPrecMax), xFrom(K, extendedPrecMax)
	y := xMul(xMul(sol.e.t(), xr), sol.e)
	if !(sol.warningResidual(xFrom(A, extendedPrecMax), xFrom(B, extendedPrecMax), xr, y, k) <= newtonTol) {
		return nil
	}
	if !data.centre(encDDIn(data.ws, X), encDDIn(data.ws, K)).wPD() {
		return nil
	}
	r := &RiccatiResult{X: X, K: K, Eig: eig, Rcnd: placedRcnd(X.RawMatrix().Data, n), accuracy: 1}
	if !isIdentityDescriptor(d.E) {
		r.xe = y0.dense()
		yr := xFrom(r.xe, extendedPrecMax)
		if !(sol.warningResidual(sol.ae, sol.be, yr, yr, k) <= newtonTol) {
			return nil
		}
	}
	return r
}

// A rounding error dq in Q enters the first BₑᵀQBₑ with diagonal
// bounds dq·‖Bₑ[:,j]‖². Use that scale for each input separately.
func (d extendedDare) shiftCost(data *encData, be *mat.Dense) (extendedDare, bool) {
	n, m := be.Dims()
	dq := eps() * mat.Norm(d.Q, 1)
	if !(dq > 0 && isFinite(dq)) {
		return d, false
	}
	cost := data.ws.mat(n+m, n+m)
	setBlock(cost, 0, 0, d.Q)
	setBlock(cost, n, n, d.R)
	if d.S != nil {
		setBlock(cost, 0, n, d.S)
		cost.Slice(n, n+m, 0, n).(*mat.Dense).Copy(d.S.T())
	}
	raw := cost.RawMatrix()
	for i := range n {
		raw.Data[i*(raw.Stride+1)] += dq
	}
	lost := false
	for j := range m {
		b := mat.Norm(be.ColView(j), 2)
		dr := dq * b * b
		i := (n + j) * (raw.Stride + 1)
		lost = lost || dr >= raw.Data[i]
		raw.Data[i] += dr
	}
	if !lost || !allFiniteDense(cost) || !data.exactPD(data.dd.r) || !data.exactPD(encDDIn(data.ws, cost)) {
		return d, false
	}
	d.Q = cost.Slice(0, n, 0, n).(*mat.Dense)
	d.R = cost.Slice(n, n+m, n, n+m).(*mat.Dense)
	return d, true
}

// Check both equations with the returned K. Solving for K again from
// the rounded X can erase small directions of R+BᵀXB.
func (sol extendedSol) warningResidual(a, b, x, y, k xMat) float64 {
	ax := xMul(a.t(), x)
	h := xMul(ax, a)
	g := xMul(ax, b)
	if sol.s.r > 0 {
		g = xAdd(g, sol.s, 1)
	}
	w := xAdd(sol.r, xMul(xMul(b.t(), x), b), 1)
	u := xMul(g, k)
	r := xAdd(xAdd(h, y, -1), xAdd(sol.q, u, -1), 1)
	t := xAdd(xMul(w, k), g.t(), -1)
	rs := h.maxAbs() + y.maxAbs() + sol.q.maxAbs() + u.maxAbs()
	ts := w.maxAbs()*k.maxAbs() + g.maxAbs()
	if !isFinite(rs) || !isFinite(ts) {
		return math.Inf(1)
	}
	return max(r.maxAbs()/rs, t.maxAbs()/ts)
}
