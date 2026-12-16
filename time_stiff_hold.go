package controlsys

import (
	"fmt"
	"math"

	"plantcontrol.org/v1/gonum/mat"
)

// stiffTimeHold reports a ZOH hold of the continuous explicit (a, b) over
// dt that stiffModalHold does not split although one exponential of a·dt
// loses its slow modes: ‖a‖₁·dt ≥ 1/qzLargeRatio, with a not in real Schur
// shape. Such an a is either graded (its norm far above its eigenvalues)
// or dense with modes far apart; its squarings round every mode to
// ε·‖a·dt‖.
func stiffTimeHold(a *mat.Dense, dt float64) bool {
	n, _ := a.Dims()
	return n > 1 && mat.Norm(a, 1)*dt*qzLargeRatio >= 1 && !upperQuasiTriangular(a)
}

// balancedSchurHold is the ZOH hold (e^{a·dt}, ∫₀^dt e^{a·s} ds·b) of a
// stiffTimeHold a, in a's coordinates, through exact power-of-two balancing
// of a alone (Osborne), ã = T·a·T⁻¹, and, where ã·dt is still stiff, the
// real Schur form ã = Z·t·Zᵀ, whose mode clusters stiffModalHold splits.
// Each slow mode then keeps its own scale instead of ε·‖a·dt‖; on a dense
// a the Schur form itself holds the slow eigenvalues only to ε·‖ã‖, which
// is left to the caller to certify. The result is mapped back by Z and
// then T⁻¹, which is exact. b may have no columns. ok is false where a
// scaling would round an entry or the Schur form fails.
func balancedSchurHold(a, b *mat.Dense, dt float64) (ad, bd *mat.Dense, ok bool) {
	n, _ := a.Dims()
	_, m := b.Dims()
	s := balanceExponents(a)
	at, ok := scaleRowsCols(a, s, true)
	if !ok {
		return nil, nil, false
	}
	bt := b
	if m > 0 {
		if bt, ok = scaleRowsCols(b, s, false); !ok {
			return nil, nil, false
		}
	}
	var phi, gam *mat.Dense
	if !(mat.Norm(at, 1)*dt*qzLargeRatio >= 1) || upperQuasiTriangular(at) {
		phi, gam = zohHoldOf(at, bt, dt)
	} else {
		tt, z, ok := realSchur(at)
		if !ok {
			return nil, nil, false
		}
		T, Z := mat.NewDense(n, n, tt), mat.NewDense(n, n, z)
		bz := newDense(n, m)
		if m > 0 {
			bz.Mul(Z.T(), bt)
		}
		pt, gt := zohHoldOf(T, bz, dt)
		var tmp mat.Dense
		tmp.Mul(Z, pt)
		phi = mat.NewDense(n, n, nil)
		phi.Mul(&tmp, Z.T())
		gam = newDense(n, m)
		if m > 0 {
			gam.Mul(Z, gt)
		}
	}
	for i := range s {
		s[i] = -s[i]
	}
	if ad, ok = scaleBack(phi, s, true); !ok {
		return nil, nil, false
	}
	bd = gam
	if m > 0 {
		if bd, ok = scaleBack(gam, s, false); !ok {
			return nil, nil, false
		}
	}
	return ad, bd, true
}

// scaleBack is scaleRowsCols for a computed result, where an entry that
// leaves the normal range only below it may round; ok is false on overflow.
func scaleBack(m *mat.Dense, s []int, cols bool) (*mat.Dense, bool) {
	r, c := m.Dims()
	out := mat.NewDense(r, c, nil)
	src, dst := m.RawMatrix(), out.RawMatrix()
	for i := range r {
		for j := range c {
			e := s[i]
			if cols {
				e -= s[j]
			}
			w := math.Ldexp(src.Data[i*src.Stride+j], e)
			if math.IsInf(w, 0) || math.IsNaN(w) {
				return nil, false
			}
			dst.Data[i*dst.Stride+j] = w
		}
	}
	return out, true
}

// timeZOH is the ZOH model at dt that a time response simulates for the
// continuous sys: for a delay-free explicit sys with a stiffTimeHold A
// that stiffModalHold does not split, the balancedSchurHold; otherwise, or
// where that fails, c2dUnguarded.
func (sys *System) timeZOH(dt float64) (*System, error) {
	if ad, bd, ok := sys.timeHold(dt); ok {
		out := &System{A: ad, B: bd, C: denseCopy(sys.C), D: denseCopy(sys.D), Dt: dt}
		propagateNames(out, sys)
		return out, nil
	}
	return sys.c2dUnguarded(dt, C2DOptions{})
}

// timeHold is the balancedSchurHold of timeZOH; ok is false where it does
// not apply.
func (sys *System) timeHold(dt float64) (ad, bd *mat.Dense, ok bool) {
	n, m, _ := sys.Dims()
	if n == 0 || m == 0 || !sys.IsContinuous() || sys.IsDescriptor() || sys.HasDelay() || sys.LFT != nil {
		return nil, nil, false
	}
	if !(dt > 0) || !isFinite(dt) || !stiffTimeHold(sys.A, dt) || !allFiniteDense(sys.A) || !allFiniteDense(sys.B) {
		return nil, nil, false
	}
	if _, _, split := stiffModalHold(sys.A, sys.B, dt, zohHoldLeaf, true); split {
		return nil, nil, false
	}
	return balancedSchurHold(sys.A, sys.B, dt)
}

// stiffTimeExp is e^{a·dt} by balancedSchurHold where a is stiffTimeHold
// and stiffModalHold does not split it; ok is false otherwise.
func stiffTimeExp(a *mat.Dense, dt float64) (*mat.Dense, bool) {
	if !(dt > 0) || !isFinite(dt) || !stiffTimeHold(a, dt) || !allFiniteDense(a) {
		return nil, false
	}
	n, _ := a.Dims()
	ad, _, ok := balancedSchurHold(a, newDense(n, 0), dt)
	return ad, ok
}

// zohHoldOf is the ZOH hold of (a, b) over dt as discretizeZOHHold takes
// it: stiffModalHold, else one augmented exponential (one exponential
// without inputs).
func zohHoldOf(a, b *mat.Dense, dt float64) (ad, bd *mat.Dense) {
	n, _ := a.Dims()
	_, m := b.Dims()
	if hd, gammas, ok := stiffModalHold(a, b, dt, zohHoldLeaf, true); ok {
		if m == 0 {
			return hd, newDense(n, 0)
		}
		return hd, gammas[0]
	}
	if m == 0 {
		return expmScaled(a, dt), newDense(n, 0)
	}
	return zohAugmented(a, b, dt)
}

// balanceExponents returns s with T = diag(2^sᵢ) balancing a alone, as
// gradedTimeResponse takes it.
func balanceExponents(a *mat.Dense) []int {
	n, _ := a.Dims()
	br := newRealizationCopy(&System{A: a}, n, 0, 0)
	t := make([]float64, n)
	for i := range t {
		t[i] = 1
	}
	br.balanceWeighted(t, 0, 0)
	s := make([]int, n)
	for i, v := range t {
		s[i] = math.Ilogb(v)
	}
	return s
}

// scaleRowsCols returns m with row i scaled by 2^sᵢ and, where cols, column
// j by 2^-sⱼ; ok is false where that would round an entry.
func scaleRowsCols(m *mat.Dense, s []int, cols bool) (*mat.Dense, bool) {
	r, c := m.Dims()
	out := mat.NewDense(r, c, nil)
	src, dst := m.RawMatrix(), out.RawMatrix()
	for i := range r {
		for j := range c {
			e := s[i]
			if cols {
				e -= s[j]
			}
			v := src.Data[i*src.Stride+j]
			w := math.Ldexp(v, e)
			if !normalScaled(v, w) {
				return nil, false
			}
			dst.Data[i*dst.Stride+j] = w
		}
	}
	return out, true
}

// stiffTimeRouted reports a time response of sys on a grid of step dt
// that meets a stiffTimeHold A not split by stiffModalHold: the explicit
// continuous sys without internal delays whose ZOH model (timeZOH) or free
// exponential (holdExp) takes balancedSchurHold, or, with I/O delays,
// the single exponential.
func stiffTimeRouted(sys *System, dt float64) bool {
	if sys == nil || sys.A == nil || !sys.IsContinuous() || sys.IsDescriptor() || sys.LFT != nil {
		return false
	}
	if n, _, _ := sys.Dims(); n == 0 || !(dt > 0) || !isFinite(dt) || !allFiniteDense(sys.A) || !stiffTimeHold(sys.A, dt) {
		return false
	}
	_, split := stiffExp(sys.A, dt)
	return !split
}

// stiffChecked wraps run with the certificate of a stiffTimeRouted
// response: where run returns it with a nil error, the same run on sys
// with every nonzero entry of A moved by one ulp (ulpNudged), in each of
// two patterns, must reproduce it within a quarter of the time-response line,
// max|ΔY| ≤ ¼·1e-7·max|Y|, on the same grid; otherwise the response comes
// with ErrAccuracyUnverified. The exact power-of-two balancing and a Schur
// form that only permutes keep a slow mode to its own rounding, so such a
// response moves by rounding alone; a Schur form that mixes the slow modes
// with a stiff one holds them only to ε·‖A‖, as does the single
// exponential, and the moved data move the response by as much.
func stiffChecked(op string, run timeRun) timeRun {
	return func(sys *System, x0 *mat.VecDense, tFinal float64) (*TimeResponse, error) {
		resp, err := run(sys, x0, tFinal)
		if err != nil || resp == nil || resp.Y == nil || len(resp.T) < 2 || !stiffTimeRouted(sys, resp.T[1]-resp.T[0]) {
			return resp, err
		}
		tf := tFinal
		if tf == 0 {
			tf = resp.T[len(resp.T)-1]
		}
		for draw := range uint64(2) {
			alt, aerr := run(ulpNudged(sys, draw), x0, tf)
			if aerr != nil || alt == nil {
				return resp, fmt.Errorf("%s: stiff A not certified (perturbed run: %v): %w", op, aerr, ErrAccuracyUnverified)
			}
			rel, ok := timeResponseGap(resp, alt)
			if !ok {
				return resp, fmt.Errorf("%s: stiff A not certified (perturbed grid differs): %w", op, ErrAccuracyUnverified)
			}
			if !(rel <= 0.25e-7) {
				return resp, fmt.Errorf("%s: stiff A: response moves %.3g of its peak under one-ulp changes of A: %w", op, rel, ErrAccuracyUnverified)
			}
		}
		return resp, nil
	}
}

// ulpNudged is sys with every nonzero entry of A moved by one ulp, up or
// down by the fixed pseudo-random pattern draw; zeros stay zero.
func ulpNudged(sys *System, draw uint64) *System {
	out := sys.Copy()
	raw := out.A.RawMatrix()
	st := 0x9e3779b97f4a7c15 + 0x6a09e667f3bcc909*draw
	for i := range raw.Rows {
		row := raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols]
		for j, v := range row {
			st ^= st << 13
			st ^= st >> 7
			st ^= st << 17
			if v == 0 {
				continue
			}
			dir := math.Inf(1)
			if st&1 == 1 {
				dir = math.Inf(-1)
			}
			if w := math.Nextafter(v, dir); isFinite(w) {
				row[j] = w
			}
		}
	}
	return out
}
