package controlsys

import (
	"fmt"
	"math"
	"math/cmplx"

	"plantcontrol.org/v1/gonum/mat"
)

// stiffTimeHold reports a hold of the continuous explicit a over dt that
// one exponential of a·dt rounds: ‖a‖₁·dt ≥ 1/qzLargeRatio, with a not in
// real Schur shape, so that stiffModalHold may not split it. Such an a is
// graded (its norm far above its eigenvalues) or dense with modes far
// apart; the squarings of one exponential round every mode to ε·‖a·dt‖.
func stiffTimeHold(a *mat.Dense, dt float64) bool {
	n, _ := a.Dims()
	return n > 1 && mat.Norm(a, 1)*dt*qzLargeRatio >= 1 && !upperQuasiTriangular(a)
}

// stiffTimeForm is a stiffTimeHold a over dt in the coordinates its hold
// takes: ã = T·a·T⁻¹, T = diag(2^sᵢ) balancing a alone (Osborne), exact;
// where ã·dt is still stiff and ã is not in real Schur shape, also its
// real Schur form ã = Z·t·Zᵀ (z, t not nil) when t·dt is spectrally
// stiff; otherwise ã, stiff in norm only, is held as it stands by one
// exponential.
type stiffTimeForm struct {
	s    []int
	at   *mat.Dense
	t, z *mat.Dense
}

// newStiffTimeForm is the stiffTimeForm of a over dt; ok is false where a
// scaling would round an entry or the Schur form fails.
func newStiffTimeForm(a *mat.Dense, dt float64) (f stiffTimeForm, ok bool) {
	f.s = balanceExponents(a)
	if f.at, ok = scaleRowsCols(a, f.s, true); !ok {
		return f, false
	}
	if !(mat.Norm(f.at, 1)*dt*qzLargeRatio >= 1) || upperQuasiTriangular(f.at) {
		return f, true
	}
	n, _ := a.Dims()
	tt, z, ok := realSchur(f.at)
	if !ok {
		return f, false
	}
	t := mat.NewDense(n, n, tt)
	if !spectrallyStiff(t, dt) {
		return f, true
	}
	f.t, f.z = t, mat.NewDense(n, n, z)
	return f, true
}

// hold is the ZOH hold (e^{a·dt}, ∫₀^dt e^{a·s} ds·b) of the stored a and
// b in a's coordinates: that of ã, or of t with b in Schur coordinates,
// by zohHoldOf, mapped back by Z and then T⁻¹, which is exact. b̃ = T·b is
// first scaled down by 2^β to the size of ã, and the integral back up, so
// that b does not reach the augmented exponential's norm. b may have no
// columns. ok is false where the result leaves float64 range.
func (f stiffTimeForm) hold(b *mat.Dense, dt float64) (ad, bd *mat.Dense, ok bool) {
	n, _ := f.at.Dims()
	_, m := b.Dims()
	bt := b
	beta := 0
	if m > 0 {
		if bt, ok = scaleRowsCols(b, f.s, false); !ok {
			return nil, nil, false
		}
		if e, nz := ilogbNonzero(bt.RawMatrix().Data); nz {
			beta = max(0, e-ilogbOf(f.at.RawMatrix().Data))
		}
		if beta > 0 {
			if down, ok := ldexpDenseExact(bt, -beta); ok {
				bt = down
			} else {
				beta = 0
			}
		}
	}
	var phi, gam *mat.Dense
	if f.z == nil {
		phi, gam = zohHoldOf(f.at, bt, dt)
	} else {
		bz := newDense(n, m)
		if m > 0 {
			bz.Mul(f.z.T(), bt)
		}
		pt, gt := zohHoldOf(f.t, bz, dt)
		var tmp mat.Dense
		tmp.Mul(f.z, pt)
		phi = mat.NewDense(n, n, nil)
		phi.Mul(&tmp, f.z.T())
		gam = newDense(n, m)
		if m > 0 {
			gam.Mul(f.z, gt)
		}
	}
	back := make([]int, n)
	for i, v := range f.s {
		back[i] = -v
	}
	if ad, ok = scaleBack(phi, back, true, 0); !ok {
		return nil, nil, false
	}
	bd = gam
	if m > 0 {
		if bd, ok = scaleBack(gam, back, false, beta); !ok {
			return nil, nil, false
		}
	}
	return ad, bd, true
}

// verdict reports why a time response held by f over dt to tEnd is not
// certified, nil where it is. The hold must split the stiff matrix it
// exponentiates into mode clusters (stiffModalHold), unless ã·dt is no
// longer stiff in norm. A Schur form whose vectors keep modes
// 1/qzLargeRatio apart on disjoint rows only permutes them. In that
// case stiffChecked checks sensitivity to the scaling of the inputs and
// outputs separately. A Schur form that mixes them
// holds the slow modes only to the backward error of the Schur form,
// u·‖ã‖₂ with u = 4(n+5)ε, which moves the response by up to
// η = u·‖ã‖₂·κ·tEnd relative, κ the largest eigenvalue condition number
// of ã; that is certified only where η is within a quarter of the
// time-response line, 1e-7. An ã stiff in norm only is held by one
// exponential, whose squarings carry the same backward error; it takes
// the same bound. ã has the zero pattern of a, which is not in real Schur
// shape.
func (f stiffTimeForm) verdict(dt, tEnd float64) error {
	if f.z == nil {
		if !(mat.Norm(f.at, 1)*dt*qzLargeRatio >= 1) {
			return nil
		}
		if eta, ok := f.eta(tEnd); !ok {
			return fmt.Errorf("balanced A stiff in norm only; one exponential held to %.3g of the response", eta)
		}
		return nil
	}
	if _, split := stiffExp(f.t, dt); !split {
		return fmt.Errorf("Schur form not split into mode clusters")
	}
	if !schurMixesModes(f.t, f.z) {
		return nil
	}
	if eta, ok := f.eta(tEnd); !ok {
		return fmt.Errorf("Schur form mixes modes %.0e apart; slow modes held to %.3g of the response", 1/qzLargeRatio, eta)
	}
	return nil
}

// eta is η = 4(n+5)ε·‖ã‖₂·κ·tEnd; ok reports it within a quarter of the
// time-response line.
func (f stiffTimeForm) eta(tEnd float64) (float64, bool) {
	n, _ := f.at.Dims()
	kappa, ok := maxEigenCondition(f.at)
	eta := 4 * float64(n+5) * 0x1p-52 * mat.Norm(f.at, 2) * kappa * tEnd
	return eta, ok && eta <= 0.25e-7
}

// spectrallyStiff reports ρ(t)·dt ≥ 1/qzLargeRatio for t upper
// quasi-triangular. A t below it is stiff only in norm (non-normal), and
// stiffModalHold leaves it to the single exponential of the non-stiff
// route.
func spectrallyStiff(t *mat.Dense, dt float64) bool {
	n, _ := t.Dims()
	rho := 0.0
	r := t.RawMatrix()
	data := r.Data
	if r.Stride != n {
		data = rawCopy(t, n, n)
	}
	for _, l := range schurEigenvaluesRaw(data, n) {
		rho = math.Max(rho, cmplx.Abs(l))
	}
	return rho*dt*qzLargeRatio >= 1
}

// schurMixesModes reports a row of the Schur vectors z with nonzero
// entries in the columns of two eigenvalues of t whose moduli are
// 1/qzLargeRatio or more apart.
func schurMixesModes(t, z *mat.Dense) bool {
	n, _ := t.Dims()
	lam := schurEigenvaluesRaw(t.RawMatrix().Data, n)
	zr := z.RawMatrix()
	for i := range n {
		lo, hi := math.Inf(1), 0.0
		for j := range n {
			if zr.Data[i*zr.Stride+j] == 0 {
				continue
			}
			v := cmplx.Abs(lam[j])
			lo, hi = math.Min(lo, v), math.Max(hi, v)
		}
		if lo < qzLargeRatio*hi {
			return true
		}
	}
	return false
}

// maxEigenCondition is the largest condition number ‖y‖‖x‖/|yᴴx| of an
// eigenvalue of a; ok is false where the eigensolver fails or an
// eigenvalue is defective.
func maxEigenCondition(a *mat.Dense) (float64, bool) {
	var eig mat.Eigen
	if !eig.Factorize(a, mat.EigenBoth) {
		return 0, false
	}
	var vr, vl mat.CDense
	eig.VectorsTo(&vr)
	eig.LeftVectorsTo(&vl)
	n, _ := a.Dims()
	worst := 1.0
	for k := range n {
		var dot complex128
		nx, ny := 0.0, 0.0
		for i := range n {
			x, y := vr.At(i, k), vl.At(i, k)
			dot += cmplx.Conj(y) * x
			nx += real(x)*real(x) + imag(x)*imag(x)
			ny += real(y)*real(y) + imag(y)*imag(y)
		}
		c := math.Sqrt(nx*ny) / cmplx.Abs(dot)
		if !(c < math.Inf(1)) {
			return 0, false
		}
		worst = math.Max(worst, c)
	}
	return worst, true
}

// zohHoldOf is the ZOH hold of (a, b) over dt as discretizeZOHHold takes
// it, with the input rescaled separately for each slow block: a modal
// split, else one augmented exponential (one exponential
// without inputs).
func zohHoldOf(a, b *mat.Dense, dt float64) (ad, bd *mat.Dense) {
	n, _ := a.Dims()
	_, m := b.Dims()
	if hd, gammas, ok := stiffModalHold(a, b, dt, timeHoldLeaf, true); ok {
		if m == 0 {
			return hd, newDense(n, 0)
		}
		return hd, gammas[0]
	}
	if m == 0 {
		return expmScaled(a, dt), newDense(n, 0)
	}
	return zohAugmentedMode(a, b, dt, false)
}

// Each edge integrates over a fraction of dt. Along a length-k chain
// the Taylor coefficient has a 1/k! factor. A fast decay at rate r
// can shorten the effective interval further, to order 1/r.
func timePathStep(a *mat.Dense, dt float64) int {
	r := a.RawMatrix()
	step := math.Ilogb(dt) - int(math.Ceil(math.Log2(float64(r.Rows))))
	for i := range r.Rows {
		if v := r.Data[i*r.Stride+i]; v < 0 {
			step = min(step, -1-math.Ilogb(-v))
		}
	}
	return step
}

// A split can remove the large entries of A while leaving B large.
// Normalize B again on that block so it cannot bury the slow modes.
func timeHoldLeaf(a, b *mat.Dense, dt float64, fast bool) (*mat.Dense, []*mat.Dense, bool) {
	if fast || a.RawMatrix().Rows == 1 {
		return zohHoldLeaf(a, b, dt, fast)
	}
	if beta := timeHoldInputScale(a, b, dt); beta > 0 {
		if down, ok := ldexpDenseExact(b, -beta); ok {
			var shifts []int
			if b.RawMatrix().Cols > 1 && timeHoldPathUnderflow(a, b, dt, beta) {
				shifts = timeHoldColumnShifts(down, dt)
			}
			ad, g, ok := zohHoldLeaf(a, down, dt, false)
			if ok && allFiniteDense(ad) && allFiniteDense(g[0]) && restoreTimeHoldColumns(g[0], beta, shifts) {
				return ad, g, true
			}
		}
	}
	return zohHoldLeaf(a, b, dt, false)
}

// A large, possibly unused input can push a different column below
// the subnormal floor inside the exponential. Lift each weak column
// to at most unit one-norm after multiplication by dt.
func timeHoldColumnShifts(b *mat.Dense, dt float64) []int {
	r := b.RawMatrix()
	shifts := make([]int, r.Cols)
	for j := range r.Cols {
		var norm float64
		for i := range r.Rows {
			norm += math.Abs(r.Data[i*r.Stride+j])
		}
		if norm == 0 {
			continue
		}
		shift := -2 - math.Ilogb(norm) - math.Ilogb(dt)
		if shift <= 0 {
			continue
		}
		shifts[j] = shift
		for i := range r.Rows {
			k := i*r.Stride + j
			r.Data[k] = math.Ldexp(r.Data[k], shift)
		}
	}
	return shifts
}

func restoreTimeHoldColumns(g *mat.Dense, beta int, shifts []int) bool {
	if shifts == nil {
		return ldexpInPlace(g, beta)
	}
	n, _ := g.Dims()
	for j, shift := range shifts {
		if !ldexpInPlace(g.Slice(0, n, j, j+1).(*mat.Dense), beta-shift) {
			return false
		}
	}
	return true
}

// timeHoldInputScale is β where ‖b·dt‖₁ is 2^β or more times max(‖a·dt‖₁, 1)
// with β ≥ timeHoldScaleMin, the norm by which one exponential of
// [a b; 0 0]·dt picks its squarings: there b would square the exponential
// far past what a needs, and e^{a·dt} ≈ I + a·dt loses a·dt to the
// rounding of I. β is capped so that b·2^-β keeps every entry normal; 0
// elsewhere.
func timeHoldInputScale(a, b *mat.Dense, dt float64) int {
	if b.IsEmpty() || a.IsEmpty() {
		return 0
	}
	nb := mat.Norm(b, 1) * dt
	if !(nb > 1) || math.IsInf(nb, 0) {
		return 0
	}
	na := mat.Norm(a, 1) * dt
	if !(na*qzLargeRatio < 1) {
		return 0
	}
	beta := math.Ilogb(nb) - math.Ilogb(math.Max(na, 1))
	if beta < timeHoldScaleMin {
		return 0
	}
	small := math.Inf(1)
	raw := b.RawMatrix()
	for i := range raw.Rows {
		for _, v := range raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols] {
			if v != 0 {
				small = math.Min(small, math.Abs(v))
			}
		}
	}
	return max(0, min(beta, math.Ilogb(small)+1022))
}

// A normalized column of B can stay normal and still vanish when
// multiplied by a weak coupling on the way through the exponential.
func timeHoldPathUnderflow(a, b *mat.Dense, dt float64, beta int) bool {
	ar, br := a.RawMatrix(), b.RawMatrix()
	step := timePathStep(a, dt)
	path := 0
	for i := range ar.Rows {
		for j, v := range ar.Data[i*ar.Stride:][:ar.Cols] {
			if i != j && v != 0 {
				path = min(path, math.Ilogb(math.Abs(v))+step)
			}
		}
	}
	for i := range br.Rows {
		for _, v := range br.Data[i*br.Stride:][:br.Cols] {
			if v != 0 && math.Ilogb(math.Abs(v))+step-beta+(ar.Rows-1)*path < -1022 {
				return true
			}
		}
	}
	return false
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

// scaleBack is scaleRowsCols of a computed result times 2^extra, where an
// entry that leaves the normal range only below it may round; ok is false
// on overflow.
func scaleBack(m *mat.Dense, s []int, cols bool, extra int) (*mat.Dense, bool) {
	r, c := m.Dims()
	out := mat.NewDense(r, c, nil)
	src, dst := m.RawMatrix(), out.RawMatrix()
	for i := range r {
		for j := range c {
			e := s[i] + extra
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
// continuous sys: timeHold where it applies, else c2dUnguarded.
func (sys *System) timeZOH(dt float64, folded bool) (*System, error) {
	if ad, bd, ok := sys.timeHold(dt, folded); ok {
		out := &System{A: ad, B: bd, C: denseCopy(sys.C), D: denseCopy(sys.D), Dt: dt}
		propagateNames(out, sys)
		return out, nil
	}
	return sys.c2dUnguarded(dt, C2DOptions{})
}

// impulseZOH is discretizeZOH of an Impulse part; own marks the caller's
// explicit model itself, which takes timeHold where that applies.
func (sys *System) impulseZOH(dt float64, own, folded bool) (*System, error) {
	if !own {
		return sys.discretizeZOHHold(dt, false, false)
	}
	if ad, bd, ok := sys.timeHold(dt, folded); ok {
		out := &System{A: ad, B: bd, C: denseCopy(sys.C), D: denseCopy(sys.D), Dt: dt}
		propagateNames(out, sys)
		return out, nil
	}
	return sys.discretizeZOHHold(dt, false, false)
}

// timeHold is the ZOH hold of a delay-free continuous explicit sys at dt
// with input scaling before and inside stiff splits. An unsplit stiff hold uses
// the balanced stiffTimeForm.
func (sys *System) timeHold(dt float64, folded bool) (ad, bd *mat.Dense, ok bool) {
	n, m, _ := sys.Dims()
	if n < 2 || m == 0 || !sys.IsContinuous() || sys.IsDescriptor() || sys.HasDelay() || !(dt > 0) || !isFinite(dt) {
		return nil, nil, false
	}
	if !(mat.Norm(sys.A, 1)*dt*qzLargeRatio >= 1) {
		// Folding E can introduce a new scale. For explicit inputs the
		// outer run already normalizes B and needs the original hold
		// as a fallback when the scaled response overflows.
		if !folded {
			return nil, nil, false
		}
		beta := timeHoldInputScale(sys.A, sys.B, dt)
		if beta == 0 || timeHoldPathUnderflow(sys.A, sys.B, dt, beta) {
			return nil, nil, false
		}
		a, g, ok := timeHoldLeaf(sys.A, sys.B, dt, false)
		if !ok {
			return nil, nil, false
		}
		return a, g[0], true
	}
	if !allFiniteDense(sys.A) || !allFiniteDense(sys.B) {
		return nil, nil, false
	}
	// A hold that still needs global scaling belongs to the stored
	// fallback. Rescaling its leaves can overflow the only finite estimate.
	if _, _, stored := timeScale(sys, nil, true); !stored {
		if a, g, ok := stiffModalHold(sys.A, sys.B, dt, timeHoldLeaf, true); ok {
			return a, g[0], true
		}
	}
	if !stiffTimeRouted(sys, dt) {
		return nil, nil, false
	}
	f, ok := newStiffTimeForm(sys.A, dt)
	if !ok {
		return nil, nil, false
	}
	return f.hold(sys.B, dt)
}

// stiffTimeExp is e^{a·dt} in the stiffTimeForm of a stiffTimeHold a;
// ok is false otherwise.
func stiffTimeExp(a *mat.Dense, dt float64) (*mat.Dense, bool) {
	if !(dt > 0) || !isFinite(dt) || !stiffTimeHold(a, dt) || !allFiniteDense(a) {
		return nil, false
	}
	f, ok := newStiffTimeForm(a, dt)
	if !ok {
		return nil, false
	}
	n, _ := a.Dims()
	ad, _, ok := f.hold(newDense(n, 0), dt)
	return ad, ok
}

// stiffTimeRouted reports a time response of sys on a grid of step dt
// that meets a stiffTimeHold A not split by stiffModalHold: an explicit
// continuous sys without internal delays.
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

// A large off-diagonal entry can drive the squaring count even if
// no eigenvalue is stiff. Check the response in balanced coordinates
// whenever the normwise rounding bound can exceed a quarter of the line.
func checkTriangularHold(sys *System, x0 *mat.VecDense, tf float64, resp *TimeResponse, run timeRun, holdInput bool) error {
	if sys == nil || sys.A == nil || !sys.IsContinuous() || sys.IsDescriptor() || sys.LFT != nil {
		return nil
	}
	dt := resp.T[1] - resp.T[0]
	n, m, _ := sys.Dims()
	if n < 2 || !(dt > 0) || !isFinite(dt) || !allFiniteDense(sys.A) {
		return nil
	}
	size := mat.Norm(sys.A, 1) * dt
	if !(size*qzLargeRatio >= 1) || !upperQuasiTriangular(sys.A) {
		return nil
	}
	if spectrallyStiff(sys.A, dt) {
		_, split := stiffExp(sys.A, dt)
		if split && holdInput && m > 0 && allFiniteDense(sys.B) {
			// The delayed hold cannot scale its input. Even without delay,
			// keeping a tiny entry normal can leave too many squarings.
			delayed := sys.HasDelay()
			unresolved := false
			lost := false
			leaf := func(a, b *mat.Dense, dt float64, fast bool) (*mat.Dense, []*mat.Dense, bool) {
				if !fast && a.RawMatrix().Rows > 1 {
					beta := 0
					if !delayed {
						beta = timeHoldInputScale(a, b, dt)
					}
					if beta > 0 && timeHoldPathUnderflow(a, b, dt, beta) {
						lost = true
						return nil, nil, false
					}
					nb := math.Ldexp(mat.Norm(b, 1)*dt, -beta)
					if nb >= math.Ldexp(math.Max(1, mat.Norm(a, 1)*dt), timeHoldScaleMin) {
						unresolved = true
						return nil, nil, false
					}
				}
				if delayed {
					return zohHoldLeaf(a, b, dt, fast)
				}
				return timeHoldLeaf(a, b, dt, fast)
			}
			_, _, split = stiffModalHold(sys.A, sys.B, dt, leaf, true)
			if lost {
				return fmt.Errorf("input scaling can underflow a path through the slow block")
			}
			if unresolved {
				return fmt.Errorf("large input dominates a slow block of the hold")
			}
		}
		if !split {
			return fmt.Errorf("Schur-shaped A not split into mode clusters")
		}
	}
	if 4*float64(n+5)*eps()*size > 0.25e-7 {
		return stiffScaleCheck(sys, x0, tf, resp, run)
	}
	return nil
}

func checkedStiffTimeForm(sys *System, dt, span float64) (stiffTimeForm, error) {
	f, ok := newStiffTimeForm(sys.A, dt)
	if !ok {
		return f, fmt.Errorf("balanced Schur form unavailable")
	}
	return f, f.verdict(dt, span)
}

// stiffChecked wraps run, a time response of the stored sys, with the
// verdict on a response that run returns with a nil error. A triangular
// hold must pass checkTriangularHold. A stiffTimeRouted one must have
// its stiffTimeForm certified (stiffTimeForm.verdict) over the grid of the
// response, and a forced response of one with I/O delays, whose ZOH model
// stays one exponential, is refused. So is one whose output peak is so far
// in the subnormal range that (n+5) subnormal ulps, the rounding of its
// products there, exceed a quarter of the line 1e-7 of that peak; no
// float64 response represents it that closely. A computed peak of 0 is
// refused too, since the output may have underflowed whole, unless the
// output is exactly zero: C = 0 or zeroDrive (no input through B and a
// zero x0). A refused response comes with ErrAccuracyUnverified.
func stiffChecked(op string, forced bool, zeroDrive func(sys *System, x0 *mat.VecDense) bool, run timeRun) timeRun {
	return func(sys *System, x0 *mat.VecDense, tFinal float64) (*TimeResponse, error) {
		resp, err := run(sys, x0, tFinal)
		if err != nil || resp == nil || resp.Y == nil || len(resp.T) < 2 {
			return resp, err
		}
		dt := resp.T[1] - resp.T[0]
		if err := checkTriangularHold(sys, x0, tFinal, resp, run, forced || op == "Impulse" && !sys.HasDelay()); err != nil {
			return resp, fmt.Errorf("%s: stiff A: %v: %w", op, err, ErrAccuracyUnverified)
		}
		if !stiffTimeRouted(sys, dt) {
			return resp, nil
		}
		if forced && sys.HasDelay() {
			return resp, fmt.Errorf("%s: stiff A with I/O delays: the ZOH model is one exponential: %w", op, ErrAccuracyUnverified)
		}
		f, verr := checkedStiffTimeForm(sys, dt, resp.T[len(resp.T)-1]-resp.T[0])
		if verr != nil {
			return resp, fmt.Errorf("%s: stiff A: %v: %w", op, verr, ErrAccuracyUnverified)
		}
		if f.z != nil && !schurMixesModes(f.t, f.z) {
			if err := stiffScaleCheck(sys, x0, tFinal, resp, run); err != nil {
				return resp, fmt.Errorf("%s: stiff A: %v: %w", op, err, ErrAccuracyUnverified)
			}
		}
		n, _, _ := sys.Dims()
		if peak := maxAbsDense(resp.Y); subnormalPeak(peak, n) && !(peak == 0 && (allZeroDense(sys.C) || zeroDrive(sys, x0))) {
			return resp, fmt.Errorf("%s: stiff A: output peak %.3g is subnormal, held only to %d subnormal ulps: %w", op, peak, n+5, ErrAccuracyUnverified)
		}
		return resp, nil
	}
}

// zeroInputDrive reports whether Step and Impulse, driven through B alone,
// keep an exactly zero state.
func zeroInputDrive(sys *System, _ *mat.VecDense) bool { return allZeroDense(sys.B) }

// freeZeroDrive reports whether Initial keeps an exactly zero state.
func freeZeroDrive(_ *System, x0 *mat.VecDense) bool { return x0 == nil || allZeroVec(x0) }

// stiffScaleCheck repeats a triangular or non-mixing hold in coordinates that
// balance B and C when a state scaling can amplify one ulp beyond a quarter
// of the response tolerance. Balancing A alone can miss a one-way coupling.
func stiffScaleCheck(sys *System, x0 *mat.VecDense, tf float64, resp *TimeResponse, run timeRun) error {
	n, m, p := sys.Dims()
	br := newRealizationCopy(sys, n, m, p)
	t := make([]float64, n)
	for i := range t {
		t[i] = 1
	}
	br.balance(t)
	// Large B and C can balance the very coupling that spoils the
	// exponential. A second hold must resolve the slow modes.
	dt := resp.T[1] - resp.T[0]
	if upperQuasiTriangular(sys.A) && !spectrallyStiff(sys.A, dt) {
		size := mat.Norm(mat.NewDense(n, n, br.a), 1) * dt
		if !(4*float64(n+5)*eps()*size <= 0.25e-7) {
			return fmt.Errorf("large coupling remains after balancing the hold")
		}
	}
	s := make([]int, n)
	lo, hi := math.MaxInt, math.MinInt
	for i, v := range t {
		if !(v > 0) || !isFinite(v) {
			return fmt.Errorf("state scaling outside float64 range")
		}
		s[i] = math.Ilogb(v)
		lo, hi = min(lo, s[i]), max(hi, s[i])
	}
	if math.Ldexp(eps(), hi-lo) <= 0.25e-7 {
		return nil
	}
	g := gradedForm{sys: sys, x0: x0, s: s}
	return g.reproduced(resp, sys, x0, tf, run)
}
