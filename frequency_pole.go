package controlsys

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/big"
	"math/cmplx"
	"slices"
	"sync/atomic"

	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/mat"
)

// poleResponse is the response entry at one of its poles. Like MATLAB's 1/0
// it is real +Inf; multiplying by a unit-modulus delay factor keeps
// cmplx.IsInf true.
var poleResponse = complex(math.Inf(1), 0)

const (
	poleStepFraction = 1e-5
	// poleResidueTol and poleResidueFloor are the tuned residue test of
	// legacyPoleLimit, outside certifiedPoleLimit's scope.
	poleResidueTol   = 1e-6
	poleResidueFloor = 1e-10
	poleRelativeTol  = 1e-3
	poleClusterTol   = 1e-6
	// poleClusterSpread allows for the conditioning of a multiple pole's
	// eigenvectors in its eps^{1/k} spread.
	poleClusterSpread = 10
)

// evalWithPoleLimit sets dst to eval(pt), or where eval fails to the
// response there: at a numerical pole of the realization its pole limit
// (see poleLimitInto), and off every pole the double-double response of the
// delay-free realization (ddResponseInto). A computed pole p is near pt
// when it lies within poleRelativeTol of s relative to max(|s|, |p|) and
// within the pole limit's step poleStepFraction·rho of s, where its samples
// see p at s; farther out, as beside a lightly damped pair, they straddle p
// and misread the finite response as a pole. At DC (s = 0, or z = 1 for a
// discrete model) a near pole is a pole at pt, and for s = 0 so is one
// within poleClusterTol of the spectral scale, the radius poleSpacing takes
// as s itself: a computed integrator is of order eps·‖A‖ and a k-fold one
// spreads by eps^{1/k}. Elsewhere a computed pole locates the realization's
// own pole only to about eps over its separation from the next pole, which
// beside a lightly damped pair exceeds the step, so the double-double
// response decides: pt is a pole where that is singular too or its
// simple-pole fit (ddAtPole) puts the pole within working precision of s.
// Next to a pole cluster at the origin the double solve fails at |s| of the
// cluster's size, where no pole is near s and the response is large but
// finite. The pole limit's samples fail there too;
// each failed sample is solved in double-double, and where that is singular
// as well the step is taken past the cluster at s (poleSpacing's wide).
// An internal-delay model off a near pole takes the LFT of its delay-free
// plant solved in double-double (ddLFTSampler), as beside a pole far above
// the others, where the double solve sees the rest of the pencil as
// singular; where that fails it takes the pole limit, each failed sample
// solved the same way.
// A non-finite realization or NaN point (errNonFinitePencil) fails at once,
// as does an unverified state underflow (errStateUnderflow), of the solve
// or of the double-double response. Where the double-double response puts
// a pole at pt but the pole limit is finite in every entry, the point
// fails (errPoleUnresolved).
func evalWithPoleLimit(eval func(frequencyPoint, []complex128) error, sys *System, pt frequencyPoint, dst []complex128) error {
	return evalWithPoleLimitGated(eval, sys, pt, dst, ddGate{})
}

// ddGate restricts the double-double fallback of evalWithPoleLimitGated off
// a pole. With limit set the pole limit applies there too, for a caller
// tuned to it: the rational margin search takes near-roots of an
// asymptotically real L next to an origin cluster for crossings once that
// region evaluates; off a resonance (poleGeometry.offDC) a delay-free
// model's pole there stands only where verifyOffDCPole places it at pt,
// and the point fails otherwise. Otherwise, where allow(w) reports false, eval's error is
// returned; a nil allow allows the fallback. With allow set, or snap set
// beside a pole that is not off DC (poleGeometry.offDC), a near computed
// pole is a pole at pt as at DC, without the double-double check; the
// margin search keeps the pole limit's +Inf there, beside an integrator or
// a cluster at z = 1. Beside a resonance snap takes the double-double
// response as ungated: there the step poleStepFraction·rho is a fraction
// of the distance to the next pole past the cluster tolerance, and beside
// a pair 1e-6 ± j of a realization with ‖A‖ ~ 1e7 it spans 1.4e-5, over ten
// times the pair's distance to the axis (GAHTRN). allow and limit also
// keep the pole limit's samples in double, so its errors stand for the
// caller; for an internal-delay model so does snap, and only the zero gate
// solves failed samples in double-double.
type ddGate struct {
	limit bool
	snap  bool
	allow func(float64) bool
	w     float64
	// atPole, when set, records that the double-double response resolved
	// pt and ddAtPole put a pole there, for a caller that would repeat
	// that check.
	atPole *bool
	// disk, when set, is the dc rounding disk of sys (dcRoundingDisk):
	// beside a pole that is not off DC, snap keeps the pole limit only
	// inside it and takes the double-double response outside (A2OX65).
	disk *dcDiskCache
	// limited, when set, records that the response came from the pole
	// limit (or snap) rather than a solve.
	limited *bool
}

// errPoleUnresolved rejects a point the double-double response resolved
// and ddAtPole placed at a pole whose pole limit is nonetheless finite in
// every entry (DZSEVY).
var errPoleUnresolved = fmt.Errorf("pole limit finite at a double-double pole: %w", ErrSingularTransform)

// evalWithPoleLimitGated is evalWithPoleLimit with the fallback off a pole
// restricted by gate.
func evalWithPoleLimitGated(eval func(frequencyPoint, []complex128) error, sys *System, pt frequencyPoint, dst []complex128, gate ddGate) error {
	err := eval(pt, dst)
	if err == nil || errors.Is(err, errNonFinitePencil) || errors.Is(err, errStateUnderflow) {
		return err
	}
	s := pt.value()
	sp, perr := poleSpacing(sys, s)
	if perr != nil {
		return perr
	}
	rho, wide := sp.rho, sp.wide
	delayFree := sys.internalDelayCount() == 0
	dc := s == 0 || !sys.IsContinuous() && s == 1
	ddPole := false
	outsideDisk := gate.disk != nil && gate.disk.outside(sys, s)
	if !gate.limit && delayFree && (!sp.near || gate.allow == nil && (!gate.snap || sp.offDC || outsideDisk) && !dc) {
		if gate.allow != nil && !gate.allow(gate.w) {
			return err
		}
		ddErr := errDDSingular
		if !errors.Is(err, errStallUnresolved) {
			ddErr = ddResponseResolved(sys, pt, dst)
		}
		if errors.Is(ddErr, errStateUnderflow) {
			return ddErr
		}
		if ddErr == nil {
			if !sp.near || !ddAtPole(sys, s, sp, dst) {
				return nil
			}
			ddPole = true
			if gate.atPole != nil {
				*gate.atPole = true
			}
		}
	}
	// The double-double response resolved pt and placed a pole there, so a
	// pole limit finite in every entry contradicts it: neither that
	// extrapolation from samples ρ away nor the response at pt is verified.
	setLimited := func(v bool) {
		if gate.limited != nil {
			*gate.limited = v
		}
	}
	exactHit := false
	pl := func(ev func(frequencyPoint, []complex128) error, r float64) error {
		lerr := poleLimitInto(ev, sys, pt, r, dst, err)
		if lerr == errExactOffDC {
			exactHit = true
			return nil
		}
		return lerr
	}
	limit := func(lerr error) error {
		setLimited(true)
		if exactHit {
			return lerr
		}
		if lerr == nil && ddPole && finiteResponse(dst) == nil {
			return errPoleUnresolved
		}
		return lerr
	}
	if !delayFree && !gate.limit && !gate.snap && gate.allow == nil {
		dd := newDDLFTSampler(sys)
		if !sp.near && dd.responseInto(pt, dst) {
			return nil
		}
		sample := func(pt frequencyPoint, dst []complex128) error {
			if err := eval(pt, dst); err == nil || !dd.responseInto(pt, dst) {
				return err
			}
			return nil
		}
		setLimited(true)
		return poleLimitInto(sample, sys, pt, rho, dst, err)
	}
	if !delayFree || gate.limit || gate.allow != nil {
		lerr := limit(pl(eval, rho))
		if lerr == nil && !exactHit && gate.limit && delayFree && sp.offDC && finiteResponse(dst) != nil {
			return verifyOffDCPole(sys, pt, sp, err)
		}
		return lerr
	}
	if s == 0 && sys.IsContinuous() && !gate.snap && !newDescriptorPolicy(sys).isDescriptor() {
		if done, oerr := originResponseInto(sys, sp, dst); done {
			return oerr
		}
	}
	sample := func(pt frequencyPoint, dst []complex128) error {
		if err := eval(pt, dst); err == nil || errors.Is(err, errStallUnresolved) || !ddResponseInto(sys, pt, dst) {
			return err
		}
		return nil
	}
	if lerr := pl(sample, rho); lerr == nil || wide <= rho {
		return limit(lerr)
	}
	return limit(pl(sample, wide))
}

// originResponseInto sets dst to the response at s = 0 of the continuous
// explicit sys, n ≤ exactDetMaxOrder, whose double solve failed there,
// when no pole lies within its own rounding disk around s = 0: the pole
// limit's snap to an integrator then has no rounding of A to rest on, and
// its samples, past a slow pole far below ‖A‖, miss the response. No
// cluster of the computed poles may reach s = 0 (originPoleCluster), and
// as the computed poles err by the eigensolver's normwise backward error,
// far beyond their componentwise disks, det(sI − A) must also have no
// exact root in |s| ≤ c, c the largest first-order bound
// ε·|y|ᵀ|A||x|/|yᴴx| on a pole's move (c as poleSpacing formed it where it
// did). That Rouché test runs in double-double (originDiskRootBound), and
// in exact arithmetic (originDiskRootFree) only where that does not decide
// it. The order affects only the cost: the double-double Rouché test runs
// first where poleSpacing formed c and no computed pole lies within the
// single-pole scale of the cluster test (poleGeometry.originInside), the
// cluster test first otherwise. A computed pole exactly at 0 keeps the snap at
// once. The response
// is then −CA⁻¹B + D as DCGain certifies it: solveDCRegular, else the
// exact solve of the float model. done is false, leaving dst unchanged,
// where those tests fail or A is exactly singular.
func originResponseInto(sys *System, sp poleGeometry, dst []complex128) (done bool, err error) {
	n, _, _ := sys.Dims()
	if n > exactDetMaxOrder || sp.originZero {
		return false, nil
	}
	cluster := func() bool {
		reached, ok := originPoleReached(sys.A, n)
		return ok && !reached
	}
	rouche := func() bool {
		move := sp.originMove
		if !(move > 0) {
			pe, ok := newLegacyPoleEigen(sys.A)
			if !ok {
				return false
			}
			for k := range pe.poles {
				move = max(move, pe.movement(sys.A, k))
			}
		}
		free, decided := originDiskRootBound(sys.A, move)
		return free || !decided && originDiskRootFree(sys.A, move)
	}
	if sp.originMove > 0 && !sp.originInside {
		if !(rouche() && cluster()) {
			return false, nil
		}
	} else if !(cluster() && rouche()) {
		return false, nil
	}
	g := solveDCRegular(nil, sys.A, sys.B, sys.C, sys.D, 0, false)
	if g.solveErr != nil || g.overflow || !g.certified {
		strict, overflow, ok := exactDCGainAtNonsingular(nil, sys.A, sys.B, sys.C, sys.D, 0)
		if !ok {
			return false, nil
		}
		if overflow {
			return true, fmt.Errorf("response at s = 0 overflows float64: %w", ErrOverflow)
		}
		g.g = strict
	}
	raw := g.g.RawMatrix()
	for i := range raw.Rows {
		for j, v := range raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols] {
			dst[i*raw.Cols+j] = complex(v, 0)
		}
	}
	return true, nil
}

// originDiskRootBound decides originDiskRootFree in double-double where
// it can: decided is false where it cannot, and free is then false. The
// constant term of det(sI − A) is the determinant, far below the terms it
// sums for a pole near s = 0 against ‖A‖, so a double recursion cannot
// resolve it. The coefficients cᵢ of det(sI − Â), Â = 2^−p·A scaled
// exactly to max|âᵢⱼ| < 1 (unscaled where that would leave the normal
// range; where that or the bounds' range below fails, the test is retried
// on D⁻¹AD, and runs on it at once where a product of n entries of Â may
// already fall below 2⁻⁹⁰⁰, D the exact power-of-two balancing of
// pow2Balance), come from Berkowitz's recursion in double-double (dd.add, the
// accurate sum of Joldes, Muller and Popescu, Alg. 6, relative error
// ≤ 3u²/(1 − 4u); dd.mul, their Alg. 10, ≤ 7u²; u = 2⁻⁵³), each with a
// running bound eᵢ on its error: a product x̂ŷ adds |x̂|e_y + |ŷ|e_x +
// e_x·e_y and each operation its own error, taken as 16u² of the computed
// result's modulus bound |hi|(1 + 2u). Those bounds hold away from
// underflow and overflow, so any intermediate magnitude outside
// [2⁻⁹⁰⁰, 2⁹⁰⁰] leaves the test undecided; 4·2⁻¹⁰⁷⁴ per term covers
// underflow of the bound's own products. A bound summed over k terms is
// computed in at most 14k + 2 double roundings of nonnegative terms and is
// scaled by 1 + (20k + 20)u. With
// aᵢ = |ĉ_{n−i}|(1 + 2u) + e_{n−i} and R = 2^−p·r < 1, the Horner sum
// S = Σ aᵢRⁱ, at most 6n + 6 roundings deep, is bounded above by
// fl(S)(1 + (6n + 12)u) + (2n + 2)·2⁻¹⁰⁷⁴, and the same sum of
// max(|ĉ|(1 − 2u) − e, 0) below by fl(S)(1 − (6n + 12)u) −
// (2n + 2)·2⁻¹⁰⁷⁴. The disk is root-free where the lower bound on |c₀|
// exceeds the upper one on S, and holds a root where the upper bound on
// |c₀| is at most the lower one on S, which implies the outward-rounded
// test of originDiskRootFree reaches the same answer; elsewhere, or where
// R ≥ 1, it is undecided.
func originDiskRootBound(A *mat.Dense, r float64) (free, decided bool) {
	raw := A.RawMatrix()
	n := raw.Rows
	if n == 0 || !(r >= 0) {
		return false, false
	}
	orig := func() []float64 {
		a := make([]float64, n*n)
		for i := range n {
			copy(a[i*n:(i+1)*n], raw.Data[i*raw.Stride:i*raw.Stride+n])
		}
		return a
	}
	hi, lo := math.MinInt, math.MaxInt
	for i := range n {
		for _, v := range raw.Data[i*raw.Stride : i*raw.Stride+n] {
			if v != 0 {
				_, e := math.Frexp(v)
				hi, lo = max(hi, e), min(lo, e)
			}
		}
	}
	if (lo-hi-1)*n >= -900 {
		free, decided, wide := originDiskRootBoundOf(orig(), n, r)
		if decided || !wide {
			return free, decided
		}
	}
	bal := orig()
	pow2Balance(bal, n)
	free, decided, _ = originDiskRootBoundOf(bal, n, r)
	return free, decided
}

// pow2Balance balances the n×n row-major a in place by Osborne's
// iteration with power-of-two factors: D⁻¹AD for d_i = 2^k, k half the
// exponent difference of the off-diagonal row and column sums of i, taken
// only where it lowers their total and every scaled entry stays normal, so
// that each step is exact. The total strictly decreases over a finite set
// of factors, so the iteration ends.
func pow2Balance(a []float64, n int) {
	normal := func(v float64) bool { return v == 0 || math.Abs(v) >= 0x1p-1022 && !math.IsInf(v, 0) }
	for changed := true; changed; {
		changed = false
		for i := range n {
			var c, r float64
			for j := range n {
				if j != i {
					c += math.Abs(a[j*n+i])
					r += math.Abs(a[i*n+j])
				}
			}
			if c == 0 || r == 0 {
				continue
			}
			_, ec := math.Frexp(c)
			_, er := math.Frexp(r)
			k := (er - ec) / 2
			if k == 0 || !(math.Ldexp(c, k)+math.Ldexp(r, -k) < c+r) {
				continue
			}
			ok := true
			for j := range n {
				if j != i {
					ok = ok && normal(math.Ldexp(a[j*n+i], k)) && normal(math.Ldexp(a[i*n+j], -k))
				}
			}
			if !ok {
				continue
			}
			for j := range n {
				if j != i {
					a[j*n+i] = math.Ldexp(a[j*n+i], k)
					a[i*n+j] = math.Ldexp(a[i*n+j], -k)
				}
			}
			changed = true
		}
	}
}

// originDiskRootBoundOf is originDiskRootBound on the n×n row-major a;
// wide reports a range the scaling or the double-double bounds could not
// cover.
func originDiskRootBoundOf(a []float64, n int, r float64) (free, decided, wide bool) {
	const u, eta, opErr = 0x1p-53, 0x1p-1074, 16 * 0x1p-106
	raw := blas64.General{Rows: n, Cols: n, Stride: n, Data: a}
	hi, lo := math.MinInt, math.MaxInt
	for i := range n {
		for _, v := range raw.Data[i*raw.Stride : i*raw.Stride+n] {
			if v != 0 {
				_, e := math.Frexp(v)
				hi, lo = max(hi, e), min(lo, e)
			}
		}
	}
	if hi == math.MinInt {
		return false, false, false
	}
	p := hi
	if lo-p < -1021 {
		p, wide = 0, true
	}
	m := make([]float64, n*n)
	for i := range n {
		for j, v := range raw.Data[i*raw.Stride : i*raw.Stride+n] {
			m[i*n+j] = math.Ldexp(v, -p)
		}
	}
	R := math.Ldexp(r, -p)
	if !(R < 1) {
		return false, false, wide
	}
	type dde struct {
		v dd
		e float64
	}
	inRange := true
	mag := func(x dd) float64 {
		a := math.Abs(x.hi)
		if a != 0 && !(a >= 0x1p-900 && a <= 0x1p900) {
			inRange = false
		}
		return a * (1 + 2*u)
	}
	inflate := func(e float64, k int) float64 { return e * (1 + float64(20*k+20)*u) }
	dot := func(a []float64, x []dde) dde {
		var s dd
		var es float64
		for j, xj := range x {
			aj := a[j]
			pr := xj.v.mul(dd{aj, 0})
			es += math.Abs(aj)*xj.e + opErr*mag(pr) + 4*eta
			s = s.add(pr)
			es += opErr * mag(s)
		}
		return dde{s, inflate(es, len(x))}
	}
	c := []dde{{dd{1, 0}, 0}, {dd{-m[0], 0}, 0}}
	for r := 1; r < n; r++ {
		col := make([]dde, r+2)
		col[0], col[1] = dde{dd{1, 0}, 0}, dde{dd{-m[r*n+r], 0}, 0}
		v := make([]dde, r)
		for i := range v {
			v[i] = dde{dd{m[i*n+r], 0}, 0}
		}
		w := make([]dde, r)
		for k := range r {
			sk := dot(m[r*n:r*n+r], v)
			col[k+2] = dde{sk.v.neg(), sk.e}
			if k == r-1 {
				break
			}
			for i := range r {
				w[i] = dot(m[i*n:i*n+r], v)
			}
			v, w = w, v
		}
		next := make([]dde, r+2)
		for i := range next {
			var s dd
			var es float64
			terms := 0
			for j := max(0, i-r-1); j <= min(i, r); j++ {
				x, y := col[i-j], c[j]
				pr := x.v.mul(y.v)
				es += mag(x.v)*y.e + mag(y.v)*x.e + x.e*y.e + opErr*mag(pr) + 4*eta
				s = s.add(pr)
				es += opErr * mag(s)
				terms++
			}
			next[i] = dde{s, inflate(es, terms)}
		}
		c = next
	}
	if !inRange {
		return false, false, true
	}
	for _, x := range c {
		if math.IsInf(x.v.hi, 0) || math.IsNaN(x.v.hi) || math.IsNaN(x.v.lo) || math.IsInf(x.e, 0) || math.IsNaN(x.e) {
			return false, false, wide
		}
	}
	var sUp, sLo float64
	for i := range n {
		a := math.Abs(c[i].v.hi)
		sUp = a*(1+2*u) + c[i].e + R*sUp
		sLo = max(a*(1-2*u)-c[i].e, 0) + R*sLo
	}
	slack := float64(6*n+12) * u
	sUp = R*sUp*(1+slack) + float64(2*n+2)*eta
	sLo = R*sLo*(1-slack) - float64(2*n+2)*eta
	a0 := math.Abs(c[n].v.hi)
	c0Lo := max(a0*(1-2*u)-c[n].e, 0) * (1 - 4*u)
	c0Up := (a0*(1+2*u) + c[n].e) * (1 + 4*u)
	if math.IsInf(sUp, 0) || math.IsNaN(sUp) || math.IsInf(c0Up, 0) {
		return false, false, wide
	}
	switch {
	case c0Lo > sUp:
		return true, true, wide
	case c0Up <= sLo:
		return false, true, wide
	}
	return false, false, wide
}

// originDiskRootFree reports whether det(sI − A), in exact arithmetic, has
// no root in |s| ≤ r, by Rouché's theorem: its constant term exceeds the
// sum of the other terms' moduli on |s| = r, bounded above. A is scaled
// exactly to integers by 2^k, which scales the roots and r by 2^k too.
func originDiskRootFree(A *mat.Dense, r float64) bool {
	if !(r < math.Inf(1)) {
		return false
	}
	raw := A.RawMatrix()
	n := raw.Rows
	e0 := math.MaxInt
	for i := range n {
		for _, v := range raw.Data[i*raw.Stride : i*raw.Stride+n] {
			if v != 0 {
				_, e := math.Frexp(v)
				e0 = min(e0, e)
			}
		}
	}
	if e0 == math.MaxInt {
		return false
	}
	m := make([][]*big.Int, n)
	for i := range n {
		m[i] = make([]*big.Int, n)
		for j, v := range raw.Data[i*raw.Stride : i*raw.Stride+n] {
			f, e := math.Frexp(v)
			x := big.NewInt(int64(math.Ldexp(f, 53)))
			m[i][j] = x.Lsh(x, uint(e-e0))
		}
	}
	coef := intCharPoly(m)
	const prec = 256
	up := func() *big.Float { return new(big.Float).SetPrec(prec).SetMode(big.ToPositiveInf) }
	rr := up().SetFloat64(r)
	rr.SetMantExp(rr, 53-e0)
	sum, pow, t := up(), up().SetInt64(1), up()
	for i := n - 1; i >= 0; i-- {
		pow.Mul(pow, rr)
		t.SetInt(new(big.Int).Abs(coef[i]))
		sum.Add(sum, t.Mul(t, pow))
	}
	c0 := new(big.Float).SetPrec(prec).SetMode(big.ToNegativeInf).SetInt(new(big.Int).Abs(coef[n]))
	return c0.Cmp(sum) > 0
}

// errOffDCPoleUnverified rejects a pole limit off DC whose pole the
// double-double response does not place at pt (UG5V3W).
var errOffDCPoleUnverified = fmt.Errorf("pole limit off DC: pole not verified at ω: %w", ErrAccuracyUnverified)

// verifyOffDCPole checks the pole the limit gate's double samples put at
// pt off DC, where they straddle a resonance up to ten times nearer the
// axis than their step and fit a pole that is not there: it stands where
// the double-double response is singular at pt or ddAtPole puts the pole
// within working precision of s, as evalWithPoleLimitGated decides off a
// resonance ungated. Otherwise it fails with errOffDCPoleUnverified,
// wrapping singularErr, the double solve's failure there.
func verifyOffDCPole(sys *System, pt frequencyPoint, sp poleGeometry, singularErr error) error {
	if errors.Is(singularErr, errStallUnresolved) {
		return nil
	}
	_, m, p := sys.Dims()
	g := make([]complex128, p*m)
	ddErr := ddResponse(sys, pt, g)
	if errors.Is(ddErr, errStateUnderflow) {
		return ddErr
	}
	if ddErr != nil || ddAtPole(sys, pt.value(), sp, g) {
		return nil
	}
	return fmt.Errorf("%w (%w)", errOffDCPoleUnverified, singularErr)
}

// legacyResidueCount and certifiedResidueCount count the pole limits
// decided by the legacy residue test (legacyPoleLimit; tag legacy-residue,
// 7BNFBQ) and by certifiedPoleLimit, for the census.
var legacyResidueCount, certifiedResidueCount atomic.Int64

// poleLimitTau is the documented accuracy of a finite pole-limit entry,
// FreqResponse's "about 1e-12 relative accuracy (1e-9 at a repeated pole)"
// (frequency.go), which certifiedPoleLimit requires of its bound.
const (
	poleLimitTauSimple   = 1e-12
	poleLimitTauRepeated = 1e-9
)

// poleLimitInto sets dst to the response at s, a numerical pole of the
// realization at which eval fails. Within the rounding disk of DC (s = 0,
// or z = 1 discrete) of an explicit delay-free sys it is
// certifiedPoleLimit where that decides every entry; everywhere else, and
// where it leaves an entry undecided, it is legacyPoleLimit, counted in
// legacyResidueCount. When eval also fails
// off s the model is singular everywhere and singularErr is returned.
// poleStepFraction sets the step only; on the certified path it decides
// no value.
func poleLimitInto(eval func(frequencyPoint, []complex128) error, sys *System, pt frequencyPoint, rho float64, dst []complex128, singularErr error) error {
	s := pt.value()
	if done, err := certifiedPoleLimit(eval, sys, pt, rho, dst, singularErr); done {
		certifiedResidueCount.Add(1)
		return err
	}
	legacyResidueCount.Add(1)
	return legacyPoleLimit(eval, sys, s, rho, dst, singularErr)
}

// errPoleLimitDisk rejects a point inside the dc rounding disk, off DC,
// where pI + qA is exactly singular (A2OX65).
// errExactOffDC is certifiedPoleLimit's success with the stored model's
// exact response off DC (exactResponseAt): a solved value, which
// evalWithPoleLimitGated returns without the double-double demotion.
var errExactOffDC = errors.New("exact response off DC")

var errPoleLimitDisk = fmt.Errorf("pole limit inside the dc rounding disk: response not resolved: %w", ErrAccuracyUnverified)

// certifiedPoleLimit is the structured residue test (structuredResidue,
// A2OX65) of an explicit delay-free sys with an eigenvalue inside its own
// rounding disk of DC, at s within that disk (poleCluster.disk): DC itself
// or a point the data cannot tell from it. Five samples at s + kδ,
// δ = poleStepFraction·rho0 the scale of the residue at DC (growCluster),
// make each entry a pole (poleResponse) or finite (the quadratic
// extrapolation of its first three samples, within poleLimitTau of
// itself), in double or else on double-double samples. Where the core
// (eigenvalues samples cannot tell from DC) is nonempty and dc·I − A is
// exactly nonsingular, the response at DC is instead the stored model's
// exact one (exactDC), where DCGain certifies that value too (CORE-CONFLICT
// ruling). A point off DC inside the disk is no pole of the stored model:
// its response is the exact one there (exactResponseAt, Q1 ruling (c)),
// Inf only where that exact value overflows float64, and
// ErrAccuracyUnverified where pI + qA is exactly singular. Where
// DCGain instead keeps the rounded integrator's signed Inf (N4GQHT), the
// structured test stands, so the two agree. done is false, leaving dst unchanged, outside
// that scope (n > exactDetMaxOrder included) or where any entry stays
// undecided. A
// finite entry beside a pole inside its own rounding disk, n ≤
// exactDetMaxOrder, is checked against the stored model's response at DC
// (dcPoleLimitCheck).
func certifiedPoleLimit(eval func(frequencyPoint, []complex128) error, sys *System, pt frequencyPoint, rho float64, dst []complex128, singularErr error) (done bool, err error) {
	s := pt.value()
	if sys.internalDelayCount() > 0 {
		return false, nil
	}
	ps, ok := cachedPoleSchur(sys)
	if !ok || ps.n > exactDetMaxOrder {
		return false, nil
	}
	dc := dcPoint(sys)
	cl, ok := ps.dcCluster(dc)
	if !ok || !(cmplx.Abs(s-dc) <= cl.disk) {
		return false, nil
	}
	if s != dc {
		g, _, ok := exactResponseAt(ps, pt)
		if !ok {
			return true, fmt.Errorf("%w (%w)", errPoleLimitDisk, singularErr)
		}
		copy(dst, g)
		return true, errExactOffDC
	}
	if gain, overflow, _ := ps.exactDC(dc); exactDCScope(ps, cl, sys) {
		if overflow {
			return true, fmt.Errorf("response at DC overflows float64: %w", ErrOverflow)
		}
		raw := gain.RawMatrix()
		for j := range dst {
			dst[j] = complex(raw.Data[(j/raw.Cols)*raw.Stride+j%raw.Cols], 0)
		}
		return true, nil
	}
	tau := poleLimitTauSimple
	if cl.q0 > 1 {
		tau = poleLimitTauRepeated
	}
	k := len(dst)
	delta := poleStepFraction * cl.rho0
	g := make([]complex128, 5*k)
	for i := range 5 {
		if err := eval(pointAt(s+complex(float64(i+1)*delta, 0)), g[i*k:(i+1)*k]); err != nil {
			return false, nil
		}
	}
	key := dcLimitKey(s, delta, g)
	if r, hit := ps.dcLimitMemo(key); hit {
		if r.done {
			copy(dst, r.dst)
		}
		return r.done, nil
	}
	done = certifiedDCLimit(ps, cl, sys, s, delta, tau, g, dst)
	ps.storeDCLimit(key, done, dst)
	return done, nil
}

// certifiedDCLimit is certifiedPoleLimit at DC from its double samples g,
// a function of the model, s, δ and g alone, which ps memoizes
// (dcLimitMemo); done is false where an entry stays undecided.
func certifiedDCLimit(ps *poleSchurData, cl *poleCluster, sys *System, s complex128, delta, tau float64, g, dst []complex128) bool {
	k := len(dst)
	rt := structuredResidue(ps, cl, s, delta, g, unitRoundoff, tau)
	if rt == nil {
		return false
	}
	b3 := slices.Clone(rt.b3)
	pole := make([]bool, k)
	var gd []complex128
	for j := range k {
		if rt.pole[j] || rt.finite[j] {
			pole[j] = rt.pole[j]
			continue
		}
		if gd == nil {
			gd = make([]complex128, 5*k)
			for i := range 5 {
				if ddResponse(sys, pointAt(s+complex(float64(i+1)*delta, 0)), gd[i*k:(i+1)*k]) != nil {
					return false
				}
			}
			if rt = structuredResidue(ps, cl, s, delta, gd, ddUnitRoundoff, tau); rt == nil {
				return false
			}
		}
		if !rt.pole[j] && !rt.finite[j] {
			return false
		}
		pole[j] = rt.pole[j]
		b3[j] = rt.b3[j]
		for i := range 5 {
			g[i*k+j] = gd[i*k+j]
		}
	}
	for j := range dst {
		if pole[j] {
			dst[j] = poleResponse
			continue
		}
		var v complex128
		for i, w := range poleExtrap3 {
			v += complex(w, 0) * g[i*k+j]
		}
		dst[j] = v
	}
	if slices.Contains(pole, false) {
		dcPoleLimitCheck(ps, sys, s, b3, pole, dst)
	}
	return true
}

// dcLimitKey is certifiedDCLimit's memo key: the bits of s, δ and the
// samples.
func dcLimitKey(s complex128, delta float64, g []complex128) string {
	b := make([]byte, 0, 8*(3+2*len(g)))
	put := func(v float64) { b = binary.LittleEndian.AppendUint64(b, math.Float64bits(v)) }
	put(real(s))
	put(imag(s))
	put(delta)
	for _, v := range g {
		put(real(v))
		put(imag(v))
	}
	return string(b)
}

type dcLimitResult struct {
	done bool
	dst  []complex128
}

func (ps *poleSchurData) dcLimitMemo(key string) (dcLimitResult, bool) {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	r, ok := ps.dcLimit[key]
	return r, ok
}

func (ps *poleSchurData) storeDCLimit(key string, done bool, dst []complex128) {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	if ps.dcLimit == nil {
		ps.dcLimit = make(map[string]dcLimitResult)
	}
	ps.dcLimit[key] = dcLimitResult{done: done, dst: slices.Clone(dst)}
}

// exactDCScope reports whether certifiedPoleLimit takes the stored
// model's exact response at DC: the core of cl is nonempty, dc·I − A
// exactly nonsingular and DCGain certifies the exact value.
func exactDCScope(ps *poleSchurData, cl *poleCluster, sys *System) bool {
	_, _, singular := ps.exactDC(dcPoint(sys))
	return cl.q0 > 0 && !singular && ps.dcGainCertified(sys)
}

// diskResponseResolved reports whether certifiedPoleLimit's value at s,
// off DC inside the dc rounding disk of the explicit delay-free sys of
// order up to exactDetMaxOrder, is exactly solved (exactResponseAt)
// rather than a pole limit.
func diskResponseResolved(sys *System, s complex128) bool {
	_, ok := inExactDiskScope(sys, s)
	return ok
}

// legacyPoleLimit is the pole limit by the legacy residue test (tag
// legacy-residue): each entry is the quadratic extrapolation to s of eval
// at s+kδ, k = 1, 2, 3, δ = poleStepFraction·rho, unless kδ·G(s+kδ)
// extrapolates to a nonzero residue, in which case the entry is
// poleResponse. A residue below poleResidueFloor times the largest one is
// rounding from the solve's large state and marks a channel the pole does
// not reach. Finite entries carry an extrapolation error of order (δ/rho)³
// plus rounding of order eps·(rho/δ)^q from a pole of order q; for q > 1
// they are instead quartic extrapolations from five points with
// δ = rho·eps^{1/(q+5)}, which balances the two. It is base's rule
// unchanged, internal-delay models included.
func legacyPoleLimit(eval func(frequencyPoint, []complex128) error, sys *System, s complex128, rho float64, dst []complex128, singularErr error) error {
	k := len(dst)
	g := make([]complex128, 5*k)
	sample := func(points int, delta float64) error {
		for i := range points {
			if err := eval(pointAt(s+complex(float64(i+1)*delta, 0)), g[i*k:(i+1)*k]); err != nil {
				return singularErr
			}
		}
		return nil
	}
	delta := poleStepFraction * rho
	if err := sample(3, delta); err != nil {
		return err
	}
	d := complex(delta, 0)
	residue := make([]float64, k)
	maxResidue := 0.0
	for j := range dst {
		residue[j] = cmplx.Abs(3 * d * (g[j] - 2*g[k+j] + g[2*k+j]))
		maxResidue = max(maxResidue, residue[j])
	}
	pole := make([]bool, k)
	order := 1
	for j := range dst {
		scale := max(cmplx.Abs(d*g[j]), cmplx.Abs(2*d*g[k+j]), cmplx.Abs(3*d*g[2*k+j]))
		if residue[j] > poleResidueTol*scale && residue[j] > poleResidueFloor*maxResidue {
			pole[j] = true
			order = max(order, int(math.Round(math.Log2(cmplx.Abs(g[j])/cmplx.Abs(g[k+j])))))
		}
	}
	weights := []complex128{3, -3, 1}
	if order > 1 {
		weights = []complex128{5, -10, 10, -5, 1}
		if err := sample(len(weights), rho*math.Pow(eps(), 1/float64(order+5))); err != nil {
			return err
		}
	}
	for j := range dst {
		if pole[j] {
			dst[j] = poleResponse
			continue
		}
		var v complex128
		for i, w := range weights {
			v += w * g[i*k+j]
		}
		dst[j] = v
	}
	return nil
}

// dcPoleLimitCheck is step 2 of poleLimitInto: at DC, n ≤
// exactDetMaxOrder and a pole inside its own rounding disk of DC, each
// finite entry f̂ is replaced by the stored model's response v there where
// |v − f̂| is within f̂'s bound b3 (residueTerms), and by poleResponse
// otherwise. v is the double-double response, or where that is singular
// or underflows the exact one; an exactly singular sE − A leaves the
// entries.
func dcPoleLimitCheck(ps *poleSchurData, sys *System, s complex128, b3 []float64, pole []bool, dst []complex128) {
	n, _, _ := sys.Dims()
	dc := s == 0 && sys.IsContinuous() || s == 1 && !sys.IsContinuous()
	if !dc || n > exactDetMaxOrder {
		return
	}
	v, ok := ps.dcCheckValue(sys, s)
	if !ok {
		return
	}
	for j := range dst {
		if pole[j] {
			continue
		}
		if cmplx.Abs(v[j]-dst[j]) <= b3[j] {
			dst[j] = v[j]
		} else {
			dst[j] = poleResponse
		}
	}
}

// dcCheckValue is dcPoleLimitCheck's response v of the stored model at DC
// s, computed once per model: ok is false where no pole lies inside its
// own rounding disk of DC or the exact solve finds dc·I − A singular.
func (ps *poleSchurData) dcCheckValue(sys *System, s complex128) (v []complex128, ok bool) {
	ps.dcCheckOnce.Do(func() {
		_, m, p := sys.Dims()
		if _, inside := dcRoundingDisk(sys); !inside {
			return
		}
		v := make([]complex128, p*m)
		if ddResponse(sys, pointAt(s), v) != nil {
			gain, overflow, ok := exactDCGainAtNonsingular(nil, sys.A, sys.B, sys.C, sys.D, real(s))
			if !ok {
				return
			}
			raw := gain.RawMatrix()
			for i := range p {
				for j := range m {
					v[i*m+j] = complex(raw.Data[i*raw.Stride+j], 0)
					if overflow {
						v[i*m+j] = poleResponse
					}
				}
			}
		}
		ps.dcCheck, ps.dcCheckOK = v, true
	})
	return ps.dcCheck, ps.dcCheckOK
}

// dcDiskCache memoizes dcRoundingDisk for one system.
type dcDiskCache struct {
	done   bool
	radius float64
	ok     bool
}

// outside reports whether s lies outside the dc rounding disk of sys, the
// disk being defined (explicit delay-free sys, a pole inside its own disk).
func (c *dcDiskCache) outside(sys *System, s complex128) bool {
	r, ok := c.get(sys)
	return ok && cmplx.Abs(s-dcPoint(sys)) > r
}

// inside reports whether s lies within the dc rounding disk of sys.
func (c *dcDiskCache) inside(sys *System, s complex128) bool {
	r, ok := c.get(sys)
	return ok && cmplx.Abs(s-dcPoint(sys)) <= r
}

func (c *dcDiskCache) get(sys *System) (float64, bool) {
	if !c.done {
		c.radius, c.ok = dcRoundingDisk(sys)
		c.done = true
	}
	return c.radius, c.ok
}

func dcPoint(sys *System) complex128 {
	if sys.IsContinuous() {
		return 0
	}
	return 1
}

// dcRoundingDisk is the dc rounding disk of the explicit delay-free sys:
// the largest first-order move ε·|y|ᵀ|A||x|/|yᴴx| (eigenvalueRoundingTerms)
// among the poles within their own move of DC, s = 0 or z = 1. inside is
// false where no pole is, or sys is a descriptor or internal-delay model or
// its eigendecomposition fails. A point within it is below the data's
// resolution of DC: componentwise rounding of A can carry a pole onto it.
func dcRoundingDisk(sys *System) (radius float64, inside bool) {
	n, _, _ := sys.Dims()
	if n == 0 || sys.internalDelayCount() > 0 || newDescriptorPolicy(sys).isDescriptor() {
		return 0, false
	}
	pe, ok := newLegacyPoleEigen(sys.A)
	if !ok {
		return 0, false
	}
	dc := dcPoint(sys)
	for k, p := range pe.poles {
		yax, yx := pe.coupling(sys.A, k, k)
		move := eps() * yax / cmplx.Abs(yx)
		if math.IsInf(move, 0) || math.IsNaN(move) {
			continue
		}
		if cmplx.Abs(p-dc) <= move {
			radius, inside = max(radius, move), true
		}
	}
	return radius, inside
}

// dcDiskPoleCount is the number of computed poles of the explicit
// delay-free sys within their own first-order rounding move of DC, as
// dcRoundingDisk measures it; 0 outside its scope.
func dcDiskPoleCount(sys *System) int {
	n, _, _ := sys.Dims()
	if n == 0 || sys.internalDelayCount() > 0 || newDescriptorPolicy(sys).isDescriptor() {
		return 0
	}
	pe, ok := newLegacyPoleEigen(sys.A)
	if !ok {
		return 0
	}
	dc := dcPoint(sys)
	count := 0
	for k, p := range pe.poles {
		yax, yx := pe.coupling(sys.A, k, k)
		move := eps() * yax / cmplx.Abs(yx)
		if !math.IsInf(move, 0) && !math.IsNaN(move) && cmplx.Abs(p-dc) <= move {
			count++
		}
	}
	return count
}

// ddLFTSampler evaluates an internal-delay model where its double solve
// fails off a pole, as next to a pole cluster at the origin far below ‖A‖:
// the delay-free plant H in double-double (ddResponseInto), closed by Δ in
// double. It builds H on first use.
type ddLFTSampler struct {
	sys  *System
	h    *System
	hv   []complex128
	work []complex128

	absorbed    *System // discrete delays as shift states, built on first use
	absorbedErr error
}

func newDDLFTSampler(sys *System) *ddLFTSampler { return &ddLFTSampler{sys: sys} }

// responseInto sets dst to the LFT of H at pt. Where H is singular in
// double-double, I − H22·Δ is singular, or an entry cancels terms over
// lftCancelLimit times its size, the loop moves a pole of H, and H's
// rounding of order 1/d leaves the LFT no correct digits; so does the
// rounding of a large Δ = z^{-k} at |z| < 1. A discrete model then takes
// the double-double response of its absorbed realization, which holds the
// delays exactly; responseInto reports false where that fails too or the
// model is continuous.
func (d *ddLFTSampler) responseInto(pt frequencyPoint, dst []complex128) bool {
	if d.lftInto(pt, dst) {
		return true
	}
	abs := d.absorbedSystem()
	return abs != nil && ddResponseInto(abs, pt, dst)
}

// absorbedSystem returns sys with its discrete internal delays absorbed,
// or nil as lftWorkspace.absorbedSolver does.
func (d *ddLFTSampler) absorbedSystem() *System {
	if d.sys.IsContinuous() {
		return nil
	}
	if d.absorbed == nil && d.absorbedErr == nil {
		d.absorbed, d.absorbedErr = absorbedDiscrete(d.sys)
	}
	return d.absorbed
}

func (d *ddLFTSampler) lftInto(pt frequencyPoint, dst []complex128) bool {
	sys := d.sys
	n, m, p := sys.Dims()
	lft := sys.LFT
	N := len(lft.Tau)
	mN, pN := m+N, p+N
	if d.h == nil {
		d.h = &System{
			A:  sys.A,
			B:  newDense(n, mN),
			C:  newDense(pN, n),
			D:  newDense(pN, mN),
			E:  sys.E,
			Dt: sys.Dt,
		}
		if n > 0 {
			setBlock(d.h.B, 0, 0, sys.B)
			setBlock(d.h.B, 0, m, lft.B2)
			setBlock(d.h.C, 0, 0, sys.C)
			setBlock(d.h.C, p, 0, lft.C2)
		}
		setBlock(d.h.D, 0, 0, sys.D)
		setBlock(d.h.D, 0, m, lft.D12)
		setBlock(d.h.D, p, 0, lft.D21)
		setBlock(d.h.D, p, m, lft.D22)
		d.hv = make([]complex128, pN*mN)
		d.work = make([]complex128, N+N*N+N*m)
	}
	h := d.hv
	if !ddResponseInto(d.h, pt, h) {
		return false
	}
	delta, lhs, x := d.work[:N], d.work[N:N+N*N], d.work[N+N*N:]
	s := pt.value()
	for j, tau := range lft.Tau {
		if sys.IsContinuous() {
			delta[j] = cmplx.Exp(-s * complex(tau, 0))
		} else {
			delta[j] = pt.delayFactor(tau)
		}
	}
	for i := range N {
		row := h[(p+i)*mN:]
		for j := range N {
			lhs[i*N+j] = -row[m+j] * delta[j]
		}
		lhs[i*N+i] += 1
		copy(x[i*m:(i+1)*m], row[:m])
	}
	if cSolveInPlace(lhs, x, N, m) != nil {
		return false
	}
	for i := range p {
		row := h[i*mN:]
		for j := range m {
			v := row[j]
			terms := cabs1(v)
			for k := range N {
				t := row[m+k] * delta[k] * x[k*m+j]
				v += t
				terms += cabs1(t)
			}
			if !finiteComplex(v) || terms > lftCancelLimit*cabs1(v) {
				return false
			}
			dst[i*m+j] = v
		}
	}
	return true
}

// ddAtPole reports whether g, the double-double response at s next to a
// computed pole, is that of a pole within working precision of s, at
// poleClusterSpread·eps of the spectral scale. A simple pole p with residue
// r has 1/G(z) ≈ (z−p)/r, so G at s and at s+h, h ≪ the distance to the
// next pole, give r = h/(1/G(s+h) − 1/G(s)) and s−p = r/G(s), in the
// largest entry. A multiple pole fits nearer than it is. The response at
// s+h is ddResponseResolved's, as g's is; its failure counts as a pole,
// except a lost state (errStateUnderflow), which says nothing of the pencil
// there.
func ddAtPole(sys *System, s complex128, sp poleGeometry, g []complex128) bool {
	tol := poleClusterSpread * eps() * sp.scale
	h := max(2*sp.gap, tol)
	gh := make([]complex128, len(g))
	if err := ddResponseResolved(sys, pointAt(s+complex(h, 0)), gh); err != nil {
		return !errors.Is(err, errStateUnderflow)
	}
	j := 0
	for i, v := range g {
		if cmplx.Abs(v) > cmplx.Abs(g[j]) {
			j = i
		}
	}
	if g[j] == 0 {
		return false
	}
	r := complex(h, 0) / (1/gh[j] - 1/g[j])
	return cmplx.Abs(r/g[j]) <= tol
}

// poleGeometry locates s among the poles of the delay-free plant (A, E).
// rho is the distance from s to the nearest pole that is distinct from s,
// bounded by the overall spectral scale and, for internal delays, by 1/τ
// (continuous) or |z|/τ (discrete), over which e^{-sτ} or z^{-τ} varies:
// a step of the spectral scale would leave z^{-τ} underflowed or varying
// by orders of magnitude across the pole limit's samples. wide is rho with
// the k nearest poles also taken as s when all lie within
// poleClusterSpread·eps^{1/k} of the scale, the spread of a computed k-fold
// pole. gap is the distance to the nearest finite pole, scale the largest
// of |s| and the finite pole magnitudes, and near reports a computed pole
// near s as evalWithPoleLimit defines it. offDC reports that gap is within
// 1e-3 of the distance from s to DC (s = 0, or z = 1 for a discrete
// model): the nearest pole is a resonance, not an integrator or a cluster
// at DC. At s = 0 of an explicit model a nonzero pole the data locate to
// poleClusterTol of itself (resolvedPoles) is distinct from s however
// small against the scale: a stiff graded realization, triangular with
// one fast pole near 1e15, puts a slow pole below eps·‖A‖ that only its
// componentwise rounding moves (BLHSVK). So does an exactly stored tiny
// diagonal entry, whose response is −CA⁻¹B + D as A is nonsingular.
// originMove, where resolvedPoles ran, is the largest of those bounds and
// originInside reports a computed pole within n/2 times its own, the
// single-pole scale of originPoleCluster; originZero reports a computed
// pole exactly at s = 0.
type poleGeometry struct {
	rho, wide, gap, scale    float64
	near, offDC              bool
	originMove               float64
	originZero, originInside bool
}

func poleSpacing(sys *System, s complex128) (poleGeometry, error) {
	n, _, _ := sys.Dims()
	var poles []complex128
	if n > 0 {
		var err error
		if poles, err = newDescriptorPolicy(sys).polesEigen("pole limit", sys.A, n, polesLegacy); err != nil {
			return poleGeometry{}, err
		}
	}
	scale := cmplx.Abs(s)
	for _, p := range poles {
		if !cmplx.IsInf(p) && !cmplx.IsNaN(p) {
			scale = max(scale, cmplx.Abs(p))
		}
	}
	if scale == 0 {
		scale = 1
	}
	var resolved []bool
	originMove, originInside := 0.0, false
	originZero := s == 0 && slices.Contains(poles, 0)
	if s == 0 && !newDescriptorPolicy(sys).isDescriptor() && slices.ContainsFunc(poles, func(p complex128) bool {
		return p != 0 && cmplx.Abs(p) <= poleClusterTol*scale
	}) {
		if p, r, mv, in := resolvedPoles(sys.A, n); r != nil {
			poles, resolved, originMove, originInside = p, r, mv, in
		}
	}
	rho := scale
	near := false
	dist := make([]float64, 0, len(poles))
	var clustered []float64
	resolvedGap := math.Inf(1)
	relative := false
	for i, p := range poles {
		d := cmplx.Abs(p - s)
		distinct := resolved != nil && resolved[i]
		if (distinct || d > poleClusterTol*scale) && d < rho {
			rho = d
		}
		if !cmplx.IsInf(p) {
			relative = relative || d <= poleRelativeTol*max(cmplx.Abs(s), cmplx.Abs(p))
			near = near || s == 0 && !distinct && d <= poleClusterTol*scale
			dist = append(dist, d)
			if distinct {
				resolvedGap = min(resolvedGap, d)
			} else {
				clustered = append(clustered, d)
			}
		}
	}
	slices.Sort(dist)
	slices.Sort(clustered)
	cluster := 0
	for k, d := range clustered {
		if d <= poleClusterSpread*math.Pow(eps(), 1/float64(k+1))*scale {
			cluster = k + 1
		}
	}
	wide := scale
	if cluster < len(clustered) {
		wide = min(scale, max(rho, clustered[cluster]))
	}
	wide = min(wide, max(rho, resolvedGap))
	if sys.LFT != nil {
		for _, tau := range sys.LFT.Tau {
			if tau <= 0 {
				continue
			}
			r := 1 / tau
			if !sys.IsContinuous() {
				if s == 0 {
					continue
				}
				r = cmplx.Abs(s) / tau
			}
			rho = min(rho, r)
			wide = min(wide, r)
		}
	}
	near = near || relative && dist[0] <= poleStepFraction*rho
	gap := math.Inf(1)
	if len(dist) > 0 {
		gap = dist[0]
	}
	dc := complex(0, 0)
	if !sys.IsContinuous() {
		dc = 1
	}
	offDC := gap <= 1e-3*cmplx.Abs(s-dc)
	return poleGeometry{rho: rho, wide: wide, gap: gap, scale: scale, near: near, offDC: offDC, originMove: originMove, originZero: originZero, originInside: originInside}, nil
}

// resolvedPoles returns the eigenvalues of the n×n A with, for each, whether
// componentwise rounding of A moves it by at most poleClusterTol of its
// modulus: the first-order bound ε·|y|ᵀ|A||x| / |yᴴx| for right and left
// eigenvectors x, y, invariant under diagonal scaling of A. A rounded
// integrator, an exact zero or a computed one of a dense realization, has
// a bound of the order of its own modulus and is not resolved. Where the
// factorization fails it returns nil. move is the largest bound, +Inf
// where an eigenvalue is exactly 0, and inside reports an eigenvalue whose
// modulus is within n/2 times its bound, the scale γ_n = nu of the
// single-pole cluster test of originPoleCluster.
func resolvedPoles(A *mat.Dense, n int) (poles []complex128, resolved []bool, move float64, inside bool) {
	poles, yax, yx, ok := eigenvalueRoundingTermsWith(A, n, newLegacyPoleEigen)
	if !ok {
		return nil, nil, 0, false
	}
	resolved = make([]bool, len(poles))
	for k, p := range poles {
		if p == 0 {
			move = math.Inf(1)
			continue
		}
		resolved[k] = eps()*yax[k] <= poleClusterTol*cmplx.Abs(p)*yx[k]
		move = max(move, eps()*yax[k]/yx[k])
		inside = inside || cmplx.Abs(p)*yx[k] <= float64(n)/2*eps()*yax[k]
	}
	return poles, resolved, move, inside
}

// eigenvalueRoundingTerms returns the eigenvalues of the n×n A with, for
// each nonzero one, |y|ᵀ|A||x| and |yᴴx| for its right and left
// eigenvectors x, y: ε times the first ratio over the second bounds, to
// first order, how far componentwise rounding of A moves it. ok is false
// where the factorization fails.
func eigenvalueRoundingTerms(A *mat.Dense, n int) (poles []complex128, yax, yx []float64, ok bool) {
	return eigenvalueRoundingTermsWith(A, n, newPoleEigen)
}

func eigenvalueRoundingTermsWith(A *mat.Dense, n int, factor func(*mat.Dense) (*poleEigen, bool)) (poles []complex128, yax, yx []float64, ok bool) {
	pe, ok := factor(A)
	if !ok {
		return nil, nil, nil, false
	}
	yax = make([]float64, len(pe.poles))
	yx = make([]float64, len(pe.poles))
	for k, p := range pe.poles {
		if p == 0 {
			continue
		}
		s, d := pe.coupling(A, k, k)
		yax[k], yx[k] = s, cmplx.Abs(d)
	}
	return pe.poles, yax, yx, true
}

// poleEigen holds the eigenvalues of A with right and left eigenvectors.
type poleEigen struct {
	poles []complex128
	x, y  mat.CDense
}

func newPoleEigen(A *mat.Dense) (*poleEigen, bool) {
	var eig storedEigen
	if !eig.Factorize(A, mat.EigenBoth) {
		return nil, false
	}
	pe := &poleEigen{poles: eig.Values(nil)}
	eig.VectorsTo(&pe.x)
	eig.LeftVectorsTo(&pe.y)
	return pe, true
}

// newLegacyPoleEigen is newPoleEigen on mat.Eigen of A as stored. The
// pole-limit evaluator of the frequency responses and margins
// (poleSpacing, dcRoundingDisk, growCluster) keeps it: its gates were
// tuned on those eigenvalues, and the balance-first ones move a graded
// model's verdicts (IHNWBO ruling 2).
func newLegacyPoleEigen(A *mat.Dense) (*poleEigen, bool) {
	var eig mat.Eigen
	if !eig.Factorize(A, mat.EigenBoth) {
		return nil, false
	}
	pe := &poleEigen{poles: eig.Values(nil)}
	eig.VectorsTo(&pe.x)
	eig.LeftVectorsTo(&pe.y)
	return pe, true
}

// coupling returns |y_j|ᵀ|A||x_k| and y_jᴴx_k.
func (pe *poleEigen) coupling(A *mat.Dense, j, k int) (yax float64, yx complex128) {
	raw := A.RawMatrix()
	n := raw.Rows
	for i := range n {
		yx += cmplx.Conj(pe.y.At(i, j)) * pe.x.At(i, k)
		ax := 0.0
		for l, v := range raw.Data[i*raw.Stride : i*raw.Stride+n] {
			ax += math.Abs(v) * cmplx.Abs(pe.x.At(l, k))
		}
		yax += cmplx.Abs(pe.y.At(i, j)) * ax
	}
	return yax, yx
}

// movement is ε·|y|ᵀ|A||x| / |yᴴx|, the first-order bound on the move of
// pole k under componentwise rounding of A.
func (pe *poleEigen) movement(A *mat.Dense, k int) float64 {
	yax, yx := pe.coupling(A, k, k)
	return eps() * yax / cmplx.Abs(yx)
}

// ddResponseInto sets dst to the p×m response C(sE−A)⁻¹B + D of the
// delay-free realization at pt as ddSISOResponse forms it, with the same
// elimination for each input column. It reports false, leaving dst
// unchanged, at a pivot below 2⁻¹⁰⁰ of the magnitudes it was formed from,
// where it is cancellation noise. A pivot small against the whole pencil but
// not against its own terms is accurate, as is a companion form's last pivot
// next to an exact origin pole. It solves the balanced realization with
// pencil, B columns and C rows each scaled by a power of two
// (ddRealizationInto), so that neither a graded realization nor one far
// from unit scale overflows or underflows, and reports false where the
// response is still not finite. Where an output reads only states far
// below the largest, ddRefine refines the solution. Where the balanced
// solution still lost a state below the normal range, it takes the
// verified solve of the unbalanced realization (underflowResponseInto) and
// reports false where that does not verify.
func ddResponseInto(sys *System, pt frequencyPoint, dst []complex128) bool {
	return ddResponse(sys, pt, dst) == nil
}

// ddResponse is ddResponseInto returning why it failed: errStateUnderflow
// where a lost state does not verify unbalanced, errDDSingular otherwise.
func ddResponse(sys *System, pt frequencyPoint, dst []complex128) error {
	n, m, p := sys.Dims()
	if n == 0 {
		for i := range p {
			for j := range m {
				dst[i*m+j] = complex(sys.D.At(i, j), 0)
			}
		}
		return nil
	}
	br := newBalancedRealization(sys, n, m, p)
	g := make([]complex128, p*m)
	bad, err := ddRealizationInto(&br, pt, g, false, nil)
	if errors.Is(err, errStateUnderflow) {
		return underflowResponseInto(sys, n, m, p, pt, dst)
	}
	if err != nil {
		return err
	}
	lost := false
	for _, e := range bad {
		if e != nil && !errors.Is(e, errStateUnderflow) {
			return e
		}
		lost = lost || e != nil
	}
	if lost {
		u := newRealizationCopy(sys, n, m, p)
		ug := make([]complex128, p*m)
		ubad, uerr := ddRealizationInto(&u, pt, ug, true, nil)
		for j, e := range bad {
			if e == nil {
				continue
			}
			if uerr != nil || ubad[j] != nil {
				return errStateUnderflow
			}
			for i := range p {
				g[i*m+j] = ug[i*m+j]
			}
		}
	}
	copy(dst, g)
	return nil
}

// ddResponseResolved is ddResponse where the balanced solve verifies
// componentwise (ddRealizationInto with verify), bit for bit. Where it does
// not, or its pencil fails, it takes the verified solve of the realization
// permuted to block upper triangular form: GEPP then pivots within the
// diagonal blocks, where on the given order a large entry below a pivot
// within rounding of a pole becomes the pivot and its fill swamps the
// double-double pivots that follow (R77HNK, BTZKPE). Where neither
// verifies it is ddResponse.
func ddResponseResolved(sys *System, pt frequencyPoint, dst []complex128) error {
	n, _, _ := sys.Dims()
	if n == 0 || sys.internalDelayCount() > 0 {
		return ddResponse(sys, pt, dst)
	}
	if ddResponseVerified(sys, pt, dst) {
		return nil
	}
	return ddResponse(sys, pt, dst)
}

// ddResponseVerified is ddResponseResolved's verified branches alone: it
// reports false, leaving dst unchanged, where neither the balanced nor the
// block-triangular solve verifies componentwise. A model without states is
// its D.
func ddResponseVerified(sys *System, pt frequencyPoint, dst []complex128) bool {
	_, ok := ddVerifiedInto(sys, pt, dst, false, nil)
	return ok
}

// ddResponseCertified is ddResponseVerified whose value also passes the
// within-terms certificate (certifyStates) with the I/O delay charges io
// before it is accepted; a model without states is its D, charged as a
// rounding (ioCharges.rounded). bar is the certificate's (termsCert.bar),
// nil for the model without states.
func ddResponseCertified(sys *System, pt frequencyPoint, dst []complex128, io *ioCharges) (bar []float64, ok bool) {
	return ddVerifiedInto(sys, pt, dst, true, io)
}

func ddVerifiedInto(sys *System, pt frequencyPoint, dst []complex128, certify bool, io *ioCharges) (bar []float64, ok bool) {
	n, m, p := sys.Dims()
	if n == 0 {
		return nil, ddResponse(sys, pt, dst) == nil && io.rounded(dst, 0)
	}
	if sys.internalDelayCount() > 0 || certify && sys.IsDescriptor() {
		return nil, false
	}
	verified := func(s *System) bool {
		br := newBalancedRealization(s, n, m, p)
		g := make([]complex128, p*m)
		var x []complex128
		if certify {
			x = make([]complex128, n*m)
		}
		bad, err := ddRealizationInto(&br, pt, g, true, x)
		if err != nil {
			return false
		}
		for _, e := range bad {
			if e != nil {
				return false
			}
		}
		if certify {
			if bar, ok = certifyStates(br, pt, x, g, io); !ok {
				return false
			}
		}
		copy(dst, g)
		return true
	}
	ok = verified(sys) || verified(blockTriangularSystem(sys))
	return bar, ok
}

// certifyStates reports whether g, the response at pt of the explicit
// balanced realization br from its state solution x (row-major n×m),
// passes termsCert with br's own double GEPP factors there: through their
// comparison matrices, else the approximate-inverse tier, whose residual
// against the stored pencil is compensated as x's rows are.
func certifyStates(br balancedRealization, pt frequencyPoint, x, g []complex128, io *ioCharges) (bar []float64, ok bool) {
	if br.e != nil {
		return nil, false
	}
	bd := newBalancedDenseOf(br)
	if !bd.factorAt(pt) {
		return nil, false
	}
	bd.cert = newTermsCert(&bd.balancedRealization)
	bd.cert.io = io
	if _, ok = bd.cert.certify(&bd.balancedRealization, pt, x, br.m, 1, g, bd, nil); !ok {
		ok = bd.certifyInverse(pt, x, g)
	}
	return bd.cert.bar, ok
}

// errDDSingular is ddRealizationInto's failure other than a lost state: a
// pivot lost to cancellation, a non-finite response, or, with verify set, a
// solution that is not componentwise backward stable.
var errDDSingular = errors.New("double-double response not resolved")

// ddRealizationInto is ddResponseInto of the realization br per input
// column: it sets column j of dst unless bad[j] reports why that column
// failed, and returns err, leaving dst unchanged, where the pencil itself
// fails (a pivot lost to cancellation, or a C row the scaling would round).
// It solves the pencil scaled by σ, M̃ = (p/σ)E +
// q(A/σ), for each input column j scaled by its own power of two 2^βⱼ: the
// largest |bᵢⱼ| in [½, 1), or, where that would round an entry below the
// normal range, the least scale that keeps the smallest entry normal: x̃ = M̃⁻¹(B·2^-βⱼ) = x·σ·2^-βⱼ, and forms output
// row k from C scaled by 2^-γₖ only where n·|q|·maxᵢ|cₖᵢ||x̃ᵢ| could
// overflow, so that no state or term underflows or overflows that the
// response does not. All scalings are exact powers of two, so the result
// is that of the unscaled solve wherever that stays in the normal range; an
// entry of B or C the scaling would still round is lost data
// (errStateUnderflow), for its column or, for C, the call. It returns errStateUnderflow where a
// state of x̃ is lost below the normal range: one an output could resolve
// at its |c̃ₖᵢ|·2⁻¹⁰²² whose pencil rows fail the componentwise test
// below; a test of every row would reject a dd roundoff fill in a state
// that is exactly zero but read at no visible weight. With verify set it
// also returns errDDSingular unless every row of a state some input
// reaches (undrivenStates) passes the Oettli–Prager test |b̃ − M̃x̂| ≤
// nε(|b̃| + |M̃||x̂|) for the rounded x̂, residual in double-double:
// rounding an accurate x̃ leaves ε/2.
func ddRealizationInto(br *balancedRealization, pt frequencyPoint, dst []complex128, verify bool, xOut []complex128) (bad []error, err error) {
	n, m, p := br.n, br.m, br.p
	maxA, maxE := 0.0, 1.0
	for _, v := range br.a {
		maxA = max(maxA, math.Abs(v))
	}
	if br.e != nil {
		maxE = 0
		for _, v := range br.e {
			maxE = max(maxE, math.Abs(v))
		}
	}
	sigma, sk := 1.0, 0
	if scale := max(cabs1(pt.q)*maxA, cabs1(pt.p)*maxE); scale > 0 && !math.IsInf(scale, 0) {
		_, sk = math.Frexp(scale)
		sigma = math.Ldexp(1, sk)
	}
	bad = make([]error, m)
	bExp := make([]int, m)
	for j := range m {
		bMax, bMin := 0.0, math.Inf(1)
		for i := range n {
			if v := math.Abs(br.b[i*m+j]); v != 0 {
				bMax, bMin = max(bMax, v), min(bMin, v)
			}
		}
		_, bExp[j] = math.Frexp(bMax)
		if !br.columnExact(j, -bExp[j]) {
			_, eMin := math.Frexp(bMin)
			bExp[j] = eMin - minNormalExp
			if !br.columnExact(j, -bExp[j]) {
				bad[j] = errStateUnderflow
			}
		}
	}
	pr, pi, qr, qi := real(pt.p)/sigma, imag(pt.p)/sigma, real(pt.q), imag(pt.q)
	a := make([]ddComplex, n*n)
	x := make([]ddComplex, n*m)
	mag := make([]float64, n*n)
	for i := range n {
		for j := range n {
			var mg float64
			a[i*n+j], mg = ddPencilEntry(br, i, j, pr, pi, qr, qi, sigma)
			mag[i*n+j] = mg
		}
		for j := range m {
			x[i*m+j] = ddComplex{re: dd{math.Ldexp(br.b[i*m+j], -bExp[j]), 0}}
		}
	}
	perm := make([]int, n)
	tol := float64(n) * 0x1p-100
	for k := range n {
		piv, best := k, a[k*n+k].abs1()
		for i := k + 1; i < n; i++ {
			if v := a[i*n+k].abs1(); v > best {
				piv, best = i, v
			}
		}
		if !(best > tol*mag[piv*n+k]) {
			return nil, errDDSingular
		}
		perm[k] = piv
		if piv != k {
			for j := range n {
				a[k*n+j], a[piv*n+j] = a[piv*n+j], a[k*n+j]
				mag[k*n+j], mag[piv*n+j] = mag[piv*n+j], mag[k*n+j]
			}
		}
		for i := k + 1; i < n; i++ {
			if a[i*n+k].abs1() == 0 {
				continue
			}
			f := a[i*n+k].div(a[k*n+k])
			a[i*n+k] = f
			fm := f.abs1()
			for j := k + 1; j < n; j++ {
				a[i*n+j] = a[i*n+j].sub(f.mul(a[k*n+j]))
				mag[i*n+j] += fm * mag[k*n+j]
			}
		}
	}
	ddLUSolve(a, perm, x, n, m)
	ddRefine(a, perm, x, br, sigma, bExp, pt)
	q := ddComplex{dd{-qr, 0}, dd{-qi, 0}}
	g := make([]complex128, p*m)
	yt := make([]complex128, p*m)
	xExp := math.MinInt
	for _, v := range x {
		if a := v.abs1(); a != 0 {
			_, e := math.Frexp(a)
			xExp = max(xExp, e)
		}
	}
	_, qnExp := math.Frexp(cabs1(pt.q) * float64(n))
	_, maxExp := math.Frexp(math.MaxFloat64)
	for r := range p {
		var cMax float64
		for i := range n {
			cMax = max(cMax, math.Abs(br.c[r*n+i]))
		}
		_, cExp := math.Frexp(cMax)
		if xExp == math.MinInt || cMax == 0 {
			cExp = 0
		} else {
			cExp = max(0, cExp+xExp+qnExp-maxExp)
		}
		for i := range n {
			if !exactLdexp(br.c[r*n+i], -cExp) {
				return nil, errStateUnderflow
			}
		}
		for c := range m {
			var y ddComplex
			for i := n - 1; i >= 0; i-- {
				y = y.add(ddComplex{re: dd{math.Ldexp(br.c[r*n+i], -cExp), 0}}.mul(x[i*m+c]))
			}
			y = y.mul(q)
			k := cExp + bExp[c] - sk
			v := ddComplex{y.re.ldexp(k), y.im.ldexp(k)}.complex128()
			yt[r*m+c] = ddComplex{y.re.ldexp(cExp), y.im.ldexp(cExp)}.complex128()
			if br.d != nil {
				d := br.d[r*br.dStride+c]
				v += complex(d, 0)
				yt[r*m+c] += complex(math.Ldexp(d, sk-bExp[c]), 0)
			}
			if !finiteComplex(v) && bad[c] == nil {
				bad[c] = errDDSingular
			}
			g[r*m+c] = v
		}
	}
	sc := ddScaled{br: br, pr: pr, pi: pi, qr: qr, qi: qi, sigma: sigma, bExp: bExp}
	sc.x = make([]complex128, n*m)
	for i, v := range x {
		sc.x[i] = v.complex128()
	}
	var undriven []bool
	if verify {
		undriven = br.undrivenStates()
	}
	for j := range m {
		if bad[j] != nil {
			continue
		}
		if verify && !sc.componentwiseStable(j, undriven) {
			bad[j] = errDDSingular
		} else if sc.stateLost(j, yt, cabs1(pt.q)) {
			bad[j] = errStateUnderflow
		} else {
			for r := range p {
				dst[r*m+j] = g[r*m+j]
			}
			for i := range xOut[:min(len(xOut), n)] {
				v := x[i*m+j].mul(q)
				k := bExp[j] - sk
				xOut[i*m+j] = ddComplex{v.re.ldexp(k), v.im.ldexp(k)}.complex128()
			}
		}
	}
	return bad, nil
}

// minNormalExp is the binary exponent, as math.Frexp gives it, of the
// smallest normal float64.
var _, minNormalExp = math.Frexp(0x1p-1022)

// columnExact reports whether scaling column j of B by 2ᵏ is exact.
func (br *balancedRealization) columnExact(j, k int) bool {
	for i := range br.n {
		if !exactLdexp(br.b[i*br.m+j], k) {
			return false
		}
	}
	return true
}

// exactLdexp reports whether v·2ᵏ is exact, neither rounded below the
// normal range nor overflowed.
func exactLdexp(v float64, k int) bool {
	return math.Ldexp(math.Ldexp(v, k), -k) == v
}

// ddScaled is ddRealizationInto's scaled pencil M̃ = (pr+j·pi)E +
// (qr+j·qi)A/σ and right-hand side B·2^-βⱼ, with x the rounded solution.
type ddScaled struct {
	br             *balancedRealization
	pr, pi, qr, qi float64
	sigma          float64
	bExp           []int
	x              []complex128
}

// rowFails reports whether row k of the scaled pencil for input j has
// componentwise backward error above nε at x, the residual formed in
// double-double from the exact pencil entries.
func (sc *ddScaled) rowFails(k, j int) bool {
	br := sc.br
	n, m := br.n, br.m
	b := math.Ldexp(br.b[k*m+j], -sc.bExp[j])
	r, scale := ddComplex{re: dd{b, 0}}, math.Abs(b)
	for l := range n {
		e, _ := ddPencilEntry(br, k, l, sc.pr, sc.pi, sc.qr, sc.qi, sc.sigma)
		xv := sc.x[l*m+j]
		if e.abs1() == 0 || xv == 0 {
			continue
		}
		r = r.sub(e.mul(ddComplex{re: dd{real(xv), 0}, im: dd{imag(xv), 0}}))
		scale += e.abs1() * cabs1(xv)
	}
	return r.abs1() > float64(n)*eps()*scale
}

// componentwiseStable reports whether every pencil row of a state input j
// reaches passes rowFails; an unreached state's rows involve only unreached
// states, exactly zero but for roundoff fill.
func (sc *ddScaled) componentwiseStable(j int, undriven []bool) bool {
	br := sc.br
	for k := range br.n {
		if !undriven[k*br.m+j] && sc.rowFails(k, j) {
			return false
		}
	}
	return true
}

// stateLost reports whether a state of column j of x below the normal
// range is one an
// output of yt, the scaled response, could resolve at |cₖᵢ|·2⁻¹⁰²²·ys,
// whose pencil rows fail rowFails, as stateUnderflow does for the double
// solvers. A zero state that neither B nor a nonzero state drives
// satisfies its own row exactly and is skipped first.
func (sc *ddScaled) stateLost(j int, yt []complex128, ys float64) bool {
	const tiny = 0x1p-1022
	br := sc.br
	n, m, p, e := br.n, br.m, br.p, eps()
	for i := range n {
		v := sc.x[i*m+j]
		if max(math.Abs(real(v)), math.Abs(imag(v))) >= tiny || v == 0 && !br.drives(sc.x, i, j, m, 1) {
			continue
		}
		for k := range p {
			if math.Abs(br.c[k*n+i])*tiny*ys > e*cabs1(yt[k*m+j]) {
				if sc.columnFails(i, j) {
					return true
				}
				break
			}
		}
	}
	return false
}

// columnFails reports whether a pencil row reading state i fails rowFails
// for input j.
func (sc *ddScaled) columnFails(i, j int) bool {
	br := sc.br
	for k := range br.n {
		if e, _ := ddPencilEntry(br, k, i, sc.pr, sc.pi, sc.qr, sc.qi, sc.sigma); e.abs1() != 0 && sc.rowFails(k, j) {
			return true
		}
	}
	return false
}

// ddLUSolve overwrites the row-major n×m x with the solution of the system
// whose GEPP factors ddResponseInto left in lu, unit L below the diagonal,
// with row interchanges perm. The interchanges moved whole rows, earlier
// multipliers included, so they all apply before the forward solve.
func ddLUSolve(lu []ddComplex, perm []int, x []ddComplex, n, m int) {
	ddLUForward(lu, perm, x, n, m)
	ddLUBack(lu, x, n, m)
}

// ddLUForward is the interchanges and forward solve of ddLUSolve.
func ddLUForward(lu []ddComplex, perm []int, x []ddComplex, n, m int) {
	for k, p := range perm {
		if p != k {
			for j := range m {
				x[k*m+j], x[p*m+j] = x[p*m+j], x[k*m+j]
			}
		}
	}
	for k := range n {
		for i := k + 1; i < n; i++ {
			f := lu[i*n+k]
			if f.abs1() == 0 {
				continue
			}
			for j := range m {
				x[i*m+j] = x[i*m+j].sub(f.mul(x[k*m+j]))
			}
		}
	}
}

// ddLUBack is the back solve of ddLUSolve.
func ddLUBack(lu []ddComplex, x []ddComplex, n, m int) {
	for i := n - 1; i >= 0; i-- {
		for c := range m {
			v := x[i*m+c]
			for j := i + 1; j < n; j++ {
				v = v.sub(lu[i*n+j].mul(x[j*m+c]))
			}
			x[i*m+c] = v.div(lu[i*n+i])
		}
	}
}

// ddCancelRatio is the ratio of an output's weighted states to the
// largest state below which ddRefine refines: double-double GEPP keeps
// about ε_dd/ddCancelRatio ≈ 1e-22 relative in the other entries.
const ddCancelRatio = 1e-10

// ddRefineTol is the output-weighted correction, relative to the response
// entry, below which ddRefine stops: below the rounding of the double
// result.
const ddRefineTol = 0x1p-60

// bigSolvePrec and bigSolveMaxPrec bound the precisions of bigSolve.
const (
	bigSolvePrec    = 256
	bigSolveMaxPrec = 2048
)

// ddPencilEntry returns entry (i, j) of the pencil p/σ·E + q·A/σ of br,
// p/σ = pr + j·pi and q = qr + j·qi, in double-double, and the sum of the
// magnitudes it was formed from.
func ddPencilEntry(br *balancedRealization, i, j int, pr, pi, qr, qi, sigma float64) (ddComplex, float64) {
	n := br.n
	av := br.a[i*n+j] / sigma
	var e float64
	if br.e != nil {
		e = br.e[i*n+j]
	} else if i == j {
		e = 1
	}
	return ddComplex{ddProd(pr, e).add(ddProd(qr, av)), ddProd(pi, e).add(ddProd(qi, av))},
		math.Abs(pr*e) + math.Abs(qr*av) + math.Abs(pi*e) + math.Abs(qi*av)
}

// ddRefine refines x, the GEPP solution in lu of the pencil
// (p/σ·E + q·A/σ)x = B·2^-βⱼ of the balanced br. GEPP's error is normwise: on a
// graded companion below its poles an output reading states far below the
// largest lost ~1e-5 even in double-double, while the data determine it to
// a few ε. One step against the double-double residual is cheap and ends
// the common case. Where the outputs still move, the double-double factors
// cannot resolve them (cond·ε_dd ≳ 1), and bigSolve solves the pencil from
// the realization's doubles at rising precision.
func ddRefine(lu []ddComplex, perm []int, x []ddComplex, br *balancedRealization, sigma float64, bExp []int, pt frequencyPoint) {
	if !ddReadsSmall(x, br) {
		return
	}
	n, m := br.n, br.m
	pr, pi, qr, qi := real(pt.p)/sigma, imag(pt.p)/sigma, real(pt.q), imag(pt.q)
	r := make([]ddComplex, n*m)
	for j := range m {
		for i := range n {
			r[i*m+j] = ddComplex{re: dd{math.Ldexp(br.b[i*m+j], -bExp[j]), 0}}
		}
	}
	for i := range n {
		for k := range n {
			a, _ := ddPencilEntry(br, i, k, pr, pi, qr, qi, sigma)
			if a.abs1() == 0 {
				continue
			}
			for j := range m {
				r[i*m+j] = r[i*m+j].sub(a.mul(x[k*m+j]))
			}
		}
	}
	if !ddCorrect(lu, perm, r, x, br) {
		bigSolve(x, br, sigma, bExp, pt)
	}
}

// ddReadsSmall reports whether some response entry of the double-double
// solution x reads only states below ddCancelRatio of the largest of its
// column, the only entries GEPP's normwise error can swamp in
// double-double.
func ddReadsSmall(x []ddComplex, br *balancedRealization) bool {
	n, m := br.n, br.m
	for j := range m {
		xMax := 0.0
		for k := range n {
			xMax = max(xMax, x[k*m+j].abs1())
		}
		for i := range br.p {
			var w, cMax float64
			for k, c := range br.c[i*n : (i+1)*n] {
				w += math.Abs(c) * x[k*m+j].abs1()
				cMax = max(cMax, math.Abs(c))
			}
			if w < ddCancelRatio*cMax*xMax {
				return true
			}
		}
	}
	return false
}

// bigSolve sets x to the solution of (p/σ·E + q·A/σ)x = B·2^-βⱼ by GEPP in
// big.Float, doubling the precision from bigSolvePrec until two solutions
// agree to ddRefineTol in every response entry Σₖ|cᵢₖ||xₖⱼ|, or up to
// bigSolveMaxPrec. At an exactly singular pencil x is left unchanged.
func bigSolve(x []ddComplex, br *balancedRealization, sigma float64, bExp []int, pt frequencyPoint) {
	n, m := br.n, br.m
	pr, pi, qr, qi := real(pt.p)/sigma, imag(pt.p)/sigma, real(pt.q), imag(pt.q)
	prev := make([]ddComplex, n*m)
	for prec := uint(bigSolvePrec); prec <= bigSolveMaxPrec; prec *= 2 {
		f := func(v float64) *big.Float { return new(big.Float).SetPrec(prec).SetFloat64(v) }
		mre, mim := make([]*big.Float, n*n), make([]*big.Float, n*n)
		t := new(big.Float).SetPrec(prec)
		for i := range n {
			for k := range n {
				var e float64
				if br.e != nil {
					e = br.e[i*n+k]
				} else if i == k {
					e = 1
				}
				av := br.a[i*n+k] / sigma
				re, im := f(pr), f(pi)
				re.Mul(re, f(e)).Add(re, t.Mul(f(qr), f(av)))
				im.Mul(im, f(e)).Add(im, t.Mul(f(qi), f(av)))
				mre[i*n+k], mim[i*n+k] = re, im
			}
		}
		xre, xim := make([]*big.Float, n*m), make([]*big.Float, n*m)
		for i, v := range br.b[:n*m] {
			xre[i], xim[i] = f(math.Ldexp(v, -bExp[i%m])), f(0)
		}
		if !bigLUSolve(mre, mim, xre, xim, n, m, prec) {
			return
		}
		copy(prev, x)
		for i := range x {
			x[i] = ddComplex{bigDD(xre[i]), bigDD(xim[i])}
		}
		if prec == bigSolvePrec {
			continue
		}
		done := true
		for j := range m {
			for i := range br.p {
				var wd, wx float64
				for k, ck := range br.c[i*n : (i+1)*n] {
					wd += math.Abs(ck) * x[k*m+j].sub(prev[k*m+j]).abs1()
					wx += math.Abs(ck) * x[k*m+j].abs1()
				}
				done = done && wd <= ddRefineTol*wx
			}
		}
		if done {
			return
		}
	}
}

// bigLUSolve overwrites the n×m (xre, xim) with the GEPP solution of the
// complex system (mre, mim) at precision prec, destroying (mre, mim). It
// reports false at an exactly zero pivot.
func bigLUSolve(mre, mim, xre, xim []*big.Float, n, m int, prec uint) bool {
	nf := func() *big.Float { return new(big.Float).SetPrec(prec) }
	abs1 := func(i int) float64 {
		a, _ := mre[i].Float64()
		b, _ := mim[i].Float64()
		return math.Abs(a) + math.Abs(b)
	}
	t, u, d, fr, fi := nf(), nf(), nf(), nf(), nf()
	ire, iim := nf(), nf()
	bigCMul := func(zr, zi, ar, ai, br, bi *big.Float) {
		t.Mul(ar, br)
		u.Mul(ai, bi)
		re := nf().Sub(t, u)
		t.Mul(ar, bi)
		u.Mul(ai, br)
		zi.Add(t, u)
		zr.Set(re)
	}
	for k := range n {
		piv, best := k, abs1(k*n+k)
		for i := k + 1; i < n; i++ {
			if v := abs1(i*n + k); v > best {
				piv, best = i, v
			}
		}
		if mre[piv*n+k].Sign() == 0 && mim[piv*n+k].Sign() == 0 {
			return false
		}
		if piv != k {
			for j := range n {
				mre[k*n+j], mre[piv*n+j] = mre[piv*n+j], mre[k*n+j]
				mim[k*n+j], mim[piv*n+j] = mim[piv*n+j], mim[k*n+j]
			}
			for j := range m {
				xre[k*m+j], xre[piv*m+j] = xre[piv*m+j], xre[k*m+j]
				xim[k*m+j], xim[piv*m+j] = xim[piv*m+j], xim[k*m+j]
			}
		}
		d.Mul(mre[k*n+k], mre[k*n+k]).Add(d, t.Mul(mim[k*n+k], mim[k*n+k]))
		ire.Quo(mre[k*n+k], d)
		iim.Quo(mim[k*n+k], d).Neg(iim)
		for i := k + 1; i < n; i++ {
			if mre[i*n+k].Sign() == 0 && mim[i*n+k].Sign() == 0 {
				continue
			}
			bigCMul(fr, fi, mre[i*n+k], mim[i*n+k], ire, iim)
			for j := k + 1; j < n; j++ {
				if mre[k*n+j].Sign() == 0 && mim[k*n+j].Sign() == 0 {
					continue
				}
				zr, zi := nf(), nf()
				bigCMul(zr, zi, fr, fi, mre[k*n+j], mim[k*n+j])
				mre[i*n+j].Sub(mre[i*n+j], zr)
				mim[i*n+j].Sub(mim[i*n+j], zi)
			}
			for j := range m {
				zr, zi := nf(), nf()
				bigCMul(zr, zi, fr, fi, xre[k*m+j], xim[k*m+j])
				xre[i*m+j].Sub(xre[i*m+j], zr)
				xim[i*m+j].Sub(xim[i*m+j], zi)
			}
		}
		mre[k*n+k], mim[k*n+k] = nf().Set(ire), nf().Set(iim)
	}
	for i := n - 1; i >= 0; i-- {
		for c := range m {
			vr, vi := nf().Set(xre[i*m+c]), nf().Set(xim[i*m+c])
			for j := i + 1; j < n; j++ {
				zr, zi := nf(), nf()
				bigCMul(zr, zi, mre[i*n+j], mim[i*n+j], xre[j*m+c], xim[j*m+c])
				vr.Sub(vr, zr)
				vi.Sub(vi, zi)
			}
			bigCMul(xre[i*m+c], xim[i*m+c], vr, vi, mre[i*n+i], mim[i*n+i])
		}
	}
	return true
}

// bigDD rounds v to double-double.
func bigDD(v *big.Float) dd {
	hi, _ := v.Float64()
	lo, _ := new(big.Float).SetPrec(v.Prec()).Sub(v, new(big.Float).SetFloat64(hi)).Float64()
	return quickTwoSum(hi, lo)
}

// ddCorrect solves for the correction from the residual r in place, adds it
// to x and reports whether it is below ddRefineTol in every response entry.
func ddCorrect(lu []ddComplex, perm []int, r, x []ddComplex, br *balancedRealization) bool {
	n, m := br.n, br.m
	ddLUSolve(lu, perm, r, n, m)
	done := true
	for j := range m {
		for i := range br.p {
			var wd, wx float64
			for k, ck := range br.c[i*n : (i+1)*n] {
				wd += math.Abs(ck) * r[k*m+j].abs1()
				wx += math.Abs(ck) * x[k*m+j].abs1()
			}
			done = done && wd <= ddRefineTol*wx
		}
	}
	for i, v := range r {
		x[i] = x[i].add(v)
	}
	return done
}

// evalFrLFTFrozenInto sets ws.g to G(s) by closing the delay channels with
// their values at s, K = Δ(I-D22Δ)⁻¹ = (I-ΔD22)⁻¹Δ, and solving the complex
// realization (sE - A - B2·K·C2, B1 + B2·K·D21, C1 + D12·K·C2, D11 + D12·K·D21)
// once; descriptor models off the plain point solve it as
// c·(pE + qA − c·B2·K·C2)⁻¹, c = −q, with the point's exact p and q. Unlike
// the H-then-LFT form it stays regular at poles of the delay-free plant that
// the delay loop moves, such as an integrator inside it. Where a pivot of
// the solve is below 1/refineCondition of the pencil, frozenRefine refines
// it against the factored loop.
func evalFrLFTFrozenInto(ws *lftWorkspace, pt frequencyPoint, N, p, m int) error {
	br := &ws.bd.balancedRealization
	n, mN := br.n, m+N
	nm := n + m
	if ws.frozen == nil {
		ws.frozen = make([]complex128, 2*N*N+N*nm+2*n*n+2*n*m)
	}
	buf := ws.frozen
	clear(buf)
	take := func(k int) []complex128 {
		out := buf[:k:k]
		buf = buf[k:]
		return out
	}
	K, lhs, T, pencil, x := take(N*N), take(N*N), take(N*nm), take(n*n), take(n*m)
	lu, r := take(n*n), take(n*m)
	for i := range N {
		K[i*N+i] = ws.delta[i]
		for j := range N {
			lhs[i*N+j] = -ws.delta[i] * complex(br.d[(p+i)*br.dStride+m+j], 0)
		}
		lhs[i*N+i] += 1
	}
	if err := cSolveInPlace(lhs, K, N, N); err != nil {
		return err
	}
	for i := range N {
		for k := range N {
			kik := K[i*N+k]
			if kik == 0 {
				continue
			}
			row := p + k
			for j := range n {
				T[i*nm+j] += kik * complex(br.c[row*n+j], 0)
			}
			for j := range m {
				T[i*nm+n+j] += kik * complex(br.d[row*br.dStride+j], 0)
			}
		}
	}
	scaled := !pt.isPlain() && br.e != nil
	for i := range n {
		for j := range n {
			a := br.a[i*n+j]
			var v complex128
			switch {
			case scaled:
				e := br.e[i*n+j]
				v = complex(real(pt.p)*(e-a), imag(pt.p)*(e+a))
			case br.e != nil:
				v = -complex(a, 0) + pt.value()*complex(br.e[i*n+j], 0)
			case i == j && !pt.isPlain():
				v = pt.shift(a)
			default:
				v = -complex(a, 0)
				if i == j {
					v += pt.value()
				}
			}
			pencil[i*n+j] = v
		}
		for j := range m {
			x[i*m+j] = complex(br.b[i*mN+j], 0)
		}
		for k := range N {
			b2 := complex(br.b[i*mN+m+k], 0)
			if b2 == 0 {
				continue
			}
			b2c := b2
			if scaled {
				b2c *= pt.scale()
			}
			for j := range n {
				pencil[i*n+j] -= b2c * T[k*nm+j]
			}
			for j := range m {
				x[i*m+j] += b2 * T[k*nm+n+j]
			}
		}
	}
	if n > 0 {
		copy(lu, pencil)
		growth, err := cSolveGrowthInPlace(pencil, x, n, m)
		if err != nil {
			return err
		}
		if growth > refineCondition {
			ws.frozenRefine(pt, K, lu, x, r, n, p, m, N, scaled)
		}
		if scaled {
			for i := range x {
				x[i] *= pt.scale()
			}
		}
	}
	for i := range p {
		for j := range m {
			v := complex(br.d[i*br.dStride+j], 0)
			for k := range N {
				v += complex(br.d[i*br.dStride+m+k], 0) * T[k*nm+n+j]
			}
			for l := range n {
				c := complex(br.c[i*n+l], 0)
				for k := range N {
					c += complex(br.d[i*br.dStride+m+k], 0) * T[k*nm+l]
				}
				v += c * x[l*m+j]
			}
			ws.g[i*m+j] = v
		}
	}
	return nil
}

// frozenRefine refines x, evalFrLFTFrozenInto's solve at pt, against its
// closed-loop pencil with the loop B2·K·C2 kept factored, given lu, the
// pencil as formed, to factor. Forming B2·K·C2 rounds the pencil by
// ε|B2||K||C2|, which next to a closed-loop pole costs ε/d relative accuracy
// at distance d, where the rank-N loop that the LFT keeps does not.
func (ws *lftWorkspace) frozenRefine(pt frequencyPoint, K, lu, x, r []complex128, n, p, m, N int, scaled bool) {
	if ws.frozenPiv == nil {
		ws.frozenPiv = make([]int, n)
		ws.frozenLoop = make([]compensatedComplex, 2*N)
	}
	piv := ws.frozenPiv
	if !cLUFactor(lu, piv, n) {
		return
	}
	kappa, mu := complex(1, 0), complex(1, 0)
	switch {
	case scaled:
		mu = pt.scale()
	case !pt.isPlain() && ws.bd.e == nil:
		kappa, mu = pt.scale(), pt.scale()
	}
	ik := crecip(kappa)
	for step := range maxRefineSteps {
		ws.frozenResidual(pt, K, x, r, n, p, m, N, kappa, mu)
		if kappa != 1 {
			for i := range r {
				r[i] *= ik
			}
		}
		cLUSolve(lu, piv, r, n, m)
		var dMax, xMax float64
		for i, v := range r {
			dMax = max(dMax, cabs1(v))
			xMax = max(xMax, cabs1(x[i]))
		}
		if step == 0 && dMax <= refineCondition*eps()*xMax {
			return
		}
		xMax = 0
		for i, v := range r {
			x[i] += v
			xMax = max(xMax, cabs1(x[i]))
		}
		if dMax <= refineStop*xMax {
			return
		}
	}
}

// frozenResidual sets r = κ·B1 − (pE + qA)·x + B2·K·(κ·D21 + μ·C2·x) in
// compensated arithmetic, κ·r being the residual of evalFrLFTFrozenInto's
// pencil times κ.
func (ws *lftWorkspace) frozenResidual(pt frequencyPoint, K, x, r []complex128, n, p, m, N int, kappa, mu complex128) {
	br := &ws.bd.balancedRealization
	mN := m + N
	v, w := ws.frozenLoop[:N], ws.frozenLoop[N:]
	for j := range m {
		for l := range N {
			var cx compensatedComplex
			for k, c := range br.c[(p+l)*n : (p+l+1)*n] {
				cx.addProd(complex(c, 0), x[k*m+j])
			}
			v[l] = compensatedComplex{}
			v[l].addScaled(mu, cx)
			v[l].addProd(kappa, complex(br.d[(p+l)*br.dStride+j], 0))
		}
		for k := range N {
			w[k] = compensatedComplex{}
			for l := range N {
				w[k].addScaled(K[k*N+l], v[l])
			}
		}
		for i := range n {
			var ax, ex compensatedComplex
			for k, av := range br.a[i*n : (i+1)*n] {
				ax.addProd(complex(av, 0), x[k*m+j])
			}
			if br.e == nil {
				ex.re.s, ex.im.s = real(x[i*m+j]), imag(x[i*m+j])
			} else {
				for k, ev := range br.e[i*n : (i+1)*n] {
					ex.addProd(complex(ev, 0), x[k*m+j])
				}
			}
			var res compensatedComplex
			res.addProd(kappa, complex(br.b[i*mN+j], 0))
			res.addScaled(-pt.p, ex)
			res.addScaled(-pt.q, ax)
			for k := range N {
				if b2 := br.b[i*mN+m+k]; b2 != 0 {
					res.re.addScaled(b2, w[k].re)
					res.im.addScaled(b2, w[k].im)
				}
			}
			r[i*m+j] = complex(res.re.value(), res.im.value())
		}
	}
}

// compensatedComplex is a complex compensatedSum.
type compensatedComplex struct{ re, im compensatedSum }

func (z *compensatedComplex) addProd(a, b complex128) {
	z.re.addProd(real(a), real(b))
	z.re.addProd(-imag(a), imag(b))
	z.im.addProd(real(a), imag(b))
	z.im.addProd(imag(a), real(b))
}

// addScaled adds a times the unrounded value of b.
func (z *compensatedComplex) addScaled(a complex128, b compensatedComplex) {
	z.re.addScaled(real(a), b.re)
	z.re.addScaled(-imag(a), b.im)
	z.im.addScaled(real(a), b.im)
	z.im.addScaled(imag(a), b.re)
}
