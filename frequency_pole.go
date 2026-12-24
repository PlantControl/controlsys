package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// poleResponse is the response entry at one of its poles. Like MATLAB's 1/0
// it is real +Inf; multiplying by a unit-modulus delay factor keeps
// cmplx.IsInf true.
var poleResponse = complex(math.Inf(1), 0)

const (
	poleStepFraction = 1e-5
	// poleResidueTol and poleResidueFloor are the residue test of poleLimit.
	poleResidueTol   = 1e-6
	poleResidueFloor = 1e-10
	poleRelativeTol  = 1e-3
	poleClusterTol   = 1e-6
	// poleClusterSpread allows for the conditioning of a multiple pole's
	// eigenvectors in its eps^{1/k} spread.
	poleClusterSpread = 10
)

// evalWithPoleLimit sets dst to eval(pt), or where eval fails to the
// double-double response. Where that is singular too pt is a pole and dst the
// pole limit (poleLimit), with samples eval cannot solve taken in
// double-double, stepping past a pole cluster at pt where the first step
// fails (poleSpacing's wide).
func evalWithPoleLimit(eval func(frequencyPoint, []complex128) error, sys *System, pt frequencyPoint, dst []complex128) error {
	err := eval(pt, dst)
	if err == nil || errors.Is(err, errNonFinitePencil) {
		return err
	}
	s := pt.value()
	sp, perr := poleSpacing(sys, s)
	if perr != nil {
		return perr
	}
	dd := func(pt frequencyPoint, dst []complex128) bool { return ddResponseInto(sys, pt, dst) }
	if sys.internalDelayCount() > 0 {
		sampler := newDDLFTSampler(sys)
		if !sp.near && sampler.responseInto(pt, dst) {
			return nil
		}
		dd = sampler.responseInto
	} else if dd(pt, dst) {
		return nil
	}
	sample := func(pt frequencyPoint, dst []complex128) error {
		if err := eval(pt, dst); err == nil || !dd(pt, dst) {
			return err
		}
		return nil
	}
	if lerr := poleLimit(sample, sys, s, sp.rho, dst, err); lerr == nil || sp.wide <= sp.rho {
		return lerr
	}
	return poleLimit(sample, sys, s, sp.wide, dst, err)
}

// poleLimit sets dst to the limit of the response at s, a pole of the
// model where eval fails: each entry is the quadratic extrapolation to s of eval
// at s+kδ, k = 1, 2, 3, δ = poleStepFraction·rho, unless kδ·G(s+kδ)
// extrapolates to a nonzero residue, in which case the entry is
// poleResponse. A residue below poleResidueFloor times the largest one is
// rounding from the solve's large state and marks a channel the pole does
// not reach. Finite entries carry an extrapolation error of order (δ/rho)³
// plus rounding of order eps·(rho/δ)^q from a pole of order q; for q > 1
// they are instead quartic extrapolations from five points with
// δ = rho·eps^{1/(q+5)}, which balances the two. When eval also fails off s
// the model is singular everywhere and singularErr is returned.
func poleLimit(eval func(frequencyPoint, []complex128) error, sys *System, s complex128, rho float64, dst []complex128, singularErr error) error {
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

func dcPoint(sys *System) complex128 {
	if sys.IsContinuous() {
		return 0
	}
	return 1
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
			delta[j] = delayFactor(s, tau)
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
// (poleSpacing, growCluster) keeps it: its gates were tuned on those
// eigenvalues, and the balance-first ones move a graded model's verdicts.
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
		if dMax <= math.Sqrt(eps())*xMax {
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

const (
	unitRoundoff   = 0x1p-53
	ddUnitRoundoff = 0x1p-104
)

// l2 accumulates a Euclidean norm without overflow or underflow, as LAPACK
// dlassq.
type l2 struct{ scale, ssq float64 }

func (a *l2) add(v float64) {
	v = math.Abs(v)
	if v == 0 {
		return
	}
	if a.scale < v {
		a.ssq = 1 + a.ssq*(a.scale/v)*(a.scale/v)
		a.scale = v
	} else {
		a.ssq += (v / a.scale) * (v / a.scale)
	}
}

func (a *l2) addC(v complex128) {
	a.add(real(v))
	a.add(imag(v))
}

func (a l2) norm() float64 { return a.scale * math.Sqrt(a.ssq) }
