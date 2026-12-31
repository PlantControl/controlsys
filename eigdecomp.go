package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/mat"
)

// decomposeByEigenvalues splits sys additively, G = G1 + G2, where G1 holds the
// finite eigenvalues that isGroup1 accepts and G2 the rest with the infinite
// ones. feedthroughInGroup1 puts D in G1 instead of G2. A sum that does not
// match the response of sys comes with ErrAccuracyUnverified, where MATLAB
// warns. op names the exported caller for errors.
func decomposeByEigenvalues(op string, sys *System, isGroup1 func(complex128) bool, feedthroughInGroup1 bool) (group1, group2 *System, err error) {
	if err := requireFiniteSystem(op, sys); err != nil {
		return nil, nil, err
	}
	group1, group2, sure, err := decomposeModes(sys, isGroup1)
	if err != nil {
		return nil, nil, fmt.Errorf("%s: %w", op, err)
	}
	if !sure && (sys.leaksPolynomial(group2) || !sys.splitMatchesResponse(group1, group2)) {
		err = fmt.Errorf("%s: the parts do not add up to the model's response: %w", op, ErrAccuracyUnverified)
	}
	if feedthroughInGroup1 {
		group1.D, group2.D = group2.D, group1.D
	}
	return group1, group2, err
}

// leaksPolynomial reports whether part of a proper sys is improper: the
// residue of a stiff pole has moved to the infinite modes.
func (sys *System) leaksPolynomial(part *System) bool {
	if !part.IsDescriptor() {
		return false
	}
	if _, err := part.weierstrassReduce(); !errors.Is(err, ErrImproperModel) {
		return false
	}
	proper, err := sys.isProper()
	return err == nil && proper
}

// splitPeakShare is the largest error, relative to the response at a point,
// that the rounding of a peak elsewhere excuses in the sum of the parts. A
// cluster on the stability boundary has a peak of 1/d^k at distance d, whose
// rounding hid errors of whole percents away from it.
const splitPeakShare = 1e-6

// splitMatchesResponse reports whether the responses of parts add up to that
// of sys at the points of formMatchesResponse.
func (sys *System) splitMatchesResponse(parts ...*System) bool {
	var poles []complex128
	evals := make([]frequencyEvaluator, len(parts))
	for k, part := range parts {
		p, err := part.Poles()
		if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			return false
		}
		poles, evals[k] = append(poles, p...), newFrequencyEvaluator(part)
	}
	match, _ := compareForm(sys, func(s complex128) [][]complex128 {
		var sum [][]complex128
		for _, e := range evals {
			g, err := e.eval(s)
			if err != nil {
				return nil
			}
			if sum == nil {
				sum = g
				continue
			}
			for i, row := range g {
				for j, v := range row {
					sum[i][j] += v
				}
			}
		}
		return sum
	}, poles, poles, 1, splitPeakShare)
	return match
}

func modesAllInGroup2(policy realizationTransformPolicy, sys *System) (group1, group2 *System, err error) {
	group1, err = policy.zeroOrderZeroFeedthrough()
	if err != nil {
		return nil, nil, err
	}
	return group1, sys.Copy(), nil
}

func modesAllInGroup1(policy realizationTransformPolicy, group1 *System) (*System, *System, error) {
	group2, err := policy.zeroOrderOriginalFeedthrough()
	if err != nil {
		return nil, nil, err
	}
	return group1, group2, nil
}

// keepsPoles reports whether the parts have n finite poles, each in its part.
func keepsPoles(n int, group1, group2 *System, isGroup1 func(complex128) bool) bool {
	p1, err1 := group1.Poles()
	p2, err2 := group2.Poles()
	for _, err := range []error{err1, err2} {
		if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			return false
		}
	}
	return len(p1)+len(p2) == n && !slices.ContainsFunc(p2, isGroup1)
}

// decomposeModes is decomposeByEigenvalues with D in G2 and the sum unchecked:
// by the ordered Schur form of the explicit form, or by the generalized one when
// E is singular or its fold inaccurate. sure reports that rounding cannot have
// moved the sum: a pole's distance from the stability boundary dwarfs it.
func decomposeModes(sys *System, isGroup1 func(complex128) bool) (group1, group2 *System, sure bool, err error) {
	if sys.HasDelay() {
		return nil, nil, false, fmt.Errorf("delayed model; use Pade or AbsorbDelay first: %w", ErrDelayUnsupported)
	}
	rounding := eps()
	if sys.IsDescriptor() {
		var lu mat.LU
		lu.Factorize(sys.E)
		rounding *= lu.Cond()
		// Folding a nearly subnormal entry of B loses its digits.
		for _, v := range denseCopy(sys.B).RawMatrix().Data {
			if v != 0 && math.Abs(v) < 0x1p-900 {
				rounding = math.Inf(1)
			}
		}
		if descriptorERankDeficient(sys.E) && sys.recoveredPencil() == nil {
			group1, group2, err = decomposeGeneralized(sys, isGroup1)
			return group1, group2, false, err
		}
		if descriptorFoldInaccurate(sys.E) {
			group1, group2, err = decomposeGeneralized(sys, isGroup1)
			if err == nil && keepsPoles(sys.n(), group1, group2, isGroup1) && sys.splitMatchesResponse(group1, group2) {
				return group1, group2, true, nil
			}
		}
		if sys, err = sys.nonsingularFold(); sys == nil {
			return nil, nil, false, err
		}
	}
	policy := newRealizationTransformPolicy(sys)
	n, m, p := sys.Dims()
	if n == 0 {
		group1, group2, err = modesAllInGroup2(policy, sys)
		return group1, group2, true, err
	}

	br := newReduceBalancedRealization(sys, n, m, p)
	balanced := &System{A: mat.NewDense(n, n, br.a), B: newDense(n, m), C: newDense(p, n), D: sys.D, Dt: sys.Dt}
	if m > 0 {
		balanced.B = mat.NewDense(n, m, br.b)
	}
	if p > 0 {
		balanced.C = mat.NewDense(p, n, br.c)
	}
	t, z, err := modalSchur(balanced)
	if err != nil {
		return nil, nil, false, err
	}
	n1, err := orderSchurGroupFirst(t, z, n, isGroup1)
	if err != nil {
		return nil, nil, false, err
	}
	rounding *= mat.Norm(mat.NewDense(n, n, t), 2)
	margin := math.Inf(1)
	for _, ev := range schurEigenvaluesRaw(t, n) {
		if sys.Dt == 0 {
			margin = min(margin, math.Abs(real(ev)))
		} else {
			margin = min(margin, math.Abs(cmplx.Abs(ev)-1))
		}
	}
	margin *= 1e-9
	if n1 == 0 {
		group1, group2, err = modesAllInGroup2(policy, sys)
		return group1, group2, rounding <= margin, err
	}
	if n1 == n {
		group1, group2, err = modesAllInGroup1(policy, policy.copyWithZeroFeedthrough())
		return group1, group2, rounding <= margin, err
	}

	x, err := separateSchurBlocks(t, n, n1, "decomposition")
	if err != nil {
		return nil, nil, false, err
	}
	n2 := n - n1
	bt, ct := modalInputOutput(balanced, z, n, m, p)
	xGen := blas64.General{Rows: n1, Cols: n2, Stride: n2, Data: x}
	spread := 1 + blas64.Nrm2(blas64.Vector{N: len(x), Data: x, Inc: 1})
	rounding *= spread * spread

	B1 := extractModalBlock(bt, m, 0, n1, 0, m)
	B2 := extractModalBlock(bt, m, n1, n, 0, m)
	if m > 0 {
		blas64.Gemm(blas.NoTrans, blas.NoTrans, -1, xGen, B2.RawMatrix(), 1, B1.RawMatrix())
	}

	C1 := extractModalBlock(ct, n, 0, p, 0, n1)
	C2 := extractModalBlock(ct, n, 0, p, n1, n)
	if p > 0 {
		blas64.Gemm(blas.NoTrans, blas.NoTrans, 1, C1.RawMatrix(), xGen, 1, C2.RawMatrix())
	}
	sys1, err := policy.resultWithZeroFeedthrough(extractModalBlock(t, n, 0, n1, 0, n1), B1, C1)
	if err != nil {
		return nil, nil, false, err
	}
	sys2, err := policy.resultWithOriginalFeedthrough(extractModalBlock(t, n, n1, n, n1, n), B2, C2)
	if err != nil {
		return nil, nil, false, err
	}
	return sys1, sys2, rounding <= margin, nil
}

// descriptorFoldInaccurate reports whether E has a 1-norm condition
// estimate of illConditionedECond or more, full rank or not: the ordered
// Schur form of the LU fold E⁻¹A then smears the stiff direction over the
// slow modes (at cond 1e15 a 1e-1 error of G1 + G2), and the generalized
// Schur form of (A, E) splits them instead, as TransferFunction does.
func descriptorFoldInaccurate(E *mat.Dense) bool {
	var lu mat.LU
	lu.Factorize(E)
	return !(lu.Cond() < illConditionedECond)
}

// decomposeGeneralized splits a singular-E descriptor with the ordered
// generalized Schur form Qᵀ(A, E)Z = (S, T), selected finite eigenvalues
// leading, then removes the coupling blocks with the generalized Sylvester
// equation S11 R - L S22 = -S12, T11 R - L T22 = -T12. G1 is returned explicit
// (T11 is nonsingular); G2 keeps E = T22. The infinite structure is deflated
// to the trailing block first (deflateInfinite), so QZ never has to resolve
// an infinite Jordan chain, which it does only to |β|/|α| ~ ε^(1/k).
func decomposeGeneralized(sys *System, isGroup1 func(complex128) bool) (group1, group2 *System, err error) {
	a, e, qd, zd, nf, _, ok := deflateInfinite(sys.A, sys.E)
	if !ok {
		return nil, nil, fmt.Errorf("singular pencil (A, E): %w", ErrDescriptorSingular)
	}
	policy := newRealizationTransformPolicy(sys)
	if nf == 0 {
		return modesAllInGroup2(policy, sys)
	}
	selct := func(ar, ai, b float64) bool {
		return b != 0 && isGroup1(complex(ar/b, ai/b))
	}
	s, t, q, z, n1, recip, err := deflatedSchur(a, e, qd, zd, nf, selct, false)
	if err != nil {
		return nil, nil, err
	}
	if n1 == 0 {
		return modesAllInGroup2(policy, sys)
	}
	return splitGeneralizedSchur(policy, sys, s, t, q, z, n1, recip)
}

// descriptorERankDeficient reports whether E fails MATLAB rank
// (eRankDeficient).
func descriptorERankDeficient(E *mat.Dense) bool {
	var lu mat.LU
	lu.Factorize(E)
	return eRankDeficient(E, &lu)
}

// deflatedSchur completes the deflation Qdᵀ(A, E)Zd = (a, e) of
// deflateInfinite (finite block nf leading) to a generalized Schur form
// Qᵀ(A, E)Z = (S, T): the finite block by orderedQZ, its n1 eigenvalues
// selected by selct leading, and the infinite block by QZ on its own, so the
// exact block structure is kept. When n1 is 0 the form is built only if
// full is set.
func deflatedSchur(a, e, qd, zd *mat.Dense, nf int, selct func(ar, ai, b float64) bool, full bool) (s, t, q, z []float64, n1 int, recip bool, err error) {
	n := a.RawMatrix().Rows
	ninf := n - nf
	sf := make([]float64, nf*nf)
	tf := make([]float64, nf*nf)
	qf := make([]float64, nf*nf)
	zf := make([]float64, nf*nf)
	alphar := make([]float64, n)
	alphai := make([]float64, n)
	beta := make([]float64, n)
	aRaw, eRaw := a.RawMatrix(), e.RawMatrix()
	if nf > 0 {
		var ok bool
		n1, recip, ok = orderedQZ(nf, blas64.General{Rows: nf, Cols: nf, Stride: aRaw.Stride, Data: aRaw.Data},
			blas64.General{Rows: nf, Cols: nf, Stride: eRaw.Stride, Data: eRaw.Data}, selct, sf, tf, qf, zf, alphar[:nf], alphai[:nf], beta[:nf])
		if !ok {
			return nil, nil, nil, nil, 0, false, fmt.Errorf("ordered generalized Schur failed: %w", ErrSchurFailed)
		}
	}
	if n1 == 0 && !full {
		return nil, nil, nil, nil, 0, false, nil
	}

	s = make([]float64, n*n)
	t = make([]float64, n*n)
	q = make([]float64, n*n)
	z = make([]float64, n*n)
	copyStrided(s, n, sf, nf, nf, nf)
	copyStrided(t, n, tf, nf, nf, nf)
	qfGen := blas64.General{Rows: nf, Cols: nf, Stride: nf, Data: qf}
	zfGen := blas64.General{Rows: nf, Cols: nf, Stride: nf, Data: zf}
	qdRaw, zdRaw := qd.RawMatrix(), zd.RawMatrix()
	if nf > 0 {
		blas64.Gemm(blas.NoTrans, blas.NoTrans, 1, blas64.General{Rows: n, Cols: nf, Stride: qdRaw.Stride, Data: qdRaw.Data}, qfGen,
			0, blas64.General{Rows: n, Cols: nf, Stride: n, Data: q})
		blas64.Gemm(blas.NoTrans, blas.NoTrans, 1, blas64.General{Rows: n, Cols: nf, Stride: zdRaw.Stride, Data: zdRaw.Data}, zfGen,
			0, blas64.General{Rows: n, Cols: nf, Stride: n, Data: z})
	}
	if ninf > 0 {
		si := make([]float64, ninf*ninf)
		ti := make([]float64, ninf*ninf)
		qi := make([]float64, ninf*ninf)
		zi := make([]float64, ninf*ninf)
		copyStrided(si, ninf, aRaw.Data[nf*aRaw.Stride+nf:], aRaw.Stride, ninf, ninf)
		copyStrided(ti, ninf, eRaw.Data[nf*eRaw.Stride+nf:], eRaw.Stride, ninf, ninf)
		first, second := si, ti
		if recip {
			first, second = ti, si
		}
		bwork := make([]bool, ninf)
		var query [1]float64
		ar, ai, b := alphar[nf:], alphai[nf:], beta[nf:]
		impl.Dgges(lapack.SchurHess, lapack.SchurHess, lapack.SortNone, nil, ninf, first, ninf, second, ninf,
			ar, ai, b, qi, ninf, zi, ninf, query[:], -1, bwork)
		work := make([]float64, int(query[0]))
		if _, ok := impl.Dgges(lapack.SchurHess, lapack.SchurHess, lapack.SortNone, nil, ninf, first, ninf, second, ninf,
			ar, ai, b, qi, ninf, zi, ninf, work, len(work), bwork); !ok {
			return nil, nil, nil, nil, 0, false, fmt.Errorf("generalized Schur of the infinite part failed: %w", ErrSchurFailed)
		}
		copyStrided(s[nf*n+nf:], n, si, ninf, ninf, ninf)
		copyStrided(t[nf*n+nf:], n, ti, ninf, ninf, ninf)
		qiGen := blas64.General{Rows: ninf, Cols: ninf, Stride: ninf, Data: qi}
		ziGen := blas64.General{Rows: ninf, Cols: ninf, Stride: ninf, Data: zi}
		blas64.Gemm(blas.NoTrans, blas.NoTrans, 1, blas64.General{Rows: n, Cols: ninf, Stride: qdRaw.Stride, Data: qdRaw.Data[nf:]}, qiGen,
			0, blas64.General{Rows: n, Cols: ninf, Stride: n, Data: q[nf:]})
		blas64.Gemm(blas.NoTrans, blas.NoTrans, 1, blas64.General{Rows: n, Cols: ninf, Stride: zdRaw.Stride, Data: zdRaw.Data[nf:]}, ziGen,
			0, blas64.General{Rows: n, Cols: ninf, Stride: n, Data: z[nf:]})
		if nf == 0 {
			return s, t, q, z, n1, recip, nil
		}
		tmp := make([]float64, nf*ninf)
		tmpGen := blas64.General{Rows: nf, Cols: ninf, Stride: ninf, Data: tmp}
		for _, pair := range [2]struct {
			src blas64.General
			dst []float64
		}{{blas64.General{Rows: nf, Cols: ninf, Stride: aRaw.Stride, Data: aRaw.Data[nf:]}, s[nf:]},
			{blas64.General{Rows: nf, Cols: ninf, Stride: eRaw.Stride, Data: eRaw.Data[nf:]}, t[nf:]}} {
			blas64.Gemm(blas.Trans, blas.NoTrans, 1, qfGen, pair.src, 0, tmpGen)
			blas64.Gemm(blas.NoTrans, blas.NoTrans, 1, tmpGen, ziGen, 0, blas64.General{Rows: nf, Cols: ninf, Stride: n, Data: pair.dst})
		}
	}
	return s, t, q, z, n1, recip, nil
}

// deflateInfinite reduces the regular pencil (A, E) by orthogonal Q, Z to
// Qᵀ(A, E)Z = ([Af Ax; 0 A∞], [Ef Ex; 0 N]), Ef nonsingular and the
// trailing n − nf eigenvalues all infinite (A∞ nonsingular, N nilpotent),
// with the staircase of Van Dooren: compress the rows of E to expose its
// null space, compress the matching rows of A onto the trailing columns,
// and repeat on the leading block until its E is nonsingular. The rank of
// E is MATLAB's; an index-1 pencil, whose A is nonsingular between the null
// spaces of E, stops there. Deeper blocks carry the rounding of the levels
// above, which loss bounds in units of ε. A pencil that a level finds
// singular sets ok false.
func deflateInfinite(A, E *mat.Dense) (a, e, q, z *mat.Dense, nf int, loss float64, ok bool) {
	n, _ := A.Dims()
	a, e, q, z = mat.DenseCopyOf(A), mat.DenseCopyOf(E), eyeDense(n), eyeDense(n)
	normA, normE := mat.Norm(A, 2), mat.Norm(E, 2)
	loss = 1
	k := n
	for k > 0 {
		var svd mat.SVD
		if !svd.Factorize(e.Slice(0, k, 0, k), mat.SVDFull) {
			return nil, nil, nil, nil, 0, 0, false
		}
		sv := svd.Values(nil)
		r := 0
		if k == n {
			r = matlabRank(sv)
		} else {
			r = rankAtGap(sv, float64(n)*eps()*normE)
		}
		d := k - r
		if d == 0 {
			break
		}
		if r > 0 {
			loss = max(loss, normE/sv[r-1])
		}
		var u, v mat.Dense
		svd.UTo(&u)
		svd.VTo(&v)
		applyLeft(a, &u, k)
		applyLeft(e, &u, k)
		applyRight(q, &u, k)
		for i := r; i < k; i++ {
			for j := range k {
				e.Set(i, j, 0)
			}
		}
		var null mat.Dense
		null.Mul(a.Slice(r, k, 0, k), v.Slice(0, k, r, k))
		var nullSVD mat.SVD
		index1 := k == n && nullSVD.Factorize(&null, mat.SVDNone) && nullSVD.Values(nil)[d-1] > math.Sqrt(eps())*normA

		// Rows r..k of A, by an orthogonal Zk, become [0 R].
		var svdA mat.SVD
		if !svdA.Factorize(a.Slice(r, k, 0, k), mat.SVDFullV) {
			return nil, nil, nil, nil, 0, 0, false
		}
		sa := svdA.Values(nil)
		if !(sa[d-1] > 10*float64(n)*eps()*normA) {
			return nil, nil, nil, nil, 0, 0, false
		}
		loss *= max(1, normA/sa[d-1])
		var w mat.Dense
		svdA.VTo(&w)
		zk := mat.NewDense(k, k, nil)
		for i := range k {
			for j := range k {
				zk.Set(i, (j+r)%k, w.At(i, j))
			}
		}
		applyRight(a, zk, k)
		applyRight(e, zk, k)
		applyRight(z, zk, k)
		for i := r; i < k; i++ {
			for j := range r {
				a.Set(i, j, 0)
			}
		}
		k = r
		if index1 {
			break
		}
	}
	return a, e, q, z, k, loss, true
}

// rankAtGap is the rank by the widest gap of the descending singular values sv
// between unit and 1e7·unit: the rounding a level of the staircase leaves can
// reach far above unit, and a finite pole near infinity far below the rest.
func rankAtGap(sv []float64, unit float64) int {
	top := 1e7 * unit
	at := func(i int) float64 {
		if i < len(sv) {
			return min(max(sv[i], unit), top)
		}
		return unit
	}
	rank, widest, above := 0, 0.0, top
	for i := 0; i <= len(sv); i++ {
		if gap := above / at(i); gap >= widest && (gap > 1 || i == 0) {
			rank, widest = i, gap
		}
		above = at(i)
	}
	return rank
}

// applyLeft overwrites the leading k rows of m by uᵀ times them.
func applyLeft(m, u *mat.Dense, k int) {
	_, c := m.Dims()
	var t mat.Dense
	t.Mul(u.T(), m.Slice(0, k, 0, c))
	m.Slice(0, k, 0, c).(*mat.Dense).Copy(&t)
}

// applyRight overwrites the leading k columns of m by them times v.
func applyRight(m, v *mat.Dense, k int) {
	r, _ := m.Dims()
	var t mat.Dense
	t.Mul(m.Slice(0, r, 0, k), v)
	m.Slice(0, r, 0, k).(*mat.Dense).Copy(&t)
}

// splitGeneralizedSchur decouples the n1 leading modes of the generalized
// Schur form Qᵀ(A, E)Z = (S, T) of orderedQZ (recip as it returns) from the
// rest; see decomposeGeneralized. A cut inside a 2×2 block (S or T
// nonzero at (n1, n1−1), as Dgges leaves for a near-defective real pair it
// reports as two real eigenvalues, reference LAPACK alike) returns
// ErrSchurFailed for every caller.
func splitGeneralizedSchur(policy realizationTransformPolicy, sys *System, s, t, q, z []float64, n1 int, recip bool) (group1, group2 *System, err error) {
	n, m, p := sys.Dims()
	n2 := n - n1
	if splitsQZBlock(s, t, n, n1) {
		return nil, nil, errModesInseparable()
	}

	bq := make([]float64, n*m)
	cz := make([]float64, p*n)
	bRaw, cRaw := sys.B.RawMatrix(), sys.C.RawMatrix()
	qGen := blas64.General{Rows: n, Cols: n, Stride: n, Data: q}
	zGen := blas64.General{Rows: n, Cols: n, Stride: n, Data: z}
	if m > 0 {
		blas64.Gemm(blas.Trans, blas.NoTrans, 1, qGen, blas64.General{Rows: n, Cols: m, Stride: bRaw.Stride, Data: bRaw.Data},
			0, blas64.General{Rows: n, Cols: m, Stride: m, Data: bq})
	}
	if p > 0 {
		blas64.Gemm(blas.NoTrans, blas.NoTrans, 1, blas64.General{Rows: p, Cols: n, Stride: cRaw.Stride, Data: cRaw.Data}, zGen,
			0, blas64.General{Rows: p, Cols: n, Stride: n, Data: cz})
	}

	var r, l []float64
	if n2 > 0 {
		r = make([]float64, n1*n2)
		l = make([]float64, n1*n2)
		for i := range n1 {
			for j := range n2 {
				r[i*n2+j] = -s[i*n+n1+j]
				l[i*n2+j] = -t[i*n+n1+j]
			}
		}
		scale, ok := qzSylvester(n, n1, recip, s, t, r, l)
		if !ok || scale < 1e-12 {
			return nil, nil, errModesInseparable()
		}
		for i := range r {
			r[i] /= scale
			l[i] /= scale
		}
		lGen := blas64.General{Rows: n1, Cols: n2, Stride: n2, Data: l}
		rGen := blas64.General{Rows: n1, Cols: n2, Stride: n2, Data: r}
		if m > 0 {
			blas64.Gemm(blas.NoTrans, blas.NoTrans, -1, lGen, blas64.General{Rows: n2, Cols: m, Stride: m, Data: bq[n1*m:]},
				1, blas64.General{Rows: n1, Cols: m, Stride: m, Data: bq})
		}
		if p > 0 {
			blas64.Gemm(blas.NoTrans, blas.NoTrans, 1, blas64.General{Rows: p, Cols: n1, Stride: n, Data: cz}, rGen,
				1, blas64.General{Rows: p, Cols: n2, Stride: n, Data: cz[n1:]})
		}
	}

	A1 := extractModalBlock(s, n, 0, n1, 0, n1)
	B1 := extractModalBlock(bq, m, 0, n1, 0, m)
	if recip {
		var lu mat.LU
		lu.Factorize(extractModalBlock(t, n, 0, n1, 0, n1))
		if err := lu.SolveTo(A1, false, A1); err != nil {
			return nil, nil, fmt.Errorf("retained modes: %w", ErrSchurFailed)
		}
		if m > 0 {
			if err := lu.SolveTo(B1, false, B1); err != nil {
				return nil, nil, fmt.Errorf("retained modes: %w", ErrSchurFailed)
			}
		}
	} else {
		t11 := blas64.Triangular{Uplo: blas.Upper, Diag: blas.NonUnit, N: n1, Stride: n, Data: t}
		blas64.Trsm(blas.Left, blas.NoTrans, 1, t11, A1.RawMatrix())
		if m > 0 {
			blas64.Trsm(blas.Left, blas.NoTrans, 1, t11, B1.RawMatrix())
		}
	}
	group1, err = policy.resultWithZeroFeedthrough(A1, B1, extractModalBlock(cz, n, 0, p, 0, n1))
	if err != nil {
		return nil, nil, err
	}
	if n2 == 0 {
		return modesAllInGroup1(policy, group1)
	}
	group2, err = policy.resultWithOriginalFeedthrough(
		extractModalBlock(s, n, n1, n, n1, n), extractModalBlock(bq, m, n1, n, 0, m), extractModalBlock(cz, n, 0, p, n1, n))
	if err != nil {
		return nil, nil, err
	}
	group2.E = extractModalBlock(t, n, n1, n, n1, n)
	return group1, group2, nil
}

func errModesInseparable() error {
	return fmt.Errorf("retained and discarded modes cannot be separated reliably: %w", ErrSchurFailed)
}

// orderSchurGroupFirst reorders the real Schur form (t, z) so the blocks whose
// eigenvalues satisfy inGroup lead, and returns their total size.
func orderSchurGroupFirst(t, z []float64, n int, inGroup func(complex128) bool) (int, error) {
	work := make([]float64, n)
	placed := 0
	for i := 0; i < n; {
		size := schurBlockSize(t, n, i)
		if !inGroup(schurBlockEigenvalue(t, n, i)) {
			i += size
			continue
		}
		if i != placed {
			if _, _, ok := impl.Dtrexc(lapack.UpdateSchur, n, t, n, z, n, i, placed, work); !ok {
				return 0, fmt.Errorf("reordering the Schur form: %w", ErrSchurFailed)
			}
		}
		// Dtrexc may split a moved 2x2 block (e.g. a double real pole stored as
		// a ±1e-16i pair) into two 1x1 blocks; classify each part.
		end := placed + size
		for j := placed; j < end; {
			bs := schurBlockSize(t, n, j)
			if inGroup(schurBlockEigenvalue(t, n, j)) {
				if j != placed {
					if _, _, ok := impl.Dtrexc(lapack.UpdateSchur, n, t, n, z, n, j, placed, work); !ok {
						return 0, fmt.Errorf("reordering the Schur form: %w", ErrSchurFailed)
					}
				}
				placed += bs
			}
			j += bs
		}
		i += size
	}
	return placed, nil
}

func schurBlockEigenvalue(t []float64, n, i int) complex128 {
	if schurBlockSize(t, n, i) == 2 {
		return schurBlock2x2Eig(t, n, i)
	}
	return complex(t[i*n+i], 0)
}

func schurEigenvaluesRaw(t []float64, n int) []complex128 {
	evals := make([]complex128, n)
	i := 0
	for i < n {
		if i+1 < n && t[(i+1)*n+i] != 0 {
			evals[i], evals[i+1] = schur2x2Eigenvalues(t[i*n+i], t[i*n+i+1], t[(i+1)*n+i], t[(i+1)*n+i+1])
			i += 2
		} else {
			evals[i] = complex(t[i*n+i], 0)
			i++
		}
	}
	return evals
}

// schur2x2Eigenvalues returns the eigenvalues of [a b; c d] via Dlanv2, which
// avoids the trace/determinant cancellation of the quadratic formula. Complex
// pairs come positive imaginary part first, real pairs in descending order.
func schur2x2Eigenvalues(a, b, c, d float64) (complex128, complex128) {
	_, _, _, _, rt1r, rt1i, rt2r, rt2i, _, _ := impl.Dlanv2(a, b, c, d)
	if rt1i == 0 && rt1r < rt2r {
		rt1r, rt2r = rt2r, rt1r
	}
	return complex(rt1r, rt1i), complex(rt2r, rt2i)
}

func isConjugate(a, b complex128) bool {
	return math.Abs(real(a)-real(b)) < 1e-10*math.Max(1, math.Abs(real(a))) &&
		math.Abs(imag(a)+imag(b)) < 1e-10*math.Max(1, math.Abs(imag(a)))
}

// A near-defective 2×2 block can be counted as two real roots
// without a split in S (or T for the reciprocal pencil).
func splitsQZBlock(s, t []float64, n, order int) bool {
	return splitsSchurBlock(s, n, order) || splitsSchurBlock(t, n, order)
}

// orderedQZ writes the generalized Schur form Qᵀ(A, E)Z = (S, T) of the
// n×n pencil (a, e) to s and t, Q to q and Z to z, with eigenvalues
// (α_r + iα_i)/β, ordered so that the n1 selected by selct lead. Dgges,
// like LAPACK DTGEX2, rejects a swap of blocks decided by rounding, also
// for well-separated eigenvalues; the reorder is then retried on the
// reciprocal pencil (E, A), which has the same deflating subspaces, and
// recip is set: S is then upper triangular and T quasi-triangular. The
// retry is kept only when its eigenvalues match the first run's one to
// one within qzRetryTol (chordal), each selected alike; otherwise ok is
// false.
func orderedQZ(n int, a, e blas64.General, selct func(ar, ai, b float64) bool,
	s, t, q, z, alphar, alphai, beta []float64) (n1 int, recip, ok bool) {
	copyStrided(s, n, a.Data, a.Stride, n, n)
	copyStrided(t, n, e.Data, e.Stride, n, n)
	bwork := make([]bool, n)
	var query [1]float64
	impl.Dgges(lapack.SchurHess, lapack.SchurHess, lapack.SortSelected, selct, n, s, n, t, n,
		alphar, alphai, beta, q, n, z, n, query[:], -1, bwork)
	work := make([]float64, int(query[0]))
	n1, ok = impl.Dgges(lapack.SchurHess, lapack.SchurHess, lapack.SortSelected, selct, n, s, n, t, n,
		alphar, alphai, beta, q, n, z, n, work, len(work), bwork)
	if ok || n1 == 0 {
		return n1, false, ok && !splitsQZBlock(s, t, n, n1)
	}

	first := make([]float64, 3*n)
	copy(first, alphar)
	copy(first[n:], alphai)
	copy(first[2*n:], beta)
	reciprocal := func(ar, ai, b float64) bool {
		return selct(qzReciprocal(ar, ai, b))
	}
	copyStrided(s, n, a.Data, a.Stride, n, n)
	copyStrided(t, n, e.Data, e.Stride, n, n)
	n1r, okr := impl.Dgges(lapack.SchurHess, lapack.SchurHess, lapack.SortSelected, reciprocal, n, t, n, s, n,
		alphar, alphai, beta, q, n, z, n, work, len(work), bwork)
	for i := range n {
		alphar[i], alphai[i], beta[i] = qzReciprocal(alphar[i], alphai[i], beta[i])
	}
	if !okr || n1r != n1 || splitsQZBlock(s, t, n, n1) || !qzRetryConsistent(first, alphar, alphai, beta, selct) {
		return n1, false, false
	}
	return n1, true, true
}

// qzReciprocal maps an eigenvalue μ = (α_r + iα_i)/β of the reciprocal
// pencil (E, A) to λ = 1/μ of (A, E), as (α_r, α_i, β) with β ≥ 0.
func qzReciprocal(ar, ai, b float64) (float64, float64, float64) {
	mod := math.Hypot(ar, ai)
	if mod == 0 {
		return b, 0, 0
	}
	return b * (ar / mod), -b * (ai / mod), mod
}

// qzInfiniteTol returns the bound on |β|/|α| below which an eigenvalue of
// the pencil (A, E), with Frobenius norms normA and normE, counts as
// infinite: |λ| ≥ ‖A‖/(ratio·‖E‖), MATLAB's |β| ≤ tol·|α| on the
// norm-scaled pencil. Decomposition uses ratio 100·n·ε, since a
// rank-deficient E leaves rounding-level β, not 0.
func qzInfiniteTol(ratio, normA, normE float64) float64 {
	if normA == 0 {
		return 0
	}
	return ratio * normE / normA
}

func qzInfinite(ar, ai, b, tol float64) bool {
	return math.Abs(b) <= tol*math.Hypot(ar, ai)
}

// matlabRank is MATLAB's rank from the descending singular values sv of a
// square matrix: those above n·eps(σ₁), with eps(σ₁) the float spacing at σ₁.
func matlabRank(sv []float64) int {
	n := len(sv)
	tol := float64(n) * (math.Nextafter(sv[0], math.Inf(1)) - sv[0])
	r := 0
	for r < n && sv[r] > tol {
		r++
	}
	return r
}

// qzSylvester solves S11·R − L·S22 = scale·C, T11·R − L·T22 = scale·F for
// the n1-leading split of the generalized Schur form (s, t) of orderedQZ,
// with C, F given in r, l and overwritten by R, L.
func qzSylvester(n, n1 int, recip bool, s, t, r, l []float64) (scale float64, ok bool) {
	n2 := n - n1
	if recip {
		s, t = t, s
		for i := range r {
			r[i], l[i] = l[i], r[i]
		}
	}
	iwork := make([]int, n+6)
	var query [1]float64
	impl.Dtgsyl(blas.NoTrans, 0, n1, n2, s, n, s[n1*n+n1:], n, r, n2, t, n, t[n1*n+n1:], n, l, n2, query[:], -1, iwork)
	work := make([]float64, max(1, int(query[0])))
	scale, _, ok = impl.Dtgsyl(blas.NoTrans, 0, n1, n2, s, n, s[n1*n+n1:], n, r, n2, t, n, t[n1*n+n1:], n, l, n2, work, len(work), iwork)
	return scale, ok
}

// qzRetryTol bounds the chordal distance between the eigenvalues of the
// first and the reciprocal QZ of orderedQZ.
const qzRetryTol = 1e-8

// qzRetryConsistent reports whether the eigenvalues (alphar, alphai, beta)
// match those in first (α_r, α_i, β blocks) one to one within qzRetryTol,
// each selected alike by selct.
func qzRetryConsistent(first, alphar, alphai, beta []float64, selct func(ar, ai, b float64) bool) bool {
	n := len(alphar)
	used := make([]bool, n)
	for i := range n {
		ai := complex(alphar[i], alphai[i])
		ni := math.Hypot(math.Hypot(alphar[i], alphai[i]), beta[i])
		best, bestD := -1, math.Inf(1)
		for j := range n {
			if used[j] {
				continue
			}
			aj := complex(first[j], first[n+j])
			nj := math.Hypot(math.Hypot(first[j], first[n+j]), first[2*n+j])
			d := cmplx.Abs(ai*complex(first[2*n+j], 0)-aj*complex(beta[i], 0)) / (ni * nj)
			if d < bestD {
				best, bestD = j, d
			}
		}
		if !(bestD <= qzRetryTol) ||
			selct(alphar[i], alphai[i], beta[i]) != selct(first[best], first[n+best], first[2*n+best]) {
			return false
		}
		used[best] = true
	}
	return true
}
