package controlsys

import (
	"cmp"
	"fmt"
	"math"
	"slices"

	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/mat"
)

// integratingDCGain is DCGain with a pole or zero that rounding moved off DC
// taken for the integrator or differentiator it stands for, as Pidtune
// classifies plants: where x0·I − A is singular to working precision, the
// coefficients of the transfer function decide.
func (sys *System) integratingDCGain() (*mat.Dense, error) {
	g, err := sys.DCGain()
	if err != nil || !allFiniteDense(g) || sys.HasInternalDelay() || sys.n() == 0 {
		return g, err
	}
	ex, err := sys.storedExplicit()
	if err != nil {
		return g, nil
	}
	x0 := real(dcPoint(sys))
	P := mat.DenseCopyOf(ex.A)
	for i := range ex.n() {
		P.Set(i, i, P.At(i, i)-x0)
	}
	var lu mat.LU
	if lu.Factorize(P); lu.Cond() <= mat.ConditionTolerance {
		return g, nil
	}
	res, err := ex.rationalTransferFunction(nil)
	if err != nil {
		return g, nil
	}
	for i := range res.TF.Den {
		for j := range res.TF.Num[i] {
			if v := rationalLimitAtReal(res.TF.Num[i][j], res.TF.Den[i], x0); v == 0 || math.IsInf(v, 0) {
				g.Set(i, j, v)
			}
		}
	}
	return g, nil
}

// DCGain returns the steady-state gain G(0), or G(1) for a discrete model,
// with every delay at its DC value of one. Like MATLAB dcgain it is the gain
// of the model as stored: a pole that rounding moved off DC gives a large
// finite gain.
//
// Where the model has a pole at DC, each entry is the limit from the right: a
// signed Inf where the pole reaches it, otherwise the gain of the remaining
// modes. A pole whose residue is within rounding of zero counts as cancelled.
// ErrAccuracyUnverified comes with a gain for which that decision is not
// clear of rounding.
//
// A gain beyond float64 returns ErrOverflow, a singular pencil sE − A
// ErrDescriptorSingular, a model without inputs or outputs
// ErrDimensionMismatch and a NaN or Inf entry ErrInvalidArgument.
func (sys *System) DCGain() (*mat.Dense, error) {
	if err := requireFiniteSystem("DCGain", sys); err != nil {
		return nil, err
	}
	if err := requireInputsOutputs("DCGain", sys); err != nil {
		return nil, err
	}
	core, x0 := dcPencil(sys)
	n, m, p := core.Dims()
	gain := denseCopySafe(sys.D, p, m)
	if n == 0 {
		return gain, nil
	}
	r := newSampledResponse(core, []complex128{complex(x0, 0)})
	if math.IsInf(r.eta[0], 1) {
		if !ddResponseInto(core, pointAt(complex(x0, 0)), r.g) {
			return dcGainAtPole(core, x0)
		}
		gain.Zero()
	}
	for i := range p {
		for j := range m {
			gain.Set(i, j, gain.At(i, j)+real(r.g[i*m+j]))
		}
	}
	if !allFiniteDense(gain) {
		return nil, fmt.Errorf("DCGain: gain overflows float64: %w", ErrOverflow)
	}
	return gain, nil
}

// dcPencil returns a delay-free pencil sE − A that has the response of sys at
// the DC point x0, and its first two derivatives there, without the states no
// input-output path uses. An internal delay of input z and output w is its
// Padé approximant (1 + b·ε)·w = (1 − a·ε)·z in ε = s − x0, with both as
// states.
func dcPencil(sys *System) (core *System, x0 float64) {
	n, m, p := sys.Dims()
	q := sys.internalDelayCount()
	if sys.IsDiscrete() {
		x0 = 1
	}
	N := n + 2*q
	A, B, C, E := newDense(N, N), newDense(N, m), newDense(p, N), newDense(N, N)
	if n > 0 {
		setBlock(A, 0, 0, sys.A)
		setBlock(B, 0, 0, sys.B)
		setBlock(C, 0, 0, sys.C)
		setBlockOrIdentity(E, 0, sys.E, n)
	}
	if q > 0 {
		if n > 0 {
			setBlock(A, 0, n, sys.LFT.B2)
			setBlock(A, n+q, 0, sys.LFT.C2)
		}
		setBlock(A, n+q, n, sys.LFT.D22)
		setBlock(B, n+q, 0, sys.LFT.D21)
		setBlock(C, 0, n, sys.LFT.D12)
		for k, tau := range sys.LFT.Tau {
			w, z := n+k, n+q+k
			a, b := (tau-x0)/2, (tau+x0)/2
			E.Set(w, w, b)
			E.Set(w, z, a)
			A.Set(w, w, x0*b-1)
			A.Set(w, z, x0*a+1)
			A.Set(z, z, -1)
		}
	}
	core = &System{A: A, B: B, C: C, D: sys.D, E: E, Dt: sys.Dt}
	pattern := newDense(N, N)
	for i := range N {
		for j := range N {
			pattern.Set(i, j, math.Abs(A.At(i, j))+math.Abs(E.At(i, j)))
		}
	}
	keep := structuralStates(&System{A: pattern, B: B, C: C, D: sys.D}, true, true)
	if len(keep) < N {
		core = poleSubsystem(core, keep)
	}
	return core, x0
}

// dcGainAtPole is the limit at the DC point x0, from the right, of a pencil
// singular there to working precision. A Schur form splits off its poles at
// x0; an entry their Laurent coefficients reach above rounding is ±Inf, any
// other has the gain of the remaining modes.
func dcGainAtPole(core *System, x0 float64) (*mat.Dense, error) {
	n, m, p := core.Dims()
	// With ε = s − x0 the pencil is K·(T + ε·M): T = x0·I − A and M = I for an
	// identity E, otherwise T = I − σM and M = K⁻¹E for a shift σ.
	T, B, C := newDense(n, n), denseCopy(core.B), denseCopy(core.C)
	T.Scale(x0, core.E)
	T.Sub(T, core.A)
	E, identity := core.E, isIdentityDescriptor(core.E)
	W := newDense(n, n)
	W.Apply(func(_, _ int, v float64) float64 { return math.Abs(v) }, T)
	if !identity {
		E = denseCopy(E)
		weight := shiftUnit(T, E)
		W.Apply(func(i, j int, v float64) float64 { return v + weight*math.Abs(E.At(i, j)) }, W)
	}
	// Balanced before the solve in dcShift, whose rounding fills exact zeros
	// that balancing would scale up.
	scale := make([]float64, n)
	impl.Dgebal(lapack.Scale, n, W.RawMatrix().Data, n, scale)
	for l, f := range scale {
		for j := range n {
			T.Set(l, j, T.At(l, j)/f*scale[j])
			if !identity {
				E.Set(l, j, E.At(l, j)/f*scale[j])
			}
		}
		for j := range m {
			B.Set(l, j, B.At(l, j)/f)
		}
		for i := range p {
			C.Set(i, l, C.At(i, l)*f)
		}
	}
	sigma := 0.0
	if !identity {
		var ok bool
		if sigma, ok = dcShift(T, B, E); !ok {
			return nil, fmt.Errorf("DCGain: singular pencil: %w", ErrDescriptorSingular)
		}
	}
	norm := mat.Norm(T, 2)
	t, z, ok := realSchur(T)
	if !ok {
		return nil, fmt.Errorf("DCGain: %w", ErrSchurFailed)
	}
	unit := 10 * eps() * norm
	k, clear, err := dcPoleCluster(t, z, n, norm)
	if err != nil {
		return nil, err
	}
	var x []float64
	if k < n {
		if x, err = separateSchurBlocks(t, n, k, "DCGain"); err != nil {
			return nil, err
		}
	}
	Z := mat.NewDense(n, n, z)
	var bs, cs mat.Dense
	bs.Mul(Z.T(), B)
	cs.Mul(C, Z)
	spread := 1.0
	for i := range k {
		for l := range n - k {
			spread = math.Max(spread, math.Abs(x[i*(n-k)+l]))
			for j := range m {
				bs.Set(i, j, bs.At(i, j)-x[i*(n-k)+l]*bs.At(k+l, j))
			}
			for j := range p {
				cs.Set(j, k+l, cs.At(j, k+l)+cs.At(j, i)*x[i*(n-k)+l])
			}
		}
	}
	gain := denseCopySafe(core.D, p, m)
	full := mat.NewDense(n, n, t)
	// Rounding δT of T moves the residue C₀B₀ by C₂T₂⁻¹·δT·B₀ + C₀·δT·T₂⁻¹B₂,
	// capped below since a slow mode beside an integrator makes it pessimistic.
	leakC, leakB := make([]float64, p), make([]float64, m)
	if k < n {
		var fin, sol, solC mat.Dense
		T2, B2, C2 := full.Slice(k, n, k, n), bs.Slice(k, n, 0, m), cs.Slice(0, p, k, n)
		if err := sol.Solve(T2, B2); err != nil {
			clear = false
		}
		if err := solC.Solve(T2.T(), C2.T()); err != nil {
			clear = false
		}
		for i := range p {
			leakC[i] = mat.Norm(solC.ColView(i), 2)
		}
		for l := range m {
			leakB[l] = mat.Norm(sol.ColView(l), 2)
		}
		fin.Mul(C2, &sol)
		gain.Add(gain, &fin)
	}

	// The cluster contributes C₀M₀⁻¹(ε + N)⁻¹B₀ = Σ_j (−1)^j C₀M₀⁻¹N^jB₀/ε^{j+1}.
	N := mat.DenseCopyOf(full.Slice(0, k, 0, k))
	mean := mat.Trace(N) / float64(k)
	for i := range k {
		N.Set(i, i, N.At(i, i)-mean)
	}
	c0 := mat.DenseCopyOf(cs.Slice(0, p, 0, k))
	unitN, scaleC := unit, 1.0
	if sigma != 0 {
		unitN, scaleC = unit*math.Abs(sigma), math.Abs(sigma)
		M := newDense(k, k)
		for i := range k {
			for j := range k {
				M.Set(i, j, -N.At(i, j)/sigma)
			}
			M.Set(i, i, M.At(i, i)+1/sigma)
		}
		var inv, tmp mat.Dense
		if err := inv.Inverse(M); err != nil && !isCondition(err) {
			return nil, fmt.Errorf("DCGain: %w", ErrSingularTransform)
		}
		tmp.Mul(N, &inv)
		N.Copy(&tmp)
		tmp.Reset()
		tmp.Mul(c0, &inv)
		c0.Copy(&tmp)
	}
	nN := mat.Norm(N, 2)
	b0 := mat.DenseCopyOf(bs.Slice(0, k, 0, m))
	decided := make([]bool, p*m)
	inf := make([]float64, p*m)
	pow := make([]mat.Dense, k)
	pow[0].CloneFrom(b0)
	for j := 1; j < k; j++ {
		pow[j].Mul(N, &pow[j-1])
	}
	for j := k - 1; j >= 0; j-- {
		var r mat.Dense
		r.Mul(c0, &pow[j])
		noise := 30 * eps() * math.Pow(nN, float64(j))
		if j > 0 {
			noise += 10 * float64(j) * unitN * math.Pow(nN+unitN, float64(j-1))
		}
		for i := range p {
			for l := range m {
				v := r.At(i, l)
				if j%2 == 1 {
					v = -v
				}
				base := noise * mat.Norm(C.RowView(i), 2) * mat.Norm(B.ColView(l), 2)
				leak := unit * math.Pow(nN, float64(j)) * (leakC[i]*mat.Norm(b0.ColView(l), 2) + mat.Norm(cs.Slice(i, i+1, 0, k), 2)*leakB[l])
				bar := scaleC * spread * (base + math.Min(leak, 100*base))
				if !decided[i*m+l] && math.Abs(v) > bar {
					decided[i*m+l], inf[i*m+l] = true, math.Copysign(math.Inf(1), v)
					if math.Abs(v) < 10*bar {
						clear = false
					}
				}
			}
		}
	}
	for i := range p {
		for l := range m {
			if decided[i*m+l] {
				gain.Set(i, l, inf[i*m+l])
			}
		}
	}
	if !clear {
		return gain, fmt.Errorf("DCGain: pole at DC not resolved from rounding: %w", ErrAccuracyUnverified)
	}
	return gain, nil
}

func isCondition(err error) bool {
	_, ok := err.(mat.Condition)
	return ok
}

// shiftUnit is the magnitude of s at which s·E weighs as much as T.
func shiftUnit(T, E *mat.Dense) float64 {
	unit := mat.Norm(T, 2) / mat.Norm(E, 2)
	if !(unit > 0) || math.IsInf(unit, 0) {
		return 1
	}
	return math.Ldexp(1, math.Ilogb(unit))
}

// dcShift replaces T by K⁻¹T and B by K⁻¹B, K = T + σE, for the
// best-conditioned of a few shifts σ; false for a singular pencil.
func dcShift(T, B, E *mat.Dense) (sigma float64, ok bool) {
	n, _ := T.Dims()
	unit := shiftUnit(T, E)
	var best mat.LU
	cond := math.Inf(1)
	for _, f := range []float64{1, -1, 0x1p-5, -0x1p-5, 16, -16} {
		K := newDense(n, n)
		K.Scale(f*unit, E)
		K.Add(K, T)
		var lu mat.LU
		lu.Factorize(K)
		if c := lu.Cond(); c < cond {
			best, cond, sigma = lu, c, f*unit
		}
	}
	if !(cond < 1/(float64(n)*eps())) {
		return 0, false
	}
	var t, b mat.Dense
	if !solveShifted(&t, &best, sigma, T, E, T) || !solveShifted(&b, &best, sigma, T, E, B) {
		return 0, false
	}
	T.Copy(&t)
	B.Copy(&b)
	return sigma, true
}

// solveShifted solves (σE + T)·X = F with its factors lu, refined with
// residuals in twice the working precision; σ is a power of two.
func solveShifted(X *mat.Dense, lu *mat.LU, sigma float64, T, E, F *mat.Dense) bool {
	if err := lu.SolveTo(X, false, F); err != nil && !isCondition(err) {
		return false
	}
	n, m := F.Dims()
	r := mat.NewDense(n, m, nil)
	var d mat.Dense
	for range 3 {
		for i := range n {
			for j := range m {
				sum := compensatedSum{}
				sum.add(F.At(i, j))
				for l := range n {
					sum.addProd(-T.At(i, l), X.At(l, j))
					sum.addProd(-sigma*E.At(i, l), X.At(l, j))
				}
				r.Set(i, j, sum.value())
			}
		}
		if err := lu.SolveTo(&d, false, r); err != nil && !isCondition(err) {
			return false
		}
		X.Add(X, &d)
	}
	return true
}

// dcPoleCluster moves the eigenvalues of the Schur form t = zᵀTz that
// rounding of T, of norm norm, does not separate from zero to its top left,
// and returns their number. A k-fold zero eigenvalue scatters by ε^{1/k}, but
// its mean moves only by ε over the reciprocal condition number of the
// cluster, so a cluster that splits off badly from the rest is not one; clear
// is false where no cluster's mean is that close.
func dcPoleCluster(t, z []float64, n int, norm float64) (k int, clear bool, err error) {
	type block struct {
		at, size int
		mod      float64
	}
	var blocks []block
	for i := 0; i < n; i += schurBlockSize(t, n, i) {
		b := block{i, schurBlockSize(t, n, i), math.Abs(t[i*n+i])}
		if b.size == 2 {
			b.mod = math.Hypot(t[i*n+i], math.Sqrt(math.Abs(t[i*n+i+1]*t[(i+1)*n+i])))
		}
		blocks = append(blocks, b)
	}
	slices.SortStableFunc(blocks, func(a, b block) int { return cmp.Compare(a.mod, b.mod) })
	unit := 10 * eps()
	selected := make([]bool, n)
	wr, wi, work := make([]float64, n), make([]float64, n), make([]float64, max(1, n*n))
	iwork := make([]int, max(1, n*n))
	var tk, zk []float64
	size, best, sum := 0, 0.0, 0.0
	for i, b := range blocks {
		for r := range b.size {
			selected[b.at+r] = true
			sum += t[(b.at+r)*n+b.at+r]
		}
		size += b.size
		if i > 0 && b.mod > 10*norm*math.Pow(unit, 1/float64(size)) {
			continue
		}
		// Of a wider cluster the choice below needs 10·best < s ≤ 1.
		if i > 0 && b.mod > unit*norm && (10*best >= 1 || math.Abs(sum)/float64(size) > 2*unit*norm/(10*best)) {
			continue
		}
		tc, zc := slices.Clone(t), slices.Clone(z)
		_, s, _, ok := impl.Dtrsen(1, true, selected, n, tc, n, zc, n, wr, wi, work, len(work), iwork, len(iwork))
		if !ok {
			return 0, false, fmt.Errorf("DCGain: reordering the Schur form failed: %w", ErrSchurFailed)
		}
		mean := 0.0
		for r := range size {
			mean += tc[r*n+r] / float64(size)
		}
		resolved := math.Abs(mean) <= unit*norm/s
		if i == 0 || resolved && (b.mod <= unit*norm || s > 10*best) {
			tk, zk, k, clear, best = tc, zc, size, clear || resolved, max(s, best)
		}
	}
	copy(t, tk)
	copy(z, zk)
	return k, clear, nil
}

func rationalLimitAtReal(num, den []float64, point float64) float64 {
	numMult, numValue, numZero := polynomialRootMultiplicityValue(num, point)
	if numZero {
		return 0
	}
	denMult, denValue, denZero := polynomialRootMultiplicityValue(den, point)
	if denZero {
		return math.NaN()
	}
	if denMult > numMult {
		return math.Inf(signInt(numValue / denValue))
	}
	if denMult < numMult {
		return 0
	}
	return numValue / denValue
}

func polynomialRootMultiplicityValue(poly []float64, root float64) (multiplicity int, value float64, zero bool) {
	p := trimLeadingNearZero(poly, dcGainPolyTol(poly))
	if len(p) == 0 {
		return 0, 0, true
	}
	tol := dcGainPolyTol(p)
	for len(p) > 1 {
		q, rem := deflateRealRoot(p, root)
		if math.Abs(rem) > tol {
			break
		}
		multiplicity++
		p = trimLeadingNearZero(q, tol)
		if len(p) == 0 {
			return multiplicity, 0, true
		}
		tol = dcGainPolyTol(p)
	}
	return multiplicity, real(Poly(p).Eval(complex(root, 0))), false
}

func deflateRealRoot(poly []float64, root float64) ([]float64, float64) {
	q := make([]float64, len(poly)-1)
	q[0] = poly[0]
	for i := 1; i < len(q); i++ {
		q[i] = poly[i] + root*q[i-1]
	}
	rem := poly[len(poly)-1] + root*q[len(q)-1]
	return q, rem
}

func trimLeadingNearZero(poly []float64, tol float64) []float64 {
	start := 0
	for start < len(poly) && math.Abs(poly[start]) <= tol {
		start++
	}
	return poly[start:]
}

func dcGainPolyTol(poly []float64) float64 {
	scale := 0.0
	for _, v := range poly {
		if a := math.Abs(v); a > scale {
			scale = a
		}
	}
	return 100 * eps() * scale
}
