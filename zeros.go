package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"slices"
	"sort"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/floats"
	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/mat"
)

// ZerosResult holds the invariant zeros and the normal rank of the transfer
// matrix.
type ZerosResult struct {
	// Zeros are the finite invariant zeros; empty when there are none.
	Zeros []complex128
	// Rank is the normal rank of the system pencil [A-sE B; C D] minus n,
	// which equals the normal rank of the transfer matrix (rank(D) for a
	// static gain).
	Rank int
}

// Zeros returns the finite invariant zeros: the points s where the system
// pencil [A-sE B; C D] loses rank below its normal rank (MATLAB tzero). This
// holds for SISO models too, so zeros cancelled by uncontrollable or
// unobservable poles are kept, matching MATLAB zero on ss models; they coincide
// with the transfer function numerator roots only for minimal realizations. As
// in MATLAB zero, internal delays are set to zero (zero-order Padé) and an
// ill-posed zero-delay loop returns ErrAlgebraicLoop; input/output delays
// contribute no finite zeros and are ignored. See
// https://www.mathworks.com/help/control/ref/dynamicsystem.zero.html and
// https://www.mathworks.com/help/control/ref/dynamicsystem.tzero.html.
//
// For an explicit square model a zero at which the pencil is not within
// rounding of dropping rank is returned with an error wrapping
// ErrAccuracyUnverified.
func (sys *System) Zeros() ([]complex128, error) {
	res, err := sys.zerosDetail("Zeros")
	if res == nil {
		return nil, err
	}
	if res.Zeros == nil && errors.Is(err, ErrAccuracyUnverified) {
		return []complex128{}, err
	}
	return res.Zeros, err
}

// zerosValue is Zeros without the check of each zero, for callers that use
// the zeros as seeds or scales.
func (sys *System) zerosValue() ([]complex128, error) {
	res, err := sys.zerosDetailOpt("Zeros", false)
	if res == nil {
		return nil, err
	}
	return res.Zeros, err
}

// ZerosDetail returns the invariant zeros together with the normal rank of
// the transfer matrix, as MATLAB [z, nrank] = tzero(sys). A static gain has no
// zeros and rank rank(D); a model with no inputs or outputs has rank 0.
// Non-finite model data returns ErrInvalidArgument, and zeros that fail
// their check are returned with ErrAccuracyUnverified (see Zeros). See
// https://www.mathworks.com/help/control/ref/dynamicsystem.tzero.html.
func (sys *System) ZerosDetail() (*ZerosResult, error) {
	return sys.zerosDetail("ZerosDetail")
}

func (sys *System) zerosDetail(op string) (*ZerosResult, error) {
	return sys.zerosDetailOpt(op, true)
}

func (sys *System) zerosDetailOpt(op string, certify bool) (*ZerosResult, error) {
	if err := requireFiniteSystem(op, sys); err != nil {
		return nil, err
	}
	sys, err := zeroInternalDelays(sys)
	if sys == nil {
		return nil, fmt.Errorf("%s: %w", op, err)
	}
	var warning error
	if certify && err != nil {
		warning = fmt.Errorf("%s: %w", op, err)
	}
	n, m, p := sys.Dims()
	var res *ZerosResult
	switch {
	case m == 0 || p == 0:
		return &ZerosResult{}, warning
	case n == 0:
		e := &mat.Dense{}
		_, _, _, rank := zerosStaircase(e, e, e, sys.D, 0, m, p)
		return &ZerosResult{Rank: rank}, warning
	case sys.IsDescriptor():
		res, err = descriptorZeros(sys)
	default:
		res, err = mimoZerosWork(sys, new(zerosWork))
		if err == nil && certify && m == p && !zerosBackwardOK(sys, res.Zeros, res.Rank) {
			err = fmt.Errorf("a zero does not lower the pencil's rank within rounding: %w", ErrAccuracyUnverified)
		}
	}
	if err != nil {
		if errors.Is(err, ErrAccuracyUnverified) {
			return res, fmt.Errorf("%s: %w", op, err)
		}
		return nil, fmt.Errorf("%s: %w", op, err)
	}
	return res, warning
}

// zeroInternalDelays closes the internal-delay loop of sys with every delay
// set to zero, w = z, and drops external delays.
func zeroInternalDelays(sys *System) (*System, error) {
	if !sys.HasDelay() && sys.LFT == nil {
		return sys, nil
	}
	out, err := sys.zeroDelayApprox()
	if out == nil {
		return nil, err
	}
	out.Delay, out.InputDelay, out.OutputDelay = nil, nil, nil
	return out, err
}

// descriptorZeros compresses E = U diag(Σ_r, 0) Vᵀ and treats the n-r
// algebraic states as extra inputs and the n-r algebraic equations as extra
// outputs. The resulting order-r explicit system has the same system pencil up
// to row/column permutation, so its invariant zeros are those of sys, and its
// normal rank exceeds that of sys by n-r.
func descriptorZeros(sys *System) (*ZerosResult, error) {
	n, m, p := sys.Dims()
	var svd mat.SVD
	if !svd.Factorize(sys.E, mat.SVDFull) {
		return nil, fmt.Errorf("SVD of E failed: %w", ErrSingularTransform)
	}
	sv := svd.Values(nil)
	tol := float64(n) * eps() * sv[0]
	r := 0
	for r < n && sv[r] > tol {
		r++
	}
	var U, V mat.Dense
	svd.UTo(&U)
	svd.VTo(&V)

	var At, tmp, Bt, Ct mat.Dense
	tmp.Mul(U.T(), sys.A)
	At.Mul(&tmp, &V)
	Bt.Mul(U.T(), sys.B)
	Ct.Mul(sys.C, &V)
	for i := range r {
		s := 1 / sv[i]
		for j := range n {
			At.Set(i, j, At.At(i, j)*s)
		}
		for j := range m {
			Bt.Set(i, j, Bt.At(i, j)*s)
		}
	}

	q := n - r
	mh, ph := m+q, p+q
	at, bt, ct := At.RawMatrix(), Bt.RawMatrix(), Ct.RawMatrix()
	dh := make([]float64, ph*mh)
	copyBlock(dh, mh, 0, 0, at.Data, at.Stride, r, r, q, q)
	copyBlock(dh, mh, 0, q, bt.Data, bt.Stride, r, 0, q, m)
	copyBlock(dh, mh, q, 0, ct.Data, ct.Stride, 0, r, p, q)
	dRaw := sys.D.RawMatrix()
	copyBlock(dh, mh, q, q, dRaw.Data, dRaw.Stride, 0, 0, p, m)
	Dh := mat.NewDense(ph, mh, dh)

	if r == 0 {
		_, _, _, rank := zerosStaircase(&mat.Dense{}, &mat.Dense{}, &mat.Dense{}, Dh, 0, mh, ph)
		return &ZerosResult{Rank: rank - q}, nil
	}
	ah := make([]float64, r*r)
	bh := make([]float64, r*mh)
	ch := make([]float64, ph*r)
	copyBlock(ah, r, 0, 0, at.Data, at.Stride, 0, 0, r, r)
	copyBlock(bh, mh, 0, 0, at.Data, at.Stride, 0, r, r, q)
	copyBlock(bh, mh, 0, q, bt.Data, bt.Stride, 0, 0, r, m)
	copyBlock(ch, r, 0, 0, at.Data, at.Stride, r, 0, q, r)
	copyBlock(ch, r, q, 0, ct.Data, ct.Stride, 0, 0, p, r)
	aug := &System{A: mat.NewDense(r, r, ah), B: mat.NewDense(r, mh, bh), C: mat.NewDense(ph, r, ch), D: Dh, Dt: sys.Dt}
	res, err := mimoZeros(aug)
	if err != nil {
		return nil, err
	}
	res.Rank -= q
	return res, nil
}

// mimoZeros returns the finite eigenvalues of the staircase-reduced pencil of
// the scaled model (zerosPrescale), and the normal rank.
func mimoZeros(sys *System) (*ZerosResult, error) {
	return mimoZerosWork(sys, new(zerosWork))
}

// mimoZerosWork is mimoZeros with the buffers of w, which callers computing
// the zeros of many models of one size reuse; the zeros are freshly
// allocated.
func mimoZerosWork(sys *System, w *zerosWork) (*ZerosResult, error) {
	sys = dropDependentChannels(sys)
	zs := zerosPrescaleWork(sys, w)
	if zeros, ok := invertibleDZeros(zs); ok {
		polishZeros(zs, zeros, max(pencilNorm(zs), pencilNorm(sys)))
		sortZeros(zeros)
		return &ZerosResult{Zeros: zeros, Rank: len(zs.D.RawRowView(0))}, nil
	}
	st := reduceStaircaseWork(zs, w)
	zeros, err := st.zerosWork(w)
	if err != nil {
		return nil, err
	}
	if _, m, p := sys.Dims(); m == 1 && p == 1 && st.rank == 1 && len(zeros) > 0 {
		zeros = capSISOZerosWork(sys, zeros, w)
	}
	if _, m, p := sys.Dims(); m == p && st.rank == m {
		polishZeros(zs, zeros, max(pencilNorm(zs), pencilNorm(sys)))
	}
	sortZeros(zeros)
	return &ZerosResult{Zeros: zeros, Rank: st.rank}, nil
}

// dropDependentChannels removes every output, and every input, that is a
// linear combination of earlier ones. The zeros and the normal rank stay, but
// the staircase would lose zeros eliminating it through an ill-conditioned D.
func dropDependentChannels(sys *System) *System {
	_, m, p := sys.Dims()
	if m < 2 && p < 2 {
		return sys
	}
	rows := independentLines(p, sys.C, sys.D, false)
	cols := independentLines(m, sys.B, sys.D, true)
	if len(rows) == p && len(cols) == m {
		return sys
	}
	out := *sys
	n := sys.n()
	out.B, out.C, out.D = newDense(n, len(cols)), newDense(len(rows), n), newDense(len(rows), len(cols))
	for i, r := range rows {
		for k := range n {
			out.C.Set(i, k, sys.C.At(r, k))
		}
		for j, c := range cols {
			out.D.Set(i, j, sys.D.At(r, c))
		}
	}
	for j, c := range cols {
		for k := range n {
			out.B.Set(k, j, sys.B.At(k, c))
		}
	}
	return &out
}

// independentLines lists the rows of [x d], or the columns of [x; d], that
// are not a linear combination of earlier ones to rounding.
func independentLines(count int, x, d *mat.Dense, columns bool) []int {
	var basis [][]float64
	var keep []int
	for i := range count {
		var line []float64
		if columns {
			line = append(mat.Col(nil, i, x), mat.Col(nil, i, d)...)
		} else {
			line = append(mat.Row(nil, i, x), mat.Row(nil, i, d)...)
		}
		norm := floats.Norm(line, 2)
		for range 2 {
			for _, q := range basis {
				floats.AddScaled(line, -floats.Dot(line, q), q)
			}
		}
		if left := floats.Norm(line, 2); i == 0 || left > 2*float64(len(line))*eps()*norm {
			keep = append(keep, i)
			if left > 0 {
				floats.Scale(1/left, line)
				basis = append(basis, line)
			}
		}
	}
	return keep
}

// invertibleDZeros returns the zeros of a square model with a well-conditioned
// D, the eigenvalues of A − B·D⁻¹·C, where that term does not swamp A; else false.
func invertibleDZeros(sys *System) ([]complex128, bool) {
	n, m, p := sys.Dims()
	if n == 0 || m == 0 || m != p {
		return nil, false
	}
	var lu mat.LU
	if lu.Factorize(sys.D); !(lu.Cond() <= 1e12) {
		return nil, false
	}
	var x, a mat.Dense
	if lu.SolveTo(&x, false, sys.C) != nil {
		return nil, false
	}
	a.Mul(sys.B, &x)
	if !(mat.Norm(&a, 1) <= 1e3*mat.Norm(sys.A, 1)) {
		return nil, false
	}
	a.Sub(sys.A, &a)
	var eig storedEigen
	if !eig.Factorize(&a, mat.EigenNone) {
		return nil, false
	}
	return eig.Values(nil), true
}

// polishZeros refines the zeros of a square model that rounding of the
// pencil's norm may have moved by more than 1e-12 relative, by secant steps
// on det P(s), P(s) = [sI−A −B; C D], in double-double. Together the zeros of
// an ill-conditioned set are more accurate than each alone, so where one does
// not converge near its start, as a multiple one, all are kept.
func polishZeros(sys *System, zeros []complex128, scale float64) {
	const tol = 1e-13
	if n, m, _ := sys.Dims(); !isFinite(scale) || n+m > maxPolishOrder {
		return
	}
	loose := func(z complex128) bool {
		az := cmplx.Abs(z)
		return az != 0 && (1e-12*az < eps()*scale || az > scale)
	}
	if !slices.ContainsFunc(zeros, loose) {
		return
	}
	p, start := zerosPencil(sys), slices.Clone(zeros)
	for i, z := range start {
		if imag(z) < 0 || !loose(z) {
			continue
		}
		reach := cmplx.Abs(z)/2 + 1e3*eps()*scale
		conj := -1
		if imag(z) > 0 {
			best := 1e-8 * cmplx.Abs(z)
			for j, v := range start {
				if d := cmplx.Abs(v - cmplx.Conj(z)); imag(v) < 0 && d <= best {
					conj, best = j, d
				}
			}
		}
		for j, v := range start {
			if j != i && j != conj {
				reach = min(reach, cmplx.Abs(v-z)/2)
			}
		}
		if imag(z) > 0 && conj < 0 {
			copy(zeros, start)
			return
		}
		w, done := z, false
		for k := 0; k < 8 && !done && cmplx.Abs(w-z) <= reach; k++ {
			h := complex(0x1p-20*cmplx.Abs(w), 0)
			f, fe := pencilDet(p, sys.n(), w)
			g, ge := pencilDet(p, sys.n(), w+h)
			if g.abs1() == 0 {
				break
			}
			rho := f.div(g).complex128() * complex(math.Ldexp(1, max(-1000, min(1000, fe-ge))), 0)
			step := (w + h - w) * rho / (1 - rho)
			w -= step
			done = cmplx.Abs(step) <= tol*cmplx.Abs(w)
		}
		if !done || !(cmplx.Abs(w-z) <= reach) {
			copy(zeros, start)
			return
		}
		if conj < 0 {
			w = complex(real(w), 0)
		} else {
			zeros[conj] = cmplx.Conj(w)
		}
		zeros[i] = w
	}
}

// maxPolishOrder bounds the O(N³) double-double determinants of polishZeros.
const maxPolishOrder = 40

// zerosPencil is [−A −B; C D], row-major.
func zerosPencil(sys *System) []float64 {
	n, m, _ := sys.Dims()
	N := n + m
	p := make([]float64, N*N)
	for i := range N {
		for j := range N {
			switch {
			case i < n && j < n:
				p[i*N+j] = -sys.A.At(i, j)
			case i < n:
				p[i*N+j] = -sys.B.At(i, j-n)
			case j < n:
				p[i*N+j] = sys.C.At(i-n, j)
			default:
				p[i*N+j] = sys.D.At(i-n, j-n)
			}
		}
	}
	return p
}

// pencilDet returns d and e with det(p + s·diag(I, 0)) = d·2ᵉ, by GEPP in
// double-double.
func pencilDet(p []float64, n int, s complex128) (d ddComplex, e int) {
	N := int(math.Sqrt(float64(len(p))))
	a := make([]ddComplex, len(p))
	for i, v := range p {
		a[i].re.hi = v
	}
	for i := range n {
		a[i*N+i] = a[i*N+i].add(ddComplex{dd{real(s), 0}, dd{imag(s), 0}})
	}
	d.re.hi = 1
	for k := range N {
		piv := k
		for i := k + 1; i < N; i++ {
			if a[i*N+k].abs1() > a[piv*N+k].abs1() {
				piv = i
			}
		}
		if a[piv*N+k].abs1() == 0 {
			return ddComplex{}, 0
		}
		if piv != k {
			for j := k; j < N; j++ {
				a[k*N+j], a[piv*N+j] = a[piv*N+j], a[k*N+j]
			}
			d = ddComplex{d.re.neg(), d.im.neg()}
		}
		d = d.mul(a[k*N+k])
		_, x := math.Frexp(d.abs1())
		d, e = ddComplex{d.re.ldexp(-x), d.im.ldexp(-x)}, e+x
		for i := k + 1; i < N; i++ {
			if a[i*N+k].abs1() == 0 {
				continue
			}
			f := a[i*N+k].div(a[k*N+k])
			for j := k + 1; j < N; j++ {
				a[i*N+j] = a[i*N+j].sub(f.mul(a[k*N+j]))
			}
		}
	}
	return d, e
}

// zerosWork holds the buffers of mimoZerosWork and its helpers; the zero
// value is ready for use. Each buffer is cleared when handed out, so a reused
// one computes exactly what a fresh allocation does.
type zerosWork struct {
	real, d                       []float64
	bf, af, pencil, dp, tau, pass []float64
	query, work, qz, rd           []float64
	out                           [2][]float64
	infz, kronl, kronr, rdExp     []int
}

func growFloats(b *[]float64, n int) []float64 {
	if cap(*b) < n {
		*b = make([]float64, n)
	}
	s := (*b)[:n:n]
	clear(s)
	return s
}

func growInts(b *[]int, n int) []int {
	if cap(*b) < n {
		*b = make([]int, n)
	}
	s := (*b)[:n:n]
	clear(s)
	return s
}

// realizationCopyInto is newRealizationCopy of an explicit model into f,
// of length n·n+n·m+p·n.
func realizationCopyInto(sys *System, n, m, p int, f []float64) balancedRealization {
	br := balancedRealization{n: n, m: m, p: p, a: f[: n*n : n*n], b: f[n*n : n*n+n*m : n*n+n*m], c: f[n*n+n*m:]}
	if sys.D != nil {
		raw := sys.D.RawMatrix()
		br.d, br.dStride = raw.Data, raw.Stride
	}
	if n == 0 {
		return br
	}
	a := sys.A.RawMatrix()
	copyStrided(br.a, n, a.Data, a.Stride, n, n)
	if m > 0 {
		b := sys.B.RawMatrix()
		copyStrided(br.b, m, b.Data, b.Stride, n, m)
	}
	if p > 0 {
		c := sys.C.RawMatrix()
		copyStrided(br.c, n, c.Data, c.Stride, p, n)
	}
	return br
}

func capSISOZerosWork(sys *System, zeros []complex128, w *zerosWork) []complex128 {
	n, _, _ := sys.Dims()
	r, ok := sisoRelativeDegreeWork(sys, w)
	k := n - r
	if !ok || len(zeros) <= k {
		return zeros
	}
	sortZeros(zeros)
	if k > 0 && imag(zeros[k-1]) != 0 && cmplx.Abs(zeros[k]-cmplx.Conj(zeros[k-1])) <= 1e-8*cmplx.Abs(zeros[k]) {
		k++
	}
	return zeros[:k]
}

// markovNoiseTol and markovSignificantTol bound |h_k|/(ε·β_k) for a Markov
// parameter h_k that sisoRelativeDegree counts as zero and as nonzero.
// Exactly vanishing ones of similarity-transformed companion models
// (n ≤ 24) came below 6; nonzero ones of n ≤ 5 above 1e5, but of n ≥ 8 with
// large coefficients down to 1e-6, where the staircase zeros the cap
// would drop are themselves inaccurate (rare true zeros within 1e-3 sat
// at ratios 7 to 10, hence the gap).
const (
	markovNoiseTol       = 8
	markovSignificantTol = 100
)

func sisoRelativeDegreeWork(sys *System, w *zerosWork) (int, bool) {
	n, _, _ := sys.Dims()
	if n == 0 || sys.D.At(0, 0) != 0 {
		return 0, false
	}
	var h1, beta1 float64
	for i := range n {
		b, c := sys.B.At(i, 0), sys.C.At(0, i)
		h1 += c * b
		beta1 += 2 * math.Abs(c*b)
	}
	if math.Abs(h1) > markovSignificantTol*eps()*beta1 {
		return 1, true
	}
	ar := sys.A.RawMatrix()
	nn := n * n
	buf := growFloats(&w.rd, 4*nn+5*n)
	a, absA, ws, us := buf[:nn], buf[nn:2*nn], buf[2*nn:3*nn], buf[3*nn:4*nn]
	vec := buf[4*nn:]
	v, vt, absV, absB, absC := vec[:n], vec[n:2*n], vec[2*n:3*n], vec[3*n:4*n], vec[4*n:5*n]
	c := ws[:n]
	for i := range n {
		copy(a[i*n:(i+1)*n], ar.Data[i*ar.Stride:i*ar.Stride+n])
		v[i] = sys.B.At(i, 0)
		c[i] = sys.C.At(0, i)
	}
	unitScale(a)
	unitScale(v)
	unitScale(c)
	for i, x := range a {
		absA[i] = math.Abs(x)
	}
	for i := range n {
		absB[i], absC[i] = math.Abs(v[i]), math.Abs(c[i])
	}
	e := growInts(&w.rdExp, 2*n)
	ev, ew := e[:n], e[n:]
	bl := blas64.Implementation()
	for k := 1; k <= n; k++ {
		if k > 1 {
			bl.Dgemv(blas.NoTrans, n, n, 1, absA, n, absV, 1, 0, us[(k-2)*n:(k-1)*n], 1)
			bl.Dgemv(blas.NoTrans, n, n, 1, a, n, v, 1, 0, vt, 1)
			v, vt = vt, v
			ev[k-1] = ev[k-2] + unitScale(v)
			wk := ws[(k-1)*n : k*n]
			bl.Dgemv(blas.Trans, n, n, 1, a, n, ws[(k-2)*n:(k-1)*n], 1, 0, wk, 1)
			ew[k-1] = ew[k-2] + unitScale(wk)
		}
		var h, beta, tb float64
		for i, x := range ws[(k-1)*n : k*n] {
			h += c[i] * v[i]
			absV[i] = math.Abs(v[i])
			beta += absC[i] * absV[i]
			tb += math.Abs(x) * absB[i]
		}
		beta += math.Ldexp(tb, ew[k-1]-ev[k-1])
		for j := 0; j+2 <= k; j++ {
			var t float64
			uj := us[(k-2-j)*n : (k-1-j)*n]
			for i, x := range ws[j*n : (j+1)*n] {
				t += math.Abs(x) * uj[i]
			}
			beta += math.Ldexp(t, ew[j]+ev[k-2-j]-ev[k-1])
		}
		switch ah := math.Abs(h); {
		case ah > markovSignificantTol*eps()*beta:
			return k, true
		case ah > markovNoiseTol*eps()*beta:
			return 0, false
		}
	}
	return 0, false
}

// unitScale scales x by the power of two bringing its largest magnitude
// into [1/2, 1) and returns the exponent removed (0 when x is zero).
func unitScale(x []float64) int {
	var mx float64
	for _, v := range x {
		mx = max(mx, math.Abs(v))
	}
	e, ok := binaryExp(mx)
	if !ok {
		return 0
	}
	f := math.Ldexp(1, -e)
	for i := range x {
		x[i] *= f
	}
	return e
}

// staircase is the reduced pencil s·bf − af of order nu from zerosStaircase.
type staircase struct {
	af, bf   []float64
	nu, rank int
}

// reduceStaircaseWork is reduceStaircase with the buffers of w; the reduced
// pencil lives in w.out until the next reduction into it.
func reduceStaircaseWork(sys *System, w *zerosWork) staircase {
	n, m, p := sys.Dims()
	af, bf, nu, rank := zerosStaircaseWork(sys.A, sys.B, sys.C, sys.D, n, m, p, w)
	return staircase{af: af, bf: bf, nu: nu, rank: rank}
}

// zeroBackwardTol bounds σ_{n+rank}(P(z))/σ₁(P(z)) in zeroBackwardOK, in
// units of the staircase rank tolerance ε·√((n+p)(n+m)).
const zeroBackwardTol = 1e3

// zeroBackwardOK reports whether P(z) = [A−zI B; C D] lies within
// zeroBackwardTol staircase tolerances of dropping below normal rank
// n+rank. P(z) is embedded as the real [Re −Im; Im Re], whose singular
// values are those of P(z), each twice.
func zeroBackwardOK(sys *System, z complex128, rank int) bool {
	n, m, p := sys.Dims()
	return zeroBackwardRatio(sys, z, rank) <= zeroBackwardTol*math.Sqrt(float64((n+p)*(n+m)))*eps()
}

// zerosBackwardOK reports whether every zero passes zeroBackwardOK on the
// scaled model. A pencilProbe settles nearly every zero of a square pencil in
// O(n²) operations; the O(n³) SVD judges the others.
func zerosBackwardOK(sys *System, zeros []complex128, rank int) bool {
	if len(zeros) == 0 {
		return true
	}
	zs := zerosPrescale(sys)
	n, m, p := zs.Dims()
	var probe *pencilProbe
	if rank == m && m == p {
		probe = newPencilProbe(zs)
	}
	tol := zeroBackwardTol * math.Sqrt(float64((n+p)*(n+m))) * eps()
	return !slices.ContainsFunc(zeros, func(z complex128) bool {
		if probe != nil && probe.ratioBound(z) <= tol {
			return false
		}
		return !zeroBackwardOK(zs, z, rank)
	})
}

// zeroBackwardRatio returns σ_{n+rank}(P(z))/σ₁(P(z)), +Inf when the rank
// is out of range or the SVD fails.
func zeroBackwardRatio(sys *System, z complex128, rank int) float64 {
	n, m, p := sys.Dims()
	r, c := n+p, n+m
	k := n + rank
	if k <= 0 || k > min(r, c) {
		return math.Inf(1)
	}
	R := mat.NewDense(2*r, 2*c, nil)
	raw := R.RawMatrix()
	set := func(i, j int, re, im float64) {
		raw.Data[i*raw.Stride+j] = re
		raw.Data[i*raw.Stride+j+c] = -im
		raw.Data[(i+r)*raw.Stride+j] = im
		raw.Data[(i+r)*raw.Stride+j+c] = re
	}
	a, b, cm, d := sys.A.RawMatrix(), sys.B.RawMatrix(), sys.C.RawMatrix(), sys.D.RawMatrix()
	for i := range n {
		for j := range n {
			set(i, j, a.Data[i*a.Stride+j], 0)
		}
		set(i, i, a.Data[i*a.Stride+i]-real(z), -imag(z))
		for j := range m {
			set(i, n+j, b.Data[i*b.Stride+j], 0)
		}
	}
	for i := range p {
		for j := range n {
			set(n+i, j, cm.Data[i*cm.Stride+j], 0)
		}
		for j := range m {
			set(n+i, n+j, d.Data[i*d.Stride+j], 0)
		}
	}
	var svd mat.SVD
	if !svd.Factorize(R, mat.SVDNone) {
		return math.Inf(1)
	}
	sv := svd.Values(nil)
	if !(sv[0] > 0) {
		return math.Inf(1)
	}
	return sv[2*k-1] / sv[0]
}

func (st staircase) zerosWork(w *zerosWork) ([]complex128, error) {
	afData, bfData, nu := st.af, st.bf, st.nu
	if nu == 0 {
		return nil, nil
	}

	lwork := dggevEigenvaluesWorkLen(nu)
	buf := growFloats(&w.qz, 3*nu+lwork)
	alphar, alphai, beta, work := buf[:nu], buf[nu:2*nu], buf[2*nu:3*nu], buf[3*nu:]

	ok := impl.Dggev(lapack.LeftEVNone, lapack.RightEVNone, nu,
		afData, nu, bfData, nu,
		alphar, alphai, beta,
		nil, 1, nil, 1,
		work, lwork)
	if !ok {
		return nil, fmt.Errorf("QZ of the reduced pencil did not converge: %w", ErrSchurFailed)
	}

	betaTol := float64(nu) * eps()
	var zeros []complex128
	for j := range nu {
		if math.Abs(beta[j]) <= betaTol {
			continue
		}
		re := alphar[j] / beta[j]
		im := alphai[j] / beta[j]
		if math.Abs(im) < math.Abs(re)*eps()*100 {
			im = 0
		}
		zeros = append(zeros, complex(re, im))
	}
	return zeros, nil
}

// zerosPrescale returns sys after the exact power-of-two state scaling of
// the frequency solvers (balance, SLICOT TB01ID as AB08ND with EQUIL = 'S'
// applies) alternated with power-of-two input and output scaling
// (scaleIO), all of which leave the zeros unchanged; sys itself when the
// scaling is the identity. Without the I/O scaling a model with ‖B‖ small
// and ‖C‖ large (or a D swamped by them) keeps blocks below the staircase
// rank tolerance ε·‖[A B; C D]‖ however its states are scaled.
func zerosPrescale(sys *System) *System {
	return zerosPrescaleWork(sys, new(zerosWork))
}

// zerosPrescaleWork is zerosPrescale with the buffers of w; the scaled
// model, unless it is sys, is valid until the next call with w.
func zerosPrescaleWork(sys *System, w *zerosWork) *System {
	n, m, p := sys.Dims()
	var br balancedRealization
	if sys.E == nil {
		br = realizationCopyInto(sys, n, m, p, growFloats(&w.real, n*n+n*m+p*n))
	} else {
		br = newRealizationCopy(sys, n, m, p)
	}
	br.balance(nil)
	D := sys.D
	if n > 0 && m > 0 && p > 0 {
		d := growFloats(&w.d, p*m)
		raw := sys.D.RawMatrix()
		copyStrided(d, m, raw.Data, raw.Stride, p, m)
		for range 4 {
			if !scaleIO(&br, d) {
				break
			}
			br.balance(nil)
		}
		D = mat.NewDense(p, m, d)
	}
	zs := &System{A: mat.NewDense(n, n, br.a), B: mat.NewDense(n, m, br.b), C: mat.NewDense(p, n, br.c), D: D, Dt: sys.Dt}
	if mat.Equal(zs.A, sys.A) && mat.Equal(zs.B, sys.B) && mat.Equal(zs.C, sys.C) && mat.Equal(zs.D, sys.D) {
		return sys
	}
	return zs
}

// scaleIO scales each input column of [B; D] (output row of [C D]) by the
// power of two bringing its largest entry nearest the geometric mean of
// those of the state columns of [A; C] (rows of [A B]), and reports
// whether any factor differed from 1.
func scaleIO(br *balancedRealization, d []float64) bool {
	n, m, p := br.n, br.m, br.p
	var colSum, rowSum, nc, nr int
	for k := range n {
		var cs, rs float64
		for i := range n {
			cs = max(cs, math.Abs(br.a[i*n+k]))
			rs = max(rs, math.Abs(br.a[k*n+i]))
		}
		for i := range p {
			cs = max(cs, math.Abs(br.c[i*n+k]))
		}
		for j := range m {
			rs = max(rs, math.Abs(br.b[k*m+j]))
		}
		if e, ok := binaryExp(cs); ok {
			colSum += e
			nc++
		}
		if e, ok := binaryExp(rs); ok {
			rowSum += e
			nr++
		}
	}
	if nc == 0 || nr == 0 {
		return false
	}
	changed := false
	colT, rowT := colSum/nc, rowSum/nr
	for j := range m {
		var s float64
		for i := range n {
			s = max(s, math.Abs(br.b[i*m+j]))
		}
		for i := range p {
			s = max(s, math.Abs(d[i*m+j]))
		}
		e, ok := binaryExp(s)
		if !ok || e == colT {
			continue
		}
		changed = true
		f := math.Ldexp(1, max(-500, min(500, colT-e)))
		for i := range n {
			br.b[i*m+j] *= f
		}
		for i := range p {
			d[i*m+j] *= f
		}
	}
	for i := range p {
		var s float64
		for j := range n {
			s = max(s, math.Abs(br.c[i*n+j]))
		}
		for j := range m {
			s = max(s, math.Abs(d[i*m+j]))
		}
		e, ok := binaryExp(s)
		if !ok || e == rowT {
			continue
		}
		changed = true
		f := math.Ldexp(1, max(-500, min(500, rowT-e)))
		for j := range n {
			br.c[i*n+j] *= f
		}
		for j := range m {
			d[i*m+j] *= f
		}
	}
	return changed
}

// binaryExp returns the exponent e with x in [2^(e-1), 2^e) for finite
// positive x.
func binaryExp(x float64) (int, bool) {
	if !(x > 0) || math.IsInf(x, 0) {
		return 0, false
	}
	_, e := math.Frexp(x)
	return e, true
}

// dggevEigenvaluesWorkLen returns the Dggev workspace length for an
// eigenvalues-only n×n pencil. The optimal size includes Dormqr's 64×64
// block-reflector buffer, but while k ≤ n stays within the Dgeqrf crossover
// and the Dormqr block size both run unblocked whatever lwork is, so the
// minimum 8n executes the same arithmetic.
func dggevEigenvaluesWorkLen(n int) int {
	nx := impl.Ilaenv(3, "DGEQRF", " ", n, n, -1, -1)
	nb := min(64, impl.Ilaenv(1, "DORMQR", "LT", n, n, n, -1))
	if n <= nx && n <= nb {
		return max(1, 8*n)
	}
	work := make([]float64, 1)
	impl.Dggev(lapack.LeftEVNone, lapack.RightEVNone, n,
		nil, n, nil, n, nil, nil, nil, nil, 1, nil, 1, work, -1)
	return int(work[0])
}

func zerosStaircase(A, B, C, D *mat.Dense, n, m, p int) (afOut, bfOut []float64, nu, rank int) {
	return zerosStaircaseWork(A, B, C, D, n, m, p, new(zerosWork))
}

// zerosStaircaseWork is zerosStaircase with the buffers of w, returning the
// pencil in w.out. Every LAPACK work array keeps the
// length zerosStaircase gives it, since lwork selects blocked code.
func zerosStaircaseWork(A, B, C, D *mat.Dense, n, m, p int, w *zerosWork) (afOut, bfOut []float64, nu, rank int) {
	if n == 0 && min(m, p) == 0 {
		return nil, nil, 0, 0
	}

	np := n + p
	mn := m + n
	stride := mn
	if stride == 0 {
		stride = 1
	}

	// Build compound matrix [B A; D C], (n+p) × (m+n), row-major
	bf := growFloats(&w.bf, np*stride)
	aRaw := A.RawMatrix()
	bRaw := B.RawMatrix()
	cRaw := C.RawMatrix()
	dRaw := D.RawMatrix()

	if m > 0 {
		copyStrided(bf, stride, bRaw.Data, bRaw.Stride, n, m)
	}
	if n > 0 {
		copyBlock(bf, stride, 0, m, aRaw.Data, aRaw.Stride, 0, 0, n, n)
	}
	if m > 0 {
		copyBlock(bf, stride, n, 0, dRaw.Data, dRaw.Stride, 0, 0, p, m)
	}
	if n > 0 {
		copyBlock(bf, stride, n, m, cRaw.Data, cRaw.Stride, 0, 0, p, n)
	}

	// Tolerance
	thresh := math.Sqrt(float64(np*mn)) * eps()
	tol := 10 * thresh

	// svlmax = Frobenius norm of compound matrix
	svlmax := 0.0
	for _, v := range bf {
		svlmax += v * v
	}
	svlmax = math.Sqrt(svlmax)

	// Pass 1: reduce D to full row rank
	infz := growInts(&w.infz, max(n, 1))
	kronl := growInts(&w.kronl, n+1)
	kronr := growInts(&w.kronr, n+1)

	nu, mu, _, ninfz := zerosStaircasePass(n, m, p, p, 0, svlmax, bf, stride, 0, infz, kronl, tol, growFloats(&w.pass, max(m+n, p+n, 1)))
	rank = mu

	numu := nu + mu
	if numu == 0 {
		return nil, nil, 0, rank
	}
	mnu := m + nu

	// Pertranspose (anti-transpose): AF[r][c] = BF[NUMU-1-c][MNU-1-r].
	// Fortran DCOPY copies each row of BF into a reversed column of AF.
	afStride := numu
	if afStride == 0 {
		afStride = 1
	}
	af := growFloats(&w.af, mnu*afStride)
	for r := range mnu {
		for c := range numu {
			af[r*afStride+c] = bf[(numu-1-c)*stride+(mnu-1-r)]
		}
	}

	nn := nu
	pp := m
	mm := mu

	if mu != m {
		// Pass 2: reduce D to square invertible
		ro2 := pp - mm
		sigma2 := mm
		nu, mu, _, _ = zerosStaircasePass(nn, mm, pp, ro2, sigma2, svlmax, af, afStride, ninfz, infz, kronr, tol, growFloats(&w.pass, max(mm+nn, pp+nn, 1)))
	}

	if nu == 0 {
		return nil, nil, 0, rank
	}

	// Pencil extraction
	i1 := nu + mu
	bfPencil := growFloats(&w.pencil, nu*i1)
	for i := 0; i < nu; i++ {
		bfPencil[i*i1+mu+i] = 1
	}

	if rank != 0 && mu > 0 {
		// D' block: MU rows × I1 cols, extract for DTZRZF
		dp := growFloats(&w.dp, mu*i1)
		copyBlock(dp, i1, 0, 0, af, afStride, nu, 0, mu, i1)

		tauRZ := growFloats(&w.tau, mu)
		work := growFloats(&w.query, 1)
		impl.Dtzrzf(mu, i1, dp, i1, tauRZ, work, -1)
		work = growFloats(&w.work, max(int(work[0]), 1))
		impl.Dtzrzf(mu, i1, dp, i1, tauRZ, work, len(work))

		l := i1 - mu
		work2 := growFloats(&w.query, 1)
		impl.Dormrz(blas.Right, blas.Trans, nu, i1, mu, l, dp, i1, tauRZ, af, afStride, work2, -1)
		work2 = growFloats(&w.work, max(int(work2[0]), 1))
		impl.Dormrz(blas.Right, blas.Trans, nu, i1, mu, l, dp, i1, tauRZ, af, afStride, work2, len(work2))
		impl.Dormrz(blas.Right, blas.Trans, nu, i1, mu, l, dp, i1, tauRZ, bfPencil, i1, work2, len(work2))
	}

	// Extract Af = af[0:nu, mu:mu+nu] and Bf = bf[0:nu, mu:mu+nu]
	afOut = growFloats(&w.out[0], nu*nu)
	bfOut = growFloats(&w.out[1], nu*nu)
	copyBlock(afOut, nu, 0, 0, af, afStride, 0, mu, nu, nu)
	copyBlock(bfOut, nu, 0, 0, bfPencil, i1, 0, mu, nu, nu)

	return afOut, bfOut, nu, rank
}

func zerosStaircasePass(n, m, p, ro, sigma int, svlmax float64, abcd []float64, stride int,
	ninfz int, infz, kronl []int, tol float64, work []float64) (nu, mu, nkrol, ninfzOut int) {

	mu = p
	nu = n
	nkrol = 0
	ninfzOut = ninfz

	iz := 0
	ik := 0
	mm1 := m

	for mu > 0 {
		ro1 := ro
		mnu := m + nu

		if m > 0 {
			// Step a: compress D rows, merge SIGMA triangular cols with RO new rows
			if sigma != 0 {
				irow := nu
				for i1 := 0; i1 < sigma; i1++ {
					colLen := ro + 1
					beta, t := impl.Dlarfg(colLen, abcd[irow*stride+i1], abcd[(irow+1)*stride+i1:], stride)
					abcd[irow*stride+i1] = beta

					if t != 0 && i1+1 < mnu {
						saved := abcd[irow*stride+i1]
						abcd[irow*stride+i1] = 1
						impl.Dlarf(blas.Left, colLen, mnu-i1-1, abcd[irow*stride+i1:], stride, t, abcd[irow*stride+i1+1:], stride, work)
						abcd[irow*stride+i1] = saved
					}
					irow++
				}
				// Zero lower triangular part
				for r := nu + 1; r < nu+ro+sigma; r++ {
					for c := 0; c < sigma && c < r-nu; c++ {
						abcd[r*stride+c] = 0
					}
				}
			}

			// Step b: rank-revealing QR on remaining D block
			if sigma < m {
				i1 := sigma
				irow := nu + sigma
				rankQR, _, jpvtSub, tauSub := colPivotQR(ro1, m-sigma, abcd[irow*stride+i1:], stride, tol, svlmax)

				// Apply column permutation to rows 0:nu+sigma, cols i1:i1+m-sigma
				impl.Dlapmt(true, nu+sigma, m-sigma, abcd[i1:], stride, jpvtSub)

				if rankQR > 0 {
					// Apply Q^T to C submatrix
					impl.Dormqr(blas.Left, blas.Trans, ro1, nu, rankQR,
						abcd[irow*stride+i1:], stride, tauSub[:rankQR],
						abcd[irow*stride+mm1:], stride, work, len(work))

					// Zero lower triangle of QR result
					if ro1 > 1 {
						for r := 1; r < ro1; r++ {
							for c := 0; c < min(r, rankQR); c++ {
								abcd[(irow+r)*stride+i1+c] = 0
							}
						}
					}
					ro1 -= rankQR
				}
			}
		}

		tau := ro1
		sigma = mu - tau

		// Infinite zero determination
		if iz > 0 {
			infz[iz-1] += ro - tau
			ninfzOut += iz * (ro - tau)
		}
		if ro1 == 0 {
			break
		}
		iz++

		if nu <= 0 {
			mu = sigma
			nu = 0
			ro = 0
		} else {
			// Step c: rank-revealing RQ on C2 block
			c2row := nu + sigma
			mntau := min(tau, nu)
			rank2, _, _, tau2 := rowPivotRQ(tau, nu, abcd[c2row*stride+mm1:], stride, tol, svlmax)

			if rank2 > 0 {
				irow2 := c2row + tau - rank2

				// Apply Q^T from RQ to [A;C1] from the right
				impl.Dormr2(blas.Right, blas.Trans, c2row, nu, rank2,
					abcd[irow2*stride+mm1:], stride, tau2[mntau-rank2:],
					abcd[mm1:], stride, work)

				// Apply Q to [B A] from the left
				impl.Dormr2(blas.Left, blas.NoTrans, nu, mnu, rank2,
					abcd[irow2*stride+mm1:], stride, tau2[mntau-rank2:],
					abcd[0:], stride, work)

				// Zero out
				for r := range rank2 {
					for c := 0; c < nu-rank2; c++ {
						abcd[(irow2+r)*stride+mm1+c] = 0
					}
				}
				if rank2 > 1 {
					for r := 1; r < rank2; r++ {
						for c := 0; c < r; c++ {
							abcd[(irow2+r)*stride+mm1+nu-rank2+c] = 0
						}
					}
				}
			}

			ro = rank2
		}

		// Kronecker indices
		kronl[ik] += tau - ro
		nkrol += kronl[ik]
		ik++

		nu -= ro
		mu = sigma + ro
		if ro == 0 {
			break
		}
	}

	return nu, mu, nkrol, ninfzOut
}

// sortZerosInsertion is the length up to which sort.Slice insertion-sorts.
const sortZerosInsertion = 12

// sortZeros orders z by modulus. Up to sortZerosInsertion zeros it runs the
// insertion sort sort.Slice uses at that length, so ties (conjugate pairs)
// land as sort.Slice puts them, without its allocations.
func sortZeros(z []complex128) {
	if len(z) <= sortZerosInsertion {
		var key [sortZerosInsertion]float64
		for i, v := range z {
			key[i] = cmplx.Abs(v)
		}
		for i := 1; i < len(z); i++ {
			for j := i; j > 0 && key[j] < key[j-1]; j-- {
				z[j], z[j-1] = z[j-1], z[j]
				key[j], key[j-1] = key[j-1], key[j]
			}
		}
		return
	}
	sort.Slice(z, func(i, j int) bool {
		return cmplx.Abs(z[i]) < cmplx.Abs(z[j])
	})
}

// pencilNorm bounds the norm of [A B; C D].
func pencilNorm(sys *System) float64 {
	return math.Hypot(math.Hypot(mat.Norm(sys.A, 2), mat.Norm(sys.B, 2)), math.Hypot(mat.Norm(sys.C, 2), mat.Norm(sys.D, 2)))
}
