package controlsys

import (
	"fmt"
	"math"
	"math/cmplx"
	"slices"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/mat"
)

// rationalRow is the zero-pole-gain form of one output row: channel j is
// gain[j]·Π(s − zeros[j])/Π(s − poles).
type rationalRow struct {
	poles []complex128
	zeros [][]complex128
	gain  []float64
}

// channelRows returns the rows of sys and the coefficients of s, s², … of its
// polynomial part, nil for a proper model. Internal delays are refused. A
// singular E is reduced as in Step and IsProper.
func (sys *System) channelRows(opts *TransferFuncOpts) ([]rationalRow, []*mat.Dense, error) {
	if sys.internalDelayCount() > 0 {
		return nil, nil, fmt.Errorf("internal delays: %w", ErrDelayNotRepresentable)
	}
	if !sys.IsDescriptor() {
		rows, err := sys.rationalRows(opts, sys)
		return rows, nil, err
	}
	var lu mat.LU
	lu.Factorize(sys.E)
	if eRankDeficient(sys.E, &lu) && sys.recoveredPencil() == nil {
		proper, poly, err := sys.weierstrassReduceParts()
		if err != nil {
			return nil, nil, err
		}
		sys.trimFeedthrough(proper)
		rows, err := proper.rationalRows(opts, proper)
		return rows, poly, err
	}
	explicit, err := sys.nonsingularFold()
	if explicit == nil {
		return nil, nil, err
	}
	rows, err := explicit.rationalRows(opts, sys)
	return rows, nil, err
}

// trimFeedthrough zeroes the feedthrough of the reduction proper of sys at the
// rounding level of the algebraic part, C·A⁻¹·B: a channel would otherwise
// have as many zeros as poles.
func (sys *System) trimFeedthrough(proper *System) {
	n, m, p := sys.Dims()
	tol := 100 * float64(n) * eps()
	a := mat.Norm(sys.A, 2)
	for i := range p {
		c := mat.Norm(sys.C.RowView(i), 2) / a
		for j := range m {
			d := proper.D.At(i, j)
			if math.Abs(d) <= tol*(math.Abs(sys.D.At(i, j))+c*mat.Norm(sys.B.ColView(j), 2)) {
				proper.D.Set(i, j, 0)
			}
		}
	}
}

// nonsingularFold is the explicit form of a descriptor with a nonsingular E:
// ToExplicit, or schurFold when E stays ill-conditioned after equilibration.
func (sys *System) nonsingularFold() (*System, error) {
	if descriptorFoldInaccurate(sys.E) {
		if eq := equilibrateDescriptor(sys); descriptorFoldInaccurate(eq.E) {
			if out, err := eq.schurFold(); err == nil {
				return out, nil
			}
		}
	}
	return sys.ToExplicit()
}

// schurFold is E⁻¹ applied in generalized Schur coordinates with the fastest
// poles first, so that small pivots of E scale only their own rows: an LU fold
// spreads the rounding of the fast modes over the slow ones.
func (sys *System) schurFold() (*System, error) {
	n, m, p := sys.Dims()
	s, t, q, z := make([]float64, n*n), make([]float64, n*n), make([]float64, n*n), make([]float64, n*n)
	alphar, alphai, beta := make([]float64, n), make([]float64, n), make([]float64, n)
	all := func(_, _, _ float64) bool { return true }
	if _, _, ok := orderedQZ(n, sys.A.RawMatrix(), sys.E.RawMatrix(), all, s, t, q, z, alphar, alphai, beta); !ok {
		return nil, fmt.Errorf("generalized Schur form: %w", ErrSchurFailed)
	}
	work := make([]float64, 4*n+16)
	for done := 0; done < n; {
		best, size, speed := done, 1, -1.0
		for i := done; i < n; {
			k, v := 1, math.Abs(s[i*n+i])/math.Abs(t[i*n+i])
			if i+1 < n && s[(i+1)*n+i] != 0 {
				k = 2
				v = math.Sqrt(math.Abs(s[i*n+i]*s[(i+1)*n+i+1]-s[i*n+i+1]*s[(i+1)*n+i])) / math.Sqrt(math.Abs(t[i*n+i]*t[(i+1)*n+i+1]))
			}
			if v > speed {
				best, size, speed = i, k, v
			}
			i += k
		}
		if best > done {
			if _, _, ok := impl.Dtgexc(true, true, n, s, n, t, n, q, n, z, n, best, done, work, len(work)); !ok {
				return nil, fmt.Errorf("generalized Schur form: %w", ErrSchurFailed)
			}
		}
		done += size
	}
	b, c := mat.NewDense(n, max(m, 1), nil), mat.NewDense(max(p, 1), n, nil)
	if m > 0 {
		b.Mul(mat.NewDense(n, n, q).T(), sys.B)
	}
	if p > 0 {
		c.Mul(sys.C, mat.NewDense(n, n, z))
	}
	blas64.Trsm(blas.Left, blas.NoTrans, 1, blas64.Triangular{Uplo: blas.Upper, Diag: blas.NonUnit, N: n, Data: t, Stride: n}, b.RawMatrix())
	blas64.Trsm(blas.Left, blas.NoTrans, 1, blas64.Triangular{Uplo: blas.Upper, Diag: blas.NonUnit, N: n, Data: t, Stride: n}, blas64.General{Rows: n, Cols: n, Stride: n, Data: s})
	if !allFinite(s) || !allFinite(b.RawMatrix().Data) {
		return nil, ErrOverflow
	}
	return &System{A: mat.NewDense(n, n, s), B: b, C: c, D: sys.D, Dt: sys.Dt}, nil
}

// rationalRows returns the rows of the explicit sys, external delays ignored,
// as MATLAB zpk(ss): each row keeps the states it structurally sees, less
// those uncontrollable or unobservable within the staircase tolerance. Its
// poles are the eigenvalues that remain, and each channel has its invariant
// zeros and the gain that matches the response
// at one point.
func (sys *System) rationalRows(opts *TransferFuncOpts, model *System) ([]rationalRow, error) {
	if opts == nil {
		opts = &TransferFuncOpts{}
	}
	n, m, p := sys.Dims()
	rows := make([]rationalRow, p)
	type group struct{ states, rows []int }
	var groups []group
	for i := range rows {
		rows[i] = rationalRow{zeros: make([][]complex128, m), gain: make([]float64, m)}
		if m == 0 {
			continue
		}
		copy(rows[i].gain, sys.D.RawRowView(i))
		if n == 0 {
			continue
		}
		states := structuralStates(outputRow(sys, i), true, true)
		if len(states) == 0 {
			continue
		}
		g := slices.IndexFunc(groups, func(g group) bool { return slices.Equal(g.states, states) })
		if g < 0 {
			g = len(groups)
			groups = append(groups, group{states: states})
		}
		groups[g].rows = append(groups[g].rows, i)
	}
	for _, g := range groups {
		sub := sys
		if len(g.states) < n {
			a, b, c := structuralSubsystem(sys, g.states)
			sub = &System{A: a, B: b, C: c, D: sys.D, Dt: sys.Dt}
		}
		if err := sub.convertRows(rows, g.rows, opts, model); err != nil {
			return nil, err
		}
	}
	return rows, nil
}

// outputRow is the one-output model of row i, sharing the data of sys.
func outputRow(sys *System, i int) *System {
	n, m, _ := sys.Dims()
	return &System{A: sys.A, B: sys.B, C: mat.NewDense(1, n, sys.C.RawRowView(i)), D: mat.NewDense(1, m, sys.D.RawRowView(i)), E: sys.E, Dt: sys.Dt}
}

// convertRows fills the given rows from sys, all of whose states they see. A
// row without its hidden modes is used only when it matches the response, with
// no slack: large terms or a high peak would excuse the loss of a slow mode.
func (sys *System) convertRows(rows []rationalRow, which []int, opts *TransferFuncOpts, model *System) error {
	n, m, _ := sys.Dims()
	hidden, err := sys.newHiddenModes(opts)
	if err != nil {
		return err
	}
	var full []complex128
	var work zerosWork
	for _, i := range which {
		row := outputRow(sys, i)
		red, err := hidden.remove(i)
		if err != nil {
			return err
		}
		if red != nil {
			r := rationalRow{zeros: make([][]complex128, m), gain: slices.Clone(rows[i].gain)}
			if red.n() > 0 {
				poles, err := closedPoles(red)
				if err != nil {
					return err
				}
				if err := r.fill(red, poles, &work); err != nil {
					return err
				}
			}
			if full == nil {
				if full, err = closedPoles(sys); err != nil {
					return err
				}
			}
			if match, _ := compareZPK(outputRow(model, i), rowsZPK([]rationalRow{r}, sys.Dt), 0, slowerPoles(full, r.poles, sys.Dt)...); match {
				rows[i] = r
				continue
			}
		}
		if full == nil {
			if full, err = closedPoles(sys); err != nil {
				return err
			}
		}
		if len(full) != n {
			return fmt.Errorf("%d poles of %d states: %w", len(full), n, ErrSchurFailed)
		}
		if err := rows[i].fill(row, full, &work); err != nil {
			return err
		}
	}
	return nil
}

// slowerPoles returns the poles much slower than every one kept, moved out to
// 10⁻³ of the slowest: further in, rounding alone gives a hidden mode a response.
func slowerPoles(poles, kept []complex128, dt float64) []complex128 {
	origin := complex(0, 0)
	if dt > 0 {
		origin = 1
	}
	slowest := math.Inf(1)
	for _, p := range kept {
		slowest = min(slowest, cmplx.Abs(p-origin))
	}
	var out []complex128
	for _, p := range poles {
		if cmplx.Abs(p-origin) < 1e-3*slowest {
			out = append(out, origin-complex(1e-3*slowest, 0))
		}
	}
	return out
}

func rowsZPK(rows []rationalRow, dt float64) *ZPK {
	z := &ZPK{Dt: dt}
	for _, r := range rows {
		poles := make([][]complex128, len(r.gain))
		for j, k := range r.gain {
			if k != 0 {
				poles[j] = copyComplex(r.poles)
			}
		}
		z.Zeros, z.Poles, z.Gain = append(z.Zeros, r.zeros), append(z.Poles, poles), append(z.Gain, r.gain)
	}
	return z
}

// hiddenModes is the controllable part of a model, on which the observability
// staircase of each output row runs. The staircases see A balanced alone and
// B and C scaled per channel, so neither state nor channel units decide a rank.
type hiddenModes struct {
	sys           *System
	at, bt, c     *mat.Dense
	inExp, outExp []int
	tol, floor    float64
	nc            int
}

func (sys *System) newHiddenModes(opts *TransferFuncOpts) (*hiddenModes, error) {
	n, m, p := sys.Dims()
	br := newRealizationCopy(sys, n, m, p)
	br.balanceWeighted(nil, 0, 0)
	a, b, c := mat.NewDense(n, n, br.a), mat.NewDense(n, m, br.b), mat.NewDense(p, n, br.c)
	h := &hiddenModes{sys: sys, tol: opts.ObservabilityTol}
	h.inExp, h.outExp = reduceIOExponents(a, b, c)
	ldexpIO(b, c, h.inExp, h.outExp, 1)
	ctrb, err := controllabilityStaircaseFloor(a, b, c, opts.ControllabilityTol, ctrbfFloor(a, opts.ControllabilityTol), false)
	if err != nil {
		return nil, err
	}
	if h.nc = ctrb.NCont; h.nc == 0 {
		return h, nil
	}
	h.at = mat.DenseCopyOf(ctrb.A.Slice(0, h.nc, 0, h.nc).T())
	h.bt = mat.DenseCopyOf(ctrb.B.Slice(0, h.nc, 0, m).T())
	h.c = ctrb.C
	h.floor = ctrbfFloor(ctrb.A, h.tol)
	if h.tol == 0 {
		h.floor *= 10
	}
	return h, nil
}

// remove returns the model of output row i without its hidden modes, nil when
// it has none.
func (h *hiddenModes) remove(i int) (*System, error) {
	n, m, _ := h.sys.Dims()
	d := mat.NewDense(1, m, h.sys.D.RawRowView(i))
	if h.nc == 0 {
		return &System{D: d, Dt: h.sys.Dt}, nil
	}
	obs, err := controllabilityStaircaseFloor(h.at, mat.DenseCopyOf(h.c.Slice(i, i+1, 0, h.nc).T()), h.bt, h.tol, h.floor, false)
	if err != nil {
		return nil, err
	}
	k := obs.NCont
	switch k {
	case n:
		return nil, nil
	case 0:
		return &System{D: d, Dt: h.sys.Dt}, nil
	}
	b, c := mat.DenseCopyOf(obs.C.Slice(0, m, 0, k).T()), mat.DenseCopyOf(obs.B.Slice(0, k, 0, 1).T())
	if h.inExp != nil {
		ldexpIO(b, c, h.inExp, h.outExp[i:i+1], -1)
	}
	return &System{A: mat.DenseCopyOf(obs.A.Slice(0, k, 0, k).T()), B: b, C: c, D: d, Dt: h.sys.Dt}, nil
}

func closedPoles(sys *System) ([]complex128, error) {
	poles, err := sys.storedPencilPoles()
	if err != nil {
		return nil, err
	}
	poles, ok := matchedConjugateClosed(poles)
	if !ok {
		return nil, fmt.Errorf("poles are not finite conjugate pairs: %w", ErrSchurFailed)
	}
	return poles, nil
}

// fill sets r to the one-output model row with the given poles.
func (r *rationalRow) fill(row *System, poles []complex128, work *zerosWork) error {
	_, m, _ := row.Dims()
	r.poles = poles
	s0 := gainProbe(row, poles)
	g := make([]complex128, m)
	if err := evalWithPoleLimit(newFrequencyEvaluator(row).pointSolver(1).evalInto, row, pointAt(s0), g); err != nil {
		return err
	}
	for j := range m {
		r.gain[j] = 0
		d := row.D.At(0, j)
		ch := row
		if m > 1 {
			ch = &System{A: row.A, B: mat.DenseCopyOf(row.B.ColView(j)), C: row.C, D: mat.NewDense(1, 1, []float64{d}), Dt: row.Dt}
		}
		res, err := mimoZerosWork(ch, work)
		if err != nil {
			return err
		}
		if res.Rank == 0 {
			continue
		}
		zeros, ok := matchedConjugateClosed(res.Zeros)
		if !ok {
			return fmt.Errorf("zeros are not finite conjugate pairs: %w", ErrSchurFailed)
		}
		k := real(g[j] / matchedRootRatio(zeros, poles, s0))
		if h, ok := leadingMarkov(ch, len(poles)-len(zeros)); ok && h != k {
			switch d := math.Abs(k - h); {
			case d <= 1e-6*math.Abs(h):
				k = h
			case d <= 1e-2*math.Abs(h):
				// The roots are inaccurate; the fit keeps the response near the poles.
			default:
				match := func(gain, slack float64) bool {
					row := rationalRow{poles: poles, zeros: [][]complex128{zeros}, gain: []float64{gain}}
					ok, _ := compareZPK(ch, rowsZPK([]rationalRow{row}, ch.Dt), slack)
					return ok
				}
				if match(h, 0) || !match(k, 1) {
					k = h
				}
			}
		}
		if math.IsInf(k, 0) || math.IsNaN(k) {
			return ErrOverflow
		}
		r.zeros[j], r.gain[j] = zeros, k
	}
	return nil
}

// leadingMarkov is the gain of the single-channel sys of relative degree r:
// D, or C·A^(r−1)·B. It reports false when cancellation spoils it.
func leadingMarkov(sys *System, r int) (float64, bool) {
	if r <= 0 {
		return sys.D.At(0, 0), r == 0
	}
	n, _, _ := sys.Dims()
	a, bl := sys.A.RawMatrix(), blas64.Implementation()
	v, size := make([]float64, n), make([]float64, n)
	for i := range v {
		v[i] = sys.B.At(i, 0)
		size[i] = math.Abs(v[i])
	}
	next, nextSize := make([]float64, n), make([]float64, n)
	for range r - 1 {
		bl.Dgemv(blas.NoTrans, n, n, 1, a.Data, a.Stride, v, 1, 0, next, 1)
		for i := range n {
			nextSize[i] = 0
			for j, x := range a.Data[i*a.Stride : i*a.Stride+n] {
				nextSize[i] += math.Abs(x) * size[j]
			}
		}
		v, next, size, nextSize = next, v, nextSize, size
	}
	var h, bound float64
	for i, c := range sys.C.RawRowView(0) {
		h += c * v[i]
		bound += math.Abs(c) * size[i]
	}
	return h, math.Abs(h) > 1e-4*bound && !math.IsInf(bound, 0)
}

// gainProbe is the point farthest from the poles among five at the angles
// 45° to 135° and the modulus of the smallest pole (about z = 1 for a discrete
// model), where the response is not yet lost to roll-off. A pole or pair that
// rounding may have moved from the origin is passed over. When every pole is
// within √ε of the origin relative to A, as rounding splits a double one, the
// modulus is the size of A: sI − A is singular to rounding nearer in.
func gainProbe(sys *System, poles []complex128) complex128 {
	origin := complex(0, 0)
	if sys.Dt > 0 {
		origin = 1
	}
	dist := make([]float64, len(poles))
	for i, p := range poles {
		dist[i] = cmplx.Abs(p - origin)
	}
	slices.Sort(dist)
	a, _ := balancedStates(sys.A)
	a = mat.DenseCopyOf(a)
	for i := range dist {
		a.Set(i, i, a.At(i, i)-real(origin))
	}
	size := mat.Norm(a, 1)
	r, noise := 1.0, 1e6*eps()*dist[len(dist)-1]
	switch far := dist[len(dist)-1]; {
	case size > 0 && far <= math.Sqrt(100*eps())*size:
		r = size
	case len(dist) > 2 && dist[1] <= math.Sqrt(noise*far):
		r = dist[2]
	case len(dist) > 1 && dist[0] <= noise:
		r = dist[1]
	case dist[0] > 0:
		r = dist[0]
	}
	if r == 0 {
		r = 1
	}
	best, at := -1.0, origin
	for _, theta := range []float64{0.25, 0.4, 0.5, 0.6, 0.75} {
		s, d := origin+cmplx.Rect(r, theta*math.Pi), math.Inf(1)
		for _, p := range poles {
			d = min(d, cmplx.Abs(s-p))
		}
		if d > best {
			best, at = d, s
		}
	}
	return at
}

// polynomials returns the monic common denominator and the numerators of r.
func (r *rationalRow) polynomials() (den []float64, num [][]float64) {
	den = polyFromComplexRoots(sortConjugatePairs(r.poles))
	num = make([][]float64, len(r.gain))
	for j, k := range r.gain {
		num[j] = polyFromComplexRoots(sortConjugatePairs(r.zeros[j])).Scale(k)
	}
	return den, num
}

// rationalTransferFunction is TransferFunction of an explicit sys, unchecked
// and without external delays.
func (sys *System) rationalTransferFunction(opts *TransferFuncOpts) (*TransferFuncResult, error) {
	rows, err := sys.rationalRows(opts, sys)
	if err != nil {
		return nil, err
	}
	return sys.expandRows(rows)
}

func (sys *System) expandRows(rows []rationalRow) (*TransferFuncResult, error) {
	p := len(rows)
	tf := &TransferFunc{Num: make([][][]float64, p), Den: make([][]float64, p), Dt: sys.Dt,
		InputName: copyStringSlice(sys.InputName), OutputName: copyStringSlice(sys.OutputName)}
	res := &TransferFuncResult{TF: tf, RowDegrees: make([]int, p)}
	for i := range rows {
		tf.Den[i], tf.Num[i] = rows[i].polynomials()
		if !allFinite(tf.Den[i]) || slices.ContainsFunc(tf.Num[i], func(c []float64) bool { return !allFinite(c) }) {
			return nil, ErrOverflow
		}
		res.RowDegrees[i] = len(rows[i].poles)
		res.MinimalOrder += len(rows[i].poles)
	}
	return res, nil
}
