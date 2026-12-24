package controlsys

import (
	"cmp"
	"math"
	"slices"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/mat"
)

// holdDirectNorm is the norm of a·dt up to which holdIntegrals squares the
// matrix as it stands. Above it the squarings of a dense matrix would lose
// the slow modes beside the fast ones, and its real Schur form is used.
const holdDirectNorm = 16

// expm returns e^{a·dt}.
func expm(a *mat.Dense, dt float64) *mat.Dense {
	ad, _ := holdIntegrals(a, nil, dt, 0)
	return ad
}

// zohHold returns e^{a·dt} and ∫₀^dt e^{a·s} ds·b.
func zohHold(a, b *mat.Dense, dt float64) (ad, bd *mat.Dense) {
	ad, g := holdIntegrals(a, b, dt, 1)
	return ad, g[0]
}

// fohHold returns e^{a·dt}, Γ₀ = ∫₀^dt e^{a·s} ds·b and
// Γ₁ = ∫₀^dt e^{a·s}·(1 − s/dt) ds·b, the responses to a unit step and to a
// ramp reaching one at dt.
func fohHold(a, b *mat.Dense, dt float64) (ad, g0, g1 *mat.Dense) {
	ad, g := holdIntegrals(a, b, dt, 2)
	return ad, g[0], g[1]
}

// holdIntegrals returns e^{a·dt} and the first order input integrals of b, by
// scaling and squaring in balanced states. An a·dt of large norm is taken in
// real Schur form, where the squarings keep the diagonal blocks at their own
// exponentials, so that modes of any spread of rates keep their accuracy (Al-Mohy
// and Higham, A new scaling and squaring algorithm for the matrix
// exponential, 2009). The permutation of the balancing isolates integrators
// and chains of them, whose poles stay exactly one.
func holdIntegrals(a, b *mat.Dense, dt float64, order int) (*mat.Dense, []*mat.Dense) {
	n, _ := a.Dims()
	m := 0
	if order > 0 {
		_, m = b.Dims()
	}
	ints := make([]*mat.Dense, order)
	if n == 0 {
		for i := range ints {
			ints[i] = newDense(0, m)
		}
		return newDense(0, 0), ints
	}
	h := mat.NewDense(n, n, nil)
	h.Scale(dt, a)
	perm, scale, ilo, ihi := balancePermuted(h)
	var g *mat.Dense
	columns := make([]float64, m)
	if m > 0 {
		g = mat.NewDense(n, m, nil)
		for j := range m {
			// A large b would add squarings to e^{a·dt}.
			peak := 0.0
			for i, s := range scale {
				v := b.At(perm[i], j) * dt / s
				g.Set(i, j, v)
				peak = math.Max(peak, math.Abs(v))
			}
			columns[j] = 1
			if peak > 0 && isFinite(peak) {
				_, e := math.Frexp(peak)
				columns[j] = math.Ldexp(1, e-1)
			}
			for i := range n {
				g.Set(i, j, g.At(i, j)/columns[j])
			}
		}
	}
	norm := mat.Norm(h, 1)
	var z *mat.Dense
	triangular := norm > holdDirectNorm && isFinite(norm)
	if triangular && !upperQuasiTriangular(h) {
		z, triangular = schurWithin(h, ilo, ihi)
		if triangular && m > 0 {
			g.Mul(z.T(), mat.DenseCopyOf(g))
		}
	}
	ad := scaledHold(h, g, norm, ints, triangular)
	if z != nil && triangular {
		var tmp mat.Dense
		tmp.Mul(z, ad)
		ad.Mul(&tmp, z.T())
		for _, x := range ints {
			if m > 0 {
				x.Mul(z, mat.DenseCopyOf(x))
			}
		}
	}
	out := mat.NewDense(n, n, nil)
	for i, s := range scale {
		for j, r := range scale {
			out.Set(perm[i], perm[j], ad.At(i, j)*s/r)
		}
	}
	for k, x := range ints {
		y := newDense(n, m)
		for i, s := range scale {
			for j, c := range columns {
				y.Set(perm[i], j, x.At(i, j)*c*s)
			}
		}
		ints[k] = y
	}
	return out, ints
}

// balancePermuted overwrites h with its balanced form H, triangular outside
// rows ilo to ihi: h[perm[i]][perm[j]] = scale[i]·H[i][j]/scale[j].
func balancePermuted(h *mat.Dense) (perm []int, scale []float64, ilo, ihi int) {
	hr := h.RawMatrix()
	n := hr.Rows
	scale, perm = make([]float64, n), make([]int, n)
	ilo, ihi = impl.Dgebal(lapack.PermuteScale, n, hr.Data, hr.Stride, scale)
	for i := range perm {
		perm[i] = i
	}
	swap := func(i int) {
		k := int(scale[i])
		perm[i], perm[k] = perm[k], perm[i]
		scale[i] = 1
	}
	for i := n - 1; i > ihi; i-- {
		swap(i)
	}
	for i := range ilo {
		swap(i)
	}
	sortGraded(h, perm, scale, ilo, ihi)
	return perm, scale, ilo, ihi
}

// blockTriangular reports a split of the active block into two diagonal
// blocks with zeros below them. Mixing them would lose a weak coupling.
func blockTriangular(h *mat.Dense, ilo, ihi int) bool {
	reach := ilo
	for j := ilo; j < ihi; j++ {
		for i := ihi; i > max(j, reach); i-- {
			if h.At(i, j) != 0 {
				reach = i
				break
			}
		}
		if reach <= j {
			return true
		}
	}
	return false
}

// sortGraded orders the states of the active block from large to small, the
// grading for which the QR algorithm keeps the small eigenvalues accurate.
func sortGraded(h *mat.Dense, perm []int, scale []float64, ilo, ihi int) {
	size := make([]float64, len(perm))
	order := make([]int, len(perm))
	for i := range order {
		order[i] = i
		for j := ilo; j <= ihi; j++ {
			size[i] = math.Max(size[i], math.Abs(h.At(i, j)))
		}
	}
	slices.SortStableFunc(order[ilo:ihi+1], func(a, b int) int { return cmp.Compare(size[b], size[a]) })
	if slices.IsSorted(order) || blockTriangular(h, ilo, ihi) {
		return
	}
	from := mat.DenseCopyOf(h)
	p, s := slices.Clone(perm), slices.Clone(scale)
	for i, a := range order {
		perm[i], scale[i] = p[a], s[a]
		for j, b := range order {
			h.Set(i, j, from.At(a, b))
		}
	}
}

// schurWithin overwrites h, which is triangular outside rows ilo to ihi,
// with its real Schur form and returns the Schur vectors.
func schurWithin(h *mat.Dense, ilo, ihi int) (*mat.Dense, bool) {
	n, _ := h.Dims()
	hr := h.RawMatrix()
	saved := mat.DenseCopyOf(h)
	tau := make([]float64, n)
	wr, wi := make([]float64, n), make([]float64, n)
	work := make([]float64, 1)
	impl.Dgehrd(n, ilo, ihi, hr.Data, hr.Stride, tau[:n-1], work, -1)
	size := work[0]
	z := mat.NewDense(n, n, nil)
	zr := z.RawMatrix()
	impl.Dhseqr(lapack.EigenvaluesAndSchur, lapack.SchurOrig, n, ilo, ihi, hr.Data, hr.Stride, wr, wi, zr.Data, zr.Stride, work, -1)
	work = make([]float64, int(max(size, work[0], float64(4*n))))
	impl.Dgehrd(n, ilo, ihi, hr.Data, hr.Stride, tau[:n-1], work, len(work))
	impl.Dlacpy(blas.Lower, n, n, hr.Data, hr.Stride, zr.Data, zr.Stride)
	impl.Dorghr(n, ilo, ihi, zr.Data, zr.Stride, tau[:n-1], work, len(work))
	for i := range n {
		for j := range i - 1 {
			h.Set(i, j, 0)
		}
	}
	if impl.Dhseqr(lapack.EigenvaluesAndSchur, lapack.SchurOrig, n, ilo, ihi, hr.Data, hr.Stride, wr, wi, zr.Data, zr.Stride, work, len(work)) != 0 {
		h.Copy(saved)
		return nil, false
	}
	return z, true
}

// scaledHold returns e^h and fills ints with the integrals of g over a unit
// step: a Padé approximant of the scaled augmented matrix, then doubling.
func scaledHold(h, g *mat.Dense, norm float64, ints []*mat.Dense, triangular bool) *mat.Dense {
	n, _ := h.Dims()
	order, m := len(ints), 0
	if g != nil {
		_, m = g.Dims()
	}
	s := 0
	if norm > 4 && isFinite(norm) {
		s = math.Ilogb(norm) - 1
	}
	step := math.Ldexp(1, -s)
	q := n + order*m
	aug := mat.NewDense(q, q, nil)
	aug.Slice(0, n, 0, n).(*mat.Dense).Scale(step, h)
	if m > 0 {
		aug.Slice(0, n, n, n+m).(*mat.Dense).Scale(step, g)
	}
	for i := n; i < n+(order-1)*m; i++ {
		aug.Set(i, i+m, 1)
	}
	var e, next mat.Dense
	expGuarded(&e, aug)
	ad := mat.DenseCopyOf(e.Slice(0, n, 0, n))
	for k := range ints {
		ints[k] = newDense(n, m)
		if m > 0 {
			ints[k].Copy(e.Slice(0, n, n+k*m, n+(k+1)*m))
		}
	}
	if triangular {
		exactExpBlocks(ad, h, step)
	}
	for ; s > 0; s-- {
		if m > 0 && order == 2 {
			// Γ₁ over the double step is (Γ₁ + E·Γ₁ + Γ₀)/2.
			next.Mul(ad, ints[1])
			ints[1].Add(ints[1], &next)
			ints[1].Add(ints[1], ints[0])
			ints[1].Scale(0.5, ints[1])
		}
		if m > 0 && order > 0 {
			next.Reset()
			next.Mul(ad, ints[0])
			ints[0].Add(ints[0], &next)
			next.Reset()
		}
		next.Mul(ad, ad)
		ad.Copy(&next)
		next.Reset()
		step *= 2
		if triangular {
			exactExpBlocks(ad, h, step)
		}
	}
	return ad
}

// exactExpBlocks sets the diagonal blocks of e, the exponential of the
// quasi-triangular t·step, to their own exponentials, and clears the
// entries below them.
func exactExpBlocks(e, t *mat.Dense, step float64) {
	n, _ := t.Dims()
	for i := 0; i < n; i++ {
		if i+1 < n && t.At(i+1, i) != 0 {
			a, b, c, d := t.At(i, i)*step, t.At(i, i+1)*step, t.At(i+1, i)*step, t.At(i+1, i+1)*step
			// e^M = e^μ·(cosh δ·I + (sinh δ/δ)·(M − μI)), δ² = ((a−d)/2)² + bc.
			mu, half := (a+d)/2, (a-d)/2
			square := half*half + b*c
			ch, sh := 1.0, 1.0
			if w := math.Sqrt(math.Abs(square)); w != 0 && square < 0 {
				ch, sh = math.Cos(w), math.Sin(w)/w
			} else if w != 0 {
				ch, sh = math.Cosh(w), math.Sinh(w)/w
			}
			f := math.Exp(mu)
			e.Set(i, i, f*(ch+sh*half))
			e.Set(i, i+1, f*sh*b)
			e.Set(i+1, i, f*sh*c)
			e.Set(i+1, i+1, f*(ch-sh*half))
			for k := range i {
				e.Set(i, k, 0)
				e.Set(i+1, k, 0)
			}
			i++
			continue
		}
		e.Set(i, i, math.Exp(t.At(i, i)*step))
		for k := range i {
			e.Set(i, k, 0)
		}
	}
}

// realSchur returns the real Schur form a = z·t·zᵀ, row-major.
func realSchur(a *mat.Dense) (t, z []float64, ok bool) {
	n, _ := a.Dims()
	t = make([]float64, n*n)
	ar := a.RawMatrix()
	copyStrided(t, n, ar.Data, ar.Stride, n, n)
	z = make([]float64, n*n)
	wr, wi := make([]float64, n), make([]float64, n)
	bwork := make([]bool, n)
	query := make([]float64, 1)
	impl.Dgees(lapack.SchurHess, lapack.SortNone, nil, n, t, n, wr, wi, z, n, query, -1, bwork)
	work := make([]float64, int(query[0]))
	_, ok = impl.Dgees(lapack.SchurHess, lapack.SortNone, nil, n, t, n, wr, wi, z, n, work, len(work), bwork)
	return t, z, ok
}

// upperQuasiTriangular reports that a is in real Schur shape: zero below
// its subdiagonal, with subdiagonal nonzeros only in non-adjacent 2×2
// diagonal blocks of complex eigenvalues.
func upperQuasiTriangular(a *mat.Dense) bool {
	n, _ := a.Dims()
	r := a.RawMatrix()
	at := func(i, j int) float64 { return r.Data[i*r.Stride+j] }
	for i := 1; i < n; i++ {
		for j := 0; j < i-1; j++ {
			if at(i, j) != 0 {
				return false
			}
		}
		if at(i, i-1) == 0 {
			continue
		}
		if i >= 2 && at(i-1, i-2) != 0 {
			return false
		}
		h := (at(i-1, i-1) - at(i, i)) / 2
		if !(h*h+at(i-1, i)*at(i, i-1) < 0) {
			return false
		}
	}
	return true
}
