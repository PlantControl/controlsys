package controlsys

import (
	"math"
	"math/cmplx"
	"sync"
)

// boundedResponse is the strictly proper response G(s) − D = C(sI−A)⁻¹B
// of an explicit model at points s, row-major p×m per point, with for each
// entry three first-order bounds: comp, on the error of the computed
// strictly proper response for the stored data (the exact identity
// G_sp − CÛ = C(sI−A)⁻¹(B − (sI−A)Û) with the residual formed in
// compensated arithmetic, one refinement step where the solve is poorly
// conditioned, and the rounding of the output product); ver, comp plus the
// a-priori GEPP term for the error of the computed C(sI−A)⁻¹, rigorous to
// second order and used only to verify; and data, ε·(|L||A||U| + |C||U| +
// |L||B|), U = (sI−A)⁻¹B and L = C(sI−A)⁻¹, the change of the response
// when every entry of A, B and C moves by ε relative: the resolution of
// the stored model; and terms, Σ_l |C_il||Û_lj|, the entry's own terms,
// the scale against which a reduction is judged. GEPP's backward error is |L̂||Û|-shaped and fills
// structural zeros of A, so it is not a componentwise perturbation of the
// data and data does not bound it. D is left out: it is shared by a model
// and its cut, and (Ĝ_sp + D) − D loses Ĝ_sp below ε|D|.
//
// newBoundedResponse forms comp and ver from the residual in plain double
// (its rounding bounded by γ_{k+4}·(|B| + |A||Û| + √2|s||Û|), k the
// nonzeros of a row of A: the plain complex product s·û errs by at most
// 2√2u|s||û| ≤ γ_{k+4}·√2|s||û|, the k + 2-term sum by γ_{k+1} of its
// terms) and the output product in plain double; sharp
// marks the points where sharpen has replaced them by the compensated
// bounds. A looser bound can fail to verify but never verifies wrongly, so
// callers sharpen only the points the plain bound does not verify.
// Responses and bounds are invariant under the exact power-of-two
// balancing the solve uses. ok is false at points where GEPP meets an
// exactly zero pivot. Where ok, a response or bound that leaves the double
// range is non-finite, and every judge takes its entry as undetermined:
// it neither verifies nor refutes (zpkJudgeEntries).
type boundedResponse struct {
	p, m  int
	g     []complex128
	comp  []float64
	ver   []float64
	data  []float64
	terms []float64
	ok    []bool
	sharp []bool
	ev    *responseEvaluator
}

// responseEvaluator keeps what sharpen needs per model: the balanced
// realization, the nonzeros of Â by row, Û and |L̂ᵀ| per point, and,
// formed at the first sharpen, the Veltkamp splits of Â's nonzeros and of
// Ĉ and the row constants of the compensated residual bound.
type responseEvaluator struct {
	br   balancedRealization
	n    int
	pts  []complex128
	rows []int
	cols []int
	aval []float64
	gamP []float64

	u     []complex128
	absV  []float64
	x     []complex128
	piv   []int
	lu    []complex128
	lupiv []int

	buf *responseBuffers
}

// responseBuffers holds the storage of a boundedResponse for reuse across
// calls (release), which otherwise dominate the cost on small
// models by allocation.
type responseBuffers struct {
	ints  []int
	f     []float64
	c     []complex128
	flags []bool
	lu    []complex128
	lupiv []int
	ev    responseEvaluator
}

var responseBufferPool = sync.Pool{New: func() any { return new(responseBuffers) }}

// zeroed is s resized to n zero elements, reallocated only when short.
func zeroed[T any](s []T, n int) []T {
	if cap(s) < n {
		return make([]T, n)
	}
	s = s[:n]
	clear(s)
	return s
}

// release returns b's storage for reuse; b must not be used afterwards.
func (b *boundedResponse) release() {
	if b.ev == nil || b.ev.buf == nil {
		return
	}
	buf := b.ev.buf
	buf.ev = responseEvaluator{}
	*b = boundedResponse{}
	responseBufferPool.Put(buf)
}

func gammaN(k int) float64 {
	ku := float64(k) * eps()
	return ku / (1 - ku)
}

// boundedResponseOf is newBoundedResponse for the explicit realization br,
// taken as is.
func boundedResponseOf(rz balancedRealization, pts []complex128) boundedResponse {
	return boundedResponseKeep(rz, pts, false)
}

// boundedResponseKeep is boundedResponseOf keeping, with keep, the GEPP
// factors of every point for factorsAt and sharpenAt.
func boundedResponseKeep(rz balancedRealization, pts []complex128, keep bool) boundedResponse {
	n, m, p := rz.n, rz.m, rz.p
	np, pm := len(pts), p*m
	buf := responseBufferPool.Get().(*responseBuffers)
	ev := &buf.ev
	*ev = responseEvaluator{br: rz, n: n, pts: pts, buf: buf}
	br := &ev.br
	nnz := 0
	for _, a := range br.a {
		if a != 0 {
			nnz++
		}
	}
	buf.ints = zeroed(buf.ints, 2*n+1+nnz)
	ints := buf.ints
	ev.rows, ev.cols, ev.piv = ints[:n+1], ints[n+1:n+1+nnz], ints[n+1+nnz:]
	buf.f = zeroed(buf.f, nnz+n+4*np*pm+np*n*p+3*n*m)
	f := buf.f
	ev.aval, ev.gamP, f = f[:nnz], f[nnz:nnz+n], f[nnz+n:]
	nnz = 0
	for i := range n {
		for l, a := range br.a[i*n : (i+1)*n] {
			if a != 0 {
				ev.cols[nnz], ev.aval[nnz] = l, a
				nnz++
			}
		}
		ev.rows[i+1] = nnz
		ev.gamP[i] = gammaN(nnz - ev.rows[i] + 4)
	}
	out := boundedResponse{
		p: p, m: m,
		comp:  f[:np*pm],
		ver:   f[np*pm : 2*np*pm],
		data:  f[2*np*pm : 3*np*pm],
		terms: f[3*np*pm : 4*np*pm],
		ev:    ev,
	}
	buf.flags = zeroed(buf.flags, 2*np)
	flags := buf.flags
	out.ok, out.sharp = flags[:np], flags[np:]
	f = f[4*np*pm:]
	ev.absV, f = f[:np*n*p], f[np*n*p:]
	au, absU, rb := f[:n*m], f[n*m:2*n*m], f[2*n*m:]
	buf.c = zeroed(buf.c, np*pm+np*n*m+n*n+n*p)
	out.g = buf.c[:np*pm]
	w := buf.c[np*pm:]
	ev.u, ev.x = w[:np*n*m], w[np*n*m:np*n*m+n*n]
	v := w[np*n*m+n*n:]
	if keep {
		buf.lu, buf.lupiv = zeroed(buf.lu, np*n*n), zeroed(buf.lupiv, np*n)
		ev.lu, ev.lupiv = buf.lu, buf.lupiv
	}
	safety, gn := 1+2*float64(n+4)*eps(), gammaN(n)
	for k, s := range pts {
		if !ev.factor(s) {
			continue
		}
		if keep {
			copy(ev.lu[k*n*n:(k+1)*n*n], ev.x)
			copy(ev.lupiv[k*n:(k+1)*n], ev.piv)
		}
		u, absV := ev.u[k*n*m:(k+1)*n*m], ev.absV[k*n*p:(k+1)*n*p]
		for i, b := range br.b {
			u[i] = complex(b, 0)
		}
		for i := range n {
			for j := range p {
				v[i*p+j] = complex(br.c[j*n+i], 0)
			}
		}
		cgeppSolve(ev.x, n, ev.piv, u, m)
		cgeppSolveT(ev.x, n, ev.piv, v, p)
		ev.absProducts(u, absU, au, m)
		sr, si, as := real(s), imag(s), math.Sqrt2*cmplx.Abs(s)
		for i := range n {
			for j := range p {
				absV[i*p+j] = cabs(v[i*p+j])
			}
			for j := range m {
				b := br.b[i*m+j]
				re, im := b, 0.0
				for q := ev.rows[i]; q < ev.rows[i+1]; q++ {
					a, z := ev.aval[q], u[ev.cols[q]*m+j]
					re += a * real(z)
					im += a * imag(z)
				}
				z := u[i*m+j]
				re += si*imag(z) - sr*real(z)
				im -= sr*imag(z) + si*real(z)
				rb[i*m+j] = cabs(complex(re, im)) + ev.gamP[i]*(math.Abs(b)+au[i*m+j]+as*absU[i*m+j])
			}
		}
		o := k * pm
		for i := range p {
			ci := br.c[i*n : (i+1)*n]
			for j := range m {
				var gr, gi, t, tc, cu float64
				for l, c := range ci {
					z, al := u[l*m+j], absV[l*p+i]
					gr += c * real(z)
					gi += c * imag(z)
					cl := math.Abs(c) * absU[l*m+j]
					t += al*(au[l*m+j]+math.Abs(br.b[l*m+j])) + cl
					tc += al * rb[l*m+j]
					cu += cl
				}
				out.g[o+i*m+j] = complex(gr, gi)
				out.data[o+i*m+j] = eps() * t
				out.terms[o+i*m+j] = cu
				bnd := safety * (tc + gn*cu)
				out.comp[o+i*m+j], out.ver[o+i*m+j] = bnd, bnd
			}
		}
		out.ok[k] = true
	}
	return out
}

// factor overwrites ev.x with the GEPP factors of sI − Â, pivots in
// ev.piv; false at an exactly zero pivot.
func (ev *responseEvaluator) factor(s complex128) bool {
	x := ev.x
	for i, a := range ev.br.a {
		x[i] = complex(-a, 0)
	}
	for i := range ev.n {
		x[i*ev.n+i] += s
	}
	return cgeppFactor(x, ev.n, ev.piv)
}

// absProducts sets absU = |u| and au = |Â||u| for the n×m u.
func (ev *responseEvaluator) absProducts(u []complex128, absU, au []float64, m int) {
	for i, z := range u {
		absU[i] = cabs(z)
	}
	clear(au)
	for i := range ev.n {
		ai := au[i*m : (i+1)*m]
		for q := ev.rows[i]; q < ev.rows[i+1]; q++ {
			a := math.Abs(ev.aval[q])
			for j, x := range absU[ev.cols[q]*m : (ev.cols[q]+1)*m] {
				ai[j] += a * x
			}
		}
	}
}

// cabs is |z|, by math.Hypot only where the squares leave the normal range.
func cabs(z complex128) float64 {
	re, im := real(z), imag(z)
	if s := re*re + im*im; s > 0x1p-1000 && s < 0x1p1000 {
		return math.Sqrt(s)
	}
	return math.Hypot(re, im)
}
