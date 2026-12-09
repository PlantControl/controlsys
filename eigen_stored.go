package controlsys

import (
	"math"
	"math/cmplx"

	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/lapack"
	"plantcontrol.org/v1/gonum/lapack/gonum"
	"plantcontrol.org/v1/gonum/mat"
)

// geevBignum is the largest entry LAPACK's xGEEV leaves unscaled:
// 1/(√safmin/ulp) with ulp = 2⁻⁵², safmin = 2⁻¹⁰²².
const geevBignum = 0x1p459

// storedEigen is mat.Eigen for model data, which may be graded far beyond
// the floating-point range of one row. xGEEV scales A by xLASCL into
// [smlnum, bignum] before it balances, so where the largest entry exceeds
// bignum it flushes the entries more than ~2³⁰⁰ below it, which a diagonal
// similarity would have brought to the scale of the eigenvalues; the
// eigenvalues come back wrong with no sign of failure. Such an A is
// balanced first (permutation and power-of-two scaling, DGEBAL), and the
// eigenvalues are those of the balanced matrix, the same as A's in exact
// arithmetic; eigenvectors are mapped back to A's coordinates and
// normalized as xGEEV returns them. Below bignum, A goes to mat.Eigen as
// stored, unchanged. Factorize fails with lossy set when the balanced
// matrix still spans more than xGEEV keeps, so its result is unverified.
type storedEigen struct {
	eig      mat.Eigen
	scale    []float64
	ilo, ihi int
	lossy    bool
}

// Factorize computes the eigen decomposition of the square matrix a as
// mat.Eigen.Factorize does, balancing a first where its largest entry
// exceeds geevBignum.
func (e *storedEigen) Factorize(a mat.Matrix, kind mat.EigenKind) bool {
	e.scale, e.lossy = nil, false
	n, _ := a.Dims()
	if !(maxAbsEntry(a) > geevBignum) {
		return e.eig.Factorize(a, kind)
	}
	b := mat.DenseCopyOf(a)
	raw := b.RawMatrix()
	e.scale = make([]float64, n)
	e.ilo, e.ihi = gonum.Implementation{}.Dgebal(lapack.PermuteScale, n, raw.Data, raw.Stride, e.scale)
	if balancedLossy(raw, n, e.ilo, e.ihi, kind != mat.EigenNone) {
		e.lossy = true
		return false
	}
	return e.eig.Factorize(b, kind)
}

// balancedLossy reports whether xGEEV would still scale the balanced
// matrix so that a nonzero entry it reads falls below the normal range.
// The eigenvalues read only the diagonal and the unreduced block
// [ilo, ihi]; the eigenvectors read every entry.
func balancedLossy(raw blas64.General, n, ilo, ihi int, vectors bool) bool {
	big := 0.0
	for i := range n {
		for _, v := range raw.Data[i*raw.Stride : i*raw.Stride+n] {
			big = math.Max(big, math.Abs(v))
		}
	}
	if !(big > geevBignum) {
		return false
	}
	floor := math.SmallestNonzeroFloat64 * 0x1p52 * (big / geevBignum)
	for i := range n {
		for j, v := range raw.Data[i*raw.Stride : i*raw.Stride+n] {
			read := vectors || i == j || (ilo <= i && i <= ihi && ilo <= j && j <= ihi)
			if read && v != 0 && math.Abs(v) < floor {
				return true
			}
		}
	}
	return false
}

// maxAbsEntry returns the largest |a_ij|, NaN if any entry is NaN.
func maxAbsEntry(a mat.Matrix) float64 {
	r, c := a.Dims()
	big := 0.0
	if d, ok := a.(*mat.Dense); ok {
		raw := d.RawMatrix()
		for i := range r {
			for _, v := range raw.Data[i*raw.Stride : i*raw.Stride+c] {
				if math.IsNaN(v) {
					return v
				}
				big = math.Max(big, math.Abs(v))
			}
		}
		return big
	}
	for i := range r {
		for j := range c {
			v := a.At(i, j)
			if math.IsNaN(v) {
				return v
			}
			big = math.Max(big, math.Abs(v))
		}
	}
	return big
}

// Values returns the eigenvalues as mat.Eigen.Values does.
func (e *storedEigen) Values(dst []complex128) []complex128 {
	return e.eig.Values(dst)
}

// VectorsTo stores the right eigenvectors of a in dst.
func (e *storedEigen) VectorsTo(dst *mat.CDense) {
	e.eig.VectorsTo(dst)
	e.backTransform(dst, false)
}

// LeftVectorsTo stores the left eigenvectors of a in dst.
func (e *storedEigen) LeftVectorsTo(dst *mat.CDense) {
	e.eig.LeftVectorsTo(dst)
	e.backTransform(dst, true)
}

// backTransform maps eigenvectors of the balanced matrix D⁻¹PᵀAPD to
// those of A, x = PDx̂ and y = PD⁻¹ŷ, as DGEBAK does, and normalizes each
// to unit 2-norm.
func (e *storedEigen) backTransform(v *mat.CDense, left bool) {
	if e.scale == nil {
		return
	}
	raw := v.RawCMatrix()
	n := raw.Rows
	row := func(i int) []complex128 { return raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols] }
	for i := e.ilo; i <= e.ihi; i++ {
		s := e.scale[i]
		if left {
			s = 1 / s
		}
		for j := range row(i) {
			row(i)[j] *= complex(s, 0)
		}
	}
	swap := func(i int) {
		k := int(e.scale[i])
		if k == i {
			return
		}
		ri, rk := row(i), row(k)
		for j := range ri {
			ri[j], rk[j] = rk[j], ri[j]
		}
	}
	for i := e.ilo - 1; i >= 0; i-- {
		swap(i)
	}
	for i := e.ihi + 1; i < n; i++ {
		swap(i)
	}
	for j := range raw.Cols {
		big := 0.0
		for i := range n {
			big = math.Max(big, cmplx.Abs(raw.Data[i*raw.Stride+j]))
		}
		if !(big > 0) || math.IsInf(big, 0) {
			continue
		}
		s := 0.0
		for i := range n {
			v := raw.Data[i*raw.Stride+j]
			v = complex(real(v)/big, imag(v)/big)
			raw.Data[i*raw.Stride+j] = v
			s += real(v)*real(v) + imag(v)*imag(v)
		}
		s = math.Sqrt(s)
		for i := range n {
			v := raw.Data[i*raw.Stride+j]
			raw.Data[i*raw.Stride+j] = complex(real(v)/s, imag(v)/s)
		}
	}
}

// geevFlushes reports whether xGEEV's scaling of a to bignum would push a
// nonzero entry below the normal range: a graded beyond what one scaling
// keeps, not merely large.
func geevFlushes(a *mat.Dense) bool {
	big := maxAbsEntry(a)
	if !(big > geevBignum) {
		return false
	}
	floor := math.SmallestNonzeroFloat64 * 0x1p52 * (big / geevBignum)
	raw := a.RawMatrix()
	r, c := a.Dims()
	for i := range r {
		for _, v := range raw.Data[i*raw.Stride : i*raw.Stride+c] {
			if v != 0 && math.Abs(v) < floor {
				return true
			}
		}
	}
	return false
}
