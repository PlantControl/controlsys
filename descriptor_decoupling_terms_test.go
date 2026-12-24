package controlsys

import (
	"math"
	"math/big"
	"slices"
	"testing"

	"plantcontrol.org/v1/gonum/blas"
	"plantcontrol.org/v1/gonum/blas/blas64"
	"plantcontrol.org/v1/gonum/mat"
)

// descForm is a model stored in generalized Schur form, Q = Z = I, with
// its split data at n1 computed as splitGeneralizedSchur computes it.
type descForm struct {
	sys         *System
	s, t, q, z  []float64
	n, n1, m, p int
	r, l        []float64
	bq0, cz0    []float64
	bq, cz      []float64
	a1, b1f     *mat.Dense
}

func newDescForm(t *testing.T, n, n1 int, s, tt, b, c []float64) descForm {
	t.Helper()
	m, p := len(b)/n, len(c)/n
	sys, err := NewDescriptor(mat.NewDense(n, n, slices.Clone(s)), mat.NewDense(n, m, slices.Clone(b)),
		mat.NewDense(p, n, slices.Clone(c)), mat.NewDense(p, m, nil), mat.NewDense(n, n, slices.Clone(tt)), 0)
	if err != nil {
		t.Fatal(err)
	}
	f := descForm{sys: sys, s: slices.Clone(s), t: slices.Clone(tt), n: n, n1: n1, m: m, p: p}
	f.q, f.z = make([]float64, n*n), make([]float64, n*n)
	for i := range n {
		f.q[i*n+i], f.z[i*n+i] = 1, 1
	}
	n2 := n - n1
	f.bq0, f.cz0 = slices.Clone(b), slices.Clone(c)
	f.bq, f.cz = slices.Clone(b), slices.Clone(c)
	f.r, f.l = make([]float64, n1*n2), make([]float64, n1*n2)
	for i := range n1 {
		for j := range n2 {
			f.r[i*n2+j] = -f.s[i*n+n1+j]
			f.l[i*n2+j] = -f.t[i*n+n1+j]
		}
	}
	scale, ok := qzSylvester(n, n1, false, f.s, f.t, f.r, f.l)
	if !ok || scale == 0 {
		t.Fatal("qzSylvester failed")
	}
	for i := range f.r {
		f.r[i] /= scale
		f.l[i] /= scale
	}
	blas64.Gemm(blas.NoTrans, blas.NoTrans, -1, blas64.General{Rows: n1, Cols: n2, Stride: n2, Data: f.l},
		blas64.General{Rows: n2, Cols: m, Stride: m, Data: f.bq[n1*m:]}, 1, blas64.General{Rows: n1, Cols: m, Stride: m, Data: f.bq})
	blas64.Gemm(blas.NoTrans, blas.NoTrans, 1, blas64.General{Rows: p, Cols: n1, Stride: n, Data: f.cz},
		blas64.General{Rows: n1, Cols: n2, Stride: n2, Data: f.r}, 1, blas64.General{Rows: p, Cols: n2, Stride: n, Data: f.cz[n1:]})
	f.a1 = extractModalBlock(f.s, n, 0, n1, 0, n1)
	f.b1f = extractModalBlock(f.bq, m, 0, n1, 0, m)
	t11 := blas64.Triangular{Uplo: blas.Upper, Diag: blas.NonUnit, N: n1, Stride: n, Data: f.t}
	blas64.Trsm(blas.Left, blas.NoTrans, 1, t11, f.a1.RawMatrix())
	blas64.Trsm(blas.Left, blas.NoTrans, 1, t11, f.b1f.RawMatrix())
	return f
}

// descTriangularForm: S = [−1 γ 1/2; 0 1 1/4; 0 0 1], T = diag(1, 1, 0),
// one stable, one unstable and one infinite mode, split at n1 = 1 with
// coupling R, L ≈ γ/2.
func descTriangularForm(t *testing.T, gamma float64) descForm {
	return newDescForm(t, 3, 1, []float64{-1, gamma, 0.5, 0, 1, 0.25, 0, 0, 1}, []float64{1, 0, 0, 0, 1, 0, 0, 0, 0},
		[]float64{1, 0.5, 1}, []float64{0.5, 1, 1})
}

// desc320InverseFro is ‖(sE − A)⁻¹‖_F in 320 bits.
func desc320InverseFro(sys *System, s complex128) (float64, bool) {
	n, _, _ := sys.Dims()
	K := newHbMat(2*n, 2*n)
	for i := range n {
		for j := range n {
			e := new(big.Float).SetPrec(hbPrec).SetFloat64(sys.E.At(i, j))
			re := new(big.Float).SetPrec(hbPrec).SetFloat64(real(s))
			re.Mul(re, e)
			re.Sub(re, new(big.Float).SetPrec(hbPrec).SetFloat64(sys.A.At(i, j)))
			im := new(big.Float).SetPrec(hbPrec).SetFloat64(imag(s))
			im.Mul(im, e)
			K.at(i, j).Set(re)
			K.at(n+i, n+j).Set(re)
			K.at(i, n+j).Neg(im)
			K.at(n+i, j).Set(im)
		}
	}
	id := newHbMat(2*n, 2*n)
	for i := range 2 * n {
		id.at(i, i).SetFloat64(1)
	}
	inv := hbSolve(K, id)
	var acc l2
	for i := range n {
		for j := range n {
			re, _ := inv.at(i, j).Float64()
			im, _ := inv.at(n+i, j).Float64()
			acc.addC(complex(re, im))
		}
	}
	v := acc.norm()
	return v, !math.IsInf(v, 0) && !math.IsNaN(v)
}

// desc320Inverse is (sE − A)⁻¹ and its Frobenius norm in 320 bits.
func desc320Inverse(sys *System, s complex128) ([]complex128, float64, bool) {
	n, _, _ := sys.Dims()
	K := newHbMat(2*n, 2*n)
	for i := range n {
		for j := range n {
			e := new(big.Float).SetPrec(hbPrec).SetFloat64(sys.E.At(i, j))
			re := new(big.Float).SetPrec(hbPrec).SetFloat64(real(s))
			re.Mul(re, e)
			re.Sub(re, new(big.Float).SetPrec(hbPrec).SetFloat64(sys.A.At(i, j)))
			im := new(big.Float).SetPrec(hbPrec).SetFloat64(imag(s))
			im.Mul(im, e)
			K.at(i, j).Set(re)
			K.at(n+i, n+j).Set(re)
			K.at(i, n+j).Neg(im)
			K.at(n+i, j).Set(im)
		}
	}
	id := newHbMat(2*n, 2*n)
	for i := range 2 * n {
		id.at(i, i).SetFloat64(1)
	}
	inv := hbSolve(K, id)
	out := make([]complex128, n*n)
	var acc l2
	for i := range n {
		for j := range n {
			re, _ := inv.at(i, j).Float64()
			im, _ := inv.at(n+i, j).Float64()
			out[i*n+j] = complex(re, im)
			acc.addC(out[i*n+j])
		}
	}
	v := acc.norm()
	return out, v, !math.IsInf(v, 0) && !math.IsNaN(v) && v > 0
}

func hbSlice(d []float64, ld, r0, c0, r, c int) hbMat {
	m := newHbMat(r, c)
	for i := range r {
		for j := range c {
			m.at(i, j).SetFloat64(d[(r0+i)*ld+c0+j])
		}
	}
	return m
}

func hbVec(d []float64, r, c int) hbMat { return hbSlice(d, c, 0, 0, r, c) }

func hbFro(m hbMat) float64 {
	s := new(big.Float).SetPrec(hbPrec)
	p := new(big.Float).SetPrec(hbPrec)
	for _, v := range m.d {
		s.Add(s, p.Mul(v, v))
	}
	f, _ := s.Float64()
	return math.Sqrt(f)
}
