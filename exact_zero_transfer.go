package controlsys

import (
	"math/big"

	"plantcontrol.org/v1/gonum/mat"
)

// exactZeroMaxN caps the state dimension of the exact test of a zero
// transfer function.
const exactZeroMaxN = 32

// exactZeroVerdict is the exact verdict on C·Aᵏ·B = 0 for k = 0..n−1.
type exactZeroVerdict int

const (
	transferNonzero exactZeroVerdict = iota
	transferZero
	transferUndetermined
)

// exactZeroTransfer decides on the stored floats whether the strictly
// proper part C·(sI − A)⁻¹·B of the transfer function is exactly zero,
// that is C·Aᵏ·B = 0 for k = 0..n−1. Each matrix is 2ᵉ times an integer
// matrix, so the test runs in integers: a nonzero residue modulo a prime
// proves a nonzero, otherwise the products are formed exactly. Models with
// more than exactZeroMaxN states are undetermined.
func exactZeroTransfer(A, B, C *mat.Dense) exactZeroVerdict {
	n, _ := B.Dims()
	return exactZeroTransferSteps(A, B, C, n, n)
}

// exactZeroTransferSteps is exactZeroTransfer testing C·Aᵏ·B = 0 for
// k = 0..steps−1, with the state-count cap applied to order instead of the
// dimension of A.
func exactZeroTransferSteps(A, B, C *mat.Dense, order, steps int) exactZeroVerdict {
	n, m := B.Dims()
	p, _ := C.Dims()
	if n == 0 || m == 0 || p == 0 || zeroDense(B) || zeroDense(C) {
		return transferZero
	}
	if order > exactZeroMaxN {
		return transferUndetermined
	}
	trans := m < p
	a, b, c := newDyadicImage(A, trans), newDyadicImage(B, trans), newDyadicImage(C, trans)
	if trans {
		b, c = c, b
	}
	if markovNonzeroModP(a, b, c, modPPrime, steps) {
		return transferNonzero
	}
	return markovExactSteps(a, b, c, steps)
}

func zeroDense(M *mat.Dense) bool {
	raw := M.RawMatrix()
	for i := range raw.Rows {
		for _, x := range raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols] {
			if x != 0 {
				return false
			}
		}
	}
	return true
}

// markovNonzeroModP reports whether some entry of c·aᵏ·b, k < n, is nonzero
// modulo the prime q, which proves it nonzero over ℚ.
func markovNonzeroModP(a, b, c dyadicImage, q uint64, steps int) bool {
	n, m, p := a.rows, b.cols, c.rows
	top := max(a.maxShift, b.maxShift, c.maxShift)
	pow2 := make([]uint64, top+1)
	pow2[0] = 1
	for i := 1; i <= top; i++ {
		pow2[i] = pow2[i-1] * 2 % q
	}
	buf := make([]uint64, n*n+n*m+2*p*n)
	am, bm, w, nw := buf[:n*n], buf[n*n:n*n+n*m], buf[n*n+n*m:n*n+n*m+p*n], buf[n*n+n*m+p*n:]
	a.modP(q, pow2, am)
	b.modP(q, pow2, bm)
	c.modP(q, pow2, w)
	for k := range steps {
		for i := range p {
			for j := range m {
				s := uint64(0)
				for l := range n {
					s = addModP(s, w[i*n+l]*bm[l*m+j]%q, q)
				}
				if s != 0 {
					return true
				}
			}
		}
		if k == steps-1 {
			break
		}
		for i := range p {
			for j := range n {
				s := uint64(0)
				for l := range n {
					s = addModP(s, w[i*n+l]*am[l*n+j]%q, q)
				}
				nw[i*n+j] = s
			}
		}
		w, nw = nw, w
	}
	return false
}

// addModP returns (s + x) mod q for s, x < q < 2⁶³.
func addModP(s, x, q uint64) uint64 {
	s += x
	if s >= q {
		s -= q
	}
	return s
}

// markovExactSteps is markovExact for k < steps.
func markovExactSteps(a, b, c dyadicImage, steps int) exactZeroVerdict {
	n, m, p := a.rows, b.cols, c.rows
	toBig := func(d dyadicImage) []*big.Int {
		out := make([]*big.Int, len(d.mant))
		for k, v := range d.mant {
			x := new(big.Int).SetUint64(v)
			x.Lsh(x, uint(d.shift[k]))
			if d.neg[k] {
				x.Neg(x)
			}
			out[k] = x
		}
		return out
	}
	am, bm := toBig(a), toBig(b)
	w := toBig(c)
	nw := make([]*big.Int, p*n)
	for i := range nw {
		nw[i] = new(big.Int)
	}
	s, t := new(big.Int), new(big.Int)
	for k := range steps {
		live := false
		for i := range p {
			row := w[i*n : i*n+n]
			tz := -1
			for _, x := range row {
				if x.Sign() != 0 {
					if z := int(x.TrailingZeroBits()); tz < 0 || z < tz {
						tz = z
					}
				}
			}
			if tz < 0 {
				continue
			}
			live = true
			if tz > 0 {
				for _, x := range row {
					x.Rsh(x, uint(tz))
				}
			}
			for j := range m {
				s.SetInt64(0)
				for l := range n {
					s.Add(s, t.Mul(row[l], bm[l*m+j]))
				}
				if s.Sign() != 0 {
					return transferNonzero
				}
			}
		}
		if !live {
			return transferZero
		}
		if k == steps-1 {
			break
		}
		for i := range p {
			for j := range n {
				x := nw[i*n+j].SetInt64(0)
				for l := range n {
					x.Add(x, t.Mul(w[i*n+l], am[l*n+j]))
				}
			}
		}
		w, nw = nw, w
	}
	return transferZero
}
