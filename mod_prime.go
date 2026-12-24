package controlsys

import (
	"math"
	"math/big"
	"math/bits"
	"sync"

	"plantcontrol.org/v1/gonum/mat"
)

// dyadicImage holds a matrix M as M = 2^e0·Z with Z integer: entry k of Z is
// ±mant[k]·2^shift[k].
type dyadicImage struct {
	rows, cols int
	mant       []uint64
	neg        []bool
	shift      []int
	bits       float64
	maxShift   int
}

func newDyadicImage(M *mat.Dense, transpose bool) dyadicImage {
	r, c := M.Dims()
	if transpose {
		r, c = c, r
	}
	raw := M.RawMatrix()
	d := dyadicImage{rows: r, cols: c, mant: make([]uint64, r*c), neg: make([]bool, r*c), shift: make([]int, r*c)}
	e0 := math.MaxInt
	for i := range r {
		for j := range c {
			src := i*raw.Stride + j
			if transpose {
				src = j*raw.Stride + i
			}
			x := raw.Data[src]
			k := i*c + j
			if x == 0 {
				continue
			}
			fr, e := math.Frexp(math.Abs(x))
			mant := uint64(math.Ldexp(fr, 53))
			tz := bits.TrailingZeros64(mant)
			d.mant[k] = mant >> tz
			d.neg[k] = x < 0
			d.shift[k] = e - 53 + tz
			e0 = min(e0, d.shift[k])
		}
	}
	for k, m := range d.mant {
		if m != 0 {
			d.shift[k] -= e0
			d.maxShift = max(d.maxShift, d.shift[k])
			d.bits = math.Max(d.bits, float64(d.shift[k]+bits.Len64(m)))
		}
	}
	return d
}

// modP writes the entries modulo p into dst; pow2[s] is 2ˢ mod p for every
// shift s of d.
func (d dyadicImage) modP(p uint64, pow2, dst []uint64) {
	for k, m := range d.mant {
		if m == 0 {
			dst[k] = 0
			continue
		}
		v := m % p * pow2[d.shift[k]] % p
		if d.neg[k] && v != 0 {
			v = p - v
		}
		dst[k] = v
	}
}

func powModP(b, e, p uint64) uint64 {
	r := uint64(1)
	b %= p
	for ; e > 0; e >>= 1 {
		if e&1 != 0 {
			r = r * b % p
		}
		b = b * b % p
	}
	return r
}

// krylovModP is a row echelon basis modulo a prime of vectors of length n.
type krylovModP struct {
	n        int
	v, basis []uint64
	pivots   []int
}

// insert reduces w.v against the stored basis and appends it, normalized,
// when a nonzero remainder is left.
func (w *krylovModP) insert(p uint64) bool {
	n := w.n
	v := w.v
	for r, piv := range w.pivots {
		c := v[piv]
		if c == 0 {
			continue
		}
		row := w.basis[r*n : r*n+n]
		for i := range n {
			if row[i] != 0 {
				v[i] = (v[i] + (p-c)*row[i]) % p
			}
		}
	}
	piv := -1
	for i, x := range v {
		if x != 0 {
			piv = i
			break
		}
	}
	if piv < 0 {
		return false
	}
	inv := powModP(v[piv], p-2, p)
	r := len(w.pivots)
	row := w.basis[r*n : r*n+n]
	for i := range n {
		row[i] = v[i] * inv % p
	}
	w.pivots = append(w.pivots, piv)
	return true
}

var krylovPrimeCache struct {
	sync.Mutex
	primes []uint64
}

// krylovPrime returns the i-th prime below modPPrime in decreasing order.
// ProbablyPrime is exact below 2⁶⁴.
func krylovPrime(i int) uint64 {
	c := &krylovPrimeCache
	c.Lock()
	defer c.Unlock()
	x := uint64(modPPrime)
	if len(c.primes) > 0 {
		x = c.primes[len(c.primes)-1]
	}
	for len(c.primes) <= i {
		x -= 2
		if new(big.Int).SetUint64(x).ProbablyPrime(0) {
			c.primes = append(c.primes, x)
		}
	}
	return c.primes[i]
}

// modPPrime is the largest prime below 2³², so a product of two residues
// fits in a uint64.
const modPPrime = 4294967291
