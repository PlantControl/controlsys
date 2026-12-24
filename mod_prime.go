package controlsys

import (
	"math"
	"math/bits"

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

// modPPrime is the largest prime below 2³², so a product of two residues
// fits in a uint64.
const modPPrime = 4294967291
