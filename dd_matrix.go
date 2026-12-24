package controlsys

import (
	"math"
	"math/big"
	"sync"

	"plantcontrol.org/v1/gonum/mat"
)

// encPrec is the precision of encBig in bits.
const encPrec = 256

func fastTwoSum(a, b float64) (s, e float64) {
	s = a + b
	return s, b - (s - a)
}

// ddPlus is AccurateDWPlusDW (Joldes, Muller, Popescu 2017), relative
// error at most 3u² + 13u³.
func ddPlus(xh, xl, yh, yl float64) (float64, float64) {
	sh, sl := twoSum(xh, yh)
	th, tl := twoSum(xl, yl)
	sl += th
	sh, sl = fastTwoSum(sh, sl)
	sl += tl
	return fastTwoSum(sh, sl)
}

// ddTimes is DWTimesDW3, relative error at most 4u². The conversions
// round the products: unconverted, the compiler may fuse xh·yh into the
// final sum (an FMA on arm64), and cl1 no longer is its rounding error.
func ddTimes(xh, xl, yh, yl float64) (float64, float64) {
	ch := float64(xh * yh)
	cl1 := math.FMA(xh, yh, -ch)
	tl0 := float64(xl * yl)
	tl1 := math.FMA(xh, yl, tl0)
	cl2 := math.FMA(xl, yh, tl1)
	return fastTwoSum(ch, cl1+cl2)
}

type encDD struct {
	r, c int
	h, l []float64
	ws   *encWS
}

// encWS is the workspace of one gate call: double-double entries, float64
// matrices and the symmetric scratch of the definiteness tests, all
// reused from the pool (encWSs) so that a gate passing at X allocates
// nothing once warm. Values from it die with the call (release).
type encWS struct {
	chunks [][]float64
	ci, co int
	dense  []*mat.Dense
	dn     int
}

var encWSs = sync.Pool{New: func() any { return newEncWS() }}

func newEncWS() *encWS {
	return &encWS{}
}

// floats returns n zeroed float64s.
func (w *encWS) floats(n int) []float64 {
	const chunk = 4096
	for {
		if w.ci == len(w.chunks) {
			w.chunks = append(w.chunks, make([]float64, max(chunk, n)))
		}
		c := w.chunks[w.ci]
		if w.co+n <= len(c) {
			v := c[w.co : w.co+n : w.co+n]
			w.co += n
			clear(v)
			return v
		}
		w.ci, w.co = w.ci+1, 0
	}
}

// mat returns a zeroed r×c matrix.
func (w *encWS) mat(r, c int) *mat.Dense {
	if w.dn == len(w.dense) {
		w.dense = append(w.dense, new(mat.Dense))
	}
	m := w.dense[w.dn]
	w.dn++
	m.Reset()
	m.ReuseAs(r, c)
	return m
}

// reset frees the workspace for the next call, merging the chunks of a
// call that overflowed the first so that the next one fits in one.
func (w *encWS) reset() {
	if w.ci > 0 {
		t := 0
		for _, c := range w.chunks {
			t += len(c)
		}
		w.chunks = [][]float64{make([]float64, t)}
	}
	w.ci, w.co, w.dn = 0, 0, 0
}

func newEncDD(ws *encWS, r, c int) encDD {
	if ws != nil {
		return encDD{r, c, ws.floats(r * c), ws.floats(r * c), ws}
	}
	return encDD{r, c, make([]float64, r*c), make([]float64, r*c), nil}
}

func encDDOf(a *mat.Dense) encDD { return encDDIn(nil, a) }

func encDDIn(ws *encWS, a *mat.Dense) encDD {
	r, c := a.Dims()
	o := newEncDD(ws, r, c)
	raw := a.RawMatrix()
	copyStrided(o.h, c, raw.Data, raw.Stride, r, c)
	return o
}

// matOf is a zeroed r×c float64 matrix from ws, else allocated.
func matOf(ws *encWS, r, c int) *mat.Dense {
	if ws != nil {
		return ws.mat(r, c)
	}
	return mat.NewDense(r, c, nil)
}

func (a encDD) mul(b encDD, ta bool) encDD {
	ar, ac := a.r, a.c
	if ta {
		ar, ac = ac, ar
	}
	o := newEncDD(a.ws, ar, b.c)
	for i := range ar {
		for j := range b.c {
			var sh, sl float64
			for k := range ac {
				p := i*a.c + k
				if ta {
					p = k*a.c + i
				}
				ph, pl := ddTimes(a.h[p], a.l[p], b.h[k*b.c+j], b.l[k*b.c+j])
				sh, sl = ddPlus(sh, sl, ph, pl)
			}
			o.h[i*b.c+j], o.l[i*b.c+j] = sh, sl
		}
	}
	return o
}

func (a encDD) add(b encDD, s float64) encDD {
	o := newEncDD(a.ws, a.r, a.c)
	for i := range a.h {
		bh, bl := b.h[i], b.l[i]
		if s != 1 {
			bh, bl = ddTimes(bh, bl, s, 0)
		}
		o.h[i], o.l[i] = ddPlus(a.h[i], a.l[i], bh, bl)
	}
	return o
}

func (a encDD) scale(s float64) encDD {
	o := newEncDD(a.ws, a.r, a.c)
	for i := range a.h {
		o.h[i], o.l[i] = ddTimes(a.h[i], a.l[i], s, 0)
	}
	return o
}

func (a encDD) round() *mat.Dense {
	m := matOf(a.ws, a.r, a.c)
	d := m.RawMatrix().Data
	for i := range d {
		d[i] = a.h[i] + a.l[i]
	}
	return m
}

type encBig struct {
	r, c int
	d    []*big.Float
	ar   *encArena
}

// encArena hands out zeroed encPrec-bit values whose mantissas outlive
// one gate call (encArenas), so the encPrec tier does not allocate once
// warm; reset recycles every value at once.
type encArena struct {
	chunks [][]big.Float
	ptrs   []*big.Float
	next   int
}

var encArenas = sync.Pool{New: func() any { return new(encArena) }}

func (a *encArena) get() *big.Float {
	const chunk = 256
	if a.next == len(a.chunks)*chunk {
		a.chunks = append(a.chunks, make([]big.Float, chunk))
	}
	z := &a.chunks[a.next/chunk][a.next%chunk]
	a.next++
	return z.SetPrec(encPrec).SetInt64(0)
}

func (a *encArena) slice(n int) []*big.Float {
	if cap(a.ptrs)-len(a.ptrs) < n {
		a.ptrs = make([]*big.Float, 0, max(2*cap(a.ptrs), n, 1024))
	}
	d := a.ptrs[len(a.ptrs) : len(a.ptrs)+n]
	a.ptrs = a.ptrs[:len(a.ptrs)+n]
	for i := range d {
		d[i] = a.get()
	}
	return d
}

func (a *encArena) reset() { a.next, a.ptrs = 0, a.ptrs[:0] }

func newEncBig(ar *encArena, r, c int) encBig {
	return encBig{r, c, ar.slice(r * c), ar}
}

func encBigOf(ar *encArena, a *mat.Dense) encBig {
	r, c := a.Dims()
	o := newEncBig(ar, r, c)
	for i := range r {
		for j := range c {
			o.d[i*c+j].SetFloat64(a.At(i, j))
		}
	}
	return o
}

func (a encBig) dd() encDD {
	o := newEncDD(nil, a.r, a.c)
	t, hf := a.ar.get(), a.ar.get()
	for i, v := range a.d {
		h, _ := v.Float64()
		t.Sub(v, hf.SetFloat64(h))
		l, _ := t.Float64()
		o.h[i], o.l[i] = fastTwoSum(h, l)
	}
	return o
}

func (a encBig) mul(b encBig, ta bool) encBig {
	ar, ac := a.r, a.c
	if ta {
		ar, ac = ac, ar
	}
	o := newEncBig(a.ar, ar, b.c)
	t := a.ar.get()
	for i := range ar {
		for j := range b.c {
			for k := range ac {
				p := i*a.c + k
				if ta {
					p = k*a.c + i
				}
				t.Mul(a.d[p], b.d[k*b.c+j])
				o.d[i*b.c+j].Add(o.d[i*b.c+j], t)
			}
		}
	}
	return o
}

func (a encBig) scale(s float64) encBig {
	o := newEncBig(a.ar, a.r, a.c)
	f := a.ar.get().SetFloat64(s)
	for i := range a.d {
		o.d[i].Mul(a.d[i], f)
	}
	return o
}

func (a encBig) t() encBig {
	o := newEncBig(a.ar, a.c, a.r)
	for i := range a.r {
		for j := range a.c {
			o.d[j*a.r+i].Set(a.d[i*a.c+j])
		}
	}
	return o
}

func (a encBig) round() *mat.Dense {
	d := make([]float64, len(a.d))
	for i, v := range a.d {
		d[i], _ = v.Float64()
	}
	return mat.NewDense(a.r, a.c, d)
}

// solve returns a⁻¹b by Gaussian elimination with partial pivoting in
// encPrec bits; ok is false on a zero pivot.
func (a encBig) solve(b encBig) (encBig, bool) {
	n, nc := a.r, b.c
	w := make([][]*big.Float, n)
	for i := range n {
		w[i] = make([]*big.Float, n+nc)
		for j := range n {
			w[i][j] = a.ar.get().Set(a.d[i*n+j])
		}
		for j := range nc {
			w[i][n+j] = a.ar.get().Set(b.d[i*nc+j])
		}
	}
	t, f := a.ar.get(), a.ar.get()
	for k := range n {
		p := k
		for i := k + 1; i < n; i++ {
			if t.Abs(w[i][k]).Cmp(f.Abs(w[p][k])) > 0 {
				p = i
			}
		}
		if w[p][k].Sign() == 0 {
			return encBig{}, false
		}
		w[k], w[p] = w[p], w[k]
		for i := k + 1; i < n; i++ {
			if w[i][k].Sign() == 0 {
				continue
			}
			f.Quo(w[i][k], w[k][k])
			for j := k; j < n+nc; j++ {
				t.Mul(f, w[k][j])
				w[i][j].Sub(w[i][j], t)
			}
		}
	}
	x := newEncBig(a.ar, n, nc)
	for c := range nc {
		for i := n - 1; i >= 0; i-- {
			f.Set(w[i][n+c])
			for j := i + 1; j < n; j++ {
				t.Mul(w[i][j], x.d[j*nc+c])
				f.Sub(f, t)
			}
			x.d[i*nc+c].Quo(f, w[i][i])
		}
	}
	return x, true
}
