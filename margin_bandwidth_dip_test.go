package controlsys

import (
	"math"
	"math/big"
	"math/rand/v2"
	"testing"
)

const bandwidthDipPrec = 320

type bandwidthDipC struct{ re, im *big.Float }

func bandwidthDipF(v float64) *big.Float {
	return new(big.Float).SetPrec(bandwidthDipPrec).SetFloat64(v)
}

func bandwidthDipMul(a, b bandwidthDipC) bandwidthDipC {
	nf := func() *big.Float { return new(big.Float).SetPrec(bandwidthDipPrec) }
	return bandwidthDipC{
		nf().Sub(nf().Mul(a.re, b.re), nf().Mul(a.im, b.im)),
		nf().Add(nf().Mul(a.re, b.im), nf().Mul(a.im, b.re)),
	}
}

func bandwidthDipDiv(a, b bandwidthDipC) bandwidthDipC {
	nf := func() *big.Float { return new(big.Float).SetPrec(bandwidthDipPrec) }
	d := nf().Add(nf().Mul(b.re, b.re), nf().Mul(b.im, b.im))
	n := bandwidthDipMul(a, bandwidthDipC{b.re, nf().Neg(b.im)})
	return bandwidthDipC{n.re.Quo(n.re, d), n.im.Quo(n.im, d)}
}

func bandwidthDipSub(a, b bandwidthDipC) bandwidthDipC {
	nf := func() *big.Float { return new(big.Float).SetPrec(bandwidthDipPrec) }
	return bandwidthDipC{nf().Sub(a.re, b.re), nf().Sub(a.im, b.im)}
}

// bandwidthDipGainSq is |D + C(λI − A)⁻¹B|² of the float64 SISO model in
// big.Float at λ = jν, or z = (1+jν)/(1−jν) on the unit circle when
// discrete, so λ carries no rounding next to DC.
func bandwidthDipGainSq(sys *System, nu float64) *big.Float {
	n, _, _ := sys.Dims()
	one, zero := bandwidthDipF(1), bandwidthDipF(0)
	lam := bandwidthDipC{zero, bandwidthDipF(nu)}
	if sys.IsDiscrete() {
		lam = bandwidthDipDiv(bandwidthDipC{one, bandwidthDipF(nu)}, bandwidthDipC{one, bandwidthDipF(-nu)})
	}
	m := make([]bandwidthDipC, n*n)
	x := make([]bandwidthDipC, n)
	for i := range n {
		for j := range n {
			m[i*n+j] = bandwidthDipC{bandwidthDipF(-sys.A.At(i, j)), bandwidthDipF(0)}
		}
		m[i*n+i] = bandwidthDipC{new(big.Float).SetPrec(bandwidthDipPrec).Add(m[i*n+i].re, lam.re), lam.im}
		x[i] = bandwidthDipC{bandwidthDipF(sys.B.At(i, 0)), bandwidthDipF(0)}
	}
	abs2 := func(a bandwidthDipC) *big.Float {
		v := new(big.Float).SetPrec(bandwidthDipPrec).Mul(a.re, a.re)
		return v.Add(v, new(big.Float).SetPrec(bandwidthDipPrec).Mul(a.im, a.im))
	}
	for k := range n {
		p := k
		for i := k + 1; i < n; i++ {
			if abs2(m[i*n+k]).Cmp(abs2(m[p*n+k])) > 0 {
				p = i
			}
		}
		for j := range n {
			m[k*n+j], m[p*n+j] = m[p*n+j], m[k*n+j]
		}
		x[k], x[p] = x[p], x[k]
		for i := k + 1; i < n; i++ {
			f := bandwidthDipDiv(m[i*n+k], m[k*n+k])
			for j := k; j < n; j++ {
				m[i*n+j] = bandwidthDipSub(m[i*n+j], bandwidthDipMul(f, m[k*n+j]))
			}
			x[i] = bandwidthDipSub(x[i], bandwidthDipMul(f, x[k]))
		}
	}
	h := bandwidthDipC{bandwidthDipF(sys.D.At(0, 0)), bandwidthDipF(0)}
	for k := n - 1; k >= 0; k-- {
		for j := k + 1; j < n; j++ {
			x[k] = bandwidthDipSub(x[k], bandwidthDipMul(m[k*n+j], x[j]))
		}
		x[k] = bandwidthDipDiv(x[k], m[k*n+k])
		t := bandwidthDipMul(bandwidthDipC{bandwidthDipF(sys.C.At(0, k)), bandwidthDipF(0)}, x[k])
		h.re.Add(h.re, t.re)
		h.im.Add(h.im, t.im)
	}
	return abs2(h)
}

// bandwidthDipOracle is the first ω where |H| falls 3 dB below |H(DC)|: the
// first of 30 log-spaced ν per decade from 1e-14 past which |H|² is below
// the level, bisected in ν, or +Inf when no sample on the axis, nor
// Nyquist, is.
func bandwidthDipOracle(sys *System) float64 {
	target := bandwidthDipGainSq(sys, 0)
	target.Mul(target, bandwidthDipF(math.Pow(10, -3.0/10)))
	below := func(nu float64) bool { return bandwidthDipGainSq(sys, nu).Cmp(target) < 0 }
	omega := func(nu float64) float64 {
		if sys.IsDiscrete() {
			return 2 * math.Atan(nu) / sys.Dt
		}
		return nu
	}
	top := 1e10
	if sys.IsDiscrete() {
		top = 1e17
	}
	prev := 1e-14
	for k := 1; ; k++ {
		nu := 1e-14 * math.Pow(10, float64(k)/30)
		if nu > top {
			return math.Inf(1)
		}
		if below(nu) {
			lo, hi := prev, nu
			for range 120 {
				mid := math.Sqrt(lo * hi)
				if mid <= lo || mid >= hi {
					break
				}
				if below(mid) {
					hi = mid
				} else {
					lo = mid
				}
			}
			return omega(hi)
		}
		prev = nu
	}
}

// bandwidthDipModel is 0.05·sᵏ/(s+0.7)ᵏ, or 0.05·(1−z)ᵏ/(1−0.9z)ᵏ with Ts 0.1,
// realized with D = 0.05 (0.05/0.9ᵏ) cancelling C(λI − A)⁻¹B at DC, then
// moved by a non-orthogonal similarity so A is non-symmetric, and D offset by
// delta.
func bandwidthDipModel(t *testing.T, k int, discrete bool, delta float64) *System {
	t.Helper()
	num, den := []float64{0.05}, []float64{1}
	dt := 0.0
	for range k {
		if discrete {
			num, den, dt = bandwidthDipPolyMul(num, []float64{-1, 1}), bandwidthDipPolyMul(den, []float64{-0.9, 1}), 0.1
		} else {
			num, den = bandwidthDipPolyMul(num, []float64{1, 0}), bandwidthDipPolyMul(den, []float64{1, 0.7})
		}
	}
	res, err := (&TransferFunc{Num: [][][]float64{{num}}, Den: [][]float64{den}, Dt: dt}).StateSpace()
	if err != nil {
		t.Fatal(err)
	}
	s := res.Sys
	n, _, _ := s.Dims()
	rng := rand.New(rand.NewPCG(uint64(k), 3))
	T := make([]float64, n*n)
	for i := range T {
		T[i] = 0.3 * rng.NormFloat64()
	}
	for i := range n {
		T[i*n+i]++
	}
	Ti := bandwidthDipInv(T, n)
	a, b, c := s.A.RawMatrix().Data, s.B.RawMatrix().Data, s.C.RawMatrix().Data
	ar := bandwidthDipMatMul(bandwidthDipMatMul(Ti, a, n, n, n), T, n, n, n)
	br := bandwidthDipMatMul(Ti, b, n, n, 1)
	cr := bandwidthDipMatMul(c, T, 1, n, n)
	sys, err := NewFromSlices(n, 1, 1, ar, br, cr, []float64{s.D.At(0, 0) + delta}, dt)
	if err != nil {
		t.Fatal(err)
	}
	return sys
}

func bandwidthDipPolyMul(a, b []float64) []float64 {
	o := make([]float64, len(a)+len(b)-1)
	for i, x := range a {
		for j, y := range b {
			o[i+j] += x * y
		}
	}
	return o
}

func bandwidthDipInv(a []float64, n int) []float64 {
	m := append([]float64(nil), a...)
	inv := make([]float64, n*n)
	for i := range n {
		inv[i*n+i] = 1
	}
	for k := range n {
		p := k
		for i := k + 1; i < n; i++ {
			if math.Abs(m[i*n+k]) > math.Abs(m[p*n+k]) {
				p = i
			}
		}
		for j := range n {
			m[k*n+j], m[p*n+j] = m[p*n+j], m[k*n+j]
			inv[k*n+j], inv[p*n+j] = inv[p*n+j], inv[k*n+j]
		}
		piv := m[k*n+k]
		for j := range n {
			m[k*n+j] /= piv
			inv[k*n+j] /= piv
		}
		for i := range n {
			if i != k {
				f := m[i*n+k]
				for j := range n {
					m[i*n+j] -= f * m[k*n+j]
					inv[i*n+j] -= f * inv[k*n+j]
				}
			}
		}
	}
	return inv
}

func bandwidthDipMatMul(a, b []float64, r, k, c int) []float64 {
	o := make([]float64, r*c)
	for i := range r {
		for j := range c {
			for l := range k {
				o[i*c+j] += a[i*k+l] * b[l*c+j]
			}
		}
	}
	return o
}

// Beside the same cancelled DC zeros, a δ whose term grows with the zero's
// keeps |L| above the level: the scan must not report a crossing there.
func TestBandwidthDipPastDCNoCrossingStaysInf(t *testing.T) {
	tests := []struct {
		name     string
		k        int
		discrete bool
		delta    float64
	}{
		{"s delta 1e-17", 1, false, 1e-17},
		{"s delta -1e-12", 1, false, -1e-12},
		{"(1-z) delta 1e-16", 1, true, 1e-16},
		{"(1-z) delta -1e-10", 1, true, -1e-10},
		{"s^2 delta -1e-9", 2, false, -1e-9},
		{"(1-z)^2 delta -1e-12", 2, true, -1e-12},
		{"s^3 delta 1e-15", 3, false, 1e-15},
		{"(1-z)^3 delta -1e-9", 3, true, -1e-9},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			sys := bandwidthDipModel(t, tc.k, tc.discrete, tc.delta)
			if want := bandwidthDipOracle(sys); !math.IsInf(want, 1) {
				t.Fatalf("oracle %g; the model dips", want)
			}
			if got, err := Bandwidth(sys, -3); err != nil || !math.IsInf(got, 1) {
				t.Errorf("Bandwidth = %v, %v; want +Inf", got, err)
			}
		})
	}
}
