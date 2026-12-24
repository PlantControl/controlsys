package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"slices"
	"sort"

	"plantcontrol.org/v1/gonum/mat"
)

// matchedModel is the zero-pole-gain form of the SISO source without its
// delays, shared by both directions of the matched method.
func matchedModel(source *System) (zeros, poles []complex128, gain float64, unverified, err error) {
	if _, m, p := source.Dims(); m != 1 || p != 1 {
		return nil, nil, 0, nil, fmt.Errorf("matched: sys is %d×%d, want SISO: %w", p, m, ErrNotSISO)
	}
	if source.HasInternalDelay() {
		return nil, nil, 0, nil, fmt.Errorf("matched: internal delays: %w", ErrFeedbackDelay)
	}
	res, err := ioDelayFreeCore(source).ZPKModel(nil)
	if err != nil {
		if res == nil || !errors.Is(err, ErrAccuracyUnverified) {
			return nil, nil, 0, nil, fmt.Errorf("matched: %w", err)
		}
		unverified = fmt.Errorf("matched: %w", err)
	}
	z := res.ZPK
	return z.Zeros[0][0], z.Poles[0][0], z.Gain[0][0], unverified, nil
}

// discretizeMatched converts sys, the explicit form of source. The gain
// follows from the factors 1 − e^{r·dt} ≈ −r·dt of the roots r, which at
// r = 0 leave the leading low-frequency term.
func (sys *System) discretizeMatched(dt float64, source *System) (*System, error) {
	zeros, poles, gain, unverified, err := matchedModel(source)
	if err != nil {
		return nil, err
	}
	if len(zeros) > len(poles) {
		return nil, fmt.Errorf("matched: %w", ErrImproperModel)
	}
	step := complex(dt, 0)
	k := complex(gain, 0)
	dz, dp := make([]complex128, len(zeros)), make([]complex128, len(poles))
	for i, r := range poles {
		if real(r)*dt > math.Log(math.MaxFloat64) {
			return nil, fmt.Errorf("matched: pole %v: %w", r, ErrOverflow)
		}
		dp[i] = cmplx.Exp(r * step)
		k *= matchedGrowth(r, dt)
	}
	for i, r := range zeros {
		if real(r)*dt > math.Log(math.MaxFloat64) {
			return nil, fmt.Errorf("matched: zero %v: %w", r, ErrOverflow)
		}
		dz[i] = cmplx.Exp(r * step)
		k /= matchedGrowth(r, dt)
	}
	for range len(poles) - len(zeros) - 1 {
		dz = append(dz, -1)
		k /= 2
	}
	return sys.matchedResult(dz, dp, real(k), dt, unverified)
}

// d2cMatched inverts discretizeMatched: zeros at z = −1 are taken as those it
// adds, and other roots on the nonpositive real axis have no logarithm.
func (sys *System) d2cMatched(source *System) (*System, error) {
	zeros, poles, gain, unverified, err := matchedModel(source)
	if err != nil {
		return nil, err
	}
	k := complex(gain, 0)
	kept := zeros[:0:0]
	for _, z := range zeros {
		// A k-fold root is found only to ε^{1/k}.
		if cmplx.Abs(z+1) <= matchedArtificialTol {
			k *= 2
			continue
		}
		kept = append(kept, z)
	}
	logs := func(roots []complex128) ([]complex128, error) {
		out := make([]complex128, len(roots))
		for i, z := range roots {
			if z == 0 || imag(z) == 0 && real(z) < 0 {
				return nil, fmt.Errorf("matched: root %v has no real continuous counterpart: %w", z, ErrSingularTransform)
			}
			out[i] = cmplx.Log(z) / complex(sys.Dt, 0)
		}
		return out, nil
	}
	cz, err := logs(kept)
	if err != nil {
		return nil, err
	}
	cp, err := logs(poles)
	if err != nil {
		return nil, err
	}
	for _, r := range cz {
		k *= matchedGrowth(r, sys.Dt)
	}
	for _, r := range cp {
		k /= matchedGrowth(r, sys.Dt)
	}
	return sys.matchedResult(cz, cp, real(k), 0, unverified)
}

const matchedArtificialTol = 1e-4

// matchedGrowth is (e^{r·dt} − 1)/r, dt at r = 0.
func matchedGrowth(r complex128, dt float64) complex128 {
	if r == 0 {
		return complex(dt, 0)
	}
	return cexpm1(r*complex(dt, 0)) / r
}

// matchedResult realizes the roots with the delays and names of sys, in the
// time domain of dt.
func (sys *System) matchedResult(zeros, poles []complex128, gain, dt float64, unverified error) (*System, error) {
	if !isFinite(gain) {
		return nil, fmt.Errorf("matched: gain: %w", ErrOverflow)
	}
	out := matchedCascade(zeros, poles, gain)
	if dt == 0 {
		out = sys.continuousModel(out.A, out.B, out.C, out.D)
	} else {
		var err error
		if out, err = sys.convertedModel(out.A, out.B, out.C, out.D, dt); err != nil {
			return nil, err
		}
	}
	out.StateName = nil
	return out, unverified
}

// matchedCascade realizes gain·Π(z−zeros)/Π(z−poles) as a series connection
// of sections of order at most two, whose entries, unlike those of a companion
// form, keep roots that cluster near one.
func matchedCascade(zeros, poles []complex128, gain float64) *System {
	n := len(poles)
	a, b, c := newDense(n, n), newDense(n, 1), newDense(1, n)
	d := 1.0
	off := n
	for _, s := range matchedSections(zeros, poles) {
		as, bs, cs, ds := s.realize()
		q := s.order
		off -= q
		for i := range q {
			for j := range q {
				a.Set(off+i, off+j, as[i*q+j])
			}
			for j := off + q; j < n; j++ {
				a.Set(off+i, j, bs[i]*c.At(0, j))
			}
			b.Set(off+i, 0, bs[i]*d*gain)
		}
		for j := off + q; j < n; j++ {
			c.Set(0, j, c.At(0, j)*ds)
		}
		for j := range q {
			c.Set(0, off+j, cs[j])
		}
		d *= ds
	}
	return &System{A: a, B: b, C: c, D: mat.NewDense(1, 1, []float64{d * gain})}
}

type matchedSection struct {
	p1, p2 complex128
	order  int
	zeros  []complex128
}

// matchedSections groups conjugate pairs and real roots into sections of
// order at most two, each with no more zeros than poles. Each zero joins
// the nearest pole in log z (the continuous root times T), so a section's
// gain stays moderate; a complex zero pair without a free complex pole pair
// takes the two nearest real poles.
func matchedSections(zeros, poles []complex128) []matchedSection {
	var realPoles []float64
	var realZeros, pairZeros []complex128
	sections := make([]matchedSection, 0, len(poles))
	for _, p := range poles {
		switch {
		case imag(p) == 0:
			realPoles = append(realPoles, real(p))
		case imag(p) > 0:
			sections = append(sections, matchedSection{p1: p, p2: cmplx.Conj(p), order: 2})
		}
	}
	for _, z := range zeros {
		switch {
		case imag(z) == 0:
			realZeros = append(realZeros, z)
		case imag(z) > 0:
			pairZeros = append(pairZeros, z)
		}
	}
	sort.Float64s(realPoles)
	used := make([]bool, len(realPoles))
	nearestReal := func(z complex128) int {
		best := -1
		for i, p := range realPoles {
			if !used[i] && (best < 0 || matchedLogDistance(z, complex(p, 0)) < matchedLogDistance(z, complex(realPoles[best], 0))) {
				best = i
			}
		}
		return best
	}
	for _, z := range pairZeros {
		best, dist := -1, math.Inf(1)
		for i, s := range sections {
			if len(s.zeros) == 0 && imag(s.p1) != 0 {
				if e := matchedLogDistance(z, s.p1); best < 0 || e < dist {
					best, dist = i, e
				}
			}
		}
		if free := len(realPoles) - countTrue(used); free >= 2 {
			i := nearestReal(z)
			used[i] = true
			k := nearestReal(z)
			used[i] = false
			if e := math.Max(matchedLogDistance(z, complex(realPoles[i], 0)), matchedLogDistance(z, complex(realPoles[k], 0))); best < 0 || e < dist {
				used[i], used[k] = true, true
				sections = append(sections, matchedSection{p1: complex(realPoles[min(i, k)], 0), p2: complex(realPoles[max(i, k)], 0), order: 2})
				best = len(sections) - 1
			}
		}
		sections[best].zeros = []complex128{z, cmplx.Conj(z)}
	}
	for i, p := range realPoles {
		if !used[i] {
			sections = append(sections, matchedSection{p1: complex(p, 0), order: 1})
		}
	}
	for _, z := range realZeros {
		best, dist := -1, math.Inf(1)
		for i, s := range sections {
			if len(s.zeros) >= s.order {
				continue
			}
			e := matchedLogDistance(z, s.p1)
			if s.order == 2 {
				e = math.Min(e, matchedLogDistance(z, s.p2))
			}
			if best < 0 || e < dist {
				best, dist = i, e
			}
		}
		sections[best].zeros = append(sections[best].zeros, z)
	}
	return sections
}

func matchedLogDistance(z, p complex128) float64 {
	if z == p {
		return 0
	}
	if z == 0 || p == 0 {
		return math.MaxFloat64
	}
	return cmplx.Abs(cmplx.Log(z) - cmplx.Log(p))
}

func countTrue(b []bool) int {
	n := 0
	for _, v := range b {
		if v {
			n++
		}
	}
	return n
}

// realize returns (A, B, C, D) of the section with monic numerator and
// denominator: A = [a b; −b a] for a pole pair a±ib, [p1 1; 0 p2] for two
// real poles, B = e₂, and C from the remainder of the numerator.
func (s matchedSection) realize() (a, b, c []float64, d float64) {
	if s.order == 1 {
		p := real(s.p1)
		if len(s.zeros) == 1 {
			return []float64{p}, []float64{1}, []float64{p - real(s.zeros[0])}, 1
		}
		return []float64{p}, []float64{1}, []float64{1}, 0
	}
	var r1, r0 float64
	switch len(s.zeros) {
	case 2:
		z1, z2 := s.zeros[0], s.zeros[1]
		r1 = real((s.p1 - z1) + (s.p2 - z2))
		r0 = real(z1*(z2-s.p2) + s.p2*(z1-s.p1))
		d = 1
	case 1:
		r1, r0 = 1, -real(s.zeros[0])
	default:
		r0 = 1
	}
	b = []float64{0, 1}
	if imag(s.p1) != 0 {
		re, im := real(s.p1), math.Abs(imag(s.p1))
		return []float64{re, im, -im, re}, b, []float64{(r0 + re*r1) / im, r1}, d
	}
	p1, p2 := real(s.p1), real(s.p2)
	return []float64{p1, 1, 0, p2}, b, []float64{r0 + p1*r1, r1}, d
}

// matchedConjugateClosed pairs each root with positive imaginary part with
// the nearest unpaired root of negative imaginary part, as eigensolvers
// return them, and makes the pair exact conjugates.
func matchedConjugateClosed(roots []complex128) ([]complex128, bool) {
	out := slices.Clone(roots)
	used := make([]bool, len(out))
	for i, r := range out {
		if cmplx.IsNaN(r) || cmplx.IsInf(r) {
			return nil, false
		}
		if imag(r) <= 0 {
			continue
		}
		best := -1
		for j, q := range out {
			if !used[j] && imag(q) < 0 && (best < 0 || cmplx.Abs(q-cmplx.Conj(r)) < cmplx.Abs(out[best]-cmplx.Conj(r))) {
				best = j
			}
		}
		if best < 0 || cmplx.Abs(out[best]-cmplx.Conj(r)) > 1e-8*cmplx.Abs(r) {
			return nil, false
		}
		used[best] = true
		mid := (r + cmplx.Conj(out[best])) / 2
		out[i], out[best] = mid, cmplx.Conj(mid)
	}
	for j, q := range out {
		if imag(q) < 0 && !used[j] {
			return nil, false
		}
	}
	return out, true
}

// matchedRootRatio is Π(s−zeros)/Π(s−poles), interleaved against overflow.
func matchedRootRatio(zeros, poles []complex128, s complex128) complex128 {
	r := complex(1, 0)
	for i, p := range poles {
		if i < len(zeros) {
			r *= (s - zeros[i]) / (s - p)
		} else {
			r /= s - p
		}
	}
	for _, z := range zeros[min(len(zeros), len(poles)):] {
		r *= s - z
	}
	return r
}
