package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/big"

	"plantcontrol.org/v1/gonum/mat"
)

var errOffDCSingular = errors.New("exactly singular pencil off DC")
var errPoleLimitUnverified = fmt.Errorf("channel limits at a singular pencil: %w", ErrAccuracyUnverified)

func offDCPoleLimit(eval func(frequencyPoint, []complex128) error, sys *System, pt frequencyPoint, dst []complex128) error {
	if done, err := exactPoleChannels(sys, pt, dst); done {
		certifiedResidueCount.Add(1)
		if err != nil {
			return err
		}
		n, m, p := sys.Dims()
		var io ioCharges
		if !io.load(sys, pt, p, m).rounded(dst, n) {
			return errTermsUnverified
		}
		return nil
	}
	// An exact fold can separate the pole block from unrelated states.
	// It preserves the value, but the new pattern does not bound the
	// original pencil's rounding uncertainty.
	if folded := foldPolePencil(sys); folded != nil {
		if done, _ := exactPoleChannels(folded, pt, dst); done {
			return errPoleLimitUnverified
		}
	}
	err := evalWithPoleLimit(func(at frequencyPoint, d []complex128) error {
		if at == pt {
			return errSingularPencil
		}
		return eval(at, d)
	}, sys, pt, dst)
	if err != nil {
		return err
	}
	return errPoleLimitUnverified
}

func foldPolePencil(s *System) *System {
	n, m, _ := s.Dims()
	if s.E == nil || n > 2*exactDetMaxOrder {
		return nil
	}
	inv, ok := ratInverse(ratMat(s.E))
	if !ok {
		return nil
	}
	a, ok := exactRatDense(ratMul(inv, ratMat(s.A)), n, n)
	if !ok {
		return nil
	}
	b, ok := exactRatDense(ratMul(inv, ratMat(s.B)), n, m)
	if !ok {
		return nil
	}
	return &System{A: a, B: b, C: s.C, D: s.D, Dt: s.Dt}
}

var errPoleChannel = fmt.Errorf("pole residue below the rounding of its terms: %w", ErrAccuracyUnverified)

// At an exactly singular point the order of the numerator of each
// transfer entry matters, regardless of the gain of the other channels.
// For a pole, certify its leading term against its own data rounding.
// For a removable singularity, round only after adding the feedthrough.
func exactPoleChannels(sys *System, pt frequencyPoint, dst []complex128) (bool, error) {
	sys = poleCore(sys)
	n, m, p := sys.Dims()
	z := newRatC(real(pt.p), imag(pt.p))
	if !pt.isPlain() {
		z = z.mul(newRatC(-real(pt.q), -imag(pt.q)).inv())
	}
	limits := make([]poleChannel, len(dst))
	for i := range p {
		for j, d := range sys.D.RawRowView(i) {
			limits[i*m+j].finite = newRatC(d, 0)
		}
	}
	if n != 0 {
		if x := polePencil(sys); x != nil {
			if !x.add(limits, z) {
				return false, nil
			}
		} else {
			blocks := poleBlocks(sys)
			if len(blocks) < 2 {
				return false, nil
			}
			for _, block := range blocks {
				if len(block) > exactPencilMaxStates {
					return false, nil
				}
				x := polePencil(poleSubsystem(sys, block))
				if x == nil || !x.add(limits, z) {
					return false, nil
				}
			}
		}
	}
	var warning error
	for k, t := range limits {
		if t.pole {
			dst[k] = poleResponse
			if !t.resolved {
				warning = errPoleChannel
			}
			continue
		}
		re, rOK := exactRatFloat64(t.finite.re)
		im, iOK := exactRatFloat64(t.finite.im)
		dst[k] = complex(re, im)
		if !finiteComplex(dst[k]) {
			warning = errTermsUnverified
		} else if subnormalModulus(dst[k]) && (!rOK || !iOK) {
			warning = errBelowNormalRange
		}
	}
	return true, warning
}

type poleChannel struct {
	finite         ratC
	pole, resolved bool
}

type scaledPolePencil struct {
	*exactPencilData
	input, output []int
}

func polePencil(sys *System) *scaledPolePencil {
	n, m, p := sys.Dims()
	if n > exactPencilMaxStates {
		return nil
	}
	model := &System{A: sys.A, E: sys.E, D: mat.NewDense(p, m, nil)}
	if model.E == nil {
		model.E = eyeDense(n)
	}
	var input, output []int
	model.B, input = poleScale(sys.B, true)
	model.C, output = poleScale(sys.C, false)
	if model.B == nil || model.C == nil {
		return nil
	}
	x, ok := newExactPencilData(model)
	if !ok {
		return nil
	}
	return &scaledPolePencil{x, input, output}
}

// Disconnected blocks add as transfer functions. Two singular
// contributions in one channel might cancel, so only decide that
// case when the full pencil fit and combined them before division.
func (x *scaledPolePencil) add(limits []poleChannel, z ratC) bool {
	deg, den := poleFirstTerm(x.den, z, x.n)
	if deg > x.n {
		return false
	}
	inv := den.inv()
	for i, row := range x.num {
		for j, num := range row {
			t := &limits[i*x.m+j]
			at, v := poleFirstTerm(num, z, deg)
			if at < deg {
				if t.pole {
					return false
				}
				t.pole = true
				t.resolved = poleAboveBound(num, z, at, v)
			} else if at == deg && !t.pole {
				h := v.mul(inv)
				scale := ratLdexp(1, x.input[j]+x.output[i])
				t.finite.re.Add(t.finite.re, h.re.Mul(h.re, scale))
				t.finite.im.Add(t.finite.im, h.im.Mul(h.im, scale))
			}
		}
	}
	return true
}

func poleBlocks(s *System) [][]int {
	n := s.n()
	pattern := denseCopy(s.A).RawMatrix()
	for _, v := range []*mat.Dense{s.A, s.E} {
		if v == nil {
			continue
		}
		r := v.RawMatrix()
		for i := range n {
			for j, x := range r.Data[i*r.Stride : i*r.Stride+n] {
				if x != 0 {
					pattern.Data[i*pattern.Stride+j] = 1
					pattern.Data[j*pattern.Stride+i] = 1
				}
			}
		}
	}
	return tarjanBlocks(pattern, n)
}

// Keep the paths from an input to an output through the pattern of
// A and E. For triangular E with a nonzero diagonal, the discarded
// blocks are regular, including when they carry an unobservable pole.
func poleCore(s *System) *System {
	n := s.n()
	mask := *s
	if s.E != nil {
		mask.A = denseCopy(s.A)
		a, e := mask.A.RawMatrix(), s.E.RawMatrix()
		upper, lower := true, true
		for i := range n {
			if e.Data[i*e.Stride+i] == 0 {
				return s
			}
			for j, v := range e.Data[i*e.Stride : i*e.Stride+n] {
				if v == 0 || i == j {
					continue
				}
				upper = upper && i < j
				lower = lower && i > j
				if !upper && !lower {
					return s
				}
				a.Data[i*a.Stride+j] = 1
			}
		}
	}
	keep := structuralStates(&mask, true, true)
	if len(keep) == n {
		return s
	}
	return poleSubsystem(s, keep)
}

func poleSubsystem(s *System, keep []int) *System {
	a, b, c := structuralSubsystem(s, keep)
	core := &System{A: a, B: b, C: c, D: s.D, Dt: s.Dt}
	if s.E != nil {
		core.E = selectDense(s.E, keep, keep)
	}
	return core
}

// Powers of two keep an independent channel in the integer pencil's
// bit budget without changing its relative uncertainty. Feedthrough
// is separate because it contributes no negative Laurent coefficients.
func poleScale(a *mat.Dense, cols bool) (*mat.Dense, []int) {
	r, c := a.Dims()
	n, inner := r, c
	start, step := a.RawMatrix().Stride, 1
	if cols {
		n, inner = c, r
		start, step = step, start
	}
	src := a.RawMatrix().Data
	exps := make([]int, n)
	for k := range n {
		var v float64
		for j := range inner {
			v = max(v, math.Abs(src[k*start+j*step]))
		}
		_, exps[k] = math.Frexp(v)
	}
	b := mat.NewDense(r, c, nil)
	if !pidScaleExact(b, a, func(i, j int) int {
		if cols {
			return -exps[j]
		}
		return -exps[i]
	}) {
		return nil, nil
	}
	return b, exps
}

// The first nonzero Taylor coefficient at z determines the order. The
// numerator only has to be expanded up to the denominator's order.
func poleFirstTerm(poly boundedPoly, z ratC, limit int) (int, ratC) {
	for d := 0; d <= limit; d++ {
		v := newRatC(0, 0)
		var k big.Int
		var t big.Rat
		for j := len(poly.coef) - 1; j >= d; j-- {
			v = v.mul(z)
			k.Binomial(int64(j), int64(d))
			t.SetInt(&k)
			v.re.Add(v.re, t.Mul(&t, poly.coef[j]))
		}
		if !v.isZero() {
			return d, v
		}
	}
	return limit + 1, ratC{}
}

// For P(z+h), each uncertainty b_j in the coefficient of z^j
// contributes at most binom(j,d) |z|^(j-d) b_j to the h^d term.
// Use |Re z|+|Im z| as an upper bound and compare each channel with
// twice its own data rounding uncertainty.
func poleAboveBound(p boundedPoly, z ratC, d int, v ratC) bool {
	var radius, t, b big.Rat
	var k big.Int
	radius.Add(radius.Abs(z.re), t.Abs(z.im))
	for j := len(p.coef) - 1; j >= d; j-- {
		e := math.Nextafter(p.bound[j], math.Inf(1))
		if !isFinite(e) {
			return false
		}
		k.Binomial(int64(j), int64(d))
		var f big.Rat
		t.Mul(t.SetFloat64(e), f.SetInt(&k))
		b.Add(b.Mul(&b, &radius), &t)
	}
	b.Add(&b, &b)
	return t.Abs(v.re).Cmp(&b) > 0 || t.Abs(v.im).Cmp(&b) > 0
}
