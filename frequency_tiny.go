package controlsys

import (
	"math"
	"math/big"
	"math/cmplx"
	"slices"
)

// One exact solve covers all entries below the normal range at this point.
type tinyResponseProof struct {
	ur, ui [][]*big.Rat
}

func (p *tinyResponseProof) solve(sys *System, pt frequencyPoint) bool {
	if n := sys.n(); n == 0 || n > exactDetMaxOrder || sys.HasInternalDelay() {
		return false
	}
	if p.ur == nil {
		ref := sys
		if ref.E == nil {
			ref = identityPencil(sys)
		}
		p.ur, p.ui = solveExactPencilPoint(ref, pt, nil)
		if p.ur == nil {
			return false
		}
	}
	return true
}

func (p *tinyResponseProof) matches(sys *System, pt frequencyPoint, i, j int, v complex128) bool {
	if !p.solve(sys, pt) {
		return false
	}
	re, im := exactOutputEntry(sys, p.ur, p.ui, i, j)
	var t big.Rat
	return re.Cmp(t.SetFloat64(real(v))) == 0 && im.Cmp(t.SetFloat64(imag(v))) == 0
}

// A failed certificate may leave other entries unchecked. Replace it
// only with an exact proof for every channel of the descriptor.
func (cl *closedLFT) exactTinyResponse(pt frequencyPoint, data []complex128) bool {
	for k, v := range data {
		if !subnormalModulus(v) || v != 0 && cl.ioDelayed[k] {
			return false
		}
	}
	var proof tinyResponseProof
	for k, v := range data {
		if !proof.matches(cl.sys, pt, k/cl.m, k%cl.m, v) {
			return false
		}
	}
	return true
}

func (e frequencyEvaluator) delayedPoint(pt frequencyPoint, data []complex128, unverified error, check bool) ([][]complex128, error) {
	var raw []complex128
	// A separate descriptor failure can only be cleared when the exact
	// retry replaces the entire response.
	retry := unverified == errBelowNormalRange || unverified == errDescriptorUnverified && len(data) == 1 && subnormalModulus(data[0])
	if retry && pt.isPlain() && e.sys.HasDelay() && !e.sys.HasInternalDelay() &&
		(e.sys.IsContinuous() && real(pt.p) < 0 || !e.sys.IsContinuous() && pt.p != 0 && cmplx.Abs(pt.p) < 1) {
		raw = slices.Clone(data)
	}
	warning, err := applyIODelayChecked(e.sys, pt, data, e.p, e.m)
	if err != nil {
		return nil, err
	}
	if check && unverified == nil {
		unverified = warning
	}
	if warning == nil && raw != nil && e.liftTinyEntries(pt, raw, data) {
		unverified = nil
	}
	return complexFlatToGrid(data, e.p, e.m), unverified
}

// A delay can lift a subnormal h into the normal range along with its
// rounding error. Form h times the computed factor as a rational and
// round only the final product. A normal modulus bounds this rounding
// by 2ε relatively, even if one component is subnormal. The remaining
// charge covers the factor and δ ≥ termsU(n)·|h|.
func (e frequencyEvaluator) liftTinyEntries(pt frequencyPoint, raw, data []complex128) bool {
	sys := e.sys
	var proof tinyResponseProof
	if !proof.solve(sys, pt) {
		return false
	}
	for k, v := range raw {
		if !subnormalModulus(v) {
			raw[k] = data[k]
			continue
		}
		i, j := k/e.m, k%e.m
		tau := ioDelaySum(sys, i, j)
		if tau.hi == 0 {
			if !proof.matches(sys, pt, i, j, v) {
				return false
			}
			continue
		}
		re, im := exactOutputEntry(sys, proof.ur, proof.ui, i, j)
		if re.Sign() == 0 && im.Sign() == 0 {
			raw[k] = 0
			continue
		}
		rel, _ := ioDelayCharge(sys, pt, i, j)
		if !(rel+2*termsEps <= termsU(e.n)*(1-4*termsEps)) {
			return false
		}
		var f complex128
		if sys.IsContinuous() {
			f = delayFactorSum(pt.p, tau)
		} else {
			f = pt.sampleDelayFactor(tau.hi)
		}
		if !finiteComplex(f) || !(termsAbs(f) > 1) {
			return false
		}
		var a, b, x, y, t big.Rat
		a.SetFloat64(real(f))
		b.SetFloat64(imag(f))
		x.Sub(x.Mul(&re, &a), t.Mul(&im, &b))
		y.Add(y.Mul(&im, &a), t.Mul(&re, &b))
		r, _ := x.Float64()
		s, _ := y.Float64()
		raw[k] = complex(r, s)
		if !finiteComplex(raw[k]) || subnormalModulus(raw[k]) {
			return false
		}
	}
	copy(data, raw)
	return true
}

// Even though a subnormal factor precludes a relative certificate, the
// product can be normal. Split the attenuation so neither factor loses
// precision before being applied to a large response.
func tinyFactorProduct(sys *System, pt frequencyPoint, i, j int, x, v complex128) complex128 {
	if !pt.isPlain() || termsAbs(x) <= 1 {
		return v
	}
	tau := ioDelaySum(sys, i, j)
	if sys.IsContinuous() {
		// A half factor can itself be subnormal for a gain near MaxFloat64.
		// Rotate with one quarter of the attenuation, then round each
		// component into the subnormal range only after the rotation.
		h := real(pt.p) * 0.25
		hi, lo := exactProduct(h, tau)
		mag := math.Exp(-hi) * math.Exp(-lo)
		y := delayedEntry(x, delayFactorSum(complex(h, imag(pt.p)), tau))
		return complex(real(y)*mag*mag*mag, imag(y)*mag*mag*mag)
	}
	k := math.Round(tau.hi)
	if !(k >= 0 && k < 0x1p52) {
		return v
	}
	w, e := ddPowInt(pt.p, uint64(k))
	inv := ddComplex{re: dd{1, 0}}.div(w)
	y := complex(math.Ldexp(real(x), -e/2), math.Ldexp(imag(x), -e/2))
	r := delayedEntry(y, complex(inv.re.hi, inv.im.hi))
	return complex(math.Ldexp(real(r), e/2-e), math.Ldexp(imag(r), e/2-e))
}
