package controlsys

import (
	"fmt"
	"math"
	"math/cmplx"

	"plantcontrol.org/v1/gonum/mat"
)

func (sys *System) d2cZOHRobust() (*System, error) {
	if sys.HasInternalDelay() {
		return undiscretizeInternal(sys, (*System).d2cZOHRobust)
	}
	n, m, _ := sys.Dims()
	if n == 0 {
		out := sys.Copy()
		out.Dt = 0
		d2cPropagateDelays(out, sys, sys.Dt)
		return out, nil
	}
	if fast, err := sys.d2cZOHFast(); err == nil {
		return fast, nil
	}
	augmented := mat.NewDense(n+m, n+m, nil)
	ar, br, aug := sys.A.RawMatrix(), sys.B.RawMatrix(), augmented.RawMatrix()
	for i := range n {
		copy(aug.Data[i*aug.Stride:i*aug.Stride+n], ar.Data[i*ar.Stride:i*ar.Stride+n])
		copy(aug.Data[i*aug.Stride+n:i*aug.Stride+n+m], br.Data[i*br.Stride:i*br.Stride+m])
	}
	for i := range m {
		aug.Data[(n+i)*aug.Stride+n+i] = 1
	}
	negative := false
	var values []complex128
	if !matrixRightHalfPlane(sys.A) {
		var eig storedEigen
		if !eig.Factorize(sys.A, mat.EigenNone) {
			return nil, fmt.Errorf("zoh: eigenvalue computation failed: %w", ErrSchurFailed)
		}
		values = eig.Values(nil)
		for _, v := range values {
			if v == 0 {
				return nil, fmt.Errorf("zoh: pole at z=0 has no finite continuous logarithm: %w", ErrSingularTransform)
			}
			negative = negative || (imag(v) == 0 && real(v) < 0)
		}
	}

	var out *System
	if negative {
		var err error
		out, err = sys.d2cZOHRealExtension(augmented, values)
		if err != nil {
			return nil, err
		}
	} else {
		logarithm, err := matrixLogISS(augmented)
		if err != nil {
			return nil, fmt.Errorf("zoh: %w", err)
		}
		a, b := mat.NewDense(n, n, nil), newDense(n, m)
		lr, acr, bcr := logarithm.RawMatrix(), a.RawMatrix(), b.RawMatrix()
		for i := range n {
			for j := range n {
				acr.Data[i*acr.Stride+j] = lr.Data[i*lr.Stride+j] / sys.Dt
			}
			for j := range m {
				bcr.Data[i*bcr.Stride+j] = lr.Data[i*lr.Stride+n+j] / sys.Dt
			}
		}
		exactLogIntegrators(sys.A, sys.B, sys.Dt, a, b)
		out = &System{A: a, B: b, C: denseCopy(sys.C), D: denseCopy(sys.D)}
		propagateNames(out, sys)
	}
	d2cPropagateDelays(out, sys, sys.Dt)
	return out, nil
}

// Only the negative spectral subspace needs conjugate alias states. Original
// states stay first so [x_d;0] maps initial conditions without caller sequencing.
func (sys *System) d2cZOHRealExtension(augmented *mat.Dense, values []complex128) (*System, error) {
	n, m, _ := sys.Dims()
	q := n + m
	theta := math.Pi / 4
	negativeCount := 0
	for _, v := range values {
		if imag(v) == 0 && real(v) < 0 {
			negativeCount++
			continue
		}
		if imag(v) != 0 {
			theta = math.Min(theta, (math.Pi-math.Abs(cmplx.Phase(v)))/2)
		}
	}
	if theta <= 32*(math.Nextafter(1, 2)-1) {
		return nil, fmt.Errorf("zoh: conjugate poles too close to the logarithm branch cut: %w", ErrSingularTransform)
	}
	rotated := mat.NewDense(2*q, 2*q, nil)
	rr, ar := rotated.RawMatrix(), augmented.RawMatrix()
	co, si := math.Cos(theta), -math.Sin(theta)
	for i := range q {
		for j := range q {
			v := ar.Data[i*ar.Stride+j]
			rr.Data[i*rr.Stride+j] = co * v
			rr.Data[i*rr.Stride+q+j] = -si * v
			rr.Data[(q+i)*rr.Stride+j] = si * v
			rr.Data[(q+i)*rr.Stride+q+j] = co * v
		}
	}
	logarithm, err := matrixLogISS(rotated)
	if err != nil {
		return nil, fmt.Errorf("zoh: real continuous extension: %w", err)
	}
	re, im := mat.NewDense(n, n, nil), mat.NewDense(n, n, nil)
	rb, ib := newDense(n, m), newDense(n, m)
	lr, rer, imr, rbr, ibr := logarithm.RawMatrix(), re.RawMatrix(), im.RawMatrix(), rb.RawMatrix(), ib.RawMatrix()
	for i := range n {
		for j := range n {
			rer.Data[i*rer.Stride+j] = lr.Data[i*lr.Stride+j] / sys.Dt
			v := lr.Data[(q+i)*lr.Stride+j]
			if i == j {
				v += theta
			}
			imr.Data[i*imr.Stride+j] = v / sys.Dt
		}
		for j := range m {
			rbr.Data[i*rbr.Stride+j] = lr.Data[i*lr.Stride+n+j] / sys.Dt
			ibr.Data[i*ibr.Stride+j] = lr.Data[(q+i)*lr.Stride+n+j] / sys.Dt
		}
	}
	return sys.compressZOHRealExtension(re, im, rb, ib, negativeCount)
}

// discretizeModifiedFOH uses piecewise-linear interpolation between input samples.
// The discrete state is x_d[k] = x_c(k*dt) - Gamma1*u[k].
func (sys *System) discretizeModifiedFOH(dt float64) (*System, error) {
	return sys.discretizeModifiedFOHHold(dt, false)
}

// discretizeModifiedFOHHold is discretizeModifiedFOH; own as in
// discretizeZOHHold.
func (sys *System) discretizeModifiedFOHHold(dt float64, own bool) (*System, error) {
	out, _, err := sys.discretizeModifiedFOHGammaHold(dt, own)
	return out, err
}

// discretizeModifiedFOHGamma is discretizeModifiedFOH also returning the
// Γ1 of its hold (fohInputIntegrals; nil without states or inputs).
func (sys *System) discretizeModifiedFOHGamma(dt float64) (*System, *mat.Dense, error) {
	return sys.discretizeModifiedFOHGammaHold(dt, false)
}

func (sys *System) discretizeModifiedFOHGammaHold(dt float64, own bool) (*System, *mat.Dense, error) {
	out, _, g1, err := sys.discretizeFOHIntegrals(dt, own)
	return out, g1, err
}

// discretizeFOHIntegrals also returns both input integrals used to
// form the discrete state and input matrices.
func (sys *System) discretizeFOHIntegrals(dt float64, own bool) (*System, *mat.Dense, *mat.Dense, error) {
	if sys.IsDiscrete() {
		return nil, nil, nil, fmt.Errorf("system already discrete: %w", ErrWrongDomain)
	}
	if dt <= 0 || math.IsInf(dt, 0) || math.IsNaN(dt) {
		return nil, nil, nil, ErrInvalidSampleTime
	}
	if sys.HasInternalDelay() {
		return nil, nil, nil, fmt.Errorf("foh: internal delays not supported: %w", ErrFeedbackDelay)
	}
	n, m, p := sys.Dims()
	out := sys.Copy()
	out.Dt = dt
	var g0, g1 *mat.Dense
	if n > 0 {
		ad, gamma0, gamma1 := fohInputIntegralsHold(sys.A, sys.B, dt, own)
		if m > 0 {
			g0, g1 = gamma0, gamma1
		}
		out.A = ad
		if m > 0 {
			var extra mat.Dense
			extra.Mul(ad, gamma1)
			extra.Sub(&extra, gamma1)
			out.B = newDense(n, m)
			out.B.Add(gamma0, &extra)
			if p > 0 {
				var feedthrough mat.Dense
				feedthrough.Mul(sys.C, gamma1)
				out.D.Add(out.D, &feedthrough)
			}
		}

	}
	policy := newDelayConversionPolicy(dt)
	var err error
	if out, err = policy.applyDiscreteDelayFields(out, sys); err != nil {
		return nil, nil, nil, err
	}
	return out, g0, g1, nil
}

func (sys *System) d2cFOH() (*System, error) {
	if sys.HasInternalDelay() {
		return undiscretizeInternal(sys, (*System).d2cFOH)
	}
	n, m, p := sys.Dims()
	if n == 0 {
		out := sys.Copy()
		out.Dt = 0
		d2cPropagateDelays(out, sys, sys.Dt)
		return out, nil
	}
	logarithm, err := matLog(sys.A)
	if err != nil {
		return nil, fmt.Errorf("foh: requires nonzero poles off the negative real axis: %w", err)
	}
	ac := mat.NewDense(n, n, nil)
	ac.Scale(1/sys.Dt, logarithm)
	exactLogIntegrators(sys.A, sys.B, sys.Dt, ac, nil)
	out := &System{A: ac, B: denseCopy(sys.B), C: denseCopy(sys.C), D: denseCopy(sys.D)}
	if m > 0 {
		ad, k0, k1 := fohKernel(ac, sys.Dt)
		var kernel, ak1 mat.Dense
		ak1.Mul(ad, k1)
		ak1.Sub(&ak1, k1)
		kernel.Add(k0, &ak1)
		var lu mat.LU
		lu.Factorize(&kernel)
		if err := lu.SolveTo(out.B, false, sys.B); err != nil {
			return nil, fmt.Errorf("foh: input reconstruction is singular: %w", ErrSingularTransform)
		}
		exactLogIntegrators(sys.A, sys.B, sys.Dt, ac, out.B)
		if p > 0 {
			var gamma1, feedthrough mat.Dense
			gamma1.Mul(k1, out.B)
			feedthrough.Mul(sys.C, &gamma1)
			out.D.Sub(sys.D, &feedthrough)
		}
	}
	propagateNames(out, sys)
	d2cPropagateDelays(out, sys, sys.Dt)
	return out, nil
}

func fohKernel(a *mat.Dense, dt float64) (ad, k0, k1 *mat.Dense) {
	n, _ := a.Dims()
	eye := mat.NewDense(n, n, nil)
	for i := range n {
		eye.Set(i, i, 1)
	}
	return fohInputIntegrals(a, eye, dt)
}

// fohInputIntegrals returns e^{a·dt}, Γ₀ = ∫₀^dt e^{a·s} ds·b and Γ₁ =
// ∫₀^dt e^{a·(dt−s)}·s ds·b/dt, by mode cluster when a·dt is stiff
// (stiffModalHold).
func fohInputIntegrals(a, b *mat.Dense, dt float64) (ad, gamma0, gamma1 *mat.Dense) {
	return fohInputIntegralsHold(a, b, dt, false)
}

// fohInputIntegralsHold is fohInputIntegrals; own as in discretizeZOHHold.
func fohInputIntegralsHold(a, b *mat.Dense, dt float64, own bool) (ad, gamma0, gamma1 *mat.Dense) {
	if _, m := b.Dims(); m > 0 {
		if ad, g, ok := stiffModalHold(a, b, dt, fohHoldLeaf, own); ok {
			return ad, g[0], g[1]
		}
	}
	return fohAugmented(a, b, dt)
}

// fohAugmented returns e^{a·dt}, Γ₀ and Γ₁ from one exponential of
// [a b 0; 0 0 I/dt; 0 0 0]·dt, in the integratorOrder of a.
func fohAugmented(a, b *mat.Dense, dt float64) (ad, gamma0, gamma1 *mat.Dense) {
	ad, gammas := integratorHold(a, b, dt, func(a, b *mat.Dense) (*mat.Dense, []*mat.Dense) {
		ad, g0, g1 := fohAugmentedExp(a, b, dt)
		return ad, []*mat.Dense{g0, g1}
	})
	return ad, gammas[0], gammas[1]
}

func fohAugmentedExp(a, b *mat.Dense, dt float64) (ad, gamma0, gamma1 *mat.Dense) {
	n, _ := a.Dims()
	_, m := b.Dims()
	q := n + 2*m
	augmented := mat.NewDense(q, q, nil)
	aug, ar, br := augmented.RawMatrix(), a.RawMatrix(), b.RawMatrix()
	for i := range n {
		for j := range n {
			aug.Data[i*aug.Stride+j] = dt * ar.Data[i*ar.Stride+j]
		}
		for j := range m {
			aug.Data[i*aug.Stride+n+j] = dt * br.Data[i*br.Stride+j]
		}
	}
	for i := range m {
		aug.Data[(n+i)*aug.Stride+n+m+i] = 1
	}
	var exponential mat.Dense
	expGuarded(&exponential, augmented)
	er := exponential.RawMatrix()
	ad, gamma0, gamma1 = mat.NewDense(n, n, nil), newDense(n, m), newDense(n, m)
	adr, g0r, g1r := ad.RawMatrix(), gamma0.RawMatrix(), gamma1.RawMatrix()
	for i := range n {
		copy(adr.Data[i*adr.Stride:i*adr.Stride+n], er.Data[i*er.Stride:i*er.Stride+n])
		copy(g0r.Data[i*g0r.Stride:i*g0r.Stride+m], er.Data[i*er.Stride+n:i*er.Stride+n+m])
		copy(g1r.Data[i*g1r.Stride:i*g1r.Stride+m], er.Data[i*er.Stride+n+m:i*er.Stride+n+2*m])
	}
	return ad, gamma0, gamma1
}

// d2cZOHFastMaxAmplification bounds ‖(Ad−I)⁻¹‖·max(1,‖Ad‖), the factor by
// which the fast path's absolute log(Ad) rounding (≈ eps·‖Ad‖) is amplified
// in Bc = (Ad−I)⁻¹·log(Ad)·Bd; beyond it the augmented logarithm is used.
const d2cZOHFastMaxAmplification = 1e6

func zohUnitAmplification(cond, gapNorm, adNorm float64) float64 {
	if gapNorm == 0 {
		return math.Inf(1)
	}
	return cond / gapNorm * math.Max(1, adNorm)
}

func (sys *System) d2cZOHFast() (*System, error) {
	n, m, _ := sys.Dims()
	var lu mat.LU
	if m > 0 {
		minus := denseCopy(sys.A)
		raw := minus.RawMatrix()
		for i := range n {
			raw.Data[i*raw.Stride+i] -= 1
		}
		gapNorm := mat.Norm(minus, 1)
		lu.Factorize(minus)
		cond := lu.Cond()
		if nearSingularCondition(cond) || zohUnitAmplification(cond, gapNorm, mat.Norm(sys.A, 1)) > d2cZOHFastMaxAmplification {
			return nil, ErrSingularTransform
		}
	}
	logarithm, err := matLogSpectral(sys.A)
	if err != nil {
		return nil, err
	}
	logarithm.Scale(1/sys.Dt, logarithm)
	bc := denseCopy(sys.B)
	if m > 0 {
		var ab mat.Dense
		ab.Mul(logarithm, sys.B)
		if err := lu.SolveTo(bc, false, &ab); err != nil {
			return nil, ErrSingularTransform
		}
	}
	exactLogIntegrators(sys.A, sys.B, sys.Dt, logarithm, bc)
	out := &System{A: logarithm, B: bc, C: denseCopy(sys.C), D: denseCopy(sys.D)}
	propagateNames(out, sys)
	d2cPropagateDelays(out, sys, sys.Dt)
	return out, nil
}
