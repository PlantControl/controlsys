package controlsys

import (
	"fmt"
	"math"
	"math/cmplx"

	"plantcontrol.org/v1/gonum/mat"
)

type timeDomain struct {
	dt float64
}

func newTimeDomain(dt float64) timeDomain {
	return timeDomain{dt: dt}
}

func (td timeDomain) isContinuous() bool {
	return td.dt == 0
}

func (td timeDomain) isDiscrete() bool {
	return td.dt > 0
}

// validateSampleTime accepts dt = 0 (continuous) or a finite positive dt
// (discrete). MATLAB's unspecified Ts = -1 is not supported.
func (td timeDomain) validateSampleTime() error {
	if !(td.dt >= 0) || math.IsInf(td.dt, 1) {
		return fmt.Errorf("sample time %g: %w", td.dt, ErrInvalidSampleTime)
	}
	return nil
}

func (td timeDomain) ensureCompatible(other timeDomain) error {
	if td.dt != other.dt {
		return fmt.Errorf("sample times %g and %g: %w", td.dt, other.dt, ErrDomainMismatch)
	}
	return nil
}

func (td timeDomain) frequencyVariable(w float64) complex128 {
	if td.isContinuous() {
		return complex(0, w)
	}
	return cmplx.Exp(complex(0, w*td.dt))
}

// frequencyPoint is a frequency variable s (z for discrete models) in the
// resolvent form (sE − A)⁻¹ = −q·(pE + qA)⁻¹, with p and q exact. Unless
// the point is plain, q = −conj(p) with |p| = 1 to rounding.
type frequencyPoint struct {
	p, q complex128
}

// pointAt is the arbitrary complex point s: p = s, q = −1.
func pointAt(s complex128) frequencyPoint {
	return frequencyPoint{p: s, q: -1}
}

// value is s rounded, for delay factors and pole distances: −p/q = p/conj(p)
// = p²/|p|² ≈ p² off the plain point.
func (pt frequencyPoint) value() complex128 {
	if pt.isPlain() {
		return pt.p
	}
	pr, pi := real(pt.p), imag(pt.p)
	return complex(math.FMA(pr, pr, -pi*pi), 2*pr*pi)
}

// delayFactor is z^-d for a whole-sample delay d. Off the plain point z =
// p/conj(p) lies exactly on the unit circle, so z^-d = e^{-2jd·arg p} keeps
// unit modulus for any d, where a power of the rounded z drifts by about dε.
func (pt frequencyPoint) delayFactor(d float64) complex128 {
	k := math.Round(d)
	if k >= math.MaxFloat64/(2*math.Pi) && k <= math.MaxFloat64 && pt.p != 0 {
		return pt.hugeDelayFactor(k)
	}
	if pt.isPlain() {
		return cmplx.Pow(pt.p, complex(-k, 0))
	}
	return cmplx.Exp(complex(0, -2*k*cmplx.Phase(pt.p)))
}

// Where 2k·arg p can overflow, k is a multiple of eight. Quarter turns
// of p disappear in p^-k and the diagonal directions give phase zero.
// This keeps |arg p| ≤ π/4, so k·arg p fits even for MaxFloat64.
func (pt frequencyPoint) hugeDelayFactor(k float64) complex128 {
	x, y := real(pt.p), imag(pt.p)
	if math.Abs(y) > math.Abs(x) {
		x, y = y, -x
	}
	a := 0.0
	if math.Abs(y) != math.Abs(x) {
		a = math.Atan(y / x)
	}
	f := delayFactor(complex(0, a), k)
	if !pt.isPlain() {
		return f * f
	}
	r := math.Pow(cmplx.Abs(pt.p), -k)
	return complex(r*real(f), r*imag(f))
}

// isPlain reports whether pt is solved as sE − A. A unit-circle point
// with q = −1 is z = 1 = s.
func (pt frequencyPoint) isPlain() bool {
	return pt.q == -1
}

// scale is the factor c = −q in (sE − A)⁻¹ = c·(pE + qA)⁻¹.
func (pt frequencyPoint) scale() complex128 { return -pt.q }

// shift is the diagonal entry s − v of sI − A. For a plain point it is
// rounded from the rounded s; otherwise it is (p + q·v)·(−1/q), with
// −1/q = p/|p|² ≈ p, whose rounding is a few ε relative to the exact s − v,
// so it stays accurate next to a pole, where s − v is small and s itself is
// not representable.
func (pt frequencyPoint) shift(v float64) complex128 {
	if pt.isPlain() {
		return pt.p - complex(v, 0)
	}
	return complex(math.FMA(real(pt.q), v, real(pt.p)), math.FMA(imag(pt.q), v, imag(pt.p))) * pt.p
}

// pencilAt is p + q·v = −q·(s − v) for complex v, such as a pole or zero,
// a few ε relative to the exact value even where it is small, next to a
// lightly damped pole. Each part sums three terms; rounded with FMAs its
// absolute error is about ε(1 + |v|), and |p + q·v| ≥ |v| − 1, so a result
// below 1/4 is summed again exactly.
func (pt frequencyPoint) pencilAt(v complex128) complex128 {
	re := math.FMA(real(pt.q), real(v), math.FMA(-imag(pt.q), imag(v), real(pt.p)))
	im := math.FMA(real(pt.q), imag(v), math.FMA(imag(pt.q), real(v), imag(pt.p)))
	if math.Abs(re)+math.Abs(im) < 0.25 {
		return pt.pencilAtExact(v)
	}
	return complex(re, im)
}

func (pt frequencyPoint) pencilAtExact(v complex128) complex128 {
	re, im := compensatedSum{s: real(pt.p)}, compensatedSum{s: imag(pt.p)}
	re.addProd(real(pt.q), real(v))
	re.addProd(-imag(pt.q), imag(v))
	im.addProd(real(pt.q), imag(v))
	im.addProd(imag(pt.q), real(v))
	return complex(re.value(), im.value())
}

// frequencyPoint is the point at frequency w. A discrete z = e^{jωT} rounded
// to complex128 lies up to ε off the unit circle, which moves the response by
// about ε/d relative at distance d from a lightly damped pole. Instead, with
// p = cos(ωT/2) + j·sin(ωT/2) as rounded, q = −conj(p) and z = −p/q =
// p/conj(p) lies exactly on the circle whatever the rounding, at a frequency
// off ω by about ε relative; p and q enter the pencil exactly. This is
// z = (1+jν)/(1−jν), ν = tan(ωT/2), scaled by cos(ωT/2).
func (td timeDomain) frequencyPoint(w float64) frequencyPoint {
	if td.isContinuous() {
		return pointAt(complex(0, w))
	}
	sn, cs := math.Sincos(w * td.dt / 2)
	return frequencyPoint{p: complex(cs, sn), q: complex(-cs, sn)}
}

func (td timeDomain) naturalFrequency(p complex128) float64 {
	if td.isContinuous() {
		return cmplx.Abs(p)
	}
	return cmplx.Abs(cmplx.Log(p)) / td.dt
}

func (td timeDomain) continuousDelay(samples float64) float64 {
	return samples * td.dt
}

func (td timeDomain) discreteDelaySamples(tau float64) (float64, error) {
	samples := tau / td.dt
	rounded := math.Round(samples)
	if math.Abs(samples-rounded) > 1e-9 {
		return 0, fmt.Errorf("delay=%g not integer multiple of dt=%g: %w", tau, td.dt, ErrFractionalDelay)
	}
	return rounded, nil
}

func (td timeDomain) convertDelayMatrixToDiscrete(delay *mat.Dense) (*mat.Dense, error) {
	r, c := delay.Dims()
	out := mat.NewDense(r, c, nil)
	inRaw := delay.RawMatrix()
	outRaw := out.RawMatrix()
	for i := range r {
		for j := range c {
			tau := inRaw.Data[i*inRaw.Stride+j]
			samples, err := td.discreteDelaySamples(tau)
			if err != nil {
				return nil, fmt.Errorf("delay[%d][%d]=%g not integer multiple of dt=%g: %w",
					i, j, tau, td.dt, ErrFractionalDelay)
			}
			outRaw.Data[i*outRaw.Stride+j] = samples
		}
	}
	return out, nil
}

func (td timeDomain) convertDelayMatrixToContinuous(delay *mat.Dense) *mat.Dense {
	r, c := delay.Dims()
	out := mat.NewDense(r, c, nil)
	inRaw := delay.RawMatrix()
	outRaw := out.RawMatrix()
	for i := range r {
		for j := range c {
			outRaw.Data[i*outRaw.Stride+j] = td.continuousDelay(inRaw.Data[i*inRaw.Stride+j])
		}
	}
	return out
}
