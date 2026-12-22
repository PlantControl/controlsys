package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"slices"
	"sort"
)

// ZPK is a p×m zero-pole-gain model, as MATLAB zpk: channel (i, j) is
// Gain[i][j]·Π(s-Zeros[i][j])/Π(s-Poles[i][j]).
type ZPK struct {
	Zeros      [][][]complex128
	Poles      [][][]complex128
	Gain       [][]float64
	Dt         float64
	InputName  []string
	OutputName []string
}

// Copy returns a deep copy of the zero-pole-gain model.
func (z *ZPK) Copy() *ZPK {
	if z == nil {
		return nil
	}
	return &ZPK{
		Zeros:      copyComplexTensor(z.Zeros),
		Poles:      copyComplexTensor(z.Poles),
		Gain:       copyFloatRows(z.Gain),
		Dt:         z.Dt,
		InputName:  copyStringSlice(z.InputName),
		OutputName: copyStringSlice(z.OutputName),
	}
}

// NewZPK returns the SISO model gain·Π(s-zeros)/Π(s-poles), as MATLAB
// zpk(z, p, k, Ts). Complex zeros and poles must come in conjugate pairs.
func NewZPK(zeros, poles []complex128, gain, dt float64) (*ZPK, error) {
	if err := newTimeDomain(dt).validateSampleTime(); err != nil {
		return nil, fmt.Errorf("NewZPK: %w", err)
	}
	if err := validatePoles(zeros); err != nil {
		return nil, fmt.Errorf("NewZPK: zeros: %w", err)
	}
	if err := validatePoles(poles); err != nil {
		return nil, fmt.Errorf("NewZPK: poles: %w", err)
	}
	return &ZPK{
		Zeros: [][][]complex128{{copyComplex(zeros)}},
		Poles: [][][]complex128{{copyComplex(poles)}},
		Gain:  [][]float64{{gain}},
		Dt:    dt,
	}, nil
}

// NewZPKMIMO returns the p×m model with channel (i, j) given by zeros[i][j],
// poles[i][j] and gain[i][j], as MATLAB zpk(Z, P, K, Ts) with cell arrays.
func NewZPKMIMO(zeros, poles [][][]complex128, gain [][]float64, dt float64) (*ZPK, error) {
	if err := newTimeDomain(dt).validateSampleTime(); err != nil {
		return nil, fmt.Errorf("NewZPKMIMO: %w", err)
	}
	p := len(gain)
	if p == 0 {
		return nil, fmt.Errorf("NewZPKMIMO: gain has no rows: %w", ErrDimensionMismatch)
	}
	m := len(gain[0])
	if m == 0 {
		return nil, fmt.Errorf("NewZPKMIMO: gain has no columns: %w", ErrDimensionMismatch)
	}
	if len(zeros) != p || len(poles) != p {
		return nil, fmt.Errorf("NewZPKMIMO: zeros has %d rows and poles %d, want %d: %w", len(zeros), len(poles), p, ErrDimensionMismatch)
	}
	for i := range p {
		if len(gain[i]) != m || len(zeros[i]) != m || len(poles[i]) != m {
			return nil, fmt.Errorf("NewZPKMIMO: row %d has %d gains, %d zero sets and %d pole sets, want %d: %w", i, len(gain[i]), len(zeros[i]), len(poles[i]), m, ErrDimensionMismatch)
		}
	}

	zCopy := make([][][]complex128, p)
	pCopy := make([][][]complex128, p)
	gCopy := make([][]float64, p)
	for i := range p {
		zCopy[i] = make([][]complex128, m)
		pCopy[i] = make([][]complex128, m)
		gCopy[i] = make([]float64, m)
		copy(gCopy[i], gain[i])
		for j := range m {
			if err := validatePoles(zeros[i][j]); err != nil {
				return nil, fmt.Errorf("NewZPKMIMO: zeros (%d,%d): %w", i, j, err)
			}
			if err := validatePoles(poles[i][j]); err != nil {
				return nil, fmt.Errorf("NewZPKMIMO: poles (%d,%d): %w", i, j, err)
			}
			zCopy[i][j] = copyComplex(zeros[i][j])
			pCopy[i][j] = copyComplex(poles[i][j])
		}
	}
	return &ZPK{Zeros: zCopy, Poles: pCopy, Gain: gCopy, Dt: dt}, nil
}

// Dims returns the number of outputs p and inputs m.
func (z *ZPK) Dims() (p, m int) {
	p = len(z.Gain)
	if p > 0 {
		m = len(z.Gain[0])
	}
	return
}

func (z *ZPK) validateShape() (p, m int, err error) {
	p, m, err = validateZPKChannelShape(z)
	if err != nil {
		return 0, 0, err
	}
	if err := newTimeDomain(z.Dt).validateSampleTime(); err != nil {
		return 0, 0, err
	}
	return p, m, nil
}

// IsContinuous reports whether z is a continuous-time model (Dt = 0).
func (z *ZPK) IsContinuous() bool { return z.Dt == 0 }

// IsDiscrete reports whether z is a discrete-time model (Dt > 0).
func (z *ZPK) IsDiscrete() bool { return z.Dt > 0 }

// Eval evaluates the frequency response H(s) at the complex point s, as
// MATLAB evalfr(sys, s). A malformed model returns an error.
func (z *ZPK) Eval(s complex128) ([][]complex128, error) {
	p, m, err := z.validateShape()
	if err != nil {
		return nil, fmt.Errorf("ZPK.Eval: %w", err)
	}
	result := make([][]complex128, p)
	for i := range p {
		result[i] = make([]complex128, m)
		for j := range m {
			result[i][j] = zpkEvalChannel(s, z.Zeros[i][j], z.Poles[i][j], z.Gain[i][j])
		}
	}
	return result, nil
}

func zpkEvalChannel(s complex128, zeros, poles []complex128, gain float64) complex128 {
	return newRationalChannel(zeros, poles, gain).eval(s)
}

// FreqResponse evaluates the frequency response at the real frequencies
// omega (rad/s), as MATLAB freqresp. A discrete z = e^{jωDt} is taken
// exactly on the unit circle, as in System.FreqResponse. An empty or
// non-finite omega returns ErrInvalidArgument.
func (z *ZPK) FreqResponse(omega []float64) (*FreqResponseMatrix, error) {
	p, m, err := z.validateShape()
	if err != nil {
		return nil, fmt.Errorf("ZPK.FreqResponse: %w", err)
	}
	if len(omega) == 0 {
		return nil, fmt.Errorf("ZPK.FreqResponse: omega is empty: %w", ErrInvalidArgument)
	}
	if err := requireFinite("ZPK.FreqResponse", "omega", omega...); err != nil {
		return nil, err
	}
	data := make([]complex128, len(omega)*p*m)
	if z.IsContinuous() {
		for k, w := range omega {
			s := complex(0, w)
			off := k * p * m
			for i := range p {
				for j := range m {
					data[off+i*m+j] = zpkEvalChannel(s, z.Zeros[i][j], z.Poles[i][j], z.Gain[i][j])
				}
			}
		}
		return newFreqResponseMatrix(data, omega, p, m, z.InputName, z.OutputName), nil
	}
	td := newTimeDomain(z.Dt)
	for k, w := range omega {
		pt := td.frequencyPoint(w)
		off := k * p * m
		for i := range p {
			for j := range m {
				data[off+i*m+j] = newRationalChannel(z.Zeros[i][j], z.Poles[i][j], z.Gain[i][j]).evalAt(pt)
			}
		}
	}
	return newFreqResponseMatrix(data, omega, p, m, z.InputName, z.OutputName), nil
}

// TransferFunction converts z to transfer-function form, as MATLAB tf(zpk).
func (z *ZPK) TransferFunction() (*TransferFunc, error) {
	tf, err := z.transferFunction()
	if err != nil {
		return nil, fmt.Errorf("ZPK.TransferFunction: %w", err)
	}
	return tf, nil
}

func (z *ZPK) transferFunction() (*TransferFunc, error) {
	p, m, err := z.validateShape()
	if err != nil {
		return nil, err
	}
	tf := &TransferFunc{
		Num: make([][][]float64, p),
		Den: make([][]float64, p),
		Dt:  z.Dt,
	}

	for i := range p {
		commonPoles := commonDenomPoles(z.Poles[i])
		tf.Den[i] = []float64(polyFromComplexRoots(sortConjugatePairs(commonPoles)))
		tf.Num[i] = make([][]float64, m)
		for j := range m {
			ch := newRationalChannel(z.Zeros[i][j], z.Poles[i][j], z.Gain[i][j])
			tf.Num[i][j] = ch.numeratorForCommonPoles(commonPoles)
		}
	}
	tf.InputName = copyStringSlice(z.InputName)
	tf.OutputName = copyStringSlice(z.OutputName)
	return tf, nil
}

// ZPK converts tf to zero-pole-gain form, as MATLAB zpk(tf). Delays cannot
// be represented and return ErrDelayNotRepresentable.
func (tf *TransferFunc) ZPK() (*ZPK, error) {
	p, m, err := tf.validateShape()
	if err != nil {
		return nil, fmt.Errorf("TransferFunc.ZPK: %w", err)
	}
	if tf.HasDelay() {
		return nil, fmt.Errorf("TransferFunc.ZPK: %w", ErrDelayNotRepresentable)
	}
	z := &ZPK{
		Zeros: make([][][]complex128, p),
		Poles: make([][][]complex128, p),
		Gain:  make([][]float64, p),
		Dt:    tf.Dt,
	}

	for i := range p {
		z.Zeros[i] = make([][]complex128, m)
		z.Poles[i] = make([][]complex128, m)
		z.Gain[i] = make([]float64, m)
		for j := range m {
			ch, err := rationalChannelFromPolynomials(tf.Num[i][j], tf.Den[i])
			if err != nil {
				return nil, fmt.Errorf("TransferFunc.ZPK: channel (%d,%d): %w", i, j, err)
			}
			z.Zeros[i][j] = ch.zeros
			z.Poles[i][j] = copyComplex(ch.poles)
			z.Gain[i][j] = ch.gain
		}
	}
	z.InputName = copyStringSlice(tf.InputName)
	z.OutputName = copyStringSlice(tf.OutputName)
	return z, nil
}

// ZPKModel returns the zero-pole-gain form of sys, as MATLAB zpk(ss). The
// orders are those of TransferFunction. For an explicit, delay-free model
// each output row takes the first of its candidates (zpkModelRows) that
// verifies against the stored model's response: the poles eig(A) and
// invariant zeros of the row's structurally minimal part, reduced or with
// certified pole-zero cancellations, the transfer-function zeros with
// eig(A), or the roots of the transfer-function polynomials. If these
// fail on an unreduced row, it also tries the pencil poles and gains
// with zeros computed from the exact channel determinants.
//
// A nil error certifies, for every output row i of such a model, within
// the limits of the sampled check (zpkRowCheck), at every axis point s
// outside the windows of the poles the row shares with the model
// (zpkSharedPoleWindows),
//
//	|G_ij(s) − Z_ij(s)| ≤ tol·max(max_j |G_ij(s)|, max_j |Z_ij(s)|, Σ_l |C_il||X_lj(s)| + |D_ij|), tol = √ε,
//
// G and X = (sI−A)⁻¹B exact for the stored data and Z the returned roots
// and gains evaluated exactly. The terms exceed |G_ij| only where the
// response cancels, as at a transmission zero, below which no roots
// computed in floating point place the zero; a row whose response lies
// below its terms at every axis point is not determined by its data in
// floating point, and any Z within tol of those terms certifies it, as
// TransferFunction's rank floor already resolves it. The row is verified
// where the data determine the terms: at points where the first-order
// bound on the computed terms reaches the terms themselves, as beside a
// tight cluster of poles, a point verifies only against the larger
// response, and otherwise neither verifies nor refutes. The check uses
// points beside every pole and zero of Z and every eigenvalue of the row's
// structurally minimal part, the static point (and z = −1 for a discrete
// model), each verified or conceded, and a geometric fill, with
// n_r + d_i + 1 verified points (n_r the order of that part, d_i the row
// degree), counted on each side of a resolved spectral gap; agreement there
// fixes a rational difference of that degree in exact arithmetic but does
// not bound it between the points. No location accuracy of individual
// roots is certified: a k-fold root is determined only to ε^{1/k} and a
// pole in a shared window only to its rounding bound. A row no candidate
// verifies is returned with the roots tried first, the pencil roots (poles
// eig(A), zeros of the system pencil, as MATLAB zpk(ss)) where they fit the
// response as well as the polynomial roots, else the polynomial roots,
// and an error wrapping ErrAccuracyUnverified.
//
// The transfer function is taken from TransferFunction without its
// explicit and E⁻¹-fold certificate, which this form's own replaces: an
// unverified explicit or fold TransferFunction does not by itself make
// the form unverified.
//
// A delay-free descriptor model (no LFT) keeps the transfer-function
// roots, verified against the pencil sE − A by TransferFunction's
// descriptor certificate with Z in place of the coefficients
// (descriptorZPKVerified): a nil error certifies |G − Z| ≤ tol·max(scale,
// T), U = (sE − A)⁻¹B in the terms, at n + nf + polyDeg + 1 axis points
// where GEPP on sE − A determines the response (n the order, nf the
// largest row denominator degree, polyDeg the polynomial degree), and that
// no judged point outside the windows of the roots puts |G − Z| beyond
// tol·max(scale, T) + δ_data, δ_data the change of G when every stored
// entry moves by ε relative, as TransferFunction's own certificate; as
// there, only the in-band response is certified, at the points judged and
// nowhere between them. A form that does not verify is returned with an
// error wrapping ErrAccuracyUnverified. Delayed and LFT models keep the transfer-function
// roots with no such certificate.
//
// Where TransferFunction's own route is unverified (a descriptor reduction
// or split it does not certify), the form built from its value is returned
// with an error wrapping ErrAccuracyUnverified, whatever the checks above
// find. So is a form with a nonzero subnormal gain: a gain that underflowed
// is not a valid value. An error with no value is returned only where no
// form exists.
//
// An explicit, delay-free model with finite data is converted in its I/O
// normal form: all of B scaled by one power of two, each row of C by one,
// D to match, so the largest |entry| of B and of each row of C is in
// [1, 2). Everything above runs on that form, and each gain is mapped back
// by its row's powers of two; a mapped gain that is not exact is returned
// with an error wrapping ErrAccuracyUnverified. Two models that differ by
// such exact scalings thus return the same zeros and poles, the gains
// scaled exactly, and the same verdict, where that verdict is nil. Where
// the scaling is not exact, the normal form gives no value, or a mapped
// gain overflows, the stored model is converted as given. opts apply to
// the model converted: the normal form, or the stored model.
//
// Where the normal form's own form is unverified, TransferFunction's
// order can depend on the I/O scaling, so the stored model is converted
// too: when its row degrees are at least the normal form's in every row
// and greater in one, its form is returned instead, with an error wrapping
// ErrAccuracyUnverified (R2.7; states controllable in some exact scaling
// are kept). An unverified form may therefore differ between scalings.
func (sys *System) ZPKModel(opts *TransferFuncOpts) (*ZPKResult, error) {
	if n, _, _ := sys.Dims(); n > 0 && !sys.IsDescriptor() && !sys.HasDelay() && sys.LFT == nil && requireFiniteSystem("ZPKModel", sys) == nil {
		if nf, eb, ec, ok := ioNormalized(sys); ok && nf != sys {
			if res, own, err := zpkModelMapped(nf, opts, eb, ec); res != nil {
				if own {
					if st, serr := sys.zpkModelMoreStates(opts, res.RowDegrees); st != nil {
						return st, serr
					}
				}
				res.ZPK.InputName = copyStringSlice(sys.InputName)
				res.ZPK.OutputName = copyStringSlice(sys.OutputName)
				return res, err
			}
		}
	}
	return sys.zpkModel(opts)
}

// zpkModelMapped runs ZPKModel on nf, the I/O normal form of a model
// (ioNormalized), and maps the gains back by 2^(eb+ec[i]). It returns no
// value where nf gives none or a mapped gain is not finite; the stored
// model decides then. own reports that nf's own form is unverified, not
// only a mapped gain.
func zpkModelMapped(nf *System, opts *TransferFuncOpts, eb int, ec []int) (res *ZPKResult, own bool, err error) {
	res, err = nf.zpkModel(opts)
	if res == nil {
		return nil, false, nil
	}
	own = err != nil
	for i, row := range res.ZPK.Gain {
		for j, k := range row {
			x := math.Ldexp(k, eb+ec[i])
			if math.IsInf(x, 0) {
				return nil, false, nil
			}
			if err == nil && (!exactLdexp(k, eb+ec[i]) || (x != 0 && math.Abs(x) < 0x1p-1022)) {
				err = fmt.Errorf("ZPKModel: output %d, input %d: gain %g underflows to %g: %w", i, j, k, x, ErrAccuracyUnverified)
			}
			row[j] = x
		}
	}
	return res, own, err
}

// zpkModelMoreStates is the stored model's form where its transfer
// function's row degrees are at least deg in every row and greater in
// one, returned with an error wrapping ErrAccuracyUnverified (R2.7); nil
// otherwise.
func (sys *System) zpkModelMoreStates(opts *TransferFuncOpts, deg []int) (*ZPKResult, error) {
	tfResult, tfErr := sys.transferFunction(opts, false)
	if tfResult == nil || len(tfResult.RowDegrees) != len(deg) {
		return nil, nil
	}
	more := false
	for i, d := range tfResult.RowDegrees {
		if d < deg[i] {
			return nil, nil
		}
		more = more || d > deg[i]
	}
	if !more {
		return nil, nil
	}
	res, err := sys.zpkModelFrom(tfResult, tfErr)
	if res == nil {
		return nil, nil
	}
	if err == nil {
		err = fmt.Errorf("ZPKModel: I/O normal form not verified; the stored model's conversion keeps more states: %w", ErrAccuracyUnverified)
	}
	return res, err
}

func (sys *System) zpkModel(opts *TransferFuncOpts) (*ZPKResult, error) {
	tfResult, tfErr := sys.transferFunction(opts, false)
	return sys.zpkModelFrom(tfResult, tfErr)
}

func (sys *System) zpkModelFrom(tfResult *TransferFuncResult, tfErr error) (*ZPKResult, error) {
	if tfErr != nil && (tfResult == nil || !errors.Is(tfErr, ErrAccuracyUnverified)) {
		return nil, fmt.Errorf("ZPKModel: %w", tfErr)
	}
	zpk, err := tfResult.TF.ZPK()
	if err != nil {
		return nil, fmt.Errorf("ZPKModel: %w", err)
	}
	bad := sys.zpkModelRows(zpk, tfResult.RowDegrees)
	descBad := tfErr == nil && sys.IsDescriptor() && !sys.HasDelay() && sys.LFT == nil && !descriptorZPKVerified(sys, tfResult.TF, zpk)
	zpk.InputName = copyStringSlice(sys.InputName)
	zpk.OutputName = copyStringSlice(sys.OutputName)
	res := &ZPKResult{
		ZPK:          zpk,
		MinimalOrder: tfResult.MinimalOrder,
		RowDegrees:   tfResult.RowDegrees,
	}
	if bad >= 0 {
		return res, fmt.Errorf("ZPKModel: output %d: zero-pole-gain form not verified against the model's response: %w", bad, ErrAccuracyUnverified)
	}
	if descBad {
		return res, fmt.Errorf("ZPKModel: zero-pole-gain form not verified against the descriptor pencil's response: %w", ErrAccuracyUnverified)
	}
	for i, row := range zpk.Gain {
		for j, k := range row {
			if k != 0 && math.Abs(k) < 0x1p-1022 {
				return res, fmt.Errorf("ZPKModel: output %d, input %d: gain %g is subnormal: %w", i, j, k, ErrAccuracyUnverified)
			}
		}
	}
	if tfErr != nil {
		return res, fmt.Errorf("ZPKModel: %w", tfErr)
	}
	return res, nil
}

// ZPKResult is the result of (*System).ZPKModel.
type ZPKResult struct {
	ZPK          *ZPK
	MinimalOrder int
	RowDegrees   []int
}

// StateSpace realizes z via its transfer function, as MATLAB ss(zpk); see
// (*TransferFunc).StateSpace.
func (z *ZPK) StateSpace() (*StateSpaceResult, error) {
	tf, err := z.transferFunction()
	if err != nil {
		return nil, fmt.Errorf("ZPK.StateSpace: %w", err)
	}
	res, err := tf.stateSpace()
	if err != nil {
		return nil, fmt.Errorf("ZPK.StateSpace: %w", err)
	}
	return res, nil
}

func copyComplex(src []complex128) []complex128 {
	if src == nil {
		return nil
	}
	dst := make([]complex128, len(src))
	copy(dst, src)
	return dst
}

func copyComplexTensor(src [][][]complex128) [][][]complex128 {
	if src == nil {
		return nil
	}
	dst := make([][][]complex128, len(src))
	for i := range src {
		dst[i] = make([][]complex128, len(src[i]))
		for j := range src[i] {
			dst[i][j] = copyComplex(src[i][j])
		}
	}
	return dst
}

func sortConjugatePairs(roots []complex128) []complex128 {
	n := len(roots)
	if n == 0 {
		return nil
	}

	result := make([]complex128, 0, n)
	cmplx_ := make([]complex128, 0, n)
	for _, r := range roots {
		if imag(r) == 0 {
			result = append(result, r)
		} else {
			cmplx_ = append(cmplx_, r)
		}
	}

	sort.Slice(result, func(i, j int) bool { return real(result[i]) < real(result[j]) })

	machTol := 100 * eps()
	used := make([]bool, len(cmplx_))
	for i, r := range cmplx_ {
		if used[i] {
			continue
		}
		partner := cmplx.Conj(r)
		if imag(r) < 0 {
			r = partner
		}
		conjR := cmplx.Conj(r)
		tol := machTol * (1 + cmplx.Abs(r))
		matched := false
		for k := i + 1; k < len(cmplx_); k++ {
			if !used[k] && cmplx.Abs(cmplx_[k]-partner) < tol {
				used[i] = true
				used[k] = true
				matched = true
				result = append(result, r, conjR)
				break
			}
		}
		if !matched {
			used[i] = true
			result = append(result, r, conjR)
		}
	}
	return result
}

// commonDenomPoles merges the channel pole sets of one row, treating poles
// within 100·eps·(1+|p|) as equal. Real poles match only real poles and a
// complex pair matches only a complex pair, so the result stays conjugate-closed.
func commonDenomPoles(channelPoles [][]complex128) []complex128 {
	if len(channelPoles) == 0 {
		return nil
	}
	if len(channelPoles) == 1 {
		return copyComplex(channelPoles[0])
	}

	result := copyComplex(channelPoles[0])
	for j := 1; j < len(channelPoles); j++ {
		avail := copyComplex(result)
		for _, p := range channelPoles[j] {
			if imag(p) < 0 {
				continue
			}
			var found bool
			avail, found = removeMatchingPole(avail, p)
			if !found {
				result = append(result, p)
				if imag(p) > 0 {
					result = append(result, cmplx.Conj(p))
				}
			}
		}
	}
	return result
}

func poleSetDifference(all, subset []complex128) []complex128 {
	remaining := copyComplex(all)
	for _, p := range subset {
		if imag(p) >= 0 {
			remaining, _ = removeMatchingPole(remaining, p)
		}
	}
	return remaining
}

// removeMatchingPole removes from set the first pole of p's kind (real or
// upper half-plane) within 100·eps·(1+|p|) of p, with its nearest lower
// half-plane partner within the same tolerance of conj(q).
func removeMatchingPole(set []complex128, p complex128) ([]complex128, bool) {
	tol := 100 * eps() * (1 + cmplx.Abs(p))
	for k, q := range set {
		if (imag(q) > 0) != (imag(p) > 0) || imag(q) < 0 || cmplx.Abs(q-p) >= tol {
			continue
		}
		set = slices.Delete(set, k, k+1)
		if imag(q) > 0 {
			cq := cmplx.Conj(q)
			qtol := 100 * eps() * (1 + cmplx.Abs(q))
			best, bestD := -1, qtol
			for c, r := range set {
				if imag(r) >= 0 {
					continue
				}
				if d := cmplx.Abs(r - cq); d < bestD {
					best, bestD = c, d
					if d == 0 {
						break
					}
				}
			}
			if best >= 0 {
				set = slices.Delete(set, best, best+1)
			}
		}
		return set, true
	}
	return set, false
}
