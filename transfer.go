package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"

	"plantcontrol.org/v1/gonum/blas/blas64"
	gonumLapack "plantcontrol.org/v1/gonum/lapack/gonum"
	"plantcontrol.org/v1/gonum/mat"
)

var impl gonumLapack.Implementation

// TransferFunc is a p×m transfer-function model, as MATLAB tf. Each output
// row i shares the denominator Den[i]; Num[i][j] is the numerator of channel
// (i, j). Coefficients are in descending powers of s (or z).
type TransferFunc struct {
	Num        [][][]float64
	Den        [][]float64
	Delay      [][]float64 // [p][m]; nil = no delay
	Dt         float64
	InputName  []string
	OutputName []string
}

// Copy returns a deep copy of the transfer-function model.
func (tf *TransferFunc) Copy() *TransferFunc {
	if tf == nil {
		return nil
	}
	return &TransferFunc{
		Num:        copyFloatTensor(tf.Num),
		Den:        copyFloatRows(tf.Den),
		Delay:      copyFloatRows(tf.Delay),
		Dt:         tf.Dt,
		InputName:  copyStringSlice(tf.InputName),
		OutputName: copyStringSlice(tf.OutputName),
	}
}

// Dims returns the number of outputs p and inputs m.
func (tf *TransferFunc) Dims() (p, m int) {
	p = len(tf.Den)
	if p > 0 && len(tf.Num) > 0 && len(tf.Num[0]) > 0 {
		m = len(tf.Num[0])
	}
	return
}

func (tf *TransferFunc) validateShape() (p, m int, err error) {
	p, m, err = validateTransferChannelShape(tf)
	if err != nil {
		return 0, 0, err
	}
	if err := newTimeDomain(tf.Dt).validateSampleTime(); err != nil {
		return 0, 0, err
	}
	return p, m, nil
}

func (tf *TransferFunc) validateFiniteCoeffs() error {
	for i, den := range tf.Den {
		if !finiteSlice(den) {
			return fmt.Errorf("denominator %d has non-finite coefficients: %w", i, ErrInvalidArgument)
		}
		for j, num := range tf.Num[i] {
			if !finiteSlice(num) {
				return fmt.Errorf("numerator (%d,%d) has non-finite coefficients: %w", i, j, ErrInvalidArgument)
			}
		}
	}
	return nil
}

// Eval evaluates the frequency response H(s) at the complex point s, as
// MATLAB evalfr(sys, s). Delays contribute exp(-s·tau) (continuous) or
// s^-tau (discrete, tau whole samples). A malformed model returns an error.
func (tf *TransferFunc) Eval(s complex128) ([][]complex128, error) {
	if err := tf.validateEval(); err != nil {
		return nil, fmt.Errorf("TransferFunc.Eval: %w", err)
	}
	return tf.eval(s), nil
}

func (tf *TransferFunc) validateEval() error {
	if _, _, err := tf.validateShape(); err != nil {
		return err
	}
	for i, row := range tf.Delay {
		for j, tau := range row {
			if tau < 0 || math.IsNaN(tau) || math.IsInf(tau, 0) {
				return fmt.Errorf("delay (%d,%d) is %g: %w", i, j, tau, ErrNegativeDelay)
			}
			if tf.Dt > 0 && tau != math.Trunc(tau) {
				return fmt.Errorf("delay (%d,%d) is %g samples: %w", i, j, tau, ErrFractionalDelay)
			}
		}
	}
	return nil
}

func (tf *TransferFunc) eval(s complex128) [][]complex128 {
	p, m := tf.Dims()
	result := make([][]complex128, p)
	for i := range p {
		result[i] = make([]complex128, m)
		dv := Poly(tf.Den[i]).Eval(s)
		for j := range m {
			h := Poly(tf.Num[i][j]).Eval(s) / dv
			if tf.Delay != nil && tf.Delay[i][j] != 0 {
				tau := tf.Delay[i][j]
				if tf.Dt == 0 {
					h *= delayFactor(s, tau)
				} else {
					h *= cmplx.Pow(s, complex(-tau, 0))
				}
			}
			result[i][j] = h
		}
	}
	return result
}

// EvalMulti evaluates Eval at each point of freqs.
func (tf *TransferFunc) EvalMulti(freqs []complex128) ([][][]complex128, error) {
	if err := tf.validateEval(); err != nil {
		return nil, fmt.Errorf("TransferFunc.EvalMulti: %w", err)
	}
	result := make([][][]complex128, len(freqs))
	for k, s := range freqs {
		result[k] = tf.eval(s)
	}
	return result, nil
}

// TransferFuncOpts tolerances are absolute and apply to the balanced,
// I/O-scaled realization (see TransferFunction); zero selects a norm-relative default.
type TransferFuncOpts struct {
	ControllabilityTol float64
	ObservabilityTol   float64
}

// TransferFuncResult is the result of (*System).TransferFunction.
type TransferFuncResult struct {
	TF           *TransferFunc
	MinimalOrder int
	RowDegrees   []int
}

func copyFloatTensor(src [][][]float64) [][][]float64 {
	if src == nil {
		return nil
	}
	dst := make([][][]float64, len(src))
	for i := range src {
		dst[i] = copyFloatRows(src[i])
	}
	return dst
}

// TransferFunction returns the rational transfer matrix with every external
// delay (IODelay, InputDelay, OutputDelay) folded into TransferFunc.Delay.
// Internal (LFT) delays have no TransferFunc form and are rejected.
//
// Like MATLAB tf(ss) it computes the zeros, poles and gain of each channel
// and expands them. Each output row uses only the states it structurally
// sees, less those uncontrollable or unobservable within rounding (or the
// tolerances of opts), so hidden modes do not enter its denominator. The
// polynomial form is ill-conditioned for high order or wide dynamic range:
// evaluate such models with EvalFr/FreqResponse on the state-space form.
//
// A descriptor model is made explicit first. An improper one has a numerator
// of higher degree than its denominator.
//
// The result is compared with the model's response at sampled frequencies,
// and one that does not match to about √ε is returned with an error wrapping
// ErrAccuracyUnverified.
func (sys *System) TransferFunction(opts *TransferFuncOpts) (*TransferFuncResult, error) {
	if err := requireFiniteSystem("TransferFunction", sys); err != nil {
		return nil, err
	}
	rows, poly, err := sys.channelRows(opts)
	if err != nil {
		return nil, fmt.Errorf("TransferFunction: %w", err)
	}
	res, err := sys.expandRows(rows)
	if err != nil {
		return nil, fmt.Errorf("TransferFunction: %w", err)
	}
	addPolynomialPart(res.TF, poly)
	if !tfMatchesResponse(sys, res.TF) {
		err = fmt.Errorf("TransferFunction: response differs from the model's: %w", ErrAccuracyUnverified)
	}
	if total := newDelayTopology(sys).totalExternal(true); total != nil {
		res.TF.Delay = denseToSlice2D(total)
	}
	return res, err
}

// addPolynomialPart adds Σ poly[k-1]·s^k to every channel of tf.
func addPolynomialPart(tf *TransferFunc, poly []*mat.Dense) {
	if len(poly) == 0 {
		return
	}
	for i, den := range tf.Den {
		for j := range tf.Num[i] {
			q := make(Poly, len(poly)+1)
			for k, c := range poly {
				q[len(poly)-1-k] = c.At(i, j)
			}
			start := 0
			for start < len(poly) && q[start] == 0 {
				start++
			}
			if start == len(poly) {
				continue
			}
			num := Poly(tf.Num[i][j]).Add(Poly(den).Mul(q[start:]))
			for len(num) > 1 && num[0] == 0 {
				num = num[1:]
			}
			tf.Num[i][j] = num
		}
	}
}

// illConditionedECond is the 1-norm condition estimate of E from which an LU
// fold E⁻¹A smears the stiff direction over the slow modes.
const illConditionedECond = 1e4

// equilibrateDescriptor returns sys with the rows of (A, B, E, B2) and the
// columns of (A, C, E, C2) scaled by powers of two so E has unit row and
// column maxima, as LAPACK DGEEQU. The scaling is exact barring overflow or
// subnormal underflow and leaves the transfer function unchanged.
func equilibrateDescriptor(sys *System) *System {
	n, m, p := sys.Dims()
	out := sys.Copy()
	e, a := out.E.RawMatrix(), out.A.RawMatrix()
	b, c := out.B.RawMatrix(), out.C.RawMatrix()
	var b2, c2 blas64.General
	nd := 0
	if out.LFT != nil && out.LFT.B2 != nil {
		_, nd = out.LFT.B2.Dims()
		b2, c2 = out.LFT.B2.RawMatrix(), out.LFT.C2.RawMatrix()
	}
	pow2 := func(x float64) int {
		_, k := math.Frexp(x)
		return 1 - k
	}
	for i := range n {
		mx := 0.0
		for j := range n {
			mx = math.Max(mx, math.Abs(e.Data[i*e.Stride+j]))
		}
		k := pow2(mx)
		for j := range n {
			e.Data[i*e.Stride+j] = math.Ldexp(e.Data[i*e.Stride+j], k)
			a.Data[i*a.Stride+j] = math.Ldexp(a.Data[i*a.Stride+j], k)
		}
		for j := range m {
			b.Data[i*b.Stride+j] = math.Ldexp(b.Data[i*b.Stride+j], k)
		}
		for j := range nd {
			b2.Data[i*b2.Stride+j] = math.Ldexp(b2.Data[i*b2.Stride+j], k)
		}
	}
	for j := range n {
		mx := 0.0
		for i := range n {
			mx = math.Max(mx, math.Abs(e.Data[i*e.Stride+j]))
		}
		k := pow2(mx)
		for i := range n {
			e.Data[i*e.Stride+j] = math.Ldexp(e.Data[i*e.Stride+j], k)
			a.Data[i*a.Stride+j] = math.Ldexp(a.Data[i*a.Stride+j], k)
		}
		for i := range p {
			c.Data[i*c.Stride+j] = math.Ldexp(c.Data[i*c.Stride+j], k)
		}
		for i := range nd {
			c2.Data[i*c2.Stride+j] = math.Ldexp(c2.Data[i*c2.Stride+j], k)
		}
	}
	return out
}

// StateSpaceResult is the result of (*TransferFunc).StateSpace.
type StateSpaceResult struct {
	// Sys is the realization; delays and I/O names carry over.
	Sys *System
	// MinimalOrder is the realization order, the sum of the row denominator
	// degrees (not necessarily minimal; use MinimalRealization).
	MinimalOrder int
	// BlockSizes[i] is the denominator degree of output row i, the size of
	// its observable-companion block in Sys.A (0 for static rows).
	BlockSizes []int
}

// StateSpace returns an observable-companion realization with one block per
// output row, as MATLAB ss(tf) (SLICOT TD04AD); like MATLAB it is not
// reduced to minimal order. An improper model gives, as MATLAB ss(tf), a
// descriptor realization with singular E: the companion blocks of the
// proper rows, then per improper row i, with N_i the largest numerator
// degree, an N_i+1 state observable-companion descriptor of the row that
// never forms the polynomial quotient (MinimalOrder counts its states;
// BlockSizes[i] stays the denominator degree). A malformed or empty model returns
// ErrDimensionMismatch, a NaN or Inf coefficient ErrInvalidArgument and a
// zero leading denominator coefficient ErrSingularDenom.
func (tf *TransferFunc) StateSpace() (*StateSpaceResult, error) {
	res, err := tf.stateSpace()
	if err != nil {
		return nil, fmt.Errorf("TransferFunc.StateSpace: %w", err)
	}
	return res, nil
}

func (tf *TransferFunc) stateSpace() (*StateSpaceResult, error) {
	p, m, err := tf.validateShape()
	if err != nil {
		return nil, err
	}
	if p == 0 || m == 0 {
		return nil, fmt.Errorf("model has %d outputs and %d inputs: %w", p, m, ErrDimensionMismatch)
	}
	if err := tf.validateFiniteCoeffs(); err != nil {
		return nil, err
	}
	if !tf.isProper() {
		return tf.improperStateSpace(p, m)
	}

	smlnum := math.SmallestNonzeroFloat64 / eps()
	bignum := 1.0 / smlnum

	degrees := make([]int, p)
	totalN := 0
	for i := range p {
		if math.Abs(tf.Den[i][0]) < smlnum {
			return nil, fmt.Errorf("row %d: %w", i, ErrSingularDenom)
		}
		degrees[i] = len(tf.Den[i]) - 1
		totalN += degrees[i]
	}

	if totalN == 0 {
		D := mat.NewDense(p, m, nil)
		dRaw := D.RawMatrix()
		for i := range p {
			scale := 1.0 / tf.Den[i][0]
			for j := range m {
				dRaw.Data[i*dRaw.Stride+j] = scale * tf.Num[i][j][0]
			}
		}
		sys, err := newDerivedGain(D, tf.Dt)
		if err != nil {
			return nil, err
		}
		if tf.Delay != nil {
			sys.Delay = slice2DToDense(tf.Delay)
		}
		sys.InputName = copyStringSlice(tf.InputName)
		sys.OutputName = copyStringSlice(tf.OutputName)
		return &StateSpaceResult{Sys: sys, MinimalOrder: 0, BlockSizes: degrees}, nil
	}

	A := mat.NewDense(totalN, totalN, nil)
	B := mat.NewDense(totalN, m, nil)
	C := mat.NewDense(p, totalN, nil)
	D := mat.NewDense(p, m, nil)

	aRaw := A.RawMatrix()
	bRaw := B.RawMatrix()
	cRaw := C.RawMatrix()
	dRaw := D.RawMatrix()

	ja := 0
	for i := range p {
		di := degrees[i]
		if di == 0 {
			scale := 1.0 / tf.Den[i][0]
			for j := range m {
				dRaw.Data[i*dRaw.Stride+j] = scale * tf.Num[i][j][0]
			}
			continue
		}

		leading := tf.Den[i][0]

		umax := 0.0
		for j := range m {
			if v := math.Abs(tf.Num[i][j][0]); v > umax {
				umax = v
			}
		}

		if math.Abs(leading) < 1 && umax > math.Abs(leading)*bignum {
			return nil, fmt.Errorf("row %d: %w", i, ErrOverflow)
		}

		if di >= 1 {
			dmx := 0.0
			for k := 1; k <= di; k++ {
				if v := math.Abs(tf.Den[i][k]); v > dmx {
					dmx = v
				}
			}
			if math.Abs(leading) >= 1 {
				if umax > 1 && (dmx/math.Abs(leading)) > (bignum/umax) {
					return nil, fmt.Errorf("row %d: %w", i, ErrOverflow)
				}
			} else {
				if umax > 1 && dmx > (bignum*math.Abs(leading))/umax {
					return nil, fmt.Errorf("row %d: %w", i, ErrOverflow)
				}
			}
		}

		scale := 1.0 / leading

		for k := 0; k < di-1; k++ {
			aRaw.Data[(ja+k+1)*aRaw.Stride+(ja+k)] = 1
		}

		// Pad numerator to di+1 coefficients (left-pad with zeros)
		padNum := make([][]float64, m)
		for j := range m {
			padNum[j] = make([]float64, di+1)
			nj := len(tf.Num[i][j])
			off := di + 1 - nj
			for idx := range nj {
				if off+idx >= 0 {
					padNum[j][off+idx] = tf.Num[i][j][idx]
				}
			}
		}

		for k := range di {
			row := ja + di - 1 - k
			temp := -scale * tf.Den[i][k+1]
			aRaw.Data[row*aRaw.Stride+(ja+di-1)] = temp
			for j := range m {
				bRaw.Data[row*bRaw.Stride+j] = padNum[j][k+1] + temp*padNum[j][0]
			}
		}

		if ja+di < totalN {
			aRaw.Data[(ja+di)*aRaw.Stride+(ja+di-1)] = 0
		}

		for j := range m {
			dRaw.Data[i*dRaw.Stride+j] = scale * padNum[j][0]
		}

		// C row
		cRaw.Data[i*cRaw.Stride+(ja+di-1)] = scale

		ja += di
	}

	sys, err := newNoCopy(A, B, C, D, tf.Dt)
	if err != nil {
		return nil, err
	}

	if tf.Delay != nil {
		sys.Delay = slice2DToDense(tf.Delay)
	}

	sys.InputName = copyStringSlice(tf.InputName)
	sys.OutputName = copyStringSlice(tf.OutputName)
	return &StateSpaceResult{
		Sys:          sys,
		MinimalOrder: totalN,
		BlockSizes:   degrees,
	}, nil
}

// improperStateSpace realizes proper rows with stateSpace and each
// improper row i, with N = max_j deg num_ij > deg den_i, as an N+1 state
// observable-companion descriptor of den_i(s)·y_i = Σ_j num_ij(s)·u_j over
// the coefficients padded to degree N, with states x_1..x_N, y_i:
// s·x_k = x_{k+1} − a_k·y_i + Σ_j b_jk·u_j and 0 = x_1 + Σ_j b_j0·u_j.
// Never forming the polynomial quotient keeps the entries at coefficient
// scale, so a small leading denominator coefficient cannot make the
// quotient and remainder parts cancel.
func (tf *TransferFunc) improperStateSpace(p, m int) (*StateSpaceResult, error) {
	smlnum := math.SmallestNonzeroFloat64 / eps()
	rem := &TransferFunc{Num: make([][][]float64, p), Den: make([][]float64, p), Dt: tf.Dt,
		Delay: tf.Delay, InputName: tf.InputName, OutputName: tf.OutputName}
	order := make([]int, p)
	nPoly := 0
	for i := range p {
		den := tf.Den[i]
		if math.Abs(den[0]) < smlnum {
			return nil, fmt.Errorf("row %d: %w", i, ErrSingularDenom)
		}
		d := len(den) - 1
		trimmed := make([][]float64, m)
		for j := range m {
			trimmed[j] = trimLeadingFloatZeros(tf.Num[i][j])
			order[i] = max(order[i], len(trimmed[j])-1)
		}
		if order[i] <= d {
			order[i] = 0
			rem.Num[i], rem.Den[i] = trimmed, den
			continue
		}
		order[i]++
		nPoly += order[i]
		rem.Num[i], rem.Den[i] = make([][]float64, m), []float64{1}
		for j := range m {
			rem.Num[i][j] = []float64{0}
		}
	}
	res, err := rem.stateSpace()
	if err != nil || nPoly == 0 {
		return res, err
	}
	base := res.Sys
	n0, _, _ := base.Dims()
	n := n0 + nPoly
	A := mat.NewDense(n, n, nil)
	E := mat.NewDense(n, n, nil)
	B := mat.NewDense(n, m, nil)
	C := mat.NewDense(p, n, nil)
	D := mat.DenseCopyOf(base.D)
	aRaw, eRaw, bRaw, cRaw := A.RawMatrix(), E.RawMatrix(), B.RawMatrix(), C.RawMatrix()
	if n0 > 0 {
		a0, b0, c0 := base.A.RawMatrix(), base.B.RawMatrix(), base.C.RawMatrix()
		for r := range n0 {
			copy(aRaw.Data[r*aRaw.Stride:r*aRaw.Stride+n0], a0.Data[r*a0.Stride:r*a0.Stride+n0])
			copy(bRaw.Data[r*bRaw.Stride:r*bRaw.Stride+m], b0.Data[r*b0.Stride:r*b0.Stride+m])
			eRaw.Data[r*eRaw.Stride+r] = 1
		}
		for r := range p {
			copy(cRaw.Data[r*cRaw.Stride:r*cRaw.Stride+n0], c0.Data[r*c0.Stride:r*c0.Stride+n0])
		}
	}
	off := n0
	for i := range p {
		if order[i] == 0 {
			continue
		}
		N := order[i] - 1
		y := off + N
		den := tf.Den[i]
		padD := N - (len(den) - 1)
		for k := 1; k <= N; k++ {
			r := off + k - 1
			eRaw.Data[r*eRaw.Stride+r] = 1
			if k < N {
				aRaw.Data[r*aRaw.Stride+r+1] = 1
			}
			if l := k - padD; l >= 0 {
				aRaw.Data[r*aRaw.Stride+y] = -den[l]
			}
		}
		aRaw.Data[y*aRaw.Stride+off] = 1
		for j := range m {
			num := trimLeadingFloatZeros(tf.Num[i][j])
			padN := N - (len(num) - 1)
			for l, c := range num {
				k := l + padN
				r := y
				if k > 0 {
					r = off + k - 1
				}
				bRaw.Data[r*bRaw.Stride+j] = c
			}
		}
		cRaw.Data[i*cRaw.Stride+y] = 1
		off += order[i]
	}
	sys, err := newDescriptorOwned(A, B, C, D, E, tf.Dt)
	if err != nil {
		return nil, err
	}
	if tf.Delay != nil {
		sys.Delay = slice2DToDense(tf.Delay)
	}
	sys.InputName = copyStringSlice(tf.InputName)
	sys.OutputName = copyStringSlice(tf.OutputName)
	blocks := res.BlockSizes
	for i := range p {
		if order[i] > 0 {
			blocks[i] = len(tf.Den[i]) - 1
		}
	}
	return &StateSpaceResult{Sys: sys, MinimalOrder: n, BlockSizes: blocks}, nil
}

// IsProper reports whether the delay-free part of sys, including internal
// delay channels, is proper, as MATLAB isproper. Explicit models always are;
// a descriptor model is proper iff its infinite eigenvalues are all
// nondynamic. A full-rank E in the balanced coordinates of Poles with n
// certified finite poles is proper, even when the stored E fails the rank
// test. A conflicting certified polynomial part on the stored pencil
// gives true with ErrAccuracyUnverified. For singular E the decision
// uses the Weierstrass reduction of Step and TransferFunction;
// s^k coefficients at rounding level
// count as zero. A singular pencil (A, E), for which properness is
// undefined, returns ErrDescriptorSingular, and a numerical failure deciding
// it returns an error rather than false. When TransferFunction would return
// the reduction with ErrAccuracyUnverified, IsProper returns its decision
// with that error as well. See
// https://www.mathworks.com/help/control/ref/dynamicsystem.isproper.html.
func (sys *System) IsProper() (bool, error) {
	if err := requireFiniteSystem("IsProper", sys); err != nil {
		return false, err
	}
	ok, err := sys.isProper()
	if err != nil {
		if errors.Is(err, ErrAccuracyUnverified) {
			return ok, fmt.Errorf("IsProper: %w", err)
		}
		return false, fmt.Errorf("IsProper: %w", err)
	}
	return ok, nil
}

func (sys *System) isProper() (bool, error) {
	if !sys.IsDescriptor() {
		return true, nil
	}
	var lu mat.LU
	lu.Factorize(sys.E)
	if !eRankDeficient(sys.E, &lu) {
		return true, nil
	}
	if sys.recoveredPencil() != nil {
		return true, nil
	}
	n, m, p := sys.Dims()
	N := sys.internalDelayCount()
	if m+N == 0 || p+N == 0 {
		return true, nil
	}
	if _, ok := regularDescriptorShift(sys.A, sys.E, n); !ok {
		return false, fmt.Errorf("pencil (A, E) is singular: %w", ErrDescriptorSingular)
	}
	return sys.isProperFloat(N)
}

// isProperFloat is isProper's decision on the float path, the Weierstrass
// reduction, for a regular singular-E descriptor with N internal delays.
func (sys *System) isProperFloat(N int) (bool, error) {
	if _, err := sys.weierstrassReduce(); err != nil {
		if errors.Is(err, ErrImproperModel) {
			if N == 0 && !sys.reductionPartsVerified() {
				return false, fmt.Errorf("descriptor reduction: %w", ErrAccuracyUnverified)
			}
			return false, nil
		}
		return false, err
	}
	if N == 0 && !sys.reductionPartsVerified() {
		return true, fmt.Errorf("descriptor reduction: %w", ErrAccuracyUnverified)
	}
	return true, nil
}

// reductionPartsVerified reports whether the Weierstrass reduction of sys
// stands and passes reductionVerified; false when it fails.
func (sys *System) reductionPartsVerified() bool {
	out, poly, err := sys.weierstrassReduceParts()
	return err == nil && sys.reductionVerified(out, poly)
}

// reductionVerified reports whether the response of the Weierstrass
// reduction (out, poly) of the singular-E descriptor sys (no internal
// delays) matches that of sys (formMatchesResponse): the verdict IsProper
// and Step share.
func (sys *System) reductionVerified(out *System, poly []*mat.Dense) bool {
	poles, err := out.Poles()
	if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		return false
	}
	e := newFrequencyEvaluator(ioDelayFreeCore(out))
	return formMatchesResponse(sys, func(s complex128) [][]complex128 {
		g, err := e.eval(s)
		if err != nil {
			return nil
		}
		sk := complex(1, 0)
		for _, c := range poly {
			sk *= s
			for i := range g {
				for j := range g[i] {
					g[i][j] += sk * complex(c.At(i, j), 0)
				}
			}
		}
		return g
	}, poles, poles)
}

// reductionUnverified reports whether sys is a proper singular-E
// descriptor (no internal delays) whose Weierstrass reduction stands but
// is not verified (reductionVerified): Step returns its response with
// ErrAccuracyUnverified.
func (sys *System) reductionUnverified() bool {
	if !sys.IsDescriptor() || sys.internalDelayCount() > 0 {
		return false
	}
	var lu mat.LU
	lu.Factorize(sys.E)
	if !eRankDeficient(sys.E, &lu) {
		return false
	}
	out, poly, err := sys.weierstrassReduceParts()
	return err == nil && poly == nil && !sys.reductionVerified(out, nil)
}

func regularDescriptorShift(A, E *mat.Dense, n int) (*mat.LU, bool) {
	var best *mat.LU
	bestCond := math.Inf(1)
	for _, sigma := range []float64{0, 1, -1, 0.618, -2.414, 3.7} {
		F := mat.NewDense(n, n, nil)
		F.Scale(-sigma, E)
		F.Add(A, F)
		lu := new(mat.LU)
		lu.Factorize(F)
		if c := lu.Cond(); c < bestCond {
			best, bestCond = lu, c
		}
	}
	if best == nil || nearSingularCondition(bestCond) {
		return nil, false
	}
	return best, true
}

// IsProper reports whether every channel's numerator degree is at most its
// row denominator degree, as MATLAB isproper. A malformed model returns an
// error.
func (tf *TransferFunc) IsProper() (bool, error) {
	if _, _, err := tf.validateShape(); err != nil {
		return false, fmt.Errorf("TransferFunc.IsProper: %w", err)
	}
	return tf.isProper(), nil
}

func (tf *TransferFunc) isProper() bool {
	p, m := tf.Dims()
	for i := range p {
		denDeg := len(tf.Den[i]) - 1
		for j := range m {
			numDeg := len(tf.Num[i][j]) - 1
			if numDeg > denDeg {
				return false
			}
		}
	}
	return true
}
