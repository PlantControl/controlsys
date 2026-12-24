package controlsys

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"math/cmplx"

	"plantcontrol.org/v1/gonum/mat"
)

// FreqResponseMatrix holds a sampled frequency response: Data is row-major
// per frequency, Data[k*P*M + i*M + j] being the response from input j to
// output i at Omega[k]; NFreq == len(Omega).
type FreqResponseMatrix struct {
	Data       []complex128
	Omega      []float64
	NFreq      int
	P, M       int
	InputName  []string
	OutputName []string
}

// At returns the response from input to output at Omega[freq]. It panics if
// any index is out of range.
func (f *FreqResponseMatrix) At(freq, output, input int) complex128 {
	checkResponseIndex("FreqResponseMatrix.At", freq, output, input, f.NFreq, f.P, f.M)
	return newSampledComplexResponse(f.Data, f.Omega, f.P, f.M).at(freq, output, input)
}

func newFreqResponseMatrix(data []complex128, omega []float64, p, m int, inputName, outputName []string) *FreqResponseMatrix {
	return &FreqResponseMatrix{
		Data:       data,
		Omega:      omega,
		NFreq:      len(omega),
		P:          p,
		M:          m,
		InputName:  copyStringSlice(inputName),
		OutputName: copyStringSlice(outputName),
	}
}

func newFreqResponseMatrixOwned(data []complex128, omega []float64, p, m int, inputName, outputName []string) *FreqResponseMatrix {
	return newFreqResponseMatrix(data, copyFloatSlice(omega), p, m, inputName, outputName)
}

// BodeResult holds the magnitude (dB) and unwrapped phase (degrees) of a
// frequency response at Omega.
type BodeResult struct {
	Omega      []float64
	magDB      []float64
	phase      []float64
	p, m       int
	InputName  []string
	OutputName []string
}

// MagDBAt returns the magnitude in dB from input to output at Omega[freq]. It
// panics if any index is out of range.
func (b *BodeResult) MagDBAt(freq, output, input int) float64 {
	checkResponseIndex("BodeResult.MagDBAt", freq, output, input, len(b.Omega), b.p, b.m)
	return newSampledScalarResponse(b.magDB, b.Omega, b.p, b.m).at(freq, output, input)
}

// PhaseAt returns the unwrapped phase in degrees from input to output at
// Omega[freq]. It panics if any index is out of range.
func (b *BodeResult) PhaseAt(freq, output, input int) float64 {
	checkResponseIndex("BodeResult.PhaseAt", freq, output, input, len(b.Omega), b.p, b.m)
	return newSampledScalarResponse(b.phase, b.Omega, b.p, b.m).at(freq, output, input)
}

func bodeResultFromResponse(omega []float64, data []complex128, p, m int, inputName, outputName []string) *BodeResult {
	response := newSampledComplexResponse(data, omega, p, m)
	return bodeResultFromAccessor(omega, p, m, inputName, outputName, response.at)
}

func bodeResultFromAccessor(omega []float64, p, m int, inputName, outputName []string, at func(k, i, j int) complex128) *BodeResult {
	nw := len(omega)
	pm := p * m
	magDB := make([]float64, nw*pm)
	phase := make([]float64, nw*pm)
	mag := newSampledScalarResponse(magDB, omega, p, m)
	phaseResp := newSampledScalarResponse(phase, omega, p, m)

	for k := range omega {
		for i := range p {
			for j := range m {
				h := at(k, i, j)
				mag.set(k, i, j, 20*math.Log10(cmplx.Abs(h)))
				phaseResp.set(k, i, j, cmplx.Phase(h)*180/math.Pi)
			}
		}
	}

	unwrapBodePhase(phase, p, m, nw)

	return &BodeResult{
		Omega:      omega,
		magDB:      magDB,
		phase:      phase,
		p:          p,
		m:          m,
		InputName:  inputName,
		OutputName: outputName,
	}
}

func unwrapBodePhase(phase []float64, p, m, nw int) {
	response := newSampledScalarResponse(phase, nil, p, m)
	for i := range p {
		for j := range m {
			prev := math.NaN()
			for k := range nw {
				cur := response.layout.offset(k, i, j)
				if math.IsNaN(phase[cur]) || math.IsInf(phase[cur], 0) {
					continue
				}
				if diff := phase[cur] - prev; math.Abs(diff) > 180 {
					turns := math.Floor((diff + 180) / 360)
					// MATLAB unwrap resolves a positive jump of an odd multiple of 180 to +180, not -180.
					if diff-360*turns == -180 && diff > 0 {
						turns--
					}
					phase[cur] -= 360 * turns
				}
				prev = phase[cur]
			}
		}
	}
}

// FreqResponse evaluates the response at each omega (rad/s; z = e^{jωDt} for
// discrete models, taken exactly on the unit circle). Each frequency is one
// solve of the balanced pencil, refined where it is ill-conditioned and
// repeated in double-double arithmetic where it is singular in double.
//
// As MATLAB freqresp and evalfr, a frequency at a pole of the model is not an
// error: entries the pole reaches are infinite (cmplx.IsInf reports true;
// their phase is meaningless) and the other entries keep their finite values,
// to about 1e-12 relative accuracy (1e-9 at a repeated pole). A frequency
// merely near a pole, as beside a lightly damped pair, gives large finite
// values, and a pole of the delay-free plant that an internal delay loop
// moves is not a pole of the model. At DC (s = 0, or z = 1) the response is
// DCGain's, with its error. ErrSingularTransform remains for models singular
// at every frequency near omega, such as det(sE-A) ≡ 0.
//
// Delays are exact: each factor e^{−sτ} (z^{−k} discrete) is formed for the
// stored delay within a few ε at any ωτ, so the phase does not drift. A
// factor that is not finite, as where ω·τ overflows or at ω = ±Inf, returns
// ErrOverflow and no value.
//
// A point left with ErrAccuracyUnverified keeps its value: the response is
// returned in full with the error, which names the first such ω.
//
// An empty omega returns ErrInvalidArgument. The result owns a copy of omega.
func (sys *System) FreqResponse(omega []float64) (*FreqResponseMatrix, error) {
	return sys.FreqResponseContext(context.Background(), omega)
}

// FreqResponseContext is like [System.FreqResponse] with cancellation between frequencies.
// The full grid selects the same solver as FreqResponse.
// Cancellation returns nil and ctx.Err(). A nil context returns ErrInvalidArgument.
func (sys *System) FreqResponseContext(ctx context.Context, omega []float64) (*FreqResponseMatrix, error) {
	return runResponse(ctx, "FreqResponse", func() (*FreqResponseMatrix, error) {
		e, err := validFrequencyEvaluator(sys, "FreqResponse")
		if err != nil {
			return nil, err
		}
		if len(omega) == 0 {
			return nil, fmt.Errorf("FreqResponse: empty frequency vector: %w", ErrInvalidArgument)
		}
		return e.response(ctx, copyFloatSlice(omega))
	})
}

// FreqResponsePointwise evaluates the frequency response with guaranteed
// per-frequency single-point arithmetic: the value at each omega[k] is
// bit-identical to FreqResponse([]float64{omega[k]}), regardless of
// len(omega). FreqResponse may evaluate multi-point sweeps of delay-free
// state-space models with A not upper Hessenberg and n large relative to the
// input count through one Hessenberg reduction of A, whose values agree with the single-point path
// to componentwise rounding but are not bit-identical;
// FreqResponsePointwise never does, at the cost of one dense solve per
// frequency. Use it when downstream comparisons require sweep results to
// reproduce single-point evaluations exactly. An empty omega returns
// ErrInvalidArgument. The result owns a copy of omega.
func (sys *System) FreqResponsePointwise(omega []float64) (*FreqResponseMatrix, error) {
	e, err := validFrequencyEvaluator(sys, "FreqResponsePointwise")
	if err != nil {
		return nil, err
	}
	if len(omega) == 0 {
		return nil, fmt.Errorf("FreqResponsePointwise: empty frequency vector: %w", ErrInvalidArgument)
	}
	return e.responsePointwise(copyFloatSlice(omega))
}

// Bode returns the magnitude (dB) and phase (deg) of sys at omega. A nil
// omega evaluates on DefaultFrequencyGrid(nPoints); a non-nil empty omega
// returns ErrInvalidArgument. The result owns a copy of omega. Where
// FreqResponse leaves a point unverified, the result is returned in full
// with its ErrAccuracyUnverified.
func (sys *System) Bode(omega []float64, nPoints int) (*BodeResult, error) {
	resp, err := sys.freqResponseOnGrid("Bode", omega, nPoints)
	if resp == nil {
		return nil, err
	}

	return bodeResultFromResponse(resp.Omega, resp.Data, resp.P, resp.M,
		copyStringSlice(sys.InputName),
		copyStringSlice(sys.OutputName),
	), err
}

// EvalFr evaluates the response at the complex point s (z for discrete
// models), as given, under the contract of FreqResponse. For continuous
// models EvalFr(jω) is bit-identical to FreqResponse at ω; a discrete z is a
// rounded e^{jωDt}, so there agreement depends on the conditioning of G at z.
// At z = 0, a pole of z^{−k}, each delayed entry is Inf.
func (sys *System) EvalFr(s complex128) ([][]complex128, error) {
	e, err := validFrequencyEvaluator(sys, "EvalFr")
	if err != nil {
		return nil, err
	}
	return e.eval(s)
}

type frequencyEvaluator struct {
	sys *System
	n   int
	m   int
	p   int
}

// validFrequencyEvaluator rejects hand-built systems whose exported fields
// disagree in shape, which the kernels index unchecked, and non-finite
// models, whose response would be NaN.
func validFrequencyEvaluator(sys *System, op string) (frequencyEvaluator, error) {
	if err := requireFiniteSystem(op, sys); err != nil {
		return frequencyEvaluator{}, err
	}
	return newFrequencyEvaluator(sys), nil
}

func newFrequencyEvaluator(sys *System) frequencyEvaluator {
	n, m, p := sys.Dims()
	return frequencyEvaluator{sys: sys, n: n, m: m, p: p}
}

// freqResponseOnGrid evaluates sys at omega, or at DefaultFrequencyGrid(nPoints)
// when omega is nil, for the plotting operation op. A response FreqResponse
// leaves unverified comes with its error; any other error with nil.
func (sys *System) freqResponseOnGrid(op string, omega []float64, nPoints int) (*FreqResponseMatrix, error) {
	if omega == nil {
		if err := requireSystem(op, sys); err != nil {
			return nil, err
		}
		var err error
		omega, err = sys.DefaultFrequencyGrid(nPoints)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", op, err)
		}
	}
	if len(omega) == 0 {
		return nil, fmt.Errorf("%s: empty frequency vector: %w", op, ErrInvalidArgument)
	}
	resp, err := sys.FreqResponse(omega)
	if err != nil {
		return unverifiedResponse(resp, fmt.Errorf("%s: %w", op, err))
	}
	return resp, nil
}

// unverifiedResponse keeps resp with err when err is ErrAccuracyUnverified,
// and drops it for any other error.
func unverifiedResponse[T any](resp *T, err error) (*T, error) {
	if resp == nil || !errors.Is(err, ErrAccuracyUnverified) {
		return nil, err
	}
	return resp, err
}

func (e frequencyEvaluator) response(ctx context.Context, omega []float64) (*FreqResponseMatrix, error) {
	return e.sweep(ctx, omega, len(omega))
}

// responsePointwise evaluates each frequency exactly as response would for
// a one-element sweep.
func (e frequencyEvaluator) responsePointwise(omega []float64) (*FreqResponseMatrix, error) {
	return e.sweep(context.Background(), omega, 1)
}

// sweep evaluates each frequency with the solver of an nw-point sweep. A
// point left unverified keeps its value and the sweep goes on; its error
// names the first such ω. Any other error ends the sweep.
func (e frequencyEvaluator) sweep(ctx context.Context, omega []float64, nw int) (*FreqResponseMatrix, error) {
	pm := e.p * e.m
	data := make([]complex128, len(omega)*pm)
	sp := e.sweepPoint(nw)
	var unverified error
	for k, w := range omega {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if err := sp.into(w, data[k*pm:(k+1)*pm]); err != nil {
			if !errors.Is(err, ErrAccuracyUnverified) {
				return nil, err
			}
			if unverified == nil {
				unverified = err
			}
		}
	}
	return e.matrix(data, omega), unverified
}

// frequencyPointSolver evaluates the delay-free explicit response at one
// complex frequency, failing when the frequency is numerically a pole.
type frequencyPointSolver interface {
	evalInto(pt frequencyPoint, dst []complex128) error
}

// sweepPoint evaluates one frequency of a model: DCGain at DC, elsewhere a
// refined solve with the pole limit where the pencil is singular, then the
// I/O delays.
type sweepPoint struct {
	e     frequencyEvaluator
	eval  func(frequencyPoint, []complex128) error
	delay *mat.Dense
}

func (e frequencyEvaluator) sweepPoint(nw int) sweepPoint {
	delay := effectiveIODelayMatrix(e.sys, e.p, e.m, true)
	if core, ok := lftCore(e.sys); ok && e.sys.HasInternalDelay() {
		e = newFrequencyEvaluator(core)
	}
	return sweepPoint{e: e, eval: e.pointEval(nw), delay: delay}
}

// into sets dst to the response at w. An unverified point keeps its value
// in dst and returns its error naming ω.
func (s sweepPoint) into(w float64, dst []complex128) error {
	if err := s.at(s.e.pointAt(w), dst); err != nil {
		return fmt.Errorf("at ω = %g: %w", w, err)
	}
	return nil
}

func (s sweepPoint) at(pt frequencyPoint, dst []complex128) error {
	if s.e.m == 0 || s.e.p == 0 {
		return nil
	}
	dc, err := s.undelayed(pt, dst)
	if err != nil && !errors.Is(err, ErrAccuracyUnverified) || dc || s.delay == nil {
		return err
	}
	warning, derr := applyIODelayMatrixChecked(s.e.sys, pt, dst, s.e.p, s.e.m, s.delay)
	return cmp.Or(derr, err, warning)
}

// undelayed is at without the I/O delays; dc reports the DC point, where
// they have no effect.
func (s sweepPoint) undelayed(pt frequencyPoint, dst []complex128) (dc bool, err error) {
	if pt.value() == dcPoint(s.e.sys) {
		g, err := s.e.sys.DCGain()
		if g != nil || errors.Is(err, ErrOverflow) {
			if g != nil {
				for i := range s.e.p {
					for j := range s.e.m {
						dst[i*s.e.m+j] = complex(g.At(i, j), 0)
					}
				}
			}
			return true, err
		}
	}
	return false, evalWithPoleLimit(s.eval, s.e.sys, pt, dst)
}

func (e frequencyEvaluator) eval(s complex128) ([][]complex128, error) {
	data := make([]complex128, e.p*e.m)
	err := e.sweepPoint(1).at(pointAt(s), data)
	if err != nil {
		err = fmt.Errorf("at s = %v: %w", s, err)
		if !errors.Is(err, ErrAccuracyUnverified) {
			return nil, err
		}
	}
	return complexFlatToGrid(data, e.p, e.m), err
}

// pointEval returns the evaluator of the response without I/O delays for an
// nw-point sweep; it fails at a pole.
func (e frequencyEvaluator) pointEval(nw int) func(frequencyPoint, []complex128) error {
	if !e.sys.HasInternalDelay() {
		return e.pointSolver(nw).evalInto
	}
	N := e.sys.internalDelayCount()
	ws := newLFTWorkspace(e.sys, e.n, N, e.p, e.m)
	return func(pt frequencyPoint, dst []complex128) error {
		if err := evalFrLFTInto(ws, e.sys, pt, N, e.p, e.m); err != nil {
			return err
		}
		copy(dst, ws.g[:e.p*e.m])
		return nil
	}
}

func (e frequencyEvaluator) pointAt(w float64) frequencyPoint {
	return newTimeDomain(e.sys.Dt).frequencyPoint(w)
}

// pointSolver picks the delay-free solver for an nw-point sweep. Both solve
// the balanced realization with componentwise-stable arithmetic; the
// Hessenberg sweep pays an O(n³) reduction once to make each point O(n²m)
// and handles only explicit models. The dense solver of a delay-free model
// takes the double-double response where its refinement stalls.
// FreqResponsePointwise and EvalFr use the nw=1 choice so single points stay
// bit-identical across entry points.
func (e frequencyEvaluator) pointSolver(nw int) frequencyPointSolver {
	if e.sys.IsDescriptor() || e.useDenseSweep(nw) {
		bd := newBalancedDense(e.sys, e.n, e.m, e.p)
		if e.sys.internalDelayCount() == 0 {
			bd.sys = e.sys
		}
		return bd
	}
	return newHessenbergSweep(e.sys, e.n, e.m, e.p)
}

// useDenseSweep reports whether per-point GEPP (n³/3 per point) beats the
// refined Hessenberg sweep for an nw-point grid. In dense points, the sweep
// costs a setup sigma = s0 + s1/n for the O(n³) reduction plus
// rho = kappa·c/n + rho0 per point with c = 8m+8 (O(n²m) solves, products
// with Q, one refinement step), so dense is kept while sigma/nw + rho >= 1.
// The constants depend on Gonum's kernels (backend_asm.go, backend_noasm.go):
// pure Go has a large setup and rho near c/n, so n <= 0.9c stays dense;
// amd64 assembly switches for n > 0.6c, after 3-6 points once n >= c.
// When A is already upper Hessenberg,
// GEPP skips the zero multipliers, costs O(n²) per point like the sweep, and
// needs no orthogonal reduction or refinement.
func (e frequencyEvaluator) useDenseSweep(nw int) bool {
	c := 8*max(e.m, 1) + 8
	excess := (20-sweepPointFloor20)*e.n - sweepPoint20*c
	return excess <= 0 || nw <= (sweepSetup20*e.n+sweepSetupFixed20)/excess || isUpperHessenberg(e.sys.A)
}

func isUpperHessenberg(a *mat.Dense) bool {
	raw := a.RawMatrix()
	for i := 2; i < raw.Rows; i++ {
		for _, v := range raw.Data[i*raw.Stride : i*raw.Stride+i-1] {
			if v != 0 {
				return false
			}
		}
	}
	return true
}

func (e frequencyEvaluator) matrix(data []complex128, omega []float64) *FreqResponseMatrix {
	return newFreqResponseMatrix(data, omega, e.p, e.m, e.sys.InputName, e.sys.OutputName)
}

// DefaultFrequencyGrid returns the frequency grid (rad per time unit) that
// Bode, Sigma and Nichols evaluate on when omega is nil, without evaluating
// the response. nPoints <= 0 selects 200 points. The points are
// log-spaced from one decade below the smallest to one decade above the
// largest natural frequency among the poles, zeros and delay corners 1/τ of
// sys; poles and zeros at s=0, z=1 or z=0 carry no feature, and without
// features the range is [0.01, 100]. For discrete models the grid ends exactly
// at the Nyquist frequency π/Dt and starts at least two decades below it. A
// single point (nPoints == 1) is the lower end of the range. Each call returns
// a fresh slice.
//
// MATLAB has no standalone equivalent; the grid plays the role of the wout
// output of [mag,phase,wout] = bode(sys), whose range likewise follows the
// system dynamics and stops at the Nyquist frequency; see
// https://www.mathworks.com/help/control/ref/dynamicsystem.bode.html.
func (sys *System) DefaultFrequencyGrid(nPoints int) ([]float64, error) {
	if err := requireFiniteSystem("DefaultFrequencyGrid", sys); err != nil {
		return nil, err
	}
	if nPoints <= 0 {
		nPoints = 200
	}
	poles, err := sys.storedPencilPoles()
	if err != nil {
		return nil, err
	}
	zeros, err := sys.zerosValue()
	if err != nil {
		return nil, err
	}
	roots := make([]complex128, 0, len(poles)+len(zeros))
	roots = append(append(roots, poles...), zeros...)
	wMin, wMax := autoFreqRange(sys, roots, systemDelays(sys))
	omega := logspace(math.Log10(wMin), math.Log10(wMax), nPoints)
	if nPoints > 1 {
		omega[nPoints-1] = wMax
	}
	return omega, nil
}

// autoFreqRange spans one decade below and above the natural frequencies of
// roots and the corners 1/τ of delays (seconds). Roots at s=0, z=1 and z=0
// (a pure delay) carry no feature. Without features the range is [0.01, 100].
// Discrete ranges end at π/Dt and start at least two decades below it.
func autoFreqRange(sys *System, roots []complex128, delays []float64) (wMin, wMax float64) {
	td := newTimeDomain(sys.Dt)
	lo, hi := math.Inf(1), 0.0
	add := func(wn float64) {
		if wn > 0 && !math.IsInf(wn, 0) {
			lo = min(lo, wn)
			hi = max(hi, wn)
		}
	}
	for _, r := range roots {
		add(td.naturalFrequency(r))
	}
	for _, tau := range delays {
		if tau > 0 {
			add(1 / tau)
		}
	}
	wMin, wMax = 0.01, 100.0
	if hi > 0 {
		wMin, wMax = lo/10, hi*10
	}
	if sys.IsDiscrete() && sys.Dt > 0 {
		wMax = math.Pi / sys.Dt
		wMin = min(wMin, wMax/100)
	}
	return wMin, wMax
}

// systemDelays lists the total I/O delay of each channel and each internal
// delay of sys, in seconds.
func systemDelays(sys *System) []float64 {
	scale := 1.0
	if sys.IsDiscrete() && sys.Dt > 0 {
		scale = sys.Dt
	}
	_, m, p := sys.Dims()
	var taus []float64
	for i := range p {
		for j := range m {
			taus = append(taus, ioDelayTotal(sys, i, j)*scale)
		}
	}
	if sys.LFT != nil {
		for _, tau := range sys.LFT.Tau {
			taus = append(taus, tau*scale)
		}
	}
	return taus
}

func logspace(start, stop float64, n int) []float64 {
	if n == 1 {
		return []float64{math.Pow(10, start)}
	}
	out := make([]float64, n)
	step := (stop - start) / float64(n-1)
	for i := range out {
		out[i] = math.Pow(10, start+float64(i)*step)
	}
	return out
}

func ioDelayTotal(sys *System, i, j int) float64 {
	return ioDelaySum(sys, i, j).hi
}

func applyIODelayAtS(sys *System, pt frequencyPoint, data []complex128, p, m int, includeDelayMatrix bool) error {
	delay := effectiveIODelayMatrix(sys, p, m, includeDelayMatrix)
	if delay == nil {
		return nil
	}
	return applyIODelayMatrixAtS(sys, pt, data, p, m, delay)
}

// applyIODelayMatrixAtS multiplies each entry of data by its channel's I/O
// delay factor at pt for the stored delays exactly: delayFactorSum of the
// unrounded total ioDelaySum (continuous), sampleDelayFactor (discrete).
// delay is effectiveIODelayMatrix(sys, p, m, true); its zero entries are
// skipped. At z = 0, an exact pole of z^{−k}, a delayed entry is Inf. Any
// other non-finite factor, where sτ or e^{−Re(s)τ} overflows or ω is
// infinite, returns ErrOverflow. An infinite entry, a pole of the
// delay-free response, stays infinite where the factor underflowed to 0.
func applyIODelayMatrixAtS(sys *System, pt frequencyPoint, data []complex128, p, m int, delay *mat.Dense) error {
	_, err := applyIODelayMatrixChecked(sys, pt, data, p, m, delay)
	return err
}

var (
	errDelayProductOverflow = fmt.Errorf("I/O delay product overflow: %w", ErrAccuracyUnverified)
)

// A warning keeps every entry, including a product that overflows
// despite both operands being finite. A nonfinite factor is a hard error.
func applyIODelayMatrixChecked(sys *System, pt frequencyPoint, data []complex128, p, m int, delay *mat.Dense) (warning, err error) {
	s := pt.value()
	dRaw := delay.RawMatrix()
	var lastK float64
	var lastF complex128
	for i := range p {
		for j := range m {
			tau := dRaw.Data[i*dRaw.Stride+j]
			if tau == 0 {
				continue
			}
			var f complex128
			switch {
			case !sys.IsContinuous() && pt.p == 0 && math.Round(tau) >= 1:
				data[i*m+j] = cmplx.Inf()
				continue
			case sys.IsContinuous():
				f = delayFactorSum(s, ioDelaySum(sys, i, j))
			case tau == lastK:
				f = lastF
			default:
				f = pt.sampleDelayFactor(tau)
				lastK, lastF = tau, f
			}
			if cmplx.IsInf(f) || cmplx.IsNaN(f) {
				return nil, fmt.Errorf("I/O delay factor at s = %v for delay %g is %v: %w", s, tau, f, ErrOverflow)
			}
			x := data[i*m+j]
			v := delayedEntry(x, f)
			switch {
			case !finiteComplex(v):
				if finiteComplex(x) {
					warning = errDelayProductOverflow
				} else if cmplx.IsInf(x) && !cmplx.IsInf(v) {
					v = cmplx.Inf()
				}
			}
			data[i*m+j] = v
		}
	}
	return warning, nil
}

// delayedEntry is x·f, with the products fused as the arm64 compiler fuses
// x *= f where f is a call result, so a factor bitwise equal to the
// rounded-argument one leaves the entry bitwise unchanged; compiled in
// place the fusion depends on the surrounding code.
func delayedEntry(x, f complex128) complex128 {
	if !hasFMA {
		return x * f
	}
	a, b, c, d := real(x), imag(x), real(f), imag(f)
	return complex(math.FMA(-b, d, float64(a*c)), math.FMA(a, d, float64(b*c)))
}

func copyRealMatrixToComplex(dst []complex128, src []float64, stride, rows, cols int) {
	if src == nil {
		clear(dst[:rows*cols])
		return
	}
	for i := range rows {
		for j := range cols {
			dst[i*cols+j] = complex(src[i*stride+j], 0)
		}
	}
}

func cSolveInPlace(a, b []complex128, n, nrhs int) error {
	_, err := cSolveGrowthInPlace(a, b, n, nrhs)
	return err
}

// cSolveGrowthInPlace is cSolveInPlace that also returns the ratio of the
// largest entry of a to its smallest GEPP pivot.
func cSolveGrowthInPlace(a, b []complex128, n, nrhs int) (float64, error) {
	if n == 1 {
		if a[0] == 0 {
			return 0, fmt.Errorf("singular complex matrix: %w", ErrSingularTransform)
		}
		for j := range nrhs {
			b[j] /= a[0]
		}
		return 1, nil
	}

	maxAbs := 0.0
	for _, v := range a[:n*n] {
		if av := cmplx.Abs(v); av > maxAbs {
			maxAbs = av
		}
	}
	tol := float64(n) * maxAbs * eps()
	if tol == 0 {
		tol = 1e-15
	}

	minPivot := math.Inf(1)
	for k := range n {
		pivot := k
		best := cmplx.Abs(a[k*n+k])
		for i := k + 1; i < n; i++ {
			if candidate := cmplx.Abs(a[i*n+k]); candidate > best {
				best = candidate
				pivot = i
			}
		}
		if best < tol {
			return 0, fmt.Errorf("singular complex matrix: %w", ErrSingularTransform)
		}
		minPivot = min(minPivot, best)
		if pivot != k {
			for j := range n {
				a[k*n+j], a[pivot*n+j] = a[pivot*n+j], a[k*n+j]
			}
			for j := range nrhs {
				b[k*nrhs+j], b[pivot*nrhs+j] = b[pivot*nrhs+j], b[k*nrhs+j]
			}
		}

		akk := a[k*n+k]
		for i := k + 1; i < n; i++ {
			factor := a[i*n+k] / akk
			a[i*n+k] = factor
			for j := k + 1; j < n; j++ {
				a[i*n+j] -= factor * a[k*n+j]
			}
		}
	}

	for i := 1; i < n; i++ {
		for k := 0; k < i; k++ {
			factor := a[i*n+k]
			for j := range nrhs {
				b[i*nrhs+j] -= factor * b[k*nrhs+j]
			}
		}
	}
	for i := n - 1; i >= 0; i-- {
		for k := i + 1; k < n; k++ {
			factor := a[i*n+k]
			for j := range nrhs {
				b[i*nrhs+j] -= factor * b[k*nrhs+j]
			}
		}
		diag := a[i*n+i]
		for j := range nrhs {
			b[i*nrhs+j] /= diag
		}
	}
	return maxAbs / minPivot, nil
}

// complexFlatToGrid returns the rows of the row-major p×m data, aliasing it.
func complexFlatToGrid(data []complex128, p, m int) [][]complex128 {
	result := make([][]complex128, p)
	for i := range p {
		result[i] = data[i*m : (i+1)*m : (i+1)*m]
	}
	return result
}

type lftWorkspace struct {
	bd    *balancedDense
	h     []complex128 // (p+N)×(m+N) [H11 H12; H21 H22]
	delta []complex128
	lhs   []complex128 // I - H22·Δ
	x     []complex128 // N×m
	g     []complex128

	absorbed    *balancedDense // discrete delays as states, built on first use
	absorbedErr error
	closed      []complex128         // closedLoopInto's result, allocated on first use
	frozen      []complex128         // evalFrLFTFrozenInto's buffers, allocated on first use
	frozenPiv   []int                // frozenRefine's pivots, allocated on first use
	frozenLoop  []compensatedComplex // frozenResidual's loop sums
	hOK         bool                 // h holds H at the last evalFrLFTInto point
}

// newLFTWorkspace balances the augmented plant [|A|+|E| B B2; C C2 ·] so
// the delay channels are solved on the same well-scaled realization as the
// I/O channels.
func newLFTWorkspace(sys *System, n, N, p, m int) *lftWorkspace {
	br := newRealizationCopy(sys, n, m, p)
	lft := sys.LFT
	mN, pN := m+N, p+N
	b := make([]float64, n*mN)
	c := make([]float64, pN*n)
	for i := range n {
		copy(b[i*mN:i*mN+m], br.b[i*m:(i+1)*m])
	}
	copy(c, br.c)
	if n > 0 {
		b2 := lft.B2.RawMatrix()
		copyStrided(b[m:], mN, b2.Data, b2.Stride, n, N)
		c2 := lft.C2.RawMatrix()
		copyStrided(c[p*n:], n, c2.Data, c2.Stride, N, n)
	}
	d := make([]float64, pN*mN)
	for _, blk := range []struct {
		src  *mat.Dense
		r, c int
	}{{sys.D, 0, 0}, {lft.D12, 0, m}, {lft.D21, p, 0}, {lft.D22, p, m}} {
		if blk.src == nil || blk.src.IsEmpty() {
			continue
		}
		raw := blk.src.RawMatrix()
		copyStrided(d[blk.r*mN+blk.c:], mN, raw.Data, raw.Stride, raw.Rows, raw.Cols)
	}
	br.m, br.p, br.b, br.c, br.d, br.dStride = mN, pN, b, c, d, mN
	br.balance(nil)
	cs := make([]complex128, pN*mN+N+N*N+N*m+p*m)
	return &lftWorkspace{
		bd:    newBalancedDenseOf(br),
		h:     cs[: pN*mN : pN*mN],
		delta: cs[pN*mN : pN*mN+N : pN*mN+N],
		lhs:   cs[pN*mN+N : pN*mN+N+N*N : pN*mN+N+N*N],
		x:     cs[pN*mN+N+N*N : pN*mN+N+N*N+N*m : pN*mN+N+N*N+N*m],
		g:     cs[pN*mN+N+N*N+N*m:],
	}
}

// evalFrLFTInto sets ws.g to G = H11 + H12·Δ·(I - H22·Δ)⁻¹·H21, or, where H
// or I - H22·Δ is singular, to the frozen-delay closed loop at s. Where a
// discrete I - H22·Δ is ill-conditioned, or an entry of G cancels terms over
// lftCancelLimit times its size, it takes closedLoopInto's response.
func evalFrLFTInto(ws *lftWorkspace, sys *System, pt frequencyPoint, N, p, m int) error {
	s := pt.value()
	cont := sys.IsContinuous()
	for j, tau := range sys.LFT.Tau {
		if cont {
			ws.delta[j] = delayFactor(s, tau)
		} else {
			ws.delta[j] = pt.delayFactor(tau)
		}
	}
	h := ws.h
	ws.hOK = false
	if err := ws.bd.evalInto(pt, h); err != nil {
		return evalFrLFTFrozenInto(ws, pt, N, p, m)
	}
	ws.hOK = true
	mN := m + N
	var loopMax, rhsMax float64
	for i := range N {
		hRow := h[(p+i)*mN:]
		for j := range N {
			ws.lhs[i*N+j] = -hRow[m+j] * ws.delta[j]
			loopMax = max(loopMax, cabs1(hRow[m+j]))
		}
		ws.lhs[i*N+i] += 1
		copy(ws.x[i*m:(i+1)*m], hRow[:m])
		for _, v := range hRow[:m] {
			rhsMax = max(rhsMax, cabs1(v))
		}
	}
	if err := cSolveInPlace(ws.lhs, ws.x, N, m); err != nil {
		return evalFrLFTFrozenInto(ws, pt, N, p, m)
	}
	if !cont {
		xMax := 0.0
		for _, v := range ws.x {
			xMax = max(xMax, cabs1(v))
		}
		if xMax*(1+loopMax) > refineCondition*rhsMax {
			if bd := ws.absorbedSolver(sys); bd != nil {
				if err := bd.evalInto(pt, ws.g); err != nil {
					return evalFrLFTFrozenInto(ws, pt, N, p, m)
				}
				return nil
			}
		}
	}
	cancels := false
	for i := range p {
		hRow := h[i*mN:]
		for j := range m {
			v := hRow[j]
			terms := cabs1(v)
			for k := range N {
				t := hRow[m+k] * ws.delta[k] * ws.x[k*m+j]
				v += t
				terms += cabs1(t)
			}
			ws.g[i*m+j] = v
			cancels = cancels || terms > lftCancelLimit*cabs1(v)
		}
	}
	if cancels {
		ws.closedLoopInto(sys, pt, N, p, m)
	}
	return nil
}

// lftCancelLimit is the ratio of the magnitudes summed into an entry of the
// LFT to the entry above which the sum's rounding exceeds the closed loop's.
const lftCancelLimit = 16

// closedLoopInto replaces ws.g, the LFT of the open-loop H, with the
// closed-loop response at pt where that evaluates, else leaves it: the
// absorbed realization for discrete delays, the frozen-delay closed loop
// otherwise. Next to an open-loop pole that the delay loop moves, H is of
// order 1/d and the LFT cancels it to the closed-loop response, losing ε/d
// relative accuracy however accurately H is solved; the rounding of Δ
// alone, times H22, costs that much.
func (ws *lftWorkspace) closedLoopInto(sys *System, pt frequencyPoint, N, p, m int) {
	lft := ws.g
	if ws.closed == nil {
		ws.closed = make([]complex128, len(lft))
	}
	g := ws.closed
	if !sys.IsContinuous() {
		if bd := ws.absorbedSolver(sys); bd != nil && bd.evalInto(pt, g) == nil {
			copy(lft, g)
			return
		}
	}
	ws.g = g
	err := evalFrLFTFrozenInto(ws, pt, N, p, m)
	ws.g = lft
	if err == nil {
		copy(lft, g)
	}
}

// maxAbsorbedStates bounds the states of the absorbed realization, whose
// dense solve costs O(n³) per point.
const maxAbsorbedStates = 256

// absorbedSolver returns the solver of sys with its discrete internal delays
// absorbed as shift states, or nil when they cannot be or would need more
// than maxAbsorbedStates states. Near a lightly damped pole of the delay
// loop, I − H22·Δ is nearly singular, and near an open-loop pole that the
// loop moves, H is large; either way the rounding of H and of Δ = z^{-k},
// which no complex128 holds on the unit circle, costs about kε/d relative
// accuracy at distance d. The absorbed pencil holds the delays exactly and
// its solver refines to the exact response.
func (ws *lftWorkspace) absorbedSolver(sys *System) *balancedDense {
	if ws.absorbed == nil && ws.absorbedErr == nil {
		abs, err := absorbedDiscrete(sys)
		if err != nil {
			ws.absorbedErr = err
			return nil
		}
		n, m, p := abs.Dims()
		ws.absorbed = newBalancedDense(abs, n, m, p)
	}
	return ws.absorbed
}

// absorbedDiscrete returns sys with its discrete internal delays absorbed
// as shift states, or an error when that would need more than
// maxAbsorbedStates states.
func absorbedDiscrete(sys *System) (*System, error) {
	n, _, _ := sys.Dims()
	total := float64(n)
	for _, tau := range sys.LFT.Tau {
		total += math.Round(tau)
	}
	if !(total <= maxAbsorbedStates) {
		return nil, fmt.Errorf("%g absorbed states: %w", total, ErrInvalidArgument)
	}
	return absorbInternalDiscreteDelay(sys)
}

func cMulInto(dst, a, b []complex128, ar, ac, bc int) {
	for i := range ar {
		for j := range bc {
			var sum complex128
			for k := range ac {
				sum += a[i*ac+k] * b[k*bc+j]
			}
			dst[i*bc+j] = sum
		}
	}
}

// NicholsResult holds Nichols chart data: open-loop phase (degrees) vs magnitude (dB).
type NicholsResult struct {
	Omega      []float64
	magDB      []float64
	phase      []float64
	p, m       int
	InputName  []string
	OutputName []string
}

// MagDBAt returns the open-loop gain in dB from input to output at
// Omega[freq].
func (r *NicholsResult) MagDBAt(freq, output, input int) float64 {
	checkResponseIndex("NicholsResult.MagDBAt", freq, output, input, len(r.Omega), r.p, r.m)
	return newSampledScalarResponse(r.magDB, r.Omega, r.p, r.m).at(freq, output, input)
}

// PhaseAt returns the open-loop phase in degrees from input to output at
// Omega[freq], shifted so the first point lies in (-360, 0].
func (r *NicholsResult) PhaseAt(freq, output, input int) float64 {
	checkResponseIndex("NicholsResult.PhaseAt", freq, output, input, len(r.Omega), r.p, r.m)
	return newSampledScalarResponse(r.phase, r.Omega, r.p, r.m).at(freq, output, input)
}

// Nichols returns the open-loop gain (dB) and phase (deg) of sys at omega.
// A nil omega evaluates on DefaultFrequencyGrid(nPoints); a non-nil empty
// omega returns ErrInvalidArgument. The result owns a copy of omega. Where
// FreqResponse leaves a point unverified, the result is returned in full
// with its ErrAccuracyUnverified.
func (sys *System) Nichols(omega []float64, nPoints int) (*NicholsResult, error) {
	resp, err := sys.freqResponseOnGrid("Nichols", omega, nPoints)
	if resp == nil {
		return nil, err
	}
	bode := bodeResultFromResponse(resp.Omega, resp.Data, resp.P, resp.M,
		copyStringSlice(sys.InputName), copyStringSlice(sys.OutputName))

	phase := bode.phase
	p, m := bode.p, bode.m
	nw := len(bode.Omega)
	phaseResp := newSampledScalarResponse(phase, bode.Omega, p, m)

	for i := range p {
		for j := range m {
			base := phaseResp.at(0, i, j)
			shift := math.Ceil(base/360) * 360
			for k := range nw {
				phaseResp.set(k, i, j, phaseResp.at(k, i, j)-shift)
			}
		}
	}

	return &NicholsResult{
		Omega:      bode.Omega,
		magDB:      bode.magDB,
		phase:      phase,
		p:          p,
		m:          m,
		InputName:  bode.InputName,
		OutputName: bode.OutputName,
	}, err
}

// SigmaResult holds singular value frequency response data.
type SigmaResult struct {
	Omega      []float64
	sv         []float64
	nSV        int
	InputName  []string
	OutputName []string
}

// At returns the svIndex-th largest singular value at Omega[freq]. It panics
// if either index is out of range.
func (r *SigmaResult) At(freq, svIndex int) float64 {
	if freq < 0 || freq >= len(r.Omega) || svIndex < 0 || svIndex >= r.nSV {
		panic(fmt.Sprintf("controlsys: SigmaResult.At(%d, %d) index out of range [%d freqs, %d singular values]", freq, svIndex, len(r.Omega), r.nSV))
	}
	return r.sv[freq*r.nSV+svIndex]
}

// NSV returns the number of singular values per frequency, min(p, m).
func (r *SigmaResult) NSV() int {
	return r.nSV
}

// Sigma returns the singular values of the frequency response of sys at
// omega. A nil omega evaluates on DefaultFrequencyGrid(nPoints); a non-nil
// empty omega returns ErrInvalidArgument. A model with no inputs or no outputs
// has no singular values and returns ErrDimensionMismatch. The result owns a
// copy of omega. Where FreqResponse leaves a point unverified, the result is
// returned in full with its ErrAccuracyUnverified.
func (sys *System) Sigma(omega []float64, nPoints int) (*SigmaResult, error) {
	if err := requireFiniteSystem("Sigma", sys); err != nil {
		return nil, err
	}
	_, m, p := sys.Dims()
	nSV := min(p, m)
	if nSV == 0 {
		return nil, fmt.Errorf("Sigma: model is %d×%d, has no singular values: %w", p, m, ErrDimensionMismatch)
	}

	resp, unverified := sys.freqResponseOnGrid("Sigma", omega, nPoints)
	if resp == nil {
		return nil, unverified
	}

	data := resp.Data
	omega = resp.Omega

	nw := len(omega)
	response := newSampledComplexResponse(data, omega, p, m)
	allSV := make([]float64, nw*nSV)
	var ws *complexSVDWorkspace
	if p != 1 || m != 1 {
		ws = newComplexSVDWorkspace(p, m)
	}

	for k := range nw {
		if err := response.singularValues(allSV[k*nSV:(k+1)*nSV], ws, k); err != nil {
			return nil, fmt.Errorf("Sigma: %w", err)
		}
	}

	return &SigmaResult{Omega: omega, sv: allSV, nSV: nSV, InputName: copyStringSlice(sys.InputName), OutputName: copyStringSlice(sys.OutputName)}, unverified
}

func cInvertInto(dst, aug, src []complex128, n int) error {
	if n == 0 {
		return nil
	}
	if n == 1 {
		if src[0] == 0 {
			return fmt.Errorf("singular complex matrix: %w", ErrSingularTransform)
		}
		dst[0] = 1 / src[0]
		return nil
	}

	w := 2 * n
	for i := range n {
		row := i * w
		copy(aug[row:row+n], src[i*n:(i+1)*n])
		for j := n; j < w; j++ {
			aug[row+j] = 0
		}
		aug[row+n+i] = 1
	}

	maxAbs := 0.0
	for _, v := range src[:n*n] {
		if a := cmplx.Abs(v); a > maxAbs {
			maxAbs = a
		}
	}
	tol := float64(n) * maxAbs * eps()
	if tol == 0 {
		tol = 1e-15
	}

	for col := range n {
		pivot := -1
		best := 0.0
		for row := col; row < n; row++ {
			v := cmplx.Abs(aug[row*w+col])
			if v > best {
				best = v
				pivot = row
			}
		}
		if best < tol {
			return fmt.Errorf("singular complex matrix: %w", ErrSingularTransform)
		}
		if pivot != col {
			for j := range w {
				aug[col*w+j], aug[pivot*w+j] = aug[pivot*w+j], aug[col*w+j]
			}
		}
		inv := 1 / aug[col*w+col]
		for j := col; j < w; j++ {
			aug[col*w+j] *= inv
		}
		for row := range n {
			if row == col {
				continue
			}
			factor := aug[row*w+col]
			if factor == 0 {
				continue
			}
			for j := col; j < w; j++ {
				aug[row*w+j] -= factor * aug[col*w+j]
			}
		}
	}

	for i := range n {
		copy(dst[i*n:(i+1)*n], aug[i*w+n:i*w+w])
	}
	return nil
}

// lftWFree reports whether no delay channel of sys reaches the response:
// C2, D21 and D22 are zero.
func lftWFree(sys *System) bool {
	L := sys.LFT
	return L == nil || (allZeroDense(L.C2) && allZeroDense(L.D21) && allZeroDense(L.D22))
}

// lftCore returns the delay-free core of a w-free sys (its I/O delays
// kept), whose FreqResponse is sys's.
func lftCore(sys *System) (*System, bool) {
	if !lftWFree(sys) {
		return nil, false
	}
	core := *sys
	core.LFT = nil
	return &core, true
}

// rawCopy returns the rows×cols src row-major, zeros for a nil or empty src.
func rawCopy(src *mat.Dense, rows, cols int) []float64 {
	dst := make([]float64, rows*cols)
	if src != nil && !src.IsEmpty() && rows > 0 && cols > 0 {
		r := src.RawMatrix()
		copyStrided(dst, cols, r.Data, r.Stride, rows, cols)
	}
	return dst
}

func poleSubsystem(s *System, keep []int) *System {
	a, b, c := structuralSubsystem(s, keep)
	core := &System{A: a, B: b, C: c, D: s.D, Dt: s.Dt}
	if s.E != nil {
		core.E = selectDense(s.E, keep, keep)
	}
	return core
}
