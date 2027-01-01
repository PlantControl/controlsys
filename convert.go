package controlsys

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"plantcontrol.org/v1/gonum/mat"
)

// C2D converts a continuous-time model to discrete time with sample time
// dt, as MATLAB sysd = c2d(sysc,Ts,opts); see
// https://www.mathworks.com/help/control/ref/dynamicsystem.c2d.html. The zero
// C2DOptions selects zero-order hold, the MATLAB default; MATLAB
// c2d(sysc,Ts,method) is C2D(dt, C2DOptions{Method: method}). Input, output
// and I/O delays become sample delays (fractional ones per opts) and internal
// delays stay internal.
//
// A descriptor model with invertible E is converted as E⁻¹A, E⁻¹B in the same
// states, and one with singular E is first reduced as MATLAB dss2ss does.
// An E conditioned worse than about 1e10 after scaling its rows and columns
// gives the model with an error wrapping ErrAccuracyUnverified.
//
// Matched (SISO) maps poles and zeros by z = e^{s·dt}, adds zeros at z = −1 up
// to relative degree one, and matches the DC gain or, with poles or zeros at
// s = 0, the leading low-frequency term. Matched and least-squares models
// have new states.
//
// An already discrete model returns ErrWrongDomain, invalid options
// ErrInvalidConversionOptions, and a result with an Inf or NaN entry
// ErrOverflow.
func (sys *System) C2D(dt float64, opts C2DOptions) (*System, error) {
	if err := requireFiniteSystem("C2D", sys); err != nil {
		return nil, err
	}
	out, err := sys.c2d(dt, opts)
	if err != nil {
		return keepUnverified(out, err), fmt.Errorf("C2D: %w", err)
	}
	return out, nil
}

// keepUnverified is out when err only leaves its accuracy unverified.
func keepUnverified(out *System, err error) *System {
	if errors.Is(err, ErrAccuracyUnverified) {
		return out
	}
	return nil
}

func (sys *System) c2d(dt float64, opts C2DOptions) (*System, error) {
	out, err := sys.c2dUnchecked(dt, opts)
	if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		return nil, err
	}
	if ferr := finiteConvertedModel(out); ferr != nil {
		return nil, ferr
	}
	return out, err
}

// c2dUnguarded is C2D without the check of its result, for time responses: a
// diverging plant's non-finite samples are reported as an overflow of the
// response, not of a model.
func (sys *System) c2dUnguarded(dt float64, opts C2DOptions) (*System, error) {
	if err := requireFiniteSystem("C2D", sys); err != nil {
		return nil, err
	}
	out, err := sys.c2dUnchecked(dt, opts)
	if err != nil {
		return keepUnverified(out, err), fmt.Errorf("C2D: %w", err)
	}
	return out, nil
}

func (sys *System) c2dUnchecked(dt float64, opts C2DOptions) (*System, error) {
	if sys.IsDiscrete() {
		return nil, fmt.Errorf("system already discrete: %w", ErrWrongDomain)
	}
	opts, err := normalizeC2DOptions(dt, opts)
	if err != nil {
		return nil, err
	}
	plan, err := newC2DPlan(sys, dt, opts)
	if err != nil {
		return nil, err
	}
	out, err := plan.run()
	if err != nil {
		return keepUnverified(out, err), err
	}
	if opts.Method == C2DMethodMatched {
		return out, nil
	}
	return out, illConditionedFold(sys)
}

// foldMaxCond is the condition of the equilibrated E above which a model
// converted as E⁻¹A is returned unverified.
const foldMaxCond = 1e8

// illConditionedFold reports a full-rank E whose inverse loses more than
// about 1e-6 of the converted model.
func illConditionedFold(sys *System) error {
	if !sys.IsDescriptor() {
		return nil
	}
	var lu mat.LU
	lu.Factorize(sys.E)
	if lu.Cond() < foldMaxCond || eRankDeficient(sys.E, &lu) {
		return nil
	}
	e := mat.DenseCopyOf(sys.E)
	n, _ := e.Dims()
	for range 3 {
		for _, rows := range []bool{true, false} {
			for i := range n {
				line := e.Slice(i, i+1, 0, n).(*mat.Dense)
				if !rows {
					line = e.Slice(0, n, i, i+1).(*mat.Dense)
				}
				if peak := mat.Max(absOf(line)); peak > 0 {
					line.Scale(1/peak, line)
				}
			}
		}
	}
	lu.Factorize(e)
	if lu.Cond() < foldMaxCond {
		return nil
	}
	return fmt.Errorf("E has condition %.2g: %w", lu.Cond(), ErrAccuracyUnverified)
}

func absOf(m *mat.Dense) *mat.Dense {
	var out mat.Dense
	out.Apply(func(_, _ int, v float64) float64 { return math.Abs(v) }, m)
	return &out
}

// ioDelayFreeCore returns sys without its I/O delays (Delay, InputDelay,
// OutputDelay) when it has no LFT; otherwise sys itself.
func ioDelayFreeCore(sys *System) *System {
	if sys.LFT != nil {
		return sys
	}
	core := *sys
	core.Delay, core.InputDelay, core.OutputDelay = nil, nil, nil
	return &core
}

func finiteConvertedModel(out *System) error {
	if err := finiteSystemMatrices("result", out, ErrOverflow); err != nil {
		return err
	}
	if !allFinite(out.InputDelay) || !allFinite(out.OutputDelay) ||
		out.Delay != nil && !allFiniteDense(out.Delay) ||
		out.LFT != nil && !allFinite(out.LFT.Tau) {
		return fmt.Errorf("result: delay exceeds float64 range: %w", ErrOverflow)
	}
	return nil
}

// discretizeZOH converts a model without internal delays; its I/O delays must
// be whole samples.
func (sys *System) discretizeZOH(dt float64) (*System, error) {
	ad, bd := zohHold(sys.A, sys.B, dt)
	return sys.convertedModel(ad, bd, denseCopy(sys.C), denseCopy(sys.D), dt)
}

// convertedModel attaches the names and the delays of sys, in samples, to
// its conversion at dt.
func (sys *System) convertedModel(a, b, c, d *mat.Dense, dt float64) (*System, error) {
	out, err := newDelayConversionPolicy(dt).applyDiscreteDelayFields(&System{A: a, B: b, C: c, D: d, Dt: dt}, sys)
	if err != nil {
		return nil, err
	}
	propagateNames(out, sys)
	return out, nil
}

// discretizeFOH interpolates the input linearly between samples. The discrete
// state is x(k·dt) − Γ₁·u[k]; Γ₀ and Γ₁ are those of fohHold.
func (sys *System) discretizeFOH(dt float64) (out *System, g0, g1 *mat.Dense, err error) {
	n, m, p := sys.Dims()
	ad, g0, g1 := fohHold(sys.A, sys.B, dt)
	b, d := newDense(n, m), denseCopy(sys.D)
	if n > 0 && m > 0 {
		b.Mul(ad, g1)
		b.Sub(b, g1)
		b.Add(b, g0)
		if p > 0 {
			var feed mat.Dense
			feed.Mul(sys.C, g1)
			d.Add(d, &feed)
		}
	}
	out, err = sys.convertedModel(ad, b, denseCopy(sys.C), d, dt)
	return out, g0, g1, err
}

func (sys *System) discretizeImpulse(dt float64) (*System, error) {
	n, m, p := sys.Dims()
	ad := expm(sys.A, dt)
	b, d := newDense(n, m), newDense(p, m)
	if n > 0 && m > 0 {
		b.Mul(ad, sys.B)
		b.Scale(dt, b)
		if p > 0 {
			d.Mul(sys.C, sys.B)
			d.Scale(dt, d)
		}
	}
	return sys.convertedModel(ad, b, denseCopy(sys.C), d, dt)
}

func (sys *System) discretizeTustin(dt, prewarp float64) (*System, error) {
	if sys.IsDiscrete() {
		return nil, fmt.Errorf("system already discrete: %w", ErrWrongDomain)
	}
	beta, err := tustinBeta(dt, prewarp)
	if err != nil {
		return nil, err
	}
	a, b, c, d, err := sys.bilinear(beta, false)
	if err != nil {
		return nil, err
	}
	return sys.convertedModel(a, b, c, d, dt)
}

func (sys *System) undiscretizeTustin(prewarp float64) (*System, error) {
	if sys.IsContinuous() {
		return nil, fmt.Errorf("system already continuous: %w", ErrWrongDomain)
	}
	beta, err := tustinBeta(sys.Dt, prewarp)
	if err != nil {
		return nil, err
	}
	a, b, c, d, err := sys.bilinear(beta, true)
	if err != nil {
		return nil, err
	}
	return sys.continuousModel(a, b, c, d), nil
}

// bilinear substitutes s = β(z−1)/(z+1), or its inverse, in sys without its
// delays. With W the inverse of βI − A,
//
//	Ad = I + 2WA, Bd = 2WB, Cd = C + CWA, Dd = D + CWB,
//
// and with W the inverse of A + I
//
//	Ac = β·W(A − I), Bc = βWB, Cc = C(I − W(A − I)), Dc = D − CWB.
//
// The differences from I keep slow poles accurate and integrators exact.
func (sys *System) bilinear(beta float64, inverse bool) (a, b, c, d *mat.Dense, err error) {
	n, m, p := sys.Dims()
	b, c, d = denseCopy(sys.B), denseCopy(sys.C), denseCopy(sys.D)
	if n == 0 {
		return newDense(0, 0), b, c, d, nil
	}
	pencil, x := mat.NewDense(n, n, nil), mat.NewDense(n, n, nil)
	pole := 0.0
	if inverse {
		pole = 1
	}
	// Rows scaled to unit size keep the slow states of a stiff model accurate.
	scale := make([]float64, n)
	ar := sys.A.RawMatrix()
	for i := range n {
		src, pr, xr := ar.Data[i*ar.Stride:][:n], pencil.RawRowView(i), x.RawRowView(i)
		copy(xr, src)
		if inverse {
			copy(pr, src)
			pr[i]++
			xr[i]--
		} else {
			for j, v := range src {
				pr[j] = -v
			}
			pr[i] = beta - src[i]
		}
		peak := 0.0
		for _, v := range pr {
			peak = max(peak, math.Abs(v))
		}
		_, e := math.Frexp(peak)
		f := math.Ldexp(1, min(-e, 1000))
		scale[i] = f
		for j := range pr {
			pr[j] *= f
			xr[j] *= f
		}
		for j := range m {
			b.Set(i, j, b.At(i, j)*f)
		}
	}
	var lu mat.LU
	lu.Factorize(pencil)
	if luNearSingular(&lu) {
		return nil, nil, nil, nil, fmt.Errorf("tustin: a pole at the singular point of the transform: %w", ErrSingularTransform)
	}
	if err := lu.SolveTo(x, false, x); err != nil {
		return nil, nil, nil, nil, fmt.Errorf("tustin: %w", ErrSingularTransform)
	}
	rows, cols := integratorStates(sys.A, pole)
	for i := range rows {
		for j := range rows {
			if rows[i] || cols[j] {
				x.Set(i, j, 0)
			}
		}
	}
	if m > 0 {
		if err := lu.SolveTo(b, false, denseCopy(b)); err != nil {
			return nil, nil, nil, nil, fmt.Errorf("tustin: %w", ErrSingularTransform)
		}
	}
	var feed mat.Dense
	if m > 0 && p > 0 {
		feed.Mul(sys.C, b)
	}
	if p > 0 {
		// Solved from the right, c reproduces sys.C through the state map.
		var row mat.Dense
		if err := lu.SolveTo(&row, true, sys.C.T()); err != nil {
			return nil, nil, nil, nil, fmt.Errorf("tustin: %w", ErrSingularTransform)
		}
		gain := beta
		if inverse {
			gain = 2
		}
		for j := range n {
			for i := range p {
				if cols == nil || !cols[j] {
					c.Set(i, j, gain*row.At(j, i)*scale[j])
				}
			}
		}
	}
	if inverse {
		x.Scale(beta, x)
		if m > 0 {
			b.Scale(beta, b)
		}
		if m > 0 && p > 0 {
			d.Sub(d, &feed)
		}
		return x, b, c, d, nil
	}
	for i := range n {
		row := x.RawRowView(i)
		for j := range row {
			row[j] *= 2
		}
		row[i]++
	}
	if m > 0 {
		b.Scale(2, b)
	}
	if m > 0 && p > 0 {
		d.Add(d, &feed)
	}
	return x, b, c, d, nil
}

// integratorStates marks the rows and the columns of the square a that are
// exactly pole·e_i: an integrator fed only by inputs, and one that feeds no
// other state. rows is nil when there is none.
func integratorStates(a *mat.Dense, pole float64) (rows, cols []bool) {
	n, _ := a.Dims()
	rows, cols = make([]bool, n), make([]bool, n)
	for j := range cols {
		cols[j] = true
	}
	found := false
	for i := range n {
		rows[i] = true
		for j, v := range a.RawRowView(i) {
			want := 0.0
			if i == j {
				want = pole
			}
			if v != want {
				rows[i], cols[j] = false, false
			}
		}
		found = found || rows[i]
	}
	if !found && !slices.Contains(cols, true) {
		return nil, nil
	}
	return rows, cols
}

// C2DOptions mirrors MATLAB c2dOptions; see
// https://www.mathworks.com/help/control/ref/c2doptions.html. Zero values
// select the MATLAB defaults: Method "" is zero-order hold, ThiranOrder 0
// rounds fractional delays to the nearest sample (tustin and matched only),
// DelayModeling "" models extra delays as internal delays, PrewarpFrequency 0
// (rad/s, tustin only, below Nyquist) disables prewarping, and FitOrder 0
// ("auto") fits least-squares models of the source order n. Above the
// minimal order the fit keeps a redundant near-cancelling pole-zero pair
// whose pole is not imposed stable and can land on or beyond z = −1, as
// MATLAB's can; the MATLAB remedy, reducing FitOrder (or the model, with
// minreal), applies to such unstable poles and z = −1 cancellations.
type C2DOptions struct {
	Method           C2DMethod
	ThiranOrder      int
	DelayModeling    C2DDelayModeling
	PrewarpFrequency float64
	FitOrder         int
}

// C2DMethod names a continuous/discrete conversion method, as the MATLAB
// c2d, d2c and d2d method strings. The empty method selects C2DMethodZOH.
type C2DMethod string

const (
	// C2DMethodZOH assumes piecewise-constant inputs (zero-order hold).
	C2DMethodZOH C2DMethod = "zoh"
	// C2DMethodTustin is the bilinear approximation, optionally prewarped.
	C2DMethodTustin C2DMethod = "tustin"
	// C2DMethodFOH assumes piecewise-linear inputs (triangle approximation).
	C2DMethodFOH C2DMethod = "foh"
	// C2DMethodImpulse is impulse-invariant discretization (c2d only).
	C2DMethodImpulse C2DMethod = "impulse"
	// C2DMethodMatched is zero-pole matching (SISO only).
	C2DMethodMatched C2DMethod = "matched"
	// C2DMethodLeastSquares fits the frequency response up to Nyquist (c2d,
	// SISO only). C2D returns the fit as MATLAB does; C2DFit also reports
	// its quality. A fit through a descriptor pencil returns
	// ErrAccuracyUnverified with the model from both.
	C2DMethodLeastSquares C2DMethod = "least-squares"
)

// C2DDelayModeling selects how C2D models delays that become extra
// discrete delays, as the MATLAB c2dOptions DelayModeling option. The empty
// value selects C2DDelayModelingInternal, the MATLAB default.
type C2DDelayModeling string

const (
	// C2DDelayModelingState models extra delays as additional states.
	C2DDelayModelingState C2DDelayModeling = "state"
	// C2DDelayModelingInternal models extra delays as internal delays.
	C2DDelayModelingInternal C2DDelayModeling = "delay"
)

func mergeDelays(existing, decomposed []float64) []float64 {
	if decomposed == nil {
		return existing
	}
	allZero := true
	for _, v := range decomposed {
		if v != 0 {
			allZero = false
			break
		}
	}
	if allZero {
		return existing
	}
	n := len(decomposed)
	out := make([]float64, n)
	copy(out, decomposed)
	for i := range existing {
		if i < n {
			out[i] += existing[i]
		}
	}
	return out
}

func convertSliceDelayToDiscrete(delay []float64, dt float64, thiranOrder int) ([]float64, error) {
	if delay == nil {
		return nil, nil
	}
	out := make([]float64, len(delay))
	for i, tau := range delay {
		if tau == 0 {
			continue
		}
		samples := tau / dt
		rounded := math.Round(samples)
		if math.Abs(samples-rounded) < 1e-9 {
			out[i] = rounded
		} else if thiranOrder > 0 {
			out[i] = 0
		} else {
			return nil, fmt.Errorf("delay[%d]=%g not integer multiple of dt=%g: %w",
				i, tau, dt, ErrFractionalDelay)
		}
	}
	return out, nil
}

func convertSliceDelayToContinuous(delay []float64, dt float64) []float64 {
	if delay == nil {
		return nil
	}
	out := make([]float64, len(delay))
	for i, d := range delay {
		out[i] = d * dt
	}
	return out
}

// D2COptions mirrors MATLAB d2cOptions. The zero Method selects zero-order
// hold, the MATLAB default; PrewarpFrequency is in rad/s, applies only to
// Tustin, and must be below Nyquist.
type D2COptions struct {
	Method           C2DMethod
	PrewarpFrequency float64
}

// D2C converts a discrete-time model to continuous time, as MATLAB
// sysc = d2c(sysd,opts); see
// https://www.mathworks.com/help/control/ref/dynamicsystem.d2c.html.
// Methods are zoh (the zero-value default), tustin, foh and matched.
// Delays of k samples become delays of k·Ts seconds; internal delays stay
// internal, inverting C2D, except that matched rejects them as MATLAB does.
// Zero-order hold adds a state for each negative real pole, as MATLAB does.
// Matched maps poles and zeros by s = log(z)/Ts, drops zeros at z = −1, and
// matches the gain as C2D does. Descriptor models and overflow are treated
// as in C2D. An already continuous model returns ErrWrongDomain.
func (sys *System) D2C(opts D2COptions) (*System, error) {
	if err := requireFiniteSystem("D2C", sys); err != nil {
		return nil, err
	}
	out, err := sys.d2c(opts)
	if err != nil {
		return keepUnverified(out, err), fmt.Errorf("D2C: %w", err)
	}
	return out, nil
}

// d2c is shared by D2C, D2CMap and D2D.
func (sys *System) d2c(opts D2COptions) (*System, error) {
	plan, err := newD2CPlan(sys, opts)
	if err != nil {
		return nil, err
	}
	out, err := plan.run()
	if err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		return nil, err
	}
	if ferr := finiteConvertedModel(out); ferr != nil {
		return nil, ferr
	}
	if err == nil && opts.Method != C2DMethodMatched {
		err = illConditionedFold(sys)
	}
	return out, err
}

// continuousModel attaches the names and the delays of the discrete sys, in
// seconds, to its conversion.
func (sys *System) continuousModel(a, b, c, d *mat.Dense) *System {
	out := &System{A: a, B: b, C: c, D: d}
	newDelayConversionPolicy(sys.Dt).applyContinuousDelayFields(out, sys)
	propagateNames(out, sys)
	return out
}

func (sys *System) d2cZOH() (*System, error) {
	n, m, p := sys.Dims()
	if n == 0 {
		return sys.continuousModel(newDense(0, 0), denseCopy(sys.B), denseCopy(sys.C), denseCopy(sys.D)), nil
	}
	l, g, err := zohLog(sys.A, sys.B)
	if err != nil {
		return nil, fmt.Errorf("zoh: %w", err)
	}
	a, im := mat.NewDense(n, n, nil), mat.NewDense(n, n, nil)
	b, ib := newDense(n, m), newDense(n, m)
	for i := range n {
		for j, v := range l[i] {
			a.Set(i, j, real(v)/sys.Dt)
			im.Set(i, j, imag(v)/sys.Dt)
		}
		for j, v := range g[i] {
			b.Set(i, j, real(v)/sys.Dt)
			ib.Set(i, j, imag(v)/sys.Dt)
		}
	}
	negative, err := negativeRealPoles(sys)
	if err != nil {
		return nil, err
	}
	if negative == 0 {
		return sys.continuousModel(a, b, denseCopy(sys.C), denseCopy(sys.D)), nil
	}
	// The logarithm is A + i·N with N nonzero only on the invariant subspace
	// Q of the negative poles. The real part of the complex state and Qᵀ
	// times the imaginary one form a real model, which starts from [x; 0].
	var svd mat.SVD
	if !svd.Factorize(im, mat.SVDThin) {
		return nil, fmt.Errorf("zoh: negative poles: %w", ErrSchurFailed)
	}
	var u mat.Dense
	svd.UTo(&u)
	q := u.Slice(0, n, 0, negative)
	total := n + negative
	A, B, C := mat.NewDense(total, total, nil), newDense(total, m), newDense(p, total)
	var nq, qn, aq, qaq mat.Dense
	nq.Mul(im, q)
	nq.Scale(-1, &nq)
	qn.Mul(q.T(), im)
	aq.Mul(a, q)
	qaq.Mul(q.T(), &aq)
	setBlock(A, 0, 0, a)
	setBlock(A, 0, n, &nq)
	setBlock(A, n, 0, &qn)
	setBlock(A, n, n, &qaq)
	if m > 0 {
		var qb mat.Dense
		qb.Mul(q.T(), ib)
		setBlock(B, 0, 0, b)
		setBlock(B, n, 0, &qb)
	}
	if p > 0 {
		setBlock(C, 0, 0, sys.C)
	}
	out := sys.continuousModel(A, B, C, denseCopy(sys.D))
	out.StateName = nil
	if len(sys.StateName) > 0 {
		out.StateName = append(copyStringSlice(sys.StateName), make([]string, negative)...)
		for i := range negative {
			out.StateName[n+i] = fmt.Sprintf("alias_%d", i+1)
		}
	}
	return out, nil
}

func negativeRealPoles(sys *System) (int, error) {
	poles, err := sys.Poles()
	if err != nil {
		return 0, err
	}
	count := 0
	for _, z := range poles {
		if imag(z) == 0 && real(z) < 0 {
			count++
		}
	}
	return count, nil
}

func (sys *System) d2cFOH() (*System, error) {
	n, m, p := sys.Dims()
	b, d := denseCopy(sys.B), denseCopy(sys.D)
	if n == 0 {
		return sys.continuousModel(newDense(0, 0), b, denseCopy(sys.C), d), nil
	}
	if negative, err := negativeRealPoles(sys); err != nil {
		return nil, err
	} else if negative > 0 {
		return nil, fmt.Errorf("foh: a pole on the negative real axis has no real logarithm: %w", ErrSingularTransform)
	}
	l, _, err := zohLog(sys.A, nil)
	if err != nil {
		return nil, fmt.Errorf("foh: %w", err)
	}
	a := mat.NewDense(n, n, nil)
	for i := range n {
		for j, v := range l[i] {
			a.Set(i, j, real(v)/sys.Dt)
		}
	}
	if err := finiteDense("foh", "A", a, ErrOverflow); err != nil {
		return nil, err
	}
	if m > 0 {
		ad, k0, k1 := fohHold(a, eyeDense(n), sys.Dt)
		var kernel mat.Dense
		kernel.Mul(ad, k1)
		kernel.Sub(&kernel, k1)
		kernel.Add(&kernel, k0)
		var lu mat.LU
		lu.Factorize(&kernel)
		if err := lu.SolveTo(b, false, sys.B); err != nil {
			return nil, fmt.Errorf("foh: input reconstruction is singular: %w", ErrSingularTransform)
		}
		if p > 0 {
			var gamma, feed mat.Dense
			gamma.Mul(k1, b)
			feed.Mul(sys.C, &gamma)
			d.Sub(d, &feed)
		}
	}
	return sys.continuousModel(a, b, denseCopy(sys.C), d), nil
}

// D2DOptions mirrors MATLAB d2dOptions. The zero Method selects zero-order
// hold, the MATLAB default; PrewarpFrequency is in rad/s and applies only to
// Tustin.
type D2DOptions struct {
	Method           C2DMethod
	PrewarpFrequency float64
}

// D2D resamples a discrete-time model to sample time dt, as MATLAB
// sys1 = d2d(sys,Ts,opts); see
// https://www.mathworks.com/help/control/ref/dynamicsystem.d2d.html. It
// converts with D2C and back with C2D using opts.Method, which must be zoh
// (the zero-value default) or tustin; a same-rate request returns a copy.
func (sys *System) D2D(dt float64, opts D2DOptions) (*System, error) {
	if err := requireFiniteSystem("D2D", sys); err != nil {
		return nil, err
	}
	out, err := sys.d2d(dt, C2DOptions{Method: opts.Method, PrewarpFrequency: opts.PrewarpFrequency})
	if err != nil {
		return keepUnverified(out, err), fmt.Errorf("D2D: %w", err)
	}
	return out, nil
}

func (sys *System) d2d(dt float64, opts C2DOptions) (*System, error) {
	if sys.IsContinuous() {
		return nil, fmt.Errorf("system is continuous: %w", ErrWrongDomain)
	}
	if err := validateConversionSampleTime(sys.Dt); err != nil {
		return nil, err
	}
	opts, err := normalizeC2DOptions(dt, opts)
	if err != nil {
		return nil, err
	}
	if opts.Method != C2DMethodZOH && opts.Method != C2DMethodTustin {
		return nil, fmt.Errorf("unsupported method %q: %w", opts.Method, ErrInvalidConversionOptions)
	}
	if err := validatePrewarp(sys.Dt, opts.Method, opts.PrewarpFrequency); err != nil {
		return nil, err
	}
	if math.Abs(dt-sys.Dt) < 1e-14*math.Max(dt, sys.Dt) {
		return sys.Copy(), nil
	}
	cont, unverified := sys.d2c(D2COptions{Method: opts.Method, PrewarpFrequency: opts.PrewarpFrequency})
	if unverified != nil && !errors.Is(unverified, ErrAccuracyUnverified) {
		return nil, unverified
	}
	out, err := cont.c2d(dt, opts)
	if err != nil {
		return nil, err
	}
	propagateNames(out, sys)
	if n, _, _ := out.Dims(); len(out.StateName) != n {
		out.StateName = nil
	}
	return out, unverified
}
