package controlsys

import (
	"context"
	"fmt"
	"math"
	"math/cmplx"
	"slices"
	"sort"
)

// TunePIDFRD is TunePID on measured SISO frequency data, interpolated in log
// frequency and never extrapolated for the margins. A zero CrossoverFrequency
// starts at the geometric mean of the band. A sample at ω = 0, whose response
// must be real, gives the DC gain.
//
// Samples cannot prove a closed loop stable, so every design comes with an
// error wrapping ErrAccuracyUnverified, where MATLAB pidtune returns it
// without one. Unless UnstablePoles is positive, candidates must pass a
// Nyquist count on the samples that takes the plant for stable, as MATLAB
// does; when none passes, or the low end of the data shows no DC gain or
// asymptote to count from, a looser count is used and Evidence.Warnings says
// so. Other errors follow TunePID and come with a nil result.
func TunePIDFRD(ctx context.Context, frd *FRD, family PidtuneType, o PIDTuningOptions) (*PIDTuningResult, error) {
	if ctx == nil {
		return nil, fmt.Errorf("TunePIDFRD: nil context: %w", ErrInvalidArgument)
	}
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("TunePIDFRD: %w", err)
	}
	invalid := func(detail string) error {
		return fmt.Errorf("TunePIDFRD: %s: %w", detail, ErrInvalidArgument)
	}
	if frd == nil || len(frd.Omega) < 3 || len(frd.Omega) > 10001 || len(frd.Response) != len(frd.Omega) || frd.Omega[0] != 0 && len(frd.Omega) > 10000 {
		return nil, invalid("require 3..10000 matched frequency samples")
	}
	if !finitePID(frd.Dt) || frd.Dt < 0 {
		return nil, invalid("invalid sample time")
	}
	for k, w := range frd.Omega {
		if !finitePID(w) || w < 0 || k > 0 && w <= frd.Omega[k-1] {
			return nil, invalid("frequencies must be finite, nonnegative, strictly increasing")
		}
		if frd.Dt > 0 && w >= math.Pi/frd.Dt {
			return nil, invalid("samples must be below Nyquist")
		}
		if len(frd.Response[k]) != 1 || len(frd.Response[k][0]) != 1 || !pidFiniteComplex(frd.Response[k][0][0]) {
			return nil, invalid("responses must be finite SISO values")
		}
	}
	if frd.Omega[0] == 0 {
		if len(frd.Omega) < 4 {
			return nil, invalid("require 3..10000 matched frequency samples above DC")
		}
		if g := frd.Response[0][0][0]; !(math.Abs(imag(g)) <= 1e-8*cmplx.Abs(g)) {
			return nil, invalid("DC response must be real")
		}
	}
	if o.UnstablePoles != nil && (*o.UnstablePoles < 0 || *o.UnstablePoles > 256) {
		return nil, invalid("unstable pole count must be 0..256 or unknown")
	}
	// Own the sampled snapshot while evaluating; callers may reuse their source.
	data := frd.Copy()
	pos, _, _ := pidTuningFRDSplitDC(data)
	wc := geoMean(pos.Omega[0], pos.Omega[len(pos.Omega)-1])
	warnings := []string{"Finite measured frequency coverage cannot certify global closed-loop stability or provide time responses."}
	if o.UnstablePoles == nil {
		warnings = append(warnings, "Unstable open-loop pole count is unknown.")
	} else {
		warnings = append(warnings, fmt.Sprintf("User-supplied unstable open-loop pole count: %d; unmeasured endpoint behavior remains unknown.", *o.UnstablePoles))
	}
	for k := 1; k < len(pos.Omega); k++ {
		if pos.Omega[k]/pos.Omega[k-1] > 1.2 {
			warnings = append(warnings, "Sparse frequency coverage may hide resonances and phase rotations; inspect measured resolution.")
			break
		}
	}
	p, certify := newPIDFRDPlant(data, o.UnstablePoles)
	t := &pidTuner{op: "TunePIDFRD", lo: p.low, hi: p.high, warnings: warnings, grid: newPIDDataGrid(p)}
	if err := t.setOptions(p.dt, family, o); err != nil {
		return nil, err
	}
	t.screen = func(float64) (func(*PID2) (bool, error), PIDStabilityEvidence, error) {
		if !certify {
			return nil, PIDStabilitySampledOnly, nil
		}
		return func(c *PID2) (bool, error) {
			stable, known := pidTuningFRDNyquistCount(*c, p)
			return stable && known, nil
		}, PIDStabilitySampledOnly, nil
	}
	res, err := t.tune(ctx, wc)
	if err != nil {
		return nil, err
	}
	note := "The design passed a Nyquist count on the samples, which cannot rule out a resonance between them or above the band."
	if !certify {
		note = "The samples show no DC gain or low-frequency asymptote of a stable plant to anchor a Nyquist count, so the closed loop may be unstable."
	}
	res.Evidence.Warnings = append(res.Evidence.Warnings, note)
	return res, fmt.Errorf("TunePIDFRD: stability not certified: %w", ErrAccuracyUnverified)
}

func newPIDDataGrid(p pidFRDPlant) *pidLoopGrid {
	q := newPIDLoopGrid(p.dt, p.low, p.high, 0, nil, p.at)
	w := slices.Concat(q.w, p.samples)
	q.w, q.g = nil, nil
	q.sample(w)
	return q
}

// pidFRDPlant is measured data with what its ends show of the plant beyond
// the band.
type pidFRDPlant struct {
	dt, low, high float64
	at            func(float64) complex128
	samples       []float64
	// dcGain, if nonzero, is the DC gain of a plant assumed stable and
	// highGain its response at high.
	dcGain   float64
	highGain complex128
	// When dcGain is 0, lowAnchor marks a low end G ≈ K·(jω)^lowOrder.
	lowAnchor bool
	lowOrder  int
	// markov, if nonzero, is lim sG(s) that continuous data show at their
	// top, and markovSpread its change over the top half decade.
	markov, markovSpread float64
}

// pidTuningFRDSplitDC returns data without a sample at ω = 0, and that
// sample's response and true when it has one.
func pidTuningFRDSplitDC(data *FRD) (pos *FRD, dc complex128, ok bool) {
	if data.Omega[0] != 0 {
		return data, 0, false
	}
	return &FRD{Omega: data.Omega[1:], Response: data.Response[1:], Dt: data.Dt}, data.Response[0][0][0], true
}

// pidTuningFRDSampledDC returns the real DC gain of a sample at ω = 0, 0
// when it is at rounding of the sampled peak, and true when data have one.
func pidTuningFRDSampledDC(data *FRD) (float64, bool) {
	_, dc, ok := pidTuningFRDSplitDC(data)
	if !ok {
		return 0, false
	}
	peak := 0.
	for _, r := range data.Response {
		peak = math.Max(peak, cmplx.Abs(r[0][0]))
	}
	if cmplx.Abs(dc) <= 1e3*0x1p-52*peak {
		return 0, true
	}
	return real(dc), true
}

// newPIDFRDPlant interpolates data it owns and, unless the plant has unstable
// poles, reads off the ends a Nyquist count needs: the DC gain, sampled or
// extrapolated, else the order of the low-end asymptote, and the Markov end of
// continuous data. certify reports that the low end anchors the count.
func newPIDFRDPlant(full *FRD, unstablePoles *int) (p pidFRDPlant, certify bool) {
	data, _, _ := pidTuningFRDSplitDC(full)
	n := len(data.Omega) - 1
	p = pidFRDPlant{dt: data.Dt, low: data.Omega[0], high: data.Omega[n], samples: data.Omega}
	p.highGain = data.Response[n][0][0]
	p.at = func(w float64) complex128 {
		if w <= p.low {
			return data.Response[0][0][0]
		}
		if w >= p.high {
			return p.highGain
		}
		k := sort.SearchFloat64s(data.Omega, w)
		if data.Omega[k] == w {
			return data.Response[k][0][0]
		}
		alpha := math.Log(w/data.Omega[k-1]) / math.Log(data.Omega[k]/data.Omega[k-1])
		return complex(1-alpha, 0)*data.Response[k-1][0][0] + complex(alpha, 0)*data.Response[k][0][0]
	}
	if unstablePoles != nil && *unstablePoles != 0 {
		return p, false
	}
	dc, sampled := pidTuningFRDSampledDC(full)
	if sampled && dc != 0 {
		p.dcGain = dc
	} else {
		p.dcGain = pidTuningFRDStrictDCGain(data, p.at)
	}
	if p.dcGain == 0 {
		p.lowOrder, p.lowAnchor = pidTuningFRDLowOrder(data, p.at)
	}
	if data.Dt == 0 {
		p.markov, p.markovSpread = pidTuningFRDMarkov(data, p.at)
	}
	return p, p.dcGain != 0 || p.lowAnchor
}

// pidTuningFRDMarkov returns m = lim sG(s) that continuous sampled data
// show at their top, as a relative-degree-one plant leaves it, with spread
// the change of jω·G over the top half decade, or 0, 0 when they show none:
// there the log slope of |G| must stay within 0.1 of −1 and jω·G within 30°
// of one side of the real axis at both ends.
func pidTuningFRDMarkov(data *FRD, at func(float64) complex128) (m, spread float64) {
	low, high := data.Omega[0], data.Omega[len(data.Omega)-1]
	w1 := math.Max(high/math.Sqrt(10), low)
	if !(w1 < high) {
		return 0, 0
	}
	g1, g2 := complex(0, w1)*at(w1), complex(0, high)*at(high)
	if g1 == 0 || g2 == 0 {
		return 0, 0
	}
	slope := math.Log(cmplx.Abs(g2)/cmplx.Abs(g1))/math.Log(high/w1) - 1
	if !(math.Abs(slope+1) <= .1) || !(math.Abs(imag(g1)) <= .5*cmplx.Abs(g1)) || !(math.Abs(imag(g2)) <= .5*cmplx.Abs(g2)) || real(g1)*real(g2) <= 0 {
		return 0, 0
	}
	return real(g2), math.Abs(real(g2 - g1))
}

// pidTuningFRDLowOrder returns n of a low end G ≈ K·(jω)^n, K real, that
// sampled data show, with ok false when they show none: over the lowest
// quarter decade the log slope of |G| must stay within 0.25 of n, n in ±1
// or ±2, and G/jⁿ within 30° of one side of the real axis, as an
// integrating or differentiating low end leaves it, turning toward that
// axis as ω falls (pidTuningFRDHeadsToAxis).
func pidTuningFRDLowOrder(data *FRD, at func(float64) complex128) (n int, ok bool) {
	low, high := data.Omega[0], data.Omega[len(data.Omega)-1]
	w2 := math.Min(low*math.Pow(10, .25), high)
	g1, g2 := data.Response[0][0][0], at(w2)
	if !(w2 > low) || g1 == 0 || g2 == 0 {
		return 0, false
	}
	slope := math.Log(cmplx.Abs(g2)/cmplx.Abs(g1)) / math.Log(w2/low)
	r := math.Round(slope)
	if !(math.Abs(slope) > .75 && math.Abs(r) <= 2 && math.Abs(slope-r) <= .25) {
		return 0, false
	}
	j := cmplx.Pow(1i, complex(r, 0))
	h1, h2 := g1/j, g2/j
	if math.Abs(imag(h1)) <= .5*cmplx.Abs(h1) && math.Abs(imag(h2)) <= .5*cmplx.Abs(h2) && real(h1)*real(h2) > 0 && pidTuningFRDHeadsToAxis(h1, h2) && pidTuningFRDHiddenTurn(data, at, int(r)) <= math.Pi/180 {
		return int(r), true
	}
	return 0, false
}

// pidTuningFRDHeadsToAxis reports whether h, at the lowest sample h1 and a
// quarter decade up h2 on one side of the real axis, turns no further from
// it toward the lower one, within half a degree, as an end analytic in ω
// does, whose phase off its asymptote vanishes with ω. An integrator, or a
// pole or zero, hidden below the band by a zero or pole near it turns h
// away from the axis as ω falls, as the turn of (jω + z)/jω grows there.
func pidTuningFRDHeadsToAxis(h1, h2 complex128) bool {
	sign := complex(math.Copysign(1, real(h1)), 0)
	return math.Abs(cmplx.Phase(sign*h1)) <= math.Abs(cmplx.Phase(sign*h2))+math.Pi/360
}

// pidTuningFRDHiddenTurn returns |c| for the fit φ = a·x + b·x³ + c/x, x =
// ω/low, of the phase of sign·G/jⁿ, n the low end's order, at the lowest
// sample and a quarter and half decade up: an end analytic at ω = 0 has
// an odd phase, c = 0, while a pole and zero pair z below the band, as an
// integrator behind a zero, adds ±z/ω, c = ±z/low. With less than that
// half decade sampled it is +Inf.
func pidTuningFRDHiddenTurn(data *FRD, at func(float64) complex128, n int) float64 {
	low, high := data.Omega[0], data.Omega[len(data.Omega)-1]
	if !(low*math.Sqrt(10) <= high) {
		return math.Inf(1)
	}
	j := cmplx.Pow(1i, complex(float64(n), 0))
	sign := complex(math.Copysign(1, real(data.Response[0][0][0]/j)), 0)
	var a [3][4]float64
	for i, x := range []float64{1, math.Pow(10, .25), math.Sqrt(10)} {
		a[i] = [4]float64{x, x * x * x, 1 / x, cmplx.Phase(sign * at(low*x) / j)}
	}
	for c := range 3 {
		p := c
		for r := c + 1; r < 3; r++ {
			if math.Abs(a[r][c]) > math.Abs(a[p][c]) {
				p = r
			}
		}
		a[c], a[p] = a[p], a[c]
		for r := range 3 {
			if r != c {
				f := a[r][c] / a[c][c]
				for k := c; k < 4; k++ {
					a[r][k] -= f * a[c][k]
				}
			}
		}
	}
	return math.Abs(a[2][3] / a[2][2])
}

// pidTuningFRDStrictDCGain is pidTuningFRDDCGain for the strict count: the
// lowest quarter decade must be flat as there, and its phase must head to
// the real axis as ω falls (pidTuningFRDHeadsToAxis), so a DC look an
// integrator hidden behind a zero just below the band gives is not taken;
// past the quarter decade the flat test may fail when a phase linear in ω
// there extrapolates to within 15° of the real axis at ω = 0, as a DC end
// leaves it.
func pidTuningFRDStrictDCGain(data *FRD, at func(float64) complex128) float64 {
	low, high := data.Omega[0], data.Omega[len(data.Omega)-1]
	g0 := data.Response[0][0][0]
	peak := 0.
	for _, r := range data.Response {
		peak = math.Max(peak, cmplx.Abs(r[0][0]))
	}
	if cmplx.Abs(g0) <= 1e3*0x1p-52*peak {
		return 0
	}
	sign := complex(math.Copysign(1, real(g0)), 0)
	flat := func(w float64) bool {
		g := sign * at(math.Min(w, high))
		r := cmplx.Abs(g) / cmplx.Abs(g0)
		return r >= .7 && r <= 1.4 && math.Abs(cmplx.Phase(g)) <= math.Pi/4
	}
	w1, w2 := low, math.Min(low*math.Pow(10, .25), high)
	if !(w2 > w1) || !flat(w1) || !flat(w2) || !pidTuningFRDHeadsToAxis(g0, at(w2)) || pidTuningFRDHiddenTurn(data, at, 0) > math.Pi/180 {
		return 0
	}
	if flat(low * math.Sqrt(10)) {
		return real(g0)
	}
	p1, p2 := cmplx.Phase(sign*g0), cmplx.Phase(sign*at(w2))
	if p0 := p1 - (p2-p1)*w1/(w2-w1); !(math.Abs(p0) <= math.Pi/12) {
		return 0
	}
	return real(g0)
}

// pidTuningFRDTopBounded reports whether |L| above the top sample high
// stays below limit over a decade (continuous) or up to Nyquist
// (discrete), so 1 + L is taken to end at 1: c is evaluated exactly, at
// eight log-spaced points past high, and |G| extrapolated at its log slope
// from w2 to high, or, discrete, held at least |G(high)|, as a discrete
// |G| flattens toward Nyquist and a pole near z = −1 lifts it. A continuous
// ideal derivative, unbounded, is not unless |G| falls at least as
// ω^−1.5 there, as on a plant of relative degree two or more, past which
// L keeps falling.
func pidTuningFRDTopBounded(c PID2, high, w2 float64, gHigh, g2 complex128, limit float64) bool {
	if !(w2 < high) || gHigh == 0 || g2 == 0 {
		return false
	}
	slope := math.Log(cmplx.Abs(gHigh)/cmplx.Abs(g2)) / math.Log(high/w2)
	if c.Dt > 0 {
		slope = math.Max(slope, 0)
	} else if c.Tf == 0 && c.Kd != 0 && !(slope <= -1.5) {
		return false
	}
	return pidTuningFRDTopBoundedSlope(c, high, gHigh, slope, limit)
}

// pidTuningFRDTopBoundedSlope is pidTuningFRDTopBounded with |G| taken at
// the given log slope past high, whose end is ten times high (continuous)
// or Nyquist (discrete).
func pidTuningFRDTopBoundedSlope(c PID2, high float64, gHigh complex128, slope, limit float64) bool {
	end := 10 * high
	if c.Dt > 0 {
		end = math.Pi / c.Dt
	}
	for k := 1; k <= 8; k++ {
		r := math.Pow(end/high, float64(k)/8)
		if !(cmplx.Abs(gHigh)*math.Pow(r, slope)*cmplx.Abs(pidTuningFeedback(c, high*r)) < limit) {
			return false
		}
	}
	return true
}

// pidTuningFRDNyquistCount is the count without the strict plant's
// anchoring, with top reporting whether the end above the band it took is
// one the data reach.
func pidTuningFRDNyquistCount(c PID2, p pidFRDPlant) (stable, known bool) {
	if p.dcGain == 0 && !p.lowAnchor {
		return true, false
	}
	if c.Dt > 0 && c.Tf == 0 && c.Kd != 0 && c.DFormula == ForwardEuler {
		return true, false
	}
	k := c.Tf + c.Dt*pidFormulaWeight(c.DFormula)
	if c.Dt > 0 && c.Kd != 0 && k != 0 && k < c.Dt/2 {
		return false, true
	}
	circle := c.Dt > 0 && c.Kd != 0 && k == c.Dt/2
	dc := complex(p.dcGain, 0)
	gLow := p.at(p.low)
	at := func(w float64) complex128 {
		g := gLow
		if w < p.low && p.lowAnchor {
			g = gLow * complex(math.Pow(w/p.low, float64(p.lowOrder)), 0)
		} else if w < p.low {
			g = dc + (gLow-dc)*complex(w/p.low, 0)
		} else if w > p.low {
			g = p.at(w)
		}
		return 1 + g*pidTuningFeedback(c, w)
	}
	l := p.highGain * pidTuningFeedback(c, p.high)
	end, bump := complex128(1), 0.
	nearReal := math.Abs(imag(l)) <= .5*cmplx.Abs(l)
	nyquist := c.Dt > 0 && p.high*c.Dt >= .9*math.Pi
	w2 := p.samples[len(p.samples)-2]
	l2 := p.at(w2) * pidTuningFeedback(c, w2)
	falling := cmplx.Abs(l2) > cmplx.Abs(l)
	switch {
	case circle:
		i, d := pidTuningBasis(c, p.high)
		g, s := p.highGain, math.Copysign(1, c.Kd*real(p.highGain))
		if !nyquist || !(math.Abs(imag(g)) <= .5*cmplx.Abs(g)) || !(cmplx.Abs(complex(c.Kd, 0)*d) >= 2*cmplx.Abs(complex(c.Kp, 0)+complex(c.Ki, 0)*i)) || !(cmplx.Abs(l) >= 2) || s*imag(l) <= 0 {
			return false, true
		}
		end, bump = complex(0, s), -math.Pi/2
	case nyquist && nearReal:
		e1, e2 := math.Pi/c.Dt-p.high, math.Pi/c.Dt-w2
		r1, r2 := real(l), real(l2)
		r0 := (r1*e2*e2 - r2*e1*e1) / (e2*e2 - e1*e1)
		if !(math.Abs(1+r0) > .5*math.Abs(r0-r1)) {
			return false, true
		}
		end = complex(1+r0, 0)
	case c.Dt == 0 && c.Tf == 0 && c.Kd != 0 && p.markov != 0:
		// The end never anchors: L does not roll off, so a pair of damping ζ
		// anywhere above the band lifts |L| past |L(∞)| by about 1/(2ζ), a
		// crossing no sample shows; band-limited data fix neither ζ nor,
		// for |L(∞)| ≥ 1, the plant's eventual roll-off through 1.
		end = complex(1+c.Kd*p.markov, 0)
		if !(math.Abs(real(end)) > math.Abs(real(1+l-end))+2*math.Abs(c.Kd)*p.markovSpread) {
			return true, false
		}
	default:
		limit := 1.
		if cmplx.Abs(l) < 1 && !falling {
			limit = .5
		}
		if nyquist && !(cmplx.Abs(l) < 1) || !(cmplx.Abs(l) < 2) || !pidTuningFRDTopBounded(c, p.high, w2, p.highGain, p.at(w2), limit) {
			return true, false
		}
	}
	start, expected := complex(1+c.Kp*p.dcGain, 0), 0.
	w0 := 1e-6 * p.low
	if p.lowAnchor {
		coef, m, ratio := c.Kd, p.lowOrder+1, 1.
		switch {
		case c.Ki != 0:
			coef, m = c.Ki, p.lowOrder-1
			ratio = math.Abs(c.Ki) / (math.Abs(c.Kp) + math.Abs(c.Kd)*p.low + math.Abs(c.Ki)/p.low)
		case c.Kp != 0:
			coef, m = c.Kp, p.lowOrder
			ratio = math.Abs(c.Kp) / (math.Abs(c.Kp) + math.Abs(c.Kd)*p.low)
		}
		j := cmplx.Pow(1i, complex(float64(p.lowOrder), 0))
		ll := cmplx.Abs(gLow * pidTuningFeedback(c, p.low))
		switch {
		case m < 0 && ll >= 2 && (c.Kp != 0 || c.Ki != 0):
			start = complex(coef*real(gLow/j), 0) * cmplx.Pow(1i, complex(float64(m), 0))
			expected = -float64(m) * math.Pi / 2
		case m > 0 && ll <= .5 && c.Ki == 0:
		default:
			return true, false
		}
		w0 = 1e-3 * p.low * ratio
	} else if c.Ki != 0 {
		start, expected = complex(0, -c.Ki*p.dcGain), math.Pi/2
		w0 = 1e-3 * math.Min(p.low, math.Abs(c.Ki*p.dcGain)/(1+math.Abs(c.Kp*p.dcGain)))
	}
	if start == 0 || !(w0 > 0) {
		return false, true
	}
	if c.Ki == 0 && !p.lowAnchor && !(math.Abs(real(start)) > math.Abs(c.Kp)*math.Abs(real(p.at(math.Min(p.low*math.Pow(10, .25), p.high)))-p.dcGain)) {
		return false, true
	}
	turn := func(a, b complex128) float64 { return cmplx.Phase(b / a) }
	var walk func(wa, wb float64, fa, fb complex128, depth int) (float64, bool)
	walk = func(wa, wb float64, fa, fb complex128, depth int) (float64, bool) {
		if fa == 0 || fb == 0 || !pidFiniteComplex(fa) || !pidFiniteComplex(fb) {
			return 0, false
		}
		d := turn(fa, fb)
		if math.Abs(d) <= math.Pi/2 {
			return d, true
		}
		if depth == 30 {
			return 0, false
		}
		wm := geoMean(wa, wb)
		if !(wm > wa && wm < wb) {
			return 0, false
		}
		fm := at(wm)
		d1, ok := walk(wa, wm, fa, fm, depth+1)
		if !ok {
			return 0, false
		}
		d2, ok := walk(wm, wb, fm, fb, depth+1)
		return d1 + d2, ok
	}
	wPrev, fPrev := w0, at(w0)
	total := turn(start, fPrev)
	if !(math.Abs(total) < math.Pi/2) {
		return false, true
	}
	step := func(w float64, f complex128) bool {
		d, ok := walk(wPrev, w, fPrev, f, 0)
		total += d
		wPrev, fPrev = w, f
		return ok
	}
	for w := w0 * math.Sqrt(10); w < p.low; w *= math.Sqrt(10) {
		if !step(w, at(w)) {
			return false, true
		}
	}
	s := p.samples
	var f0, f1, f2, f3 complex128
	for i, w := range s {
		f0, f1, f2 = f1, f2, f3
		if i == 0 {
			f2 = at(w)
		}
		if i+1 < len(s) {
			f3 = at(s[i+1])
		}
		if w > wPrev && !step(w, f2) {
			return false, true
		}
		if i > 0 && (i > 1 || i+1 < len(s)) && (i < 2 || pidTuningFRDArcHidesZero(f1, f2, f0)) && (i+1 == len(s) || pidTuningFRDArcHidesZero(f1, f2, f3)) {
			return true, false
		}
	}
	if fPrev == 0 {
		return false, true
	}
	total += turn(fPrev, end) + bump
	return math.Abs(expected-total) < math.Pi/2, true
}

// pidTuningFRDArcHidesZero reports whether 0 lies between the chord from a
// to b and the arc from a to b, not through x, of the circle through a, b
// and x, or that arc, when it is the circle's major one (1 + L sweeping
// most of a resonance loop between two samples), passes within ¼ of 0
// (|S| > 4), as a lightly damped mode traces such a circle and the count's
// interpolant follows the chord; the margin keeps the search from walking
// to a design whose 0 sits on the fitted circle, which the fit cannot
// place on either side.
func pidTuningFRDArcHidesZero(a, b, x complex128) bool {
	cross := func(u, v complex128) float64 { return real(u)*imag(v) - imag(u)*real(v) }
	u, v := b-a, x-a
	den := 2 * cross(u, v)
	if den == 0 || !pidFiniteComplex(u) || !pidFiniteComplex(v) {
		return false
	}
	nu, nv := real(u)*real(u)+imag(u)*imag(u), real(v)*real(v)+imag(v)*imag(v)
	o := complex(imag(v)*nu-imag(u)*nv, real(u)*nv-real(v)*nu) / complex(den, 0)
	r, d := cmplx.Abs(o), cmplx.Abs(-a-o)
	if d < r && cross(u, -a)*cross(u, v) < 0 {
		return true
	}
	if !(math.Abs(d-r) < .25) || d == 0 || cross(u, o)*cross(u, v) >= 0 {
		return false
	}
	return cross(u, o+(-a-o)*complex(r/d, 0))*cross(u, v) < 0
}
