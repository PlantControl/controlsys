package controlsys

import (
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"testing"
)

type expansionCase struct {
	name          string
	d22, d12, d21 []float64
	h             float64
}

var (
	// sup |G∞| is attained off φ = 0, π, where a = Re⟨g0, g1⟩ ≠ 0: the
	// finite peaks exceed it by about |a|/(lim·ω) and the highest lies
	// several periods past the grid end.
	expansionFinite = []expansionCase{
		{"near-90",
			[]float64{0.7649551391810011, -0.4053354642068646, -0.5986288790758891, -0.735255719141454},
			[]float64{-0.14804120333685122, 0.8436249853687099}, []float64{-0.40213426719214174, -0.5844303786493328},
			0.3686756259842685},
		{"near-410",
			[]float64{-0.47675042569597786, -0.7643529185038457, 0.6634435446928469, -0.4697636633641407},
			[]float64{-0.477317332593425, 0.9680775762045155}, []float64{0.9231522571301278, 0.678449994147619},
			0.11037823685884307},
	}
	// sup |G∞| is attained at φ = π with κ < 0: every passage stays below.
	expansionLimit = expansionCase{"limit",
		[]float64{-0.6008003587828393, 0.2739929683353646, -0.6159222999747516, -0.37189479027245975},
		[]float64{-0.6331344630555211, 0.728526179491567}, []float64{0.24127665933031084, 0.7586790465022555},
		0.4851105119841035}
)

func (c expansionCase) build(t testing.TB) (*System, func(float64) float64, float64) {
	t.Helper()
	sys, gain, gInf := feedthroughDifferenceLoop(t, c.d22, c.d12, c.d21, []float64{c.h, 2 * c.h}, [2]float64{1, 2})
	const k = 1 << 18
	lim := 0.0
	for i := range k {
		lim = max(lim, gInf(2*math.Pi*float64(i)/k))
	}
	return sys, gain, lim
}

// passageMax returns the largest |G| over the passage of φ = ωh through phi
// nearest wc, on a dense grid refined by golden-section search.
func passageMax(gain func(float64) float64, h, phi, wc float64) (float64, float64) {
	k := math.Round((wc*h - phi) / (2 * math.Pi))
	w0, dw := (phi+2*math.Pi*k)/h, 0.5/h
	best, bw := 0.0, 0.0
	for j := -400; j <= 400; j++ {
		w := w0 + dw*float64(j)/400
		if g := gain(w); g > best {
			best, bw = g, w
		}
	}
	bw, best = goldenMax(bw-dw/400, bw+dw/400, bw, best, gain)
	return best, bw
}

func TestHinfNormFinitePeakPastLimitScan(t *testing.T) {
	for _, c := range expansionFinite {
		t.Run(c.name, func(t *testing.T) {
			sys, gain, lim := c.build(t)
			want, wWant := oraclePeak(gain, 600, 1e-3)
			if !(want > lim*(1+1e-5)) {
				t.Fatalf("oracle peak %.12g must exceed sup |G∞| %.12g", want, lim)
			}
			got, w, err := delayedPeak(sys)
			if err != nil {
				t.Fatalf("HinfNorm: %v", err)
			}
			if math.Abs(got-want) > 1e-9*want || math.Abs(w-wWant) > 1e-3 {
				t.Fatalf("HinfNorm = (%.15g, %.10g), want (%.15g, %.10g)", got, w, want, wWant)
			}
		})
	}
}

// limitAtInfCases are delay models whose peak is the ω → ∞ limit:
// "limit" and "flat" with k = 2, "k20" with k = 20 and "far" with k = 3.
var limitAtInfCases = []struct {
	expansionCase
	k float64
}{
	{expansionLimit, 2},
	{expansionCase{"flat",
		[]float64{0.5888561770149723, -0.10453534772349099, 0.26009762791254687, -0.4187778122618928},
		[]float64{-1.3972940735741266, 0.09637692295337041}, []float64{-1.601893769323554, 0.40406439147179873},
		0.3547077050852388}, 2},
	{expansionCase{"k20",
		[]float64{-0.6267854986926139, -0.22753476407416448, 0.7604859326403655, 0.3445225407726179},
		[]float64{2.0994008736286496, -0.7771379653940502}, []float64{2.8964548762636153, -1.852398922038503},
		0.23582769791420977}, 20},
	{phaseScanLimit, 3},
}

var phaseScanLimit = expansionCase{"far",
	[]float64{-0.4379881585197284, 0.39331592038980734, -0.08540018365047253, -0.200674608663282},
	[]float64{-0.14302132366907738, -2.4255577468517746}, []float64{2.4202689080449487, 0.08789889153068065},
	0.3411510888275282}

// slightPeakCases have k = 4 and a finite peak above sup |G∞| by only
// about 1e-6 relative, far past the grid end, so tailGain alone closes the
// tail only near ω ~ 1/(peak − lim).
var slightPeakCases = []expansionCase{
	{"A230",
		[]float64{-0.4679143293904018, 0.5568820700329411, 0.5970290865070236, 0.04088492140928639},
		[]float64{-2.7256683166786164, 4.53724253238323}, []float64{-4.626184319536489, -0.5701210155921768},
		0.38635252096584244},
	{"A26",
		[]float64{-0.3076283919048543, -0.5018015133454836, 0.47779093311037, -0.14453698005791601},
		[]float64{-2.335077036398033, 1.74556187352366}, []float64{-4.571548904310475, 4.6882244033680855},
		0.19446812828709992},
}

func TestHinfNormSlightFinitePeakPastLimit(t *testing.T) {
	for _, c := range slightPeakCases {
		t.Run(c.name, func(t *testing.T) {
			sys, gain, _ := feedthroughDifferenceLoop(t, c.d22, c.d12, c.d21, []float64{c.h, 4 * c.h}, [2]float64{1, 4})
			want, wWant := oraclePeak(gain, 1500, 1e-3)
			for _, wc := range []float64{3e3, 1e4, 1e5} {
				if m, w := passageMax(gain, c.h, math.Mod(wWant*c.h, 2*math.Pi), wc); !(m < want) {
					t.Fatalf("passage at %g peaks at %.15g above the oracle peak %.15g", w, m, want)
				}
			}
			got, w, err := HinfNorm(sys)
			if !farPeakOK(got, w, want, wWant, err) {
				t.Fatalf("HinfNorm = (%.15g, %.10g), %v; want (%.15g, %.10g)", got, w, err, want, wWant)
			}
		})
	}
}

// sharpResonanceTau is the delay of sharpResonanceModel.
const sharpResonanceTau = 0.6705489857287816

// sharpResonanceModel returns the 1×2 model of
// TestHinfNormSharpResonanceLimit, its gain and |G∞(φ)| in closed form.
func sharpResonanceModel(t *testing.T, d22 float64) (*System, func(float64) float64, func(float64) float64) {
	t.Helper()
	const a, tau = -1.8797942063939619, sharpResonanceTau
	b1 := []float64{-0.02704717913348858, -0.1805137473767608}
	const b2, c1, c2 = 0.20395346902869235, 0.5803594342648284, -0.5430833291216368
	d11 := []float64{0.7650979509126943, 0.3709492250386599}
	const d12 = 0.6232424759105828
	d21 := []float64{0.5963224441233179, -0.7001397032844845}
	H, err := NewFromSlices(1, 3, 2, []float64{a}, []float64{b1[0], b1[1], b2}, []float64{c1, c2},
		[]float64{d11[0], d11[1], d12, d21[0], d21[1], d22}, 0)
	if err != nil {
		t.Fatal(err)
	}
	sys, err := SetDelayModel(H, []float64{tau})
	if err != nil {
		t.Fatal(err)
	}
	row := func(r, z complex128) float64 {
		den := 1 - z*(complex(c2, 0)*r*complex(b2, 0)+complex(d22, 0))
		var n2 float64
		for i := range 2 {
			v := complex(c2, 0)*r*complex(b1[i], 0) + complex(d21[i], 0)
			g := complex(c1, 0)*r*complex(b1[i], 0) + complex(d11[i], 0) +
				(complex(c1, 0)*r*complex(b2, 0)+complex(d12, 0))*z*v/den
			n2 += real(g)*real(g) + imag(g)*imag(g)
		}
		return math.Sqrt(n2)
	}
	gain := func(w float64) float64 {
		return row(1/(complex(0, w)-complex(a, 0)), cmplx.Exp(complex(0, -w*tau)))
	}
	gInf := func(phi float64) float64 { return row(0, cmplx.Exp(complex(0, -phi))) }
	return sys, gain, gInf
}

func BenchmarkHinfNorm_DelayLimitAtInf(b *testing.B) {
	for _, c := range limitAtInfCases {
		sys, _, _ := feedthroughDifferenceLoop(b, c.d22, c.d12, c.d21, []float64{c.h, c.k * c.h}, [2]float64{1, c.k})
		b.Run(c.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, w, err := delayedPeak(sys); err != nil || !math.IsInf(w, 1) {
					b.Fatal(w, err)
				}
			}
		})
	}
}

// TestHinfNormSharpResonanceLimit has one delay with D22 near 1, so sup |G∞|
// at φ = 0 is a resonance of width about 1 − D22 in φ, where c and a′²/α
// nearly cancel in κ. The passage maxima of the closed-form response rise
// toward the limit from below, so the peak is the limit at ω = +Inf.
func TestHinfNormSharpResonanceLimit(t *testing.T) {
	for _, d22 := range []float64{0.999, 0.9993457031381653, 0.99999} {
		t.Run(fmt.Sprint(d22), func(t *testing.T) { checkSharpResonanceLimit(t, d22) })
	}
}

func checkSharpResonanceLimit(t *testing.T, d22 float64) {
	const tau = sharpResonanceTau
	sys, gain, gInf := sharpResonanceModel(t, d22)
	const k = 1 << 16
	lim, at := 0.0, 0.0
	for i := range k {
		if g := gInf(2 * math.Pi * float64(i) / k); g > lim {
			lim, at = g, 2*math.Pi*float64(i)/k
		}
	}
	at, lim = goldenMax(at-2*math.Pi/k, at+2*math.Pi/k, at, lim, gInf)
	if math.Abs(math.Remainder(at, 2*math.Pi)) > 1e-6 {
		t.Fatalf("sup |G∞| at φ = %g, want 0", at)
	}
	prev := 0.0
	for _, kp := range []float64{1e2, 1e3, 1e4, 1e5} {
		w0, dw := 2*math.Pi*kp/tau, 20*(1-d22)/tau
		best, bw := 0.0, w0
		for j := -2000; j <= 2000; j++ {
			w := w0 + dw*float64(j)/2000
			if g := gain(w); g > best {
				best, bw = g, w
			}
		}
		_, best = goldenMax(bw-dw/2000, bw+dw/2000, bw, best, gain)
		if !(best < lim && best > prev) {
			t.Fatalf("passage %g peaks at %.15g, previous %.15g, sup |G∞| %.15g", kp, best, prev, lim)
		}
		prev = best
	}
	if peak, _ := oraclePeak(gain, 2000, 1e-3); !(peak < lim) {
		t.Fatalf("oracle peak %.15g reaches sup |G∞| %.15g", peak, lim)
	}
	got, w, err := delayedPeak(sys)
	if d22 == 0.99999 && errors.Is(err, ErrDelayUnsupported) {
		return
	}
	if err != nil {
		t.Fatalf("HinfNorm: %v", err)
	}
	if !math.IsInf(w, 1) || math.Abs(got-lim) > 1e-9*lim {
		t.Fatalf("HinfNorm = (%.15g, %g), want (%.15g, +Inf)", got, w, lim)
	}
}
