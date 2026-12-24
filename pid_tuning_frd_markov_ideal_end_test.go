package controlsys

import (
	"math"
	"math/rand/v2"
)

// pidFRDTopCutSweepCase is the top-cut family of
// TestTunePIDFRDCertificationBar: a strict sweep plant whose band stops
// 3-30 times lower.
func pidFRDTopCutSweepCase(seed uint64) pidFRDStrictCase {
	c := pidFRDStrictSweepCase(rand.New(rand.NewPCG(9108, seed)))
	c.hi = math.Max(c.hi/math.Pow(10, 0.5+rand.New(rand.NewPCG(9109, seed)).Float64()), 30*c.lo)
	return c
}

// pidFRDHiddenPairSweepCase is a plant K·ω_n²·p/((s+p)(s²+2ζω_n·s+ω_n²)),
// a third holding an extra real zero and a third an extra real pole in the
// band, sampled at 40-200 points on a band whose top stops 10-63 times
// below a pair of ζ 0.01-0.32, with a PID, PD or PI family.
func pidFRDHiddenPairSweepCase(seed uint64) pidFRDStrictCase {
	r := rand.New(rand.NewPCG(7702, seed))
	p := math.Pow(10, -2+2*r.Float64())
	wn := math.Pow(10, -1+3*r.Float64())
	z := math.Pow(10, -2+1.5*r.Float64())
	hi := wn / math.Pow(10, 1+0.8*r.Float64())
	lo := math.Min(p, hi) * math.Pow(10, -1.5-r.Float64())
	mul := func(a, b []float64) []float64 {
		o := make([]float64, len(a)+len(b)-1)
		for i, x := range a {
			for j, y := range b {
				o[i+j] += x * y
			}
		}
		return o
	}
	num, den := []float64{wn * wn * p}, mul([]float64{1, p}, []float64{1, 2 * z * wn, wn * wn})
	a := lo * math.Pow(hi/lo, r.Float64())
	switch r.IntN(3) {
	case 1:
		num = mul(num, []float64{1 / a, 1})
	case 2:
		den = mul(den, []float64{1 / a, 1})
	}
	k := math.Pow(10, -1+2*r.Float64())
	if r.IntN(2) == 0 {
		k = -k
	}
	for i := range num {
		num[i] *= k
	}
	fam := []PidtuneType{PidtunePID, PidtunePD, PidtunePI}[r.IntN(3)]
	return pidFRDStrictCase{num: num, den: den, lo: lo, hi: hi, n: 40 + r.IntN(161), family: fam}
}
