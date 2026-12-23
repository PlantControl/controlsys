package controlsys

import (
	"math"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// exp(-s)(d + sign·h²/s), or z⁻¹(d + sign·h²/(z−1)).
// The two-delay version realizes the constant term independently.
func tinyDrive(t *testing.T, dt, h, sign float64, channels int) *System {
	t.Helper()
	pole := 0.
	if dt != 0 {
		pole = 1
	}
	s := poleSys(t, 1, 1, 1, []float64{pole}, []float64{0}, []float64{1}, []float64{0}, dt)
	l := &LFTDelay{Tau: make([]float64, channels), B2: mat.NewDense(1, channels, nil), C2: mat.NewDense(channels, 1, nil), D12: mat.NewDense(1, channels, nil), D21: mat.NewDense(channels, 1, nil), D22: mat.NewDense(channels, channels, nil)}
	for k := range channels {
		l.Tau[k] = 1
	}
	if channels == 2 {
		l.D12.Set(0, 0, 1)
		l.D21.Set(0, 0, 1)
	}
	l.D21.Set(channels-1, 0, h)
	l.B2.Set(0, channels-1, sign*h)
	s.LFT = l
	return s
}

func TestDCGainInternalDelayTinyResidue(t *testing.T) {
	for _, dt := range []float64{0, .25} {
		for _, sign := range []float64{-1, 1} {
			for _, e := range []int{-537, -538, -600, -1074} {
				s := tinyDrive(t, dt, math.Ldexp(1, e), sign, 1)
				if _, ok := exactDelayClosed(s); ok != (e == -537) {
					t.Errorf("dt=%g sign=%g 2^%d: representable closure=%v", dt, sign, 2*e, ok)
				}
				gain, err := s.DCGain()
				if err != nil || gain == nil || !math.IsInf(gain.At(0, 0), int(sign)) {
					t.Errorf("dt=%g sign=%g 2^%d: gain %v, %v", dt, sign, 2*e, gain, err)
				}
			}
		}
	}
}

func TestMinimalLFTKeepsUnderflowedDrive(t *testing.T) {
	for _, dt := range []float64{0, .25} {
		for _, sign := range []float64{-1, 1} {
			for _, e := range []int{-537, -538, -600} {
				s := tinyDrive(t, dt, math.Ldexp(1, e), sign, 2)
				reduced, err := s.MinimalLFT()
				if err != nil {
					t.Fatal(err)
				}
				want := 2
				if e == -537 {
					want = 1
				}
				if n := reduced.internalDelayCount(); n != want {
					t.Errorf("dt=%g sign=%g 2^%d: %d delays, want %d", dt, sign, 2*e, n, want)
				}
				for _, m := range []*System{s, reduced} {
					g, err := m.DCGain()
					if err != nil || g == nil || !math.IsInf(g.At(0, 0), int(sign)) {
						t.Errorf("dt=%g sign=%g 2^%d: gain %v, %v", dt, sign, 2*e, g, err)
					}
				}
			}
		}
	}
}
