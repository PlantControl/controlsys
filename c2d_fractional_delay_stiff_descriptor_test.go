package controlsys

import (
	"math"
	"testing"
)

// The fractional-hold oracle agrees with C2D on the same models with a
// well-conditioned E, where the LU fold E⁻¹A and one exponential are
// accurate.
func TestC2DFractionalInternalDelayOracleMatchesWellConditionedDescriptor(t *testing.T) {
	names, systems := stiffInternalDelayCases(t)
	for _, sys := range systems {
		n, _, _ := sys.Dims()
		for i := range n {
			for j := range n {
				v := 0.1 * math.Sin(float64(3*i+j+1))
				if i == j {
					v += 1
				}
				sys.E.Set(i, j, v)
			}
		}
	}
	checkFractionalInternalDelayOracle(t, names, systems, 1e-9)
}

func checkFractionalInternalDelayOracle(t *testing.T, names []string, systems []*System, tol float64) {
	t.Helper()
	const dt = 0.1
	for k, sys := range systems {
		for _, tau := range []float64{0.25, 0.35} {
			s := sys.Copy()
			s.LFT.Tau = []float64{tau}
			_, m, _ := s.Dims()
			frac := make([]float64, m+1)
			frac[m] = tau - math.Floor(tau/dt+1e-9)*dt
			for _, meth := range []C2DMethod{C2DMethodZOH, C2DMethodFOH} {
				oracle := pencilDiscreteOracle(t, lftAugmentedDescriptor(s), meth, dt, frac)
				d, err := s.C2D(dt, C2DOptions{Method: meth})
				if err != nil {
					t.Errorf("%s τ=%g %s: C2D: %v", names[k], tau, meth, err)
					continue
				}
				if worst := lftOracleGap(t, s, d, oracle, dt); !(worst <= tol) {
					t.Errorf("%s τ=%g %s: C2D frequency response off the pencil by %.3g", names[k], tau, meth, worst)
				}
			}
		}
	}
}

// discreteLFTResponse is the response at z of the discrete d with its
// internal delays closed, without its I/O delays.
func discreteLFTResponse(t *testing.T, d *System, z complex128) [][]complex128 {
	t.Helper()
	if d.LFT == nil {
		plain := d.Copy()
		plain.InputDelay, plain.OutputDelay, plain.Delay = nil, nil, nil
		return pencilResponse(t, plain, z)
	}
	_, m, p := d.Dims()
	return lftClose(m, p, lftAugmentedAt(t, d, z), d.LFT.Tau, z)
}
