package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"
)

// gInf is G(∞) = D of the pencil modes: G(0) + Σ Rᵢ/λᵢ.
func (m stepOracleModes) gInf(i, j int) complex128 {
	g := complex(m.dc.At(i, j), 0)
	for k, l := range m.poles {
		g += m.residues[k][i][j] / l
	}
	return g
}

// foh is the exact triangle-hold discretization (z−1)²/(z·T)·Z{G(s)/s²}
// of the modes: G(∞) + Σ Rᵢ·[(z−1)(eᵢ−1)/(T·λᵢ²·(z−eᵢ)) − 1/λᵢ], eᵢ =
// e^{λᵢT}.
func (m stepOracleModes) foh(i, j int, dt float64, z complex128) complex128 {
	g := m.gInf(i, j)
	for k, l := range m.poles {
		e := cmplx.Exp(l * complex(dt, 0))
		g += m.residues[k][i][j] * ((z-1)*(e-1)/(complex(dt, 0)*l*l*(z-e)) - 1/l)
	}
	return g
}

// impulseTail is the strictly proper part T·Σ Rᵢ·eᵢ/(z − eᵢ) of the
// impulse-invariant T·Σ Rᵢ·z/(z − eᵢ), eᵢ = e^{λᵢT}. Its feedthrough T·Σ Rᵢ
// holds the residue of the stiff pole (~1e14), which an ε change of E
// moves by O(1) relative, so only the tail is compared.
func (m stepOracleModes) impulseTail(i, j int, dt float64, z complex128) complex128 {
	var g complex128
	for k, l := range m.poles {
		e := cmplx.Exp(l * complex(dt, 0))
		g += m.residues[k][i][j] * e / (z - e)
	}
	return complex(dt, 0) * g
}

// Matched C2D of the same SISO models maps the pencil poles: every discrete
// pole is e^{λT} of a 320-bit pencil pole and the DC gain is the pencil's
// G(0). A pencil with a real zero beyond 709/T (seeds 355, 46: ~1e16 next
// to the stiff pole) has e^{zT} = +Inf, so ErrOverflow is the answer
// there; the sign of G(709/T) against G(∞) certifies that zero.
func TestC2DMatchedFullRankIllConditionedEFollowsPencil(t *testing.T) {
	const dt = 0.1
	names, systems, modes := stiffDescriptorModels(t)
	for k, sys := range systems {
		if _, m, p := sys.Dims(); m != 1 || p != 1 {
			continue
		}
		d, err := sys.C2D(dt, C2DOptions{Method: C2DMethodMatched})
		if errors.Is(err, ErrOverflow) {
			s := complex(709/dt, 0)
			g := modes[k].gInf(0, 0)
			for q, l := range modes[k].poles {
				g += modes[k].residues[q][0][0] / (s - l)
			}
			if real(g)*real(modes[k].gInf(0, 0)) >= 0 {
				t.Errorf("%s: matched C2D: %v, but the pencil has no real zero beyond 709/T", names[k], err)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: matched C2D: %v", names[k], err)
			continue
		}
		poles, err := d.Poles()
		if err != nil {
			t.Fatal(err)
		}
		for _, q := range poles {
			best := math.Inf(1)
			for _, l := range modes[k].poles {
				best = math.Min(best, cmplx.Abs(q-cmplx.Exp(l*complex(dt, 0))))
			}
			if !(best <= 1e-9) {
				t.Errorf("%s: matched pole %v is %.3g from every e^{λT} of %v", names[k], q, best, modes[k].poles)
			}
		}
		g := pencilResponse(t, d, 1)[0][0]
		want := complex(modes[k].dc.At(0, 0), 0)
		if rel := cmplx.Abs(g-want) / math.Max(1, cmplx.Abs(want)); !(rel <= 1e-8) {
			t.Errorf("%s: matched DC gain %v, pencil G(0) %v", names[k], g, want)
		}
	}
}
