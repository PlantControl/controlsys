package controlsys

import (
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

func TestSimulateWorkspaceInitialAlias(t *testing.T) {
	s := weakStateSystem(t)
	s.B.Zero()
	s.C.Set(0, 1, 1)
	u := mat.NewDense(1, 2, nil)
	want := mat.NewDense(1, 2, []float64{1, 0x1p-70})
	check := func(x0, work *mat.VecDense) {
		t.Helper()
		opts := &SimulateOpts{Workspace: work}
		r, err := s.Simulate(u, x0, opts)
		if err != nil || r == nil || !mat.Equal(r.Y, want) || r.XFinal != nil {
			t.Fatalf("replay: %v, %v, want %v", r, err, mat.Formatted(want))
		}
		if opts.Workspace != work || x0.AtVec(0) != 0 || x0.AtVec(1) != 1 {
			t.Fatal("mutated initial state or options")
		}
	}
	x := mat.NewVecDense(2, []float64{0, 1})
	check(x, x)
	data := []float64{0, 1, 2}
	check(mat.NewVecDense(2, data[:2]), mat.NewVecDense(2, data[1:]))
	m := mat.NewDense(3, 2, []float64{0, 0, 1, 0, 0, 0})
	check(m.Slice(0, 2, 0, 2).(*mat.Dense).ColView(0).(*mat.VecDense),
		m.Slice(1, 3, 0, 2).(*mat.Dense).ColView(0).(*mat.VecDense))

	disjoint := []float64{3, 4, 0, 1}
	check(mat.NewVecDense(2, disjoint[2:]), mat.NewVecDense(2, disjoint[:2]))
	if disjoint[1] != 0 {
		t.Fatal("disjoint workspace was not reused")
	}
}

func TestSimulateWorkspaceInputAlias(t *testing.T) {
	s, err := New(mat.NewDense(2, 2, nil), mat.NewDense(2, 1, []float64{1, 0}),
		mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, []float64{1}), 1)
	if err != nil {
		t.Fatal(err)
	}
	u := mat.NewDense(1, 2, []float64{1, 2})
	work := u.RowView(0).(*mat.VecDense)
	r, err := s.Simulate(u, nil, &SimulateOpts{Workspace: work, FinalState: true})
	if err != nil || r == nil || !mat.Equal(r.Y, mat.NewDense(1, 2, []float64{1, 3})) ||
		r.XFinal == nil || r.XFinal == work || !mat.Equal(r.XFinal, mat.NewVecDense(2, []float64{2, 0})) {
		t.Fatalf("overlapping input: %v, %v", r, err)
	}
	if u.At(0, 0) != 1 || u.At(0, 1) != 2 {
		t.Fatal("mutated input")
	}
}
