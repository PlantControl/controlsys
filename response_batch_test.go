package controlsys

import (
	"math"
	"testing"
)

func compareTimeResponses(t *testing.T, got, want *TimeResponse, tolerance float64) {
	t.Helper()
	if len(got.T) != len(want.T) {
		t.Fatalf("time-grid lengths differ: got %d, want %d", len(got.T), len(want.T))
	}
	for i := range got.T {
		if got.T[i] != want.T[i] {
			t.Fatalf("time %d = %.17g, want %.17g", i, got.T[i], want.T[i])
		}
	}
	gotRows, gotCols := got.Y.Dims()
	wantRows, wantCols := want.Y.Dims()
	if gotRows != wantRows || gotCols != wantCols {
		t.Fatalf("response dimensions = %dx%d, want %dx%d", gotRows, gotCols, wantRows, wantCols)
	}
	for row := range gotRows {
		for col := range gotCols {
			gotValue := got.Y.At(row, col)
			wantValue := want.Y.At(row, col)
			scale := math.Max(1, math.Max(math.Abs(gotValue), math.Abs(wantValue)))
			if math.Abs(gotValue-wantValue) > tolerance*scale {
				t.Fatalf("response(%d,%d) = %.17g, want %.17g", row, col, gotValue, wantValue)
			}
		}
	}
}
