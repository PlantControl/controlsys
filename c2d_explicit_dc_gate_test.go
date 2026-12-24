package controlsys

import (
	"testing"
)

func explicitDCGateSystem(t *testing.T, name string) *System {
	t.Helper()
	for _, r := range explicitDCGateRows {
		if r.name == name {
			sys, err := New(r.A, r.B, r.C, r.D, 0)
			if err != nil {
				t.Fatal(err)
			}
			return sys
		}
	}
	t.Fatalf("no row %s", name)
	return nil
}
