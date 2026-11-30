package controlsys

import "testing"

// BenchmarkImpulseDescriptorReduction: Impulse of the singular-E rows of
// reductionImpulseCases, which take the Weierstrass reduction, with the
// TransferFunction verdict memoized across calls (warm).
func BenchmarkImpulseDescriptorReduction(b *testing.B) {
	for _, k := range reductionImpulseCases(b) {
		b.Run(k.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				_, _ = Impulse(k.sys, 0)
			}
		})
	}
}

// BenchmarkImpulseDescriptorReductionCold: as
// BenchmarkImpulseDescriptorReduction on a fresh model per call with the
// verdict memo off, so every call pays the full verification.
func BenchmarkImpulseDescriptorReductionCold(b *testing.B) {
	saved := tfVerdictMemo
	tfVerdictMemo = false
	b.Cleanup(func() { tfVerdictMemo = saved })
	for _, k := range reductionImpulseCases(b) {
		b.Run(k.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				_, _ = Impulse(k.sys.Copy(), 0)
			}
		})
	}
}
