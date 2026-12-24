package controlsys

// companionDelayQuasiLoop is k·(-31.29)(s+0.09685)/(s(s²+14.84s+367.9)(s²+7.963s+36.18))·e^{-0.5042s}
// in controllable-canonical form: ‖A‖₂ ≈ 1.4e4 against max|pole| ≈ 19.2.
func companionDelayQuasiLoop(k float64) quasiLoop {
	den := polyMul([]float64{1, 0}, polyMul([]float64{1, 14.84, 367.9}, []float64{1, 7.963, 36.18}))
	num := polyScale([]float64{-31.29, -31.29 * 0.09685}, k)
	return quasiLoop{name: "companion", num: num, den: den, tau: 0.5042, box: 60, wmax: 60}
}
