package controlsys

func (sys *System) n() int {
	n, _, _ := sys.Dims()
	return n
}
