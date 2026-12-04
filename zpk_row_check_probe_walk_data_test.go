package controlsys

// Frozen census rows and candidates of the ZPK row-check probe tests
// (EQ4BCD): models and values as hex literals, arm64 bits unless named.

import "plantcontrol.org/v1/gonum/mat"

// fz169Row is census row fz/169; fz169Cand is ZPKModel's value on main for it.
func fz169Row() *System {
	a := mat.NewDense(6, 6, []float64{0x1.005e1decca82p+00, -0x1.c8b79d5419487p-10, 0x1.6a811b7ca6138p-11, 0x1.ef2c5f6b39edp-12, -0x1.ec0d4ddb06da9p-11, 0x1.d565a4db51c59p-11, 0x1.d75f2ca007ea6p-10, 0x1.ff06347aa6d5ep-01, 0x1.564ae4ed83c69p-11, 0x1.38654db502067p-11, -0x1.36d8cbd91e7f4p-10, 0x1.2a367cf910da4p-10, 0x1.475a2fb0fb21ep-11, -0x1.ff736a0b726cep-11, 0x1.001dbe5ea8edcp+00, 0x1.d908fcba48442p-13, -0x1.daacba95b435dp-12, 0x1.da82fcd7237a4p-12, 0x1.c566966d56c0cp-19, -0x1.035167721a37ep-19, -0x1.3340e31c061d9p-19, 0x1.00003be0310dbp+00, -0x1.eadad6ee0a7d7p-18, 0x1.eb5f751140c42p-18, -0x1.a8d1695fe3a0cp-18, 0x1.e5f0d67f987efp-19, 0x1.1fe24c715124cp-18, -0x1.c6ac0ef3d4b4p-18, 0x1.0000e983beadep+00, -0x1.dc0b199b480f7p-17, 0x1.2934a71565a2ap-37, -0x1.53f7b3c8d270cp-38, -0x1.92cfb28c6406ep-38, -0x1.fca5382e5896ep-31, -0x1.1ac17974241ebp-31, 0x1.00000002bf9cap+00})
	b := mat.NewDense(6, 1, []float64{0x1.c206a7f84675fp-01, 0x1.63a817616e2eap-01, -0x1.03c023fc9d637p-01, -0x1.ee9f5ee9afb8cp-01, -0x1.37c43b846e434p-07, 0x1.ec04317bb503p-01})
	c := mat.NewDense(3, 6, []float64{0x1.56dc9fa7cbbf3p-20, 0x1.053d610af84c6p-18, -0x1.fd4158f490fcep-19, -0x1.826951183993dp-20, 0x1.3d16c9df9642fp-18, -0x1.b1ae6190c0316p-20, 0x1.0644ee7d0a9b3p-18, 0x1.4fd59f39a030bp-20, -0x1.3c8e1e7d5911dp-18, 0x1.e2e09afc61a46p-20, 0x1.dd00478562729p-19, -0x1.12edc6faada66p-18, 0x1.3b79472dc4178p-18, -0x1.099e814c2da51p-19, -0x1.cb34243eba66p-19, 0x1.1943ed37877c5p-18, 0x1.7deeac9e79717p-21, -0x1.38224f457ee69p-18})
	d := mat.NewDense(3, 1, []float64{0x1.d008a80d6adc2p-02, -0x1.7712807d9035fp-02, 0x1.08533d8c9ab45p-02})
	return &System{A: a, B: b, C: c, D: d, Dt: 0x1.a36e2eb1c432dp-14}
}

func fz169Cand() *ZPK {
	return &ZPK{Dt: 0x1.a36e2eb1c432dp-14, Zeros: [][][]complex128{{{complex(0x1.fffe088946252p-01, 0x0p+00), complex(0x1.ffff2e4a11f89p-01, 0x1.48cbf8fb7d328p-11), complex(0x1.ffff2e4a11f89p-01, -0x1.48cbf8fb7d328p-11), complex(0x1.ffffffe61e10cp-01, 0x0p+00), complex(0x1.00008e1262dd4p+00, 0x1.09072913b26eep-17), complex(0x1.00008e1262dd4p+00, -0x1.09072913b26eep-17)}}, {{complex(0x1.ffff570b82699p-01, 0x1.a7b6c78e50ad3p-16), complex(0x1.ffff570b82699p-01, -0x1.a7b6c78e50ad3p-16), complex(0x1.ffffffdbb4c79p-01, 0x0p+00), complex(0x1.000031d14ff13p+00, 0x0p+00), complex(0x1.00006037299bbp+00, 0x1.4470f3ed9bb9bp-11), complex(0x1.00006037299bbp+00, -0x1.4470f3ed9bb9bp-11)}}, {{complex(0x1.fffdac8ec6b3cp-01, 0x0p+00), complex(0x1.ffffb4b9c07a8p-01, 0x1.471b6509f8c84p-11), complex(0x1.ffffb4b9c07a8p-01, -0x1.471b6509f8c84p-11), complex(0x1.ffffffa1ba77fp-01, 0x0p+00), complex(0x1.00000fa7c59b5p+00, 0x0p+00), complex(0x1.0002878baee34p+00, 0x0p+00)}}}, Poles: [][][]complex128{{{complex(0x1.fffff97e4a361p-01, 0x1.46872966993cdp-11), complex(0x1.fffff97e4a361p-01, -0x1.46872966993cdp-11), complex(0x1.0000113b6d2b4p+00, 0x1.47f4221407c74p-17), complex(0x1.0000113b6d2b4p+00, -0x1.47f4221407c74p-17), complex(0x1.fffffff4a4005p-01, 0x0p+00), complex(0x1.ffffffffff4cdp-01, 0x0p+00)}}, {{complex(0x1.fffff97e4a361p-01, 0x1.46872966993cdp-11), complex(0x1.fffff97e4a361p-01, -0x1.46872966993cdp-11), complex(0x1.0000113b6d2b4p+00, 0x1.47f4221407c74p-17), complex(0x1.0000113b6d2b4p+00, -0x1.47f4221407c74p-17), complex(0x1.fffffff4a4005p-01, 0x0p+00), complex(0x1.ffffffffff4cdp-01, 0x0p+00)}}, {{complex(0x1.fffff97e4a361p-01, 0x1.46872966993cdp-11), complex(0x1.fffff97e4a361p-01, -0x1.46872966993cdp-11), complex(0x1.0000113b6d2b4p+00, 0x1.47f4221407c74p-17), complex(0x1.0000113b6d2b4p+00, -0x1.47f4221407c74p-17), complex(0x1.fffffff4a4005p-01, 0x0p+00), complex(0x1.ffffffffff4cdp-01, 0x0p+00)}}}, Gain: [][]float64{{0x1.d008a80d6adc2p-02}, {-0x1.7712807d9035fp-02}, {0x1.08533d8c9ab45p-02}}}
}

// axisKept197Row is census row axis-kept/197-unobs; axisKept197Cand is ZPKModel's value on main for it.
func axisKept197Row() *System {
	a := mat.NewDense(5, 5, []float64{0x1.1bcabe529f466p-05, 0x1.1523bc5d4c8dap-05, -0x1.17ff8d4744c8cp-01, -0x1.fadf02b24d009p-03, 0x1.6ad607b077f41p-01, -0x1.c836496bb0414p-02, -0x1.7c5c09102e32p-01, 0x1.00c356df9cc7fp-02, 0x1.9c001383dff7ep-04, -0x1.dcae26ac69ad8p-02, 0x1.0f48c1012dac4p-01, 0x1.ab9190f82d934p-02, -0x1.138b871ee56f8p+00, 0x1.2ee0b9ef63c88p-04, 0x1.0fede2d483ffdp-03, -0x1.6d50953231661p-01, -0x1.03285c582120ap-03, 0x1.1290ff9813e39p-02, -0x1.5949cf16e38b1p-01, -0x1.8267dc294305ap-01, -0x1.0c6ccb31ba883p-05, 0x1.9c51e5137344p-03, 0x1.a744433098945p-05, -0x1.4cd3ca85760b3p-02, -0x1.701d0b4c3a5dfp-01})
	b := mat.NewDense(5, 1, []float64{-0x1.af8cf6d2cf6b1p+00, -0x1.be5867ba98decp-01, 0x1.2fb28b1a80b41p-01, 0x1.7ca29eec70ad5p-01, 0x1.9aad7ae0e1302p+00})
	c := mat.NewDense(1, 5, []float64{0x1.f28c6ebd02f1bp-02, 0x1.29a794d8026bcp+00, -0x1.a9d19f0468486p+00, -0x1.b3f951eeca06ep-01, -0x1.5f2685aab3a39p+00})
	d := mat.NewDense(1, 1, []float64{0x0p+00})
	return &System{A: a, B: b, C: c, D: d, Dt: 0x1.999999999999ap-04}
}

func axisKept197Cand() *ZPK {
	return &ZPK{Dt: 0x1.999999999999ap-04, Zeros: [][][]complex128{{{complex(0x1.929d042411378p-03, 0x0p+00), complex(-0x1.0cab8c9763503p-01, 0x0p+00), complex(-0x1.031cffd4faf0dp+00, 0x0p+00)}}}, Poles: [][][]complex128{{{complex(0x1.9009bb3aeb684p-03, 0x0p+00), complex(-0x1.99cada2c4f1f2p-01, 0x0p+00), complex(-0x1.ac7efaf7ab6ebp-01, 0x0p+00), complex(-0x1.000000000004bp+00, 0x0p+00)}}}, Gain: [][]float64{{-0x1.69e30465465b3p+02}}}
}

// axisHid100Amd64Row is census row axis-hid/100-unc; axisHid100Amd64Cand is ZPKModel's value on main for it.
func axisHid100Amd64Row() *System {
	a := mat.NewDense(3, 3, []float64{0x1.ebd886162b0f9p-01, 0x1.390f47cb18cp-03, -0x1.7b65eafc2d94p-07, -0x1.8e06cad70edb4p-03, 0x1.ac46f2052d136p-01, 0x1.91916910c3d96p-03, 0x1.9b22b07c52057p-01, 0x1.0420fefb8e868p-04, 0x1.6f4851e0493ccp-02})
	b := mat.NewDense(3, 1, []float64{-0x1.3fdea19e5e54p-06, 0x1.51460fd3876d6p-02, -0x1.13b9286cbcf02p+00})
	c := mat.NewDense(1, 3, []float64{-0x1.3e7b13b98c435p-01, -0x1.f861dff9386cfp-01, -0x1.8b07732be5a11p-01})
	d := mat.NewDense(1, 1, []float64{0x0p+00})
	return &System{A: a, B: b, C: c, D: d, Dt: 0x1.999999999999ap-04}
}

func axisHid100Amd64Cand() *ZPK {
	return &ZPK{Dt: 0x1.999999999999ap-04, Zeros: [][][]complex128{{{complex(0x1.8ad4c7915e1bp-01, 0x0p+00)}}}, Poles: [][][]complex128{{{complex(0x1.d2117941e528dp-02, 0x0p+00), complex(0x1.66bae46a8a2cdp-01, 0x0p+00)}}}, Gain: [][]float64{{0x1.098dc05ea1c76p-01}}}
}

// axisHid100Row is census row axis-hid/100-unc; axisHid100Cand is ZPKModel's value on main for it.
func axisHid100Row() *System {
	a := mat.NewDense(3, 3, []float64{0x1.ebd886162b0f7p-01, 0x1.390f47cb18bffp-03, -0x1.7b65eafc2d919p-07, -0x1.8e06cad70edb2p-03, 0x1.ac46f2052d136p-01, 0x1.91916910c3d97p-03, 0x1.9b22b07c52056p-01, 0x1.0420fefb8e869p-04, 0x1.6f4851e0493ccp-02})
	b := mat.NewDense(3, 1, []float64{-0x1.3fdea19e5e555p-06, 0x1.51460fd3876d6p-02, -0x1.13b9286cbcf01p+00})
	c := mat.NewDense(1, 3, []float64{-0x1.3e7b13b98c434p-01, -0x1.f861dff9386cep-01, -0x1.8b07732be5a11p-01})
	d := mat.NewDense(1, 1, []float64{0x0p+00})
	return &System{A: a, B: b, C: c, D: d, Dt: 0x1.999999999999ap-04}
}

func axisHid100Cand() *ZPK {
	return &ZPK{Dt: 0x1.999999999999ap-04, Zeros: [][][]complex128{{{complex(0x1.8ad4c7915e1b3p-01, 0x0p+00)}}}, Poles: [][][]complex128{{{complex(0x1.d2117941e5274p-02, 0x0p+00), complex(0x1.66bae46a8a2dep-01, 0x0p+00)}}}, Gain: [][]float64{{0x1.098dc05ea1c72p-01}}}
}
