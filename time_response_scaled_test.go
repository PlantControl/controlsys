package controlsys

import (
	"errors"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// scaledVariant is a census plant stored with B·2^eb, C·2^ec, D·2^k and
// time scaled by 2^-a (A·2^a), frozen as hex; twin is the same model
// mapped back exactly.
type scaledVariant struct {
	a, b, c, d   *mat.Dense
	eb, ec, k, t int
}

func (v scaledVariant) sys(t *testing.T) *System {
	return mustNew(t, v.a, v.b, v.c, v.d, 0)
}

func (v scaledVariant) twin(t *testing.T) *System {
	t.Helper()
	sc := func(m *mat.Dense, e int) *mat.Dense {
		out, ok := ldexpDenseExact(m, e)
		if !ok {
			t.Fatalf("twin scaling by 2^%d rounds", e)
		}
		return out
	}
	return mustNew(t, sc(v.a, -v.t), sc(v.b, -v.eb), sc(v.c, -v.ec), sc(v.d, -v.k), 0)
}

// YSDREB: census nse-rot/171, variant ovf (eb 377, ec 572).
var nseRot171Ovf = scaledVariant{
	a:  mat.NewDense(3, 3, []float64{0x1.10df0de1cf245p+47, 0x1.9a3d83c5fe4a2p+47, 0x1.6bf26c19c9355p+48, 0x1.9a3d83c5fe456p+47, 0x1.3461bea6a972fp+48, 0x1.119528547d6e9p+49, 0x1.6bf26c19c9358p+48, 0x1.119528547d6f1p+49, 0x1.e56bb5a1b70cep+49}),
	b:  mat.NewDense(3, 1, []float64{0x1.f6ff026937b55p+424, 0x1.7a1b79b947134p+425, 0x1.4f70a54b8cec4p+426}),
	c:  mat.NewDense(1, 3, []float64{-0x1.b9db7d6ee84bfp+570, -0x1.29223aca38a1cp+571, 0x1.d7a01844d932ap+571}),
	d:  mat.NewDense(1, 1, []float64{-0x1.0dff51e9a525p+945}),
	eb: 377, ec: 572, k: 949,
}

// YSDREB: census nse-twin/46, variant time (a -666, eb -394, ec -269); its
// A is triangular and stiff on the Lsim grid, split by stiffModalHold.
var nseTwin46Time = scaledVariant{
	a:  mat.NewDense(4, 4, []float64{0x1.0c662b9b6fcebp-668, 0x1.485b843543a17p-667, 0x1.7eef1924c6977p-668, -0x1.69d29e4ace45fp-666, 0, -0x1.59b3aa91a6145p-666, 0x1.9d6461e3576fbp-667, 0x1.483ae9c6b4abep-668, 0, 0, -0x1.747581947cf28p-667, 0x1.50d3005f8e12ep-666, 0, 0, 0, -0x1.105f8ab52f6a9p-615}),
	b:  mat.NewDense(4, 1, []float64{0x1.e1e17e998ffbcp-397, -0x1.36e6a86060bf7p-393, -0x1.2ce611dda7cf4p-393, -0x1.21440e367367cp-345}),
	c:  mat.NewDense(1, 4, []float64{-0x1.a13445d3625d3p-270, 0x1.3237fefe10284p-269, 0x1.3c4574b2a0cc4p-269, 0x1.0c24c76545e3p-268}),
	d:  mat.NewDense(1, 1, []float64{0x1.cb6c8e8efd0b4p+01}),
	eb: -394, ec: -269, k: 3, t: -666,
}

// YSDREB: census axis-hid/1-unc, variant unf (eb -455, ec -620): its exact
// output peaks a few subnormal ulps above zero.
var axisHid1UncUnf = scaledVariant{
	a:  mat.NewDense(4, 4, []float64{-0x1.2050ff686e042p+00, 0x1.3067ca853000bp+01, 0x1.9fd50896202c1p+03, 0x1.421260df197f9p+01, -0x1.d4e90964f7857p+00, 0x1.a3823b77ef445p-03, -0x1.9ed2ec0bfbe95p+03, -0x1.21e62c8a06ddbp+02, -0x1.8166753d4b068p+03, 0x1.a95689af1358bp+03, 0x1.5e42e8f9048a3p-02, -0x1.b1cde415311d4p+02, -0x1.1de00a996f5bbp+00, 0x1.6adbe268476b6p+01, 0x1.5e8d4d401dc13p+02, -0x1.687584ce91369p+00}),
	b:  mat.NewDense(4, 1, []float64{-0x1.b7dfbda19ac41p-458, -0x1.948580b02155dp-456, 0x1.5b0a5a51cd344p-457, -0x1.175d8b54840cap-455}),
	c:  mat.NewDense(1, 4, []float64{0x1.19c14e8d5ed9dp-621, -0x1.229744638cfd9p-623, -0x1.3d5a94b51e65ep-620, 0x1.4c7b700733db7p-621}),
	d:  mat.NewDense(1, 1, []float64{0}),
	eb: -455, ec: -620, k: -1075,
}

// YSDREB: census axis-hid/10-unobs, variant mixB (eb 34, ec -1009): an
// output near 2^-1000 whose stored products C·x round in the subnormal
// range (base 1.2e-6 of peak off with nil).
var axisHid10UnobsMixB = scaledVariant{
	a:  mat.NewDense(5, 5, []float64{-0x1.8591ec2f816e7p+00, -0x1.8b71d5e77e2fdp+03, 0x1.4c80e58ae6af3p-01, 0x1.3b8dbaaf07fe9p+02, -0x1.3c4a621415f5dp+03, 0x1.9ab45b19b1434p+03, -0x1.d4eed0371cbafp-01, 0x1.9041199738538p+00, 0x1.2449143b2e825p+04, 0x1.aced2d3396386p+04, -0x1.a1e16e86fc4e1p-01, -0x1.17ce300a6787ap+01, -0x1.587e0f4262b0cp+01, -0x1.82d20a5a601f6p+00, -0x1.1b37f47a88adap+02, -0x1.66953cac1c4c9p+01, -0x1.39814164d43f5p+04, 0x1.ec8369da88ebdp-02, -0x1.34cfa0e00cdc9p-01, -0x1.83d97731733c7p+04, 0x1.44ce8f59a2c15p+03, -0x1.ad5bb71af9ff9p+04, 0x1.eb8372760b2cdp+01, 0x1.778ec900a7f93p+04, 0x1.f15bf3163a667p-02}),
	b:  mat.NewDense(5, 1, []float64{0x1.131f417156e1ap+34, 0x1.c58fe78ecf02ep+33, 0x1.d315eaf594d63p+33, -0x1.6de08da271fb5p+33, 0x1.5b959b180e33ep+32}),
	c:  mat.NewDense(1, 5, []float64{-0x1.36faaa03f9958p-1008, 0x1.1406af0847001p-1014, -0x1.39a52ba411f99p-1014, 0x1.0d4809ff3b36cp-1009, 0x1.858d42f26dd3fp-1011}),
	d:  mat.NewDense(1, 1, []float64{0}),
	eb: 34, ec: -1009, k: -975,
}

// scaledGap is max|y·2^-k − ref| / max|ref| over responses on one grid.
func scaledGap(t *testing.T, got, ref *TimeResponse, k int) float64 {
	t.Helper()
	if got == nil || ref == nil || len(got.T) != len(ref.T) {
		t.Fatalf("responses on different grids")
	}
	gr, rr := got.Y.RawMatrix(), ref.Y.RawMatrix()
	if gr.Rows != rr.Rows || gr.Cols != rr.Cols {
		t.Fatalf("response shapes differ")
	}
	gap, peak := 0.0, 0.0
	for i := range gr.Rows {
		for j := range gr.Cols {
			x, y := math.Ldexp(gr.Data[i*gr.Stride+j], -k), rr.Data[i*rr.Stride+j]
			gap, peak = math.Max(gap, math.Abs(x-y)), math.Max(peak, math.Abs(y))
		}
	}
	return gap / peak
}

func lsimPattern(n, m int) *mat.Dense {
	u := mat.NewDense(n, m, nil)
	for k := range n {
		for j := range m {
			u.Set(k, j, float64((k+j)%5)-2)
		}
	}
	return u
}

func uniformGrid(n int, dt float64) []float64 {
	t := make([]float64, n)
	for k := range t {
		t[k] = float64(k) * dt
	}
	return t
}

func pow2Vec(n int, e int) *mat.VecDense {
	x := mat.NewVecDense(n, nil)
	for i := range n {
		x.SetVec(i, math.Ldexp(1, e))
	}
	return x
}

// YSDREB: B scaled 2^377 drove one augmented exponential [A B; 0 0]·dt to
// about 400 squarings, which round e^{A·dt} to I; Step, Impulse and Lsim
// were 0.99 of peak off with nil. The hold now scales B down to A.
func TestStepBadlyScaledInputMatchesTwin(t *testing.T) {
	v := nseRot171Ovf
	sys, twin := v.sys(t), v.twin(t)
	n, m, _ := sys.Dims()
	for _, api := range []string{"Step", "Impulse"} {
		run := Step
		if api == "Impulse" {
			run = Impulse
		}
		got, err := run(sys, 0)
		if err != nil {
			t.Fatalf("%s: %v", api, err)
		}
		ref, err := run(twin, 0)
		if err != nil {
			t.Fatalf("%s twin: %v", api, err)
		}
		if g := scaledGap(t, got, ref, v.k); !(g <= 1e-9) {
			t.Errorf("%s: %.3g of peak off the twin", api, g)
		}
	}
	step, _ := Step(twin, 0)
	ts := uniformGrid(201, step.T[len(step.T)-1]/200)
	u := lsimPattern(201, m)
	for _, x0 := range []bool{false, true} {
		var xs, xt *mat.VecDense
		if x0 {
			xs, xt = pow2Vec(n, v.eb), pow2Vec(n, 0)
		}
		got, err := Lsim(sys, u, ts, xs)
		if err != nil {
			t.Fatalf("Lsim x0 %v: %v", x0, err)
		}
		ref, err := Lsim(twin, u, ts, xt)
		if err != nil {
			t.Fatalf("Lsim x0 %v twin: %v", x0, err)
		}
		if g := scaledGap(t, got, ref, v.k); !(g <= 1e-9) {
			t.Errorf("Lsim x0 %v: %.3g of peak off the twin", x0, g)
		}
	}
}

// YSDREB: the same failure inside a stiffModalHold leaf: nse-twin/46 time
// variant Lsim was 0.8 of peak off with nil.
func TestLsimBadlyScaledSplitHoldMatchesTwin(t *testing.T) {
	v := nseTwin46Time
	sys, twin := v.sys(t), v.twin(t)
	n, m, _ := sys.Dims()
	tt := uniformGrid(201, 0x1.12p-3)
	ts := make([]float64, len(tt))
	for k, x := range tt {
		ts[k] = math.Ldexp(x, -v.t)
	}
	u := lsimPattern(201, m)
	for _, x0 := range []bool{false, true} {
		var xs, xt *mat.VecDense
		if x0 {
			xs, xt = pow2Vec(n, v.eb-v.t), pow2Vec(n, 0)
		}
		got, err := Lsim(sys, u, ts, xs)
		if err != nil {
			t.Fatalf("Lsim x0 %v: %v", x0, err)
		}
		ref, err := Lsim(twin, u, tt, xt)
		if err != nil {
			t.Fatalf("Lsim x0 %v twin: %v", x0, err)
		}
		if g := scaledGap(t, got, ref, v.k); !(g <= 1e-9) {
			t.Errorf("Lsim x0 %v: %.3g of peak off the twin", x0, g)
		}
	}
}

// YSDREB: an output peak a few subnormal ulps above zero (census
// axis-hid/1-unc unf, base nil and up to 1.0 of peak off) is unverified;
// lifted by 2^60 into the normal range it is nil and matches the twin.
func TestTimeResponseScaledSubnormalOutputUnverified(t *testing.T) {
	v := axisHid1UncUnf
	sys := v.sys(t)
	_, m, _ := sys.Dims()
	step, err := Step(sys, 0)
	if step == nil || !errors.Is(err, ErrAccuracyUnverified) || !strings.Contains(err.Error(), "subnormal") {
		t.Fatalf("Step: err %v, want a response with subnormal-output ErrAccuracyUnverified", err)
	}
	imp, err := Impulse(sys, 0)
	if imp == nil || !errors.Is(err, ErrAccuracyUnverified) || !strings.Contains(err.Error(), "subnormal") {
		t.Fatalf("Impulse: err %v, want a response with subnormal-output ErrAccuracyUnverified", err)
	}
	ts := uniformGrid(201, step.T[len(step.T)-1]/200)
	ls, err := Lsim(sys, lsimPattern(201, m), ts, nil)
	if ls == nil || !errors.Is(err, ErrAccuracyUnverified) || !strings.Contains(err.Error(), "subnormal") {
		t.Fatalf("Lsim: err %v, want a response with subnormal-output ErrAccuracyUnverified", err)
	}
	lifted := v
	lifted.c, _ = ldexpDenseExact(v.c, 60)
	lifted.ec += 60
	lifted.k += 60
	got, err := Step(lifted.sys(t), 0)
	if err != nil {
		t.Fatalf("lifted Step: %v", err)
	}
	ref, err := Step(lifted.twin(t), 0)
	if err != nil {
		t.Fatal(err)
	}
	if g := scaledGap(t, got, ref, lifted.k); !(g <= 1e-9) {
		t.Fatalf("lifted Step %.3g of peak off the twin", g)
	}
}

// YSDREB: an output near 2^-1000 is formed in scaled coordinates; stored,
// its products C·x rounded in the subnormal range.
func TestStepSubnormalProductsScaled(t *testing.T) {
	v := axisHid10UnobsMixB
	for _, api := range []string{"Step", "Impulse"} {
		run := Step
		if api == "Impulse" {
			run = Impulse
		}
		got, err := run(v.sys(t), 0)
		if err != nil {
			t.Fatalf("%s: %v", api, err)
		}
		ref, err := run(v.twin(t), 0)
		if err != nil {
			t.Fatal(err)
		}
		if g := scaledGap(t, got, ref, v.k); !(g <= 1e-9) {
			t.Errorf("%s %.3g of peak off the twin", api, g)
		}
	}
}

func scaledSpanPlant(t *testing.T, ea int, b, c []float64, d float64) *System {
	a := mat.NewDense(2, 2, []float64{-1, 0.5, 0.25, -0.75})
	a.Scale(math.Ldexp(1, ea), a)
	return mustNew(t, a, mat.NewDense(2, 1, b), mat.NewDense(1, 2, c), mat.NewDense(1, 1, []float64{d}), 0)
}

// YSDREB: scaled coordinates apply beyond 2^±timeScaleSpan of the state
// or output scale, or where B would dominate the hold exponential. A
// scaling that would round an entry runs the model as stored, unverified.
func TestTimeResponseScaledCoordinatesSpan(t *testing.T) {
	refused := func(err error) bool {
		return errors.Is(err, ErrAccuracyUnverified) && strings.Contains(err.Error(), "would round")
	}
	for _, tc := range []struct {
		name   string
		ea     int
		b, c   []float64
		d      float64
		x0     []float64
		refuse bool
	}{
		{"step hold 2^15", 0, []float64{0x1p15, 0x1p-1020}, []float64{1, 1}, 0, nil, false},
		{"step hold 2^16", 0, []float64{0x1p16, 0x1p-1020}, []float64{1, 1}, 0, nil, true},
		{"step state 2^512", 0, []float64{0x1p512, 0x1p-600}, []float64{1, 1}, 0, nil, true},
		{"step state 2^513", 0, []float64{0x1p513, 0x1p-600}, []float64{1, 1}, 0, nil, true},
		{"step state 2^-512", 0, []float64{0x1p-512, 0x1p-513}, []float64{1, 1}, 0x1p600, nil, false},
		{"step state 2^-513", 0, []float64{0x1p-513, 0x1p-514}, []float64{1, 1}, 0x1p600, nil, true},
		{"step output 2^512", 0, []float64{1, 1}, []float64{0x1p512, 0x1p-600}, 0, nil, false},
		{"step output 2^513", 0, []float64{1, 1}, []float64{0x1p513, 0x1p-600}, 0, nil, true},
		{"initial state 2^512", 0, []float64{1, 1}, []float64{1, 1}, 0, []float64{0x1p512, 0x1p-600}, false},
		{"initial state 2^513", 0, []float64{1, 1}, []float64{1, 1}, 0, []float64{0x1p513, 0x1p-600}, true},
		{"step state 2^512 over A 2^8", 8, []float64{0x1p520, 0x1p-600}, []float64{0x1p-520, 0x1p-520}, 0, nil, true},
		{"step state 2^513 over A 2^8", 8, []float64{0x1p521, 0x1p-600}, []float64{0x1p-520, 0x1p-520}, 0, nil, true},
		{"step state 2^513 output 1", 0, []float64{0x1p513, 0x1p-600}, []float64{0x1p-513, 0x1p-513}, 0, nil, true},
		{"step state 2^-512 output 1", 0, []float64{0x1p-512, 0x1p-513}, []float64{0x1p512, 0x1p-600}, 0, nil, false},
		{"step state 2^-513 output 1", 0, []float64{0x1p-513, 0x1p-514}, []float64{0x1p513, 0x1p-600}, 0, nil, true},
		{"step output 2^-512", 0, []float64{1, 1}, []float64{0x1p-512, 0x1p-513}, 0x1p600, nil, false},
		{"step output 2^-513", 0, []float64{1, 1}, []float64{0x1p-513, 0x1p-514}, 0x1p600, nil, true},
	} {
		sys := scaledSpanPlant(t, tc.ea, tc.b, tc.c, tc.d)
		var resp *TimeResponse
		var err error
		if tc.x0 != nil {
			resp, err = Initial(sys, mat.NewVecDense(2, tc.x0), 0)
		} else {
			resp, err = Step(sys, 0)
		}
		if resp == nil {
			t.Fatalf("%s: no response: %v", tc.name, err)
		}
		if tc.refuse != refused(err) || (!tc.refuse && err != nil) {
			t.Errorf("%s: err %v, want refused %v", tc.name, err, tc.refuse)
		}
	}
}

// YSDREB: an output that underflows whole after the map back is
// unverified; one exactly zero in scaled coordinates (x1 never driven) is
// nil and zero; one beyond float64 range is ErrOverflow without a response.
func TestStepScaledOutputUnderflowOverflowZero(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{-1, 0, 0.5, -0.75})
	under := mustNew(t, a, mat.NewDense(2, 1, []float64{0x1p-600, 0x1p-600}), mat.NewDense(1, 2, []float64{0x1p-500, 0x1p-500}), mat.NewDense(1, 1, nil), 0)
	resp, err := Step(under, 0)
	if resp == nil || !errors.Is(err, ErrAccuracyUnverified) || !strings.Contains(err.Error(), "subnormal") {
		t.Fatalf("underflowed Step: err %v, want a response with subnormal-output ErrAccuracyUnverified", err)
	}
	zero := mustNew(t, a, mat.NewDense(2, 1, []float64{0, 0x1p-600}), mat.NewDense(1, 2, []float64{0x1p-500, 0}), mat.NewDense(1, 1, nil), 0)
	resp, err = Step(zero, 0)
	if err != nil || resp == nil || maxAbsDense(resp.Y) != 0 {
		t.Fatalf("structurally zero Step: err %v, want zeros with nil", err)
	}
	coupled := mustNew(t, mat.NewDense(2, 2, []float64{-1, 0x1p-1000, 0.5, -0.75}), mat.NewDense(2, 1, []float64{0, 0x1p-600}), mat.NewDense(1, 2, []float64{0x1p-500, 0}), mat.NewDense(1, 1, nil), 0)
	resp, err = Step(coupled, 0)
	if resp == nil || maxAbsDense(resp.Y) != 0 || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Step underflowed to zero through a coupling: err %v, want zeros with ErrAccuracyUnverified", err)
	}
	resp, err = Lsim(zero, mat.NewDense(50, 1, nil), uniformGrid(50, 0.1), mat.NewVecDense(2, []float64{0, 1}))
	if err != nil || resp == nil || maxAbsDense(resp.Y) != 0 {
		t.Fatalf("structurally zero Lsim from x0: err %v, want zeros with nil", err)
	}
	ts := uniformGrid(50, 0.1)
	resp, err = Lsim(zero, mat.NewDense(50, 1, nil), ts, nil)
	if err != nil || resp == nil || maxAbsDense(resp.Y) != 0 {
		t.Fatalf("Lsim with zero input: err %v, want zeros with nil", err)
	}
	over := mustNew(t, a, mat.NewDense(2, 1, []float64{0x1p600, 0x1p600}), mat.NewDense(1, 2, []float64{0x1p600, 0x1p600}), mat.NewDense(1, 1, nil), 0)
	resp, err = Step(over, 0)
	if resp != nil || !errors.Is(err, ErrOverflow) {
		t.Fatalf("Step beyond float64 range: resp %v, err %v, want ErrOverflow without a response", resp != nil, err)
	}
}

// YSDREB: where the estimated scales are far off, the scaled run may
// overflow; the stored model then runs. Here a chain of 2^458 couplings
// carries a state scale of 2^-1358 to an output of order 2^16 that the
// stored run loses to zeros; those zeros are not structural and come
// unverified.
func TestStepScaledRunOverflowRunsStored(t *testing.T) {
	a := mat.NewDense(3, 3, []float64{-1, 0x1p458, 0, 0, -1, 0x1p458, 0, 0, -1})
	sys := mustNew(t, a, mat.NewDense(3, 1, []float64{0, 0, 0x1p-900}), mat.NewDense(1, 3, []float64{1, 0, 0}), mat.NewDense(1, 1, nil), 0)
	if _, _, ok := timeScale(sys, nil, true); !ok {
		t.Fatal("plant not taken into scaled coordinates")
	}
	resp, err := Step(sys, 0)
	if resp == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Step: resp %v, err %v; want the stored response with ErrAccuracyUnverified", resp != nil, err)
	}
}

// The unscaled product B·u is normal even for the smallest input.
func TestLsimScaledTinyInput(t *testing.T) {
	sys := mustNew(t, mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{0x1p600}), mat.NewDense(1, 1, []float64{0x1p-500}), mat.NewDense(1, 1, nil), 0)
	twin := mustNew(t, mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), 0)
	ts := uniformGrid(50, 0.1)
	for _, e := range []int{-1074, -1060} {
		u := mat.NewDense(50, 1, nil)
		ut := mat.NewDense(50, 1, nil)
		for k := range 50 {
			u.Set(k, 0, math.Ldexp(1, e))
			ut.Set(k, 0, 1)
		}
		got, err := Lsim(sys, u, ts, nil)
		if err != nil {
			t.Fatalf("u 2^%d: %v", e, err)
		}
		ref, err := Lsim(twin, ut, ts, nil)
		if err != nil {
			t.Fatal(err)
		}
		if g := scaledGap(t, got, ref, 100+e); !(g <= 1e-12) {
			t.Errorf("u 2^%d: %.3g of peak off", e, g)
		}
	}
}

// YSDREB: a model whose A is graded beyond geevBignum keeps the
// coordinates of gradedTimeResponse; its largest entry is no scale of the
// state, and x0 scaled by it here would round.
func TestInitialGradedNotScaled(t *testing.T) {
	_, graded := gradedTwin(t, []int{0, 500, -480}, 0, 0)
	x0 := mat.NewVecDense(3, []float64{1, 0x1p600, 0x1p-480})
	if _, _, ok := timeScale(graded, x0, false); ok {
		t.Fatal("graded A taken into scaled coordinates")
	}
	resp, err := Initial(graded, x0, 0)
	if resp == nil || (err != nil && strings.Contains(err.Error(), "would round")) {
		t.Fatalf("Initial of a graded model: resp %v, err %v; want the graded route", resp != nil, err)
	}
}

// YSDREB: in scaled coordinates a zero output is nil only where it is
// structurally zero for the inputs u drives; one that underflowed through
// a coupling or a product D·u is unverified.
func TestLsimScaledStructuralZero(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{-1, 0, 0.5, -0.75})
	b := mat.NewDense(2, 2, []float64{0x1p-600, 0, 0, 0x1p-600})
	c := mat.NewDense(1, 2, []float64{0x1p-500, 0})
	ts := uniformGrid(50, 0.1)
	drive := func(col int, v float64) *mat.Dense {
		u := mat.NewDense(50, 2, nil)
		for k := range 50 {
			u.Set(k, col, v)
		}
		return u
	}
	cases := []struct {
		name string
		d    float64
		u    *mat.Dense
		nil_ bool
	}{
		{"undriven observed path", 0, drive(1, 1), true},
		{"driven path underflows", 0, drive(0, 0x1p-200), false},
		{"D·u underflows", 0x1p-600, drive(1, 0x1p-600), false},
	}
	for _, tc := range cases {
		sys := mustNew(t, a, b, c, mat.NewDense(1, 2, []float64{0, tc.d}), 0)
		if _, _, ok := timeScale(sys, nil, true); !ok {
			t.Fatalf("%s: plant not taken into scaled coordinates", tc.name)
		}
		resp, err := Lsim(sys, tc.u, ts, nil)
		if resp == nil || maxAbsDense(resp.Y) != 0 {
			t.Fatalf("%s: resp %v, err %v; want zeros", tc.name, resp != nil, err)
		}
		if tc.nil_ != (err == nil) || (err != nil && !errors.Is(err, ErrAccuracyUnverified)) {
			t.Errorf("%s: err %v, want nil %v else ErrAccuracyUnverified", tc.name, err, tc.nil_)
		}
	}
}

func TestTimeScaleIgnoresPadding(t *testing.T) {
	padded := mat.NewDense(2, 3, []float64{-1, 2, 0x1p700, 0, -2, 0})
	b := mat.NewDense(2, 2, []float64{0x1p600, 0x1p900, 1, 0})
	c := mat.NewDense(2, 3, []float64{0, 1, 0x1p550, 1, 0, 0})
	sys := &System{A: padded.Slice(0, 2, 0, 2).(*mat.Dense), B: b.Slice(0, 2, 0, 1).(*mat.Dense), C: c.Slice(0, 2, 0, 2).(*mat.Dense), D: mat.NewDense(2, 1, nil)}
	if beta, gamma, ok := timeScale(sys, nil, true); !ok || beta != 599 || gamma != 0 {
		t.Fatalf("timeScale = %d, %d, %v; want 599, 0, true", beta, gamma, ok)
	}
}

func TestStructuralZeroOutputDescriptorCoupling(t *testing.T) {
	sys, err := NewDescriptor(
		mat.NewDense(2, 2, []float64{-1, 0, 0, -2}),
		mat.NewDense(2, 1, []float64{0, 1}),
		mat.NewDense(1, 2, []float64{1, 0}),
		mat.NewDense(1, 1, nil),
		mat.NewDense(2, 2, []float64{1, 1, 0, 1}), 0)
	if err != nil {
		t.Fatal(err)
	}
	if structuralZeroOutput(sys, nil, allInputs) {
		t.Fatal("E couples the driven state to the observed state")
	}
}

func TestDiscreteTimeResponseHiddenGrowth(t *testing.T) {
	// [1, 3]ᵀ is a stable eigenvector. Rounding the drive can excite the
	// eigenvalue 2, although the exact response obeys y⁺ = y/2 + u.
	sys := mustNew(t, mat.NewDense(2, 2, []float64{2.75, -0.75, 2.25, -0.25}),
		mat.NewDense(2, 1, []float64{1, 3}), mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, nil), 0.1)
	times := uniformGrid(100, sys.Dt)
	u := mat.NewDense(len(times), 1, nil)
	for k := range times {
		u.Set(k, 0, 1+float64(k%3)/10)
	}
	resp, err := Lsim(sys, u, times, nil)
	if resp == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("hidden unstable mode: have response %v, err %v; want response and ErrAccuracyUnverified", resp != nil, err)
	}
	padded := mustNew(t, mat.NewDense(5, 5, nil), mat.NewDense(5, 1, []float64{0, 1, 0, 0, 3}), mat.NewDense(1, 5, []float64{0, 1, 0, 0, 0}), mat.NewDense(1, 1, nil), sys.Dt)
	padded.A.Set(1, 1, 2.75)
	padded.A.Set(1, 4, -0.75)
	padded.A.Set(4, 1, 2.25)
	padded.A.Set(4, 4, -0.25)
	resp, err = Lsim(padded, u, times, nil)
	if resp == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("padded recursion: response %t, err %v", resp != nil, err)
	}
	stable := sys.Copy()
	stable.A.Scale(0.125, stable.A)
	if _, err := Lsim(stable, u, times, nil); err != nil {
		t.Fatalf("contractive recursion: %v", err)
	}
}

// YSDREB: the input scaling is capped where B·2^-β would leave a small
// entry subnormal; uncapped it is refused and B keeps all its squarings.
func TestTimeHoldInputScaleCapped(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{-1, 0.5, 0.25, -0.75})
	b := mat.NewDense(2, 1, []float64{0x1p60, 0x1p-1000})
	if beta := timeHoldInputScale(a, b, 1); beta != 22 {
		t.Fatalf("β = %d, want 22 (cap of 2^-1000)", beta)
	}
	ad, _, ok := timeHoldLeaf(a, b, 1, false)
	if !ok {
		t.Fatal("time hold failed")
	}
	want := expmScaled(a, 1)
	d := 0.0
	for i, x := range ad.RawMatrix().Data {
		d = math.Max(d, math.Abs(x-want.RawMatrix().Data[i]))
	}
	if !(d <= 1e-3) {
		t.Fatalf("e^{a·dt} %.3g off with the capped input scaling", d)
	}
	for _, tc := range []struct {
		b0, aScale float64
		want       int
	}{
		{0x1.fffp15, 1, 0},
		{0x1p16, 1, 16},
		{0x1p19, 16, 0},
		{0x1p20, 16, 16},
	} {
		as := mat.NewDense(2, 2, nil)
		as.Scale(tc.aScale, a)
		if beta := timeHoldInputScale(as, mat.NewDense(2, 1, []float64{tc.b0, 0}), 1); beta != tc.want {
			t.Errorf("‖b‖₁ %g over ‖a‖₁ %g: β = %d, want %d", tc.b0, mat.Norm(as, 1), beta, tc.want)
		}
	}
}

func TestTimeHoldInputScaleSubnormalAndStiff(t *testing.T) {
	a := mat.NewDense(2, 2, []float64{-1, 1, 0, -1})
	b := mat.NewDense(2, 1, []float64{0x1p60, math.SmallestNonzeroFloat64})
	if got := timeHoldInputScale(a, b, 1); got != 0 {
		t.Fatalf("subnormal input: scale = %d, want 0", got)
	}
	b.Set(1, 0, 1)
	if got := timeHoldInputScale(a, b, 500); got != 0 {
		t.Fatalf("stiff augmented exponential: scale = %d, want 0", got)
	}
}

// The held-out grading of planted/2 moved Step by 2.2% of peak. The
// rotated seed 50 moved Step by 184% and Lsim by 1.5% on amd64.
func TestTimeResponseScaledStiffTwins(t *testing.T) {
	planted := stiffPlantedCase(rand.New(rand.NewPCG(2, 0x5713ff)))
	rot, _ := nearSingularEFold(t, 50)
	_, nonmix := nearSingularEFold(t, 126)
	n, _, _ := rot.Dims()
	for _, tc := range []struct {
		name   string
		sys    *System
		r      []int
		eb, ec int
	}{
		{"planted", planted, []int{-239, 227, 41, 606}, 100, 61},
		{"held-out", planted, []int{-108, 162, 124, -322}, 3, 6},
		{"rotated", rot, make([]int, n), 471, 522},
		{"nonmixing", nonmix, []int{215, -94, 617}, -22, 74},
	} {
		t.Run(tc.name, func(t *testing.T) {
			twin := tc.sys
			scaled := twin.Copy()
			scaled.A.Apply(func(i, j int, x float64) float64 { return math.Ldexp(x, tc.r[i]-tc.r[j]) }, twin.A)
			scaled.B.Apply(func(i, _ int, x float64) float64 { return math.Ldexp(x, tc.eb+tc.r[i]) }, twin.B)
			scaled.C.Apply(func(_, j int, x float64) float64 { return math.Ldexp(x, tc.ec-tc.r[j]) }, twin.C)
			scaled.D.Apply(func(_, _ int, x float64) float64 { return math.Ldexp(x, tc.eb+tc.ec) }, twin.D)
			check := func(name string, got *TimeResponse, err error, ref *TimeResponse, rerr error) {
				t.Helper()
				if got == nil || ref == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) || rerr != nil && !errors.Is(rerr, ErrAccuracyUnverified) {
					t.Fatalf("%s: got %v, %v, twin %v, %v", name, got != nil, err, ref != nil, rerr)
				}
				if err == nil {
					if rerr != nil {
						t.Fatalf("%s: scaled verified despite twin warning: %v", name, rerr)
					}
					if g := scaledGap(t, got, ref, tc.eb+tc.ec); !(g <= 1e-7) {
						t.Errorf("%s: %.3g of peak off the twin", name, g)
					}
				}
			}
			ref, rerr := Step(twin, 0)
			got, err := Step(scaled, 0)
			check("Step", got, err, ref, rerr)
			_, m, _ := twin.Dims()
			ts := uniformGrid(201, ref.T[len(ref.T)-1]/200)
			u := lsimPattern(len(ts), m)
			ref, rerr = Lsim(twin, u, ts, nil)
			got, err = Lsim(scaled, u, ts, nil)
			check("Lsim", got, err, ref, rerr)
		})
	}
}

func TestStepScaledOverflowRetainsEstimate(t *testing.T) {
	sys := scaledSpanPlant(t, 0, []float64{0x1p600, 0}, []float64{0x1p430, 1}, 0)
	run := func(model *System, _ *mat.VecDense, _ float64) (*TimeResponse, error) {
		y := 1.0
		if model == sys {
			y = math.MaxFloat64 / 4
		}
		return &TimeResponse{T: []float64{0, 1}, Y: mat.NewDense(2, 1, []float64{0, y})}, nil
	}
	got, err := scaledTimeRun("Step", sys, nil, 1, true, nil, run)
	if !errors.Is(err, ErrAccuracyUnverified) || got == nil || got.Y.At(1, 0) != math.MaxFloat64/4 {
		t.Fatalf("scaled overflow: response %v, error %v", got, err)
	}
}

func TestTimeResponseScaledTriangularCoupling(t *testing.T) {
	sys := mustNew(t, mat.NewDense(2, 2, []float64{-1, 0x1p100, 0, -2}), mat.NewDense(2, 1, []float64{0, 1}), mat.NewDense(1, 2, []float64{0x1p-100, 0}), mat.NewDense(1, 1, nil), 0)
	resp, err := Step(sys, 1)
	if resp == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Step returned a response %t, err %v", resp != nil, err)
	}
	if err == nil {
		got := resp.Y.At(0, len(resp.T)-1)
		want := 0.5 * math.Pow(-math.Expm1(-1), 2)
		if !(math.Abs(got-want) <= 1e-7*want) {
			t.Fatalf("Step(1) = %g with nil error, want %g", got, want)
		}
	}
}

func TestTimeResponseScaledPreservesInvalidDelay(t *testing.T) {
	sys := mustNew(t, mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{0x1p600}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), 0)
	sys.Delay = &mat.Dense{}
	check := func(name string, r *TimeResponse, err error) {
		t.Helper()
		if r != nil || !errors.Is(err, ErrDimensionMismatch) {
			t.Errorf("%s with empty delay: response %t, err %v", name, r != nil, err)
		}
	}
	r, err := Impulse(sys, 1)
	check("Impulse", r, err)
	r, err = Initial(sys, mat.NewVecDense(1, []float64{0x1p600}), 1)
	check("Initial", r, err)
	r, err = Lsim(sys, mat.NewDense(2, 1, []float64{0x1p-600, 0}), []float64{0, 1}, nil)
	check("Lsim", r, err)
}

func TestTimeResponseScaledIntermediateUnderflow(t *testing.T) {
	a := mat.NewDense(4, 4, []float64{
		0, 0x1p400, 0, 0,
		0, 0, 0x1p-100, 0,
		0, 0, 0, 0,
		0, 0, 0, 0,
	})
	sys := mustNew(t, a, mat.NewDense(4, 1, []float64{0x1p-100, 0, 0x1p-400, 0x1p1000}), mat.NewDense(1, 4, []float64{1, 0, 0, 0}), mat.NewDense(1, 1, nil), 1)
	check := func(api string, r *TimeResponse, err error, index int, want float64) {
		t.Helper()
		if r == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("%s: response %t err %v", api, r != nil, err)
		}
		if got := r.Y.RawMatrix().Data[index]; err == nil && got != want {
			t.Errorf("%s sample %d: got %g without warning, want %g", api, index, got, want)
		}
	}
	r, err := Step(sys, 3)
	check("Step", r, err, 3, 0x1p-99)
	r, err = Impulse(sys, 3)
	check("Impulse", r, err, 3, 0x1p-100)
	r, err = Initial(sys, mat.NewVecDense(4, []float64{0x1p-100, 0, 0x1p-400, 0x1p600}), 3)
	check("Initial", r, err, 2, 0x1p-100)
	r, err = Lsim(sys, mat.NewDense(4, 1, []float64{1, 1, 1, 1}), []float64{0, 1, 2, 3}, nil)
	check("Lsim", r, err, 3, 0x1p-99)
}

func TestTimeResponseScaledGradedZeroTrace(t *testing.T) {
	sys := mustNew(t, mat.NewDense(2, 2, []float64{0, 0x1p500, 0, 0}), mat.NewDense(2, 1, []float64{0, 0x1p-600}), mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, nil), 1)
	r, err := Lsim(sys, mat.NewDense(3, 1, []float64{0x1p-600, 0, 0}), []float64{0, 1, 2}, nil)
	if r == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Lsim: response %t err %v", r != nil, err)
	}
	if got := r.Y.RawMatrix().Data[2]; err == nil && got != 0x1p-700 {
		t.Fatalf("Lsim: got %g without warning, want 2^-700", got)
	}
}

func TestTimeResponseScaledInactiveChannel(t *testing.T) {
	sys := mustNew(t, mat.NewDense(2, 2, []float64{0, 0x1p400, 0, 0}), mat.NewDense(2, 2, []float64{0x1p1000, 0, 0, 0x1p-400}), mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 2, []float64{0, 1}), 1)
	r, err := Lsim(sys, mat.NewDense(3, 2, []float64{0, 0x1p-100, 0, 0, 0, 0}), []float64{0, 1, 2}, nil)
	if r == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Lsim: response %t err %v", r != nil, err)
	}
	if got := r.Y.RawMatrix().Data[2]; err == nil && got != 0x1p-100 {
		t.Fatalf("Lsim: got %g without warning, want 2^-100", got)
	}
}

func TestTimeResponseScaledTriangularSplit(t *testing.T) {
	sys := mustNew(t, mat.NewDense(3, 3, []float64{-0x1p80, 0, 0, 0, -1, 0.5, 0, 0, -2}), mat.NewDense(3, 1, []float64{0, 0x1p60, 0}), mat.NewDense(1, 3, []float64{0, 0x1p60, 0}), mat.NewDense(1, 1, nil), 0)
	r, err := Lsim(sys, mat.NewDense(2, 1, []float64{1, 1}), []float64{0, 1}, nil)
	if err != nil || r == nil {
		t.Fatalf("Lsim: response %t err %v", r != nil, err)
	}
	want := -math.Expm1(-1)
	if got := math.Ldexp(r.Y.RawMatrix().Data[1], -120); !(math.Abs(got-want) < 1e-12) {
		t.Fatalf("scaled Lsim: got %g want %g", got, want)
	}
}

func TestTimeResponseScaledAutonomousTriangular(t *testing.T) {
	sys := &System{A: mat.NewDense(2, 2, []float64{-0x1p20, .25, 0, -1}), C: mat.NewDense(1, 2, []float64{1, 0})}
	r, err := Lsim(sys, nil, []float64{0, 1}, mat.NewVecDense(2, []float64{0, 1}))
	if r == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Lsim: response %t err %v", r != nil, err)
	}
	want := 0.25 * math.Exp(-1) / (0x1p20 - 1)
	if got := r.Y.RawMatrix().Data[1]; err == nil && !(math.Abs(got-want) < 1e-7*want) {
		t.Fatalf("Lsim: got %g want %g", got, want)
	}
}

func TestTimeResponseScaledExactZeros(t *testing.T) {
	sys := mustNew(t, mat.NewDense(2, 2, []float64{-1, 0, .5, -2}), mat.NewDense(2, 1, []float64{0, 0x1p20}), mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, []float64{1}), 0)
	r, err := Impulse(sys, 1)
	if err != nil || r == nil || !allZeroDense(r.Y) {
		t.Fatalf("Impulse drops continuous D: response %t err %v", r != nil, err)
	}
	sys.InputDelay = []float64{2}
	r, err = Step(sys, 1)
	if err != nil || r == nil || !allZeroDense(r.Y) {
		t.Fatalf("Step before input arrival: response %t err %v", r != nil, err)
	}
}

func TestTimeResponseScaledStiffRange(t *testing.T) {
	_, twin := nearSingularEFold(t, 225)
	// At the last automatic sample, t = 7/λmax, the triangular
	// step is 385.4674482811024. Multiplying by 2^1016 overflows.
	const want = 385.4674482811024
	for _, k := range []int{1015, 1016, 1020} {
		sys := twin.Copy()
		sys.B.Scale(0x1p510, twin.B)
		sys.C.Scale(math.Ldexp(1, k-510), twin.C)
		sys.D.Scale(math.Ldexp(1, k), twin.D)
		r, err := Step(sys, 0)
		if k >= 1016 {
			if r != nil || !errors.Is(err, ErrOverflow) {
				t.Fatalf("2^%d: response %t, error %v", k, r != nil, err)
			}
			continue
		}
		if r == nil || err != nil || !allFiniteDense(r.Y) {
			t.Fatalf("2^%d: response %t, error %v", k, r != nil, err)
		}
		if got := math.Ldexp(r.Y.At(0, len(r.T)-1), -k); !(math.Abs(got-want) <= 1e-7*want) {
			t.Fatalf("2^%d: scaled final sample %g, want %g", k, got, want)
		}
	}
}

func TestTimeResponseScaledUnresolvedPeak(t *testing.T) {
	sys := scaledSpanPlant(t, 0, []float64{0x1p600, 1}, []float64{1, 1}, 0)
	for _, tiny := range []float64{0, 0x1p-1074} {
		run := func(model *System, _ *mat.VecDense, _ float64) (*TimeResponse, error) {
			y := tiny
			if model == sys {
				y = 1
			}
			return &TimeResponse{T: []float64{0, 1}, Y: mat.NewDense(1, 2, []float64{0, y})}, nil
		}
		got, err := scaledTimeRun("Step", sys, nil, 1, true, nil, run)
		if got == nil || got.Y.At(0, 1) != 1 || !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("peak %g: response %v err %v, want stored estimate with warning", tiny, got, err)
		}
	}
}

func checkScaledFinal(t *testing.T, api string, r *TimeResponse, err error, want float64) {
	t.Helper()
	if r == nil || r.Y == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("%s: response %t err %v", api, r != nil, err)
		return
	}
	got := r.Y.RawMatrix().Data[len(r.T)-1]
	if !isFinite(got) || err == nil && !(math.Abs(got/want-1) <= 1e-7) {
		t.Errorf("%s: got %.16g err %v, want %.16g or an unverified estimate", api, got, err, want)
	}
}

func TestTimeResponseScaledContinuousUnderflow(t *testing.T) {
	a := mat.NewDense(4, 4, []float64{
		1, 0x1p-100, 0, 0,
		0, 0, 0, 0,
		0, 0, 0, 0,
		0, 0, 0, 0,
	})
	v := []float64{0, 0x1p-400, 1, 0x1p600}
	sys := mustNew(t, a, mat.NewDense(4, 1, v), mat.NewDense(1, 4, []float64{1, 0, 1, 0}), mat.NewDense(1, 1, nil), 0)
	tf := 500 * math.Ln2
	r, err := Initial(sys, mat.NewVecDense(4, v), tf)
	checkScaledFinal(t, "Initial", r, err, 2)
	r, err = Impulse(sys, tf)
	checkScaledFinal(t, "Impulse", r, err, 2)
	r, err = Step(sys, tf)
	checkScaledFinal(t, "Step", r, err, tf+1)
	grid, u := make([]float64, 348), make([]float64, 348)
	for i := range grid {
		grid[i], u[i] = float64(i), 1
	}
	r, err = Lsim(sys, mat.NewDense(len(u), 1, u), grid, nil)
	checkScaledFinal(t, "Lsim", r, err, 347+0x1p-500*(math.Expm1(347)-347))
}

func TestTimeResponseScaledMixedTinySamples(t *testing.T) {
	sys := mustNew(t, mat.NewDense(1, 1, nil), mat.NewDense(1, 1, []float64{0x1p600}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{0x1p-422}), 0)
	grid, u := make([]float64, 257), make([]float64, 257)
	for i := range grid {
		grid[i], u[i] = float64(i)*.25, math.SmallestNonzeroFloat64
	}
	u[256] = 0x1p-24
	r, err := Lsim(sys, mat.NewDense(len(u), 1, u), grid, nil)
	checkScaledFinal(t, "Lsim", r, err, 0x1p-446+0x1p-468)
}

func TestTimeResponseScaledUnavailableReplay(t *testing.T) {
	a := mat.NewDense(5, 5, []float64{
		0, 0x1p400, 0, 0, 0,
		0, 0, 0x1p400, 0, 0,
		0, 0, 0, 0x1p-100, 0,
		0, 0, 0, 0, 0,
		0, 0, 0, 0, 0x1p32,
	})
	sys := mustNew(t, a, mat.NewDense(5, 1, []float64{0, 0, 0, 0x1p-400, 0x1p1000}), mat.NewDense(1, 5, []float64{1, 0, 0, 0, 0x1p-1022}), mat.NewDense(1, 1, nil), 1)
	r, err := Impulse(sys, 4)
	checkScaledFinal(t, "Impulse", r, err, 0x1p300+0x1p74)
	r, err = Lsim(sys, mat.NewDense(5, 1, []float64{1, 0, 0, 0, 0}), []float64{0, 1, 2, 3, 4}, nil)
	checkScaledFinal(t, "Lsim", r, err, 0x1p300+0x1p74)
}

func TestTimeResponseScaledSplitRange(t *testing.T) {
	a := mat.NewDense(4, 4, []float64{
		-0x1p80, 0, 0, 0,
		0, -1, .5, 0,
		0, 0, -2, 0,
		0, 0, 0, -3,
	})
	b := mat.NewDense(4, 1, []float64{0, 0x1p60, 0, 0x1p-1022})
	c := mat.NewDense(1, 4, []float64{0, 0x1p60, 0, 0})
	d := mat.NewDense(1, 1, nil)
	sys := mustNew(t, a, b, c, d, 0)
	r, err := Lsim(sys, mat.NewDense(2, 1, []float64{1, 1}), []float64{0, 1}, nil)
	want := -math.Expm1(-1) * 0x1p120
	checkScaledFinal(t, "capped scale", r, err, want)
	sys = mustNew(t, mat.DenseCopyOf(a.Slice(0, 3, 0, 3)), mat.DenseCopyOf(b.Slice(0, 3, 0, 1)), mat.DenseCopyOf(c.Slice(0, 1, 0, 3)), d, 0)
	sys.InputDelay = []float64{1}
	r, err = Lsim(sys, mat.NewDense(3, 1, []float64{1, 1, 1}), []float64{0, 1, 2}, nil)
	checkScaledFinal(t, "delayed", r, err, want)
}

func TestTimeResponseScaledPaddedSchur(t *testing.T) {
	a := mat.NewDense(2, 4, []float64{-1, 1e4, 0, -1e5, 0, -2, 0, 0}).Slice(0, 2, 0, 2).(*mat.Dense)
	if spectrallyStiff(a, 1) != spectrallyStiff(mat.DenseCopyOf(a), 1) {
		t.Fatal("padding changed the Schur stiffness test")
	}
	sys := mustNew(t, mat.DenseCopyOf(a), mat.NewDense(2, 1, []float64{0, 1}), mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, nil), 0)
	sys.A = a
	r, err := Lsim(sys, mat.NewDense(2, 1, []float64{1, 1}), []float64{0, 1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	checkScaledFinal(t, "padded", r, err, 5e3*math.Pow(math.Expm1(-1), 2))
}

func TestTimeResponseScaledChainedProducts(t *testing.T) {
	a := mat.NewDense(4, 4, []float64{
		1, 0x1p-400, 0, 0,
		0, 0, 0x1p-400, 0,
		0, 0, 0, 0,
		0, 0, 0, 0,
	})
	v := []float64{0, 0, 0x1p200, 0x1p600}
	sys := mustNew(t, a, mat.NewDense(4, 1, v), mat.NewDense(1, 4, []float64{1, 0, 1, 0}), mat.NewDense(1, 1, nil), 0)
	tf := 800 * math.Ln2
	r, err := Initial(sys, mat.NewVecDense(4, v), tf)
	checkScaledFinal(t, "Initial", r, err, 0x1p201)
	r, err = Impulse(sys, tf)
	checkScaledFinal(t, "Impulse", r, err, 0x1p201)
	r, err = Step(sys, tf)
	checkScaledFinal(t, "Step", r, err, 0x1p200*(tf+1))
	grid := uniformGrid(556, 1)
	u := mat.NewDense(len(grid), 1, nil)
	for i := range grid {
		u.Set(i, 0, 1)
	}
	r, err = Lsim(sys, u, grid, nil)
	checkScaledFinal(t, "Lsim", r, err, 0x1p200*555+0x1p-600*math.Expm1(555))
}

func TestTimeResponseScaledTriangularDrives(t *testing.T) {
	sys := mustNew(t, mat.NewDense(2, 2, []float64{-1, 0x1p100, 0, -2}), mat.NewDense(2, 1, []float64{0, 0x1p100}), mat.NewDense(1, 2, []float64{0x1p100, 0}), mat.NewDense(1, 1, nil), 0)
	x0 := mat.NewVecDense(2, []float64{0, 0x1p-200})
	want := math.Exp(-1) - math.Exp(-2)
	r, err := Initial(sys, x0, 1)
	checkScaledFinal(t, "Initial", r, err, want)
	r, err = Lsim(sys, mat.NewDense(2, 1, nil), []float64{0, 1}, x0)
	checkScaledFinal(t, "Lsim", r, err, want)
	sys.B.Set(1, 0, 1)
	sys.C.Set(0, 0, 0x1p-100)
	sys.InputDelay = []float64{1}
	r, err = Lsim(sys, mat.NewDense(3, 1, []float64{1, 1, 1}), []float64{0, 1, 2}, nil)
	checkScaledFinal(t, "delayed Lsim", r, err, .5*math.Pow(math.Expm1(-1), 2))
}

func TestTimeResponseScaledTinyGrid(t *testing.T) {
	sys := mustNew(t, mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{0x1p600}), mat.NewDense(1, 1, []float64{0x1p400}), mat.NewDense(1, 1, nil), 0)
	const dt = 0x1p-700
	r, err := Lsim(sys, mat.NewDense(2, 1, []float64{0x1p-1000, 0x1p-1000}), []float64{0, dt}, nil)
	checkScaledFinal(t, "Lsim", r, err, -math.Expm1(-dt))
}

func TestTimeResponseScaledTinyDrive(t *testing.T) {
	sys := mustNew(t, mat.NewDense(2, 2, []float64{0, 0x1p400, 0, 0}), mat.NewDense(2, 2, []float64{0, 1, 0x1p-600, 0}), mat.NewDense(1, 2, []float64{0x1p400, 0}), mat.NewDense(1, 2, []float64{0x1p200, 0}), 1)
	r, err := Lsim(sys, mat.NewDense(3, 2, []float64{0x1p-600, 0, 0, 0, 0, 0}), []float64{0, 1, 2}, nil)
	checkScaledFinal(t, "Lsim", r, err, 0x1p-400)
}
func TestTimeResponseScaledSmallInterval(t *testing.T) {
	sys := mustNew(t, mat.NewDense(1, 1, []float64{-0x1p-400}), mat.NewDense(1, 1, []float64{0x1p200}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), 0)
	r, err := Lsim(sys, mat.NewDense(2, 1, []float64{0x1p800, 0x1p800}), []float64{0, 0x1p-700}, mat.NewVecDense(1, []float64{0x1p300}))
	checkScaledFinal(t, "Lsim", r, err, 0x1p301)
}

func TestTimeResponseScaledLargeDrive(t *testing.T) {
	sys := mustNew(t, mat.NewDense(2, 2, []float64{0, 0x1p-600, 0, 0}), mat.NewDense(2, 1, []float64{0, 1}), mat.NewDense(1, 2, []float64{1, 0}), mat.NewDense(1, 1, nil), 0)
	r, err := Lsim(sys, mat.NewDense(2, 1, []float64{0x1p800, 0x1p800}), []float64{0, 1}, mat.NewVecDense(2, []float64{0x1p200, 0}))
	checkScaledFinal(t, "Lsim", r, err, 1.5*0x1p200)
}

func TestTimeResponseScaledMixedDriveUnderflow(t *testing.T) {
	sys := mustNew(t, mat.NewDense(2, 2, []float64{0, 0x1p400, 0, 0}), mat.NewDense(2, 2, []float64{0, 1, 0x1p-600, 0}), mat.NewDense(1, 2, []float64{0x1p400, 0}), mat.NewDense(1, 2, []float64{0x1p200, 0}), 1)
	r, err := Lsim(sys, mat.NewDense(3, 2, []float64{0x1p-600, 0, 0, 0, 0, 1}), []float64{0, 1, 2}, nil)
	checkScaledFinal(t, "Lsim", r, err, 0x1p-400)
	sys = mustNew(t, mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{0x1p-400}), mat.NewDense(1, 1, []float64{0x1p400}), mat.NewDense(1, 1, nil), 0)
	r, err = Lsim(sys, mat.NewDense(2, 1, []float64{1, 1}), []float64{0, 0x1p-700}, nil)
	checkScaledFinal(t, "Lsim grid", r, err, 0x1p-700)
}

func TestTimeResponseScaledPeakResolution(t *testing.T) {
	for _, tt := range []struct {
		exp  int
		warn bool
	}{{-1047, true}, {-1044, false}} {
		sys := mustNew(t, mat.NewDense(1, 1, nil), mat.NewDense(1, 1, []float64{0x1p-600}), mat.NewDense(1, 1, []float64{math.Ldexp(1, tt.exp+600)}), mat.NewDense(1, 1, nil), 1)
		r, err := Step(sys, 2)
		if r == nil || maxAbsDense(r.Y) != math.Ldexp(1, tt.exp) || tt.warn && !errors.Is(err, ErrAccuracyUnverified) || !tt.warn && err != nil {
			t.Errorf("peak 2^%d: response %v, error %v", tt.exp, r, err)
		}
	}
	sys := mustNew(t, mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, []float64{0x1p-475}), mat.NewDense(1, 1, nil), 1)
	r, err := Initial(sys, pow2Vec(1, -600), 2)
	if r == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("half an ulp from x0: response %v, error %v", r, err)
	}
}

func TestTimeResponseScaledZeroReplays(t *testing.T) {
	a := mat.NewDense(3, 3, []float64{
		0, 0x1p-600, 0,
		0, 0, 0,
		0, 0, 0x1p50,
	})
	sys := mustNew(t, a, mat.NewDense(3, 1, nil), mat.NewDense(1, 3, []float64{0x1p500, 0, 0}), mat.NewDense(1, 1, nil), 1)
	r, err := Initial(sys, mat.NewVecDense(3, []float64{0, 0x1p-500, 1}), 2)
	if r == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) || err == nil && r.Y.RawMatrix().Data[1] != 0x1p-600 {
		t.Fatalf("2^-1100 intermediate state: response %v, error %v", r, err)
	}
}

func TestLsimScaledTinySignalAndGain(t *testing.T) {
	sys := mustNew(t, mat.NewDense(1, 1, nil), mat.NewDense(1, 1, []float64{0x1p-500}), mat.NewDense(1, 1, []float64{0x1p500}), mat.NewDense(1, 1, nil), 1)
	r, err := Lsim(sys, mat.NewDense(2, 1, []float64{0x1p-650, 0}), []float64{0, 1}, nil)
	if err != nil || r == nil || maxAbsDense(r.Y) != 0x1p-650 {
		t.Fatalf("tiny drive: response %v, error %v", r, err)
	}
}

func TestTimeResponseScaledSignalReplay(t *testing.T) {
	sys := mustNew(t, mat.NewDense(1, 1, []float64{-1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), 0)
	r := &TimeResponse{T: []float64{0, 1}, Y: mat.NewDense(2, 1, []float64{0, 1})}
	for _, e := range []int{511, 512} {
		u := mat.NewDense(2, 1, []float64{math.Ldexp(1, e), 0})
		if got := timeScaleReplay(sys, nil, u, r); got != (e >= 512) {
			t.Errorf("drive 2^%d: replay %t", e, got)
		}
	}
}

func TestTimeResponseScaledPermutedSlowPair(t *testing.T) {
	sys := mustNew(t, mat.NewDense(3, 3, []float64{
		-1e12, 0, 0,
		0, -1, 0,
		0, 1, -2,
	}), mat.NewDense(3, 1, []float64{0, 0x1p-100, 0}), mat.NewDense(1, 3, []float64{0, 0, 0x1p100}), mat.NewDense(1, 1, nil), 0)
	r, err := Lsim(sys, mat.NewDense(3, 1, []float64{1, 1, 1}), []float64{0, 1, 2}, nil)
	if r == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("Lsim: response %v, error %v", r, err)
	}
	if err == nil {
		for i, x := range r.T {
			want := 0.5 * math.Pow(math.Expm1(-x), 2)
			if got := r.Y.At(0, i); !(math.Abs(got-want) < 5e-8) {
				t.Fatalf("t=%g: got %g, want %g or a warning", x, got, want)
			}
		}
	}
	replayed := false
	run := func(m *System, _ *mat.VecDense, _ float64) (*TimeResponse, error) {
		v := 1.0
		if m != sys {
			replayed = true
			v += 1e-5
		}
		return &TimeResponse{T: []float64{0, 1}, Y: mat.NewDense(1, 2, []float64{0, v})}, nil
	}
	got, err := stiffChecked("Step", true, zeroInputDrive, run)(sys, nil, 1)
	if !replayed || got == nil || got.Y.At(0, 1) != 1 || !errors.Is(err, ErrAccuracyUnverified) {
		t.Fatalf("disagreement on replay: got %v, %v", got, err)
	}
}

func TestLsimScaledTinyInputRetainsStoredTrace(t *testing.T) {
	for _, k := range []int{342, 360, 405} {
		s := mustNew(t, mat.NewDense(1, 1, []float64{math.Ldexp(1, k)}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, []float64{1}), mat.NewDense(1, 1, nil), 1)
		r, err := Lsim(s, mat.NewDense(5, 1, []float64{0x1p-600, 0, 0, 0, 0}), []float64{0, 1, 2, 3, 4}, nil)
		if r == nil || r.Y.At(0, 4) != math.Ldexp(1, 3*k-600) || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("pole 2^%d: got %v, %v", k, r, err)
		}
	}
}

func TestTimeResponseScaledMaskedContributions(t *testing.T) {
	s := mustNew(t, mat.NewDense(2, 2, []float64{0, 0x1p459, 0, 0}), mat.NewDense(2, 2, []float64{0, 0x1p-300, 0x1p-900, 0}), mat.NewDense(1, 2, []float64{0x1p700, 0}), mat.NewDense(1, 2, []float64{0, 0x1p-741}), 1)
	r, err := Lsim(s, mat.NewDense(3, 2, []float64{0x1p-1000, 0, 0, 0, 0, 1}), []float64{0, 1, 2}, nil)
	checkScaledFinal(t, "mixed input", r, err, 0x1p-740)
	s = mustNew(t, mat.NewDense(3, 3, []float64{-0x1p20, 0, 0, 0, -1, 0x1p-85, 0, 0, -2}), mat.NewDense(3, 2, []float64{0, 0, 0, 0x1p35, 0x1p-960, 0}), mat.NewDense(1, 3, []float64{0, 0x1p200, 0}), mat.NewDense(1, 2, nil), 0)
	r, err = Lsim(s, mat.NewDense(2, 2, []float64{1, 0, 1, 0}), []float64{0, 1}, nil)
	checkScaledFinal(t, "slow mode", r, err, .5*math.Pow(math.Expm1(-1), 2)*0x1p-845)
	s = mustNew(t, mat.NewDense(3, 3, []float64{0, 0x1p-600, 0, 0, 0, 0, 0, 0, 0x1p50}), mat.NewDense(3, 1, nil), mat.NewDense(1, 3, []float64{0x1p500, 0, 0x1p-650}), mat.NewDense(1, 1, nil), 1)
	x := mat.NewVecDense(3, []float64{0, 0x1p-500, 1})
	r, err = Initial(s, x, 1)
	checkScaledFinal(t, "initial state", r, err, 0x1p-599)
	r, err = Lsim(s, mat.NewDense(2, 1, nil), []float64{0, 1}, x)
	checkScaledFinal(t, "free response", r, err, 0x1p-599)
}

func TestTimeResponseScaledDelayedHiddenGrowth(t *testing.T) {
	s := mustNew(t, mat.NewDense(3, 3, []float64{2, -2, -2, 0, 0, 0, 0, 0, 0}), mat.NewDense(3, 1, []float64{5, 1, 4}), mat.NewDense(1, 3, []float64{1, 0, 0}), mat.NewDense(1, 1, nil), 1)
	u := mat.NewDense(70, 1, nil)
	u.Set(0, 0, 0x1.c000000000004p+0)
	for _, input := range []bool{false, true} {
		d := s.Copy()
		if input {
			d.InputDelay = []float64{1}
		} else {
			d.OutputDelay = []float64{1}
		}
		r, err := Lsim(d, u, uniformGrid(70, 1), nil)
		if r == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			t.Fatalf("input delay %t: %v, %v", input, r, err)
		}
		// A·B=0, so every sample after the delayed pulse must vanish.
		for i := 3; i < 70; i++ {
			if v := r.Y.At(0, i); !isFinite(v) || err == nil && math.Abs(v) > 1e-7 {
				t.Fatalf("input delay %t, k=%d: got %g, %v", input, i, v, err)
			}
		}
	}
}

func TestTimeResponseScaledWeakSecondUpdate(t *testing.T) {
	a := mat.NewDense(3, 3, []float64{
		0x1p50, 0x1p-600, 0,
		0, 0, 0x1p-500,
		0, 0, 0,
	})
	s := mustNew(t, a, mat.NewDense(3, 1, nil), mat.NewDense(1, 3, []float64{0x1p500, 0, 0}), mat.NewDense(1, 1, nil), 1)
	x := mat.NewVecDense(3, []float64{0, 0, 1})
	r, err := Initial(s, x, 2)
	checkScaledFinal(t, "second state update", r, err, 0x1p-600)
}

func TestLsimScaledDescriptorFold(t *testing.T) {
	scalar := func(x float64) *mat.Dense { return mat.NewDense(1, 1, []float64{x}) }
	for _, tc := range []struct{ a, e, d, dt, u, want float64 }{
		{-0x1p-200, 0x1p900, 0x1p-100, 0x1p800, 1, 0x1p-99},
		{-0x1p-600, 0x1p600, 0, 0x1p600, 0x1p-600, 0x1p-600},
		{-0x1p-600, 0x1p600, 0, 0x1p800, 0x1p-600, 0x1p-400},
	} {
		s, err := NewDescriptor(scalar(tc.a), scalar(1), scalar(1), scalar(tc.d), scalar(tc.e), 0)
		if err != nil {
			t.Fatal(err)
		}
		r, err := Lsim(s, mat.NewDense(2, 1, []float64{tc.u, tc.u}), []float64{0, tc.dt}, nil)
		checkScaledFinal(t, "descriptor", r, err, tc.want)
		if r != nil && r.Y.At(0, 1) != tc.want {
			t.Errorf("E=%g: got %g, want %g", tc.e, r.Y.At(0, 1), tc.want)
		}
	}
}

func TestTimeResponseScaledMaskedSecondUpdate(t *testing.T) {
	a := mat.NewDense(3, 3, []float64{0x1p50, 0x1p-600, 0, 0, 0, 0x1p-500, 0, 0, 0})
	s := mustNew(t, a, mat.NewDense(3, 1, []float64{0, 0, 1}), mat.NewDense(1, 3, []float64{0x1p500, 0, 0x1p-600}), mat.NewDense(1, 1, nil), 1)
	x := mat.NewVecDense(3, []float64{0, 0, 1})
	r, err := Initial(s, x, 2)
	checkScaledFinal(t, "masked initial", r, err, 0x1p-600)
	r, err = Lsim(s, mat.NewDense(4, 1, []float64{1, 0, 0, 0}), []float64{0, 1, 2, 3}, nil)
	checkScaledFinal(t, "masked impulse", r, err, 0x1p-600)
}

func TestTimeResponseScaledGradedZeros(t *testing.T) {
	s := mustNew(t, mat.NewDense(1, 1, []float64{0x1p500}), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil), mat.NewDense(1, 1, nil), .25)
	check := func(r *TimeResponse, err error) {
		t.Helper()
		if err != nil || r == nil || !allZeroDense(r.Y) {
			t.Fatalf("unreachable output: %v, %v", r, err)
		}
	}
	check(Step(s, .5))
	check(Impulse(s, .5))
	check(Initial(s, mat.NewVecDense(1, []float64{1}), .5))
	check(Lsim(s, mat.NewDense(3, 1, []float64{1, 1, 1}), []float64{0, .25, .5}, nil))
	zero := &TimeResponse{T: []float64{0, .25}, Y: mat.NewDense(1, 2, nil)}
	if rel, ok := timeResponseGap(zero, zero); !ok || !math.IsInf(rel, 1) {
		t.Fatalf("unresolved zero peak: got %g, %t", rel, ok)
	}
}

func TestTimeResponseScaledReplayRestoresState(t *testing.T) {
	a := mat.NewDense(4, 4, []float64{
		0, 0x1p400, 0, 0,
		0, 0, 0x1p-100, 0,
		0, 0, 0, 0,
		0, 0, 0, 0,
	})
	s := mustNew(t, a, mat.NewDense(4, 1, []float64{0x1p-100, 0, 0x1p-400, 0x1p1000}), mat.NewDense(1, 4, []float64{1, 0, 0, 0}), mat.NewDense(1, 1, nil), 1)
	r, err := Step(s, 3)
	if r == nil || !errors.Is(err, ErrAccuracyUnverified) || r.Y.At(0, 3) != 0x1p-99 {
		t.Fatalf("stored replay: got %v, %v, want 2^-99 with warning", r, err)
	}
}

func TestTimeResponseScaledBalancedUpdates(t *testing.T) {
	twin, graded := gradedDiscreteTwin(t)
	u := mat.NewDense(5, 1, []float64{1, -.5, 0, 2, 1})
	grid := uniformGrid(5, twin.Dt)
	for _, free := range []bool{false, true} {
		var x0, g0 *mat.VecDense
		if free {
			x0 = mat.NewVecDense(3, []float64{1, -1, 2})
			g0 = mat.NewVecDense(3, []float64{1, -0x1p520, 0x1p-469})
		}
		want, err := Lsim(twin, u, grid, x0)
		if err != nil {
			t.Fatal(err)
		}
		got, err := Lsim(graded, u, grid, g0)
		if err != nil {
			t.Fatalf("graded Lsim, x0=%t: %v", free, err)
		}
		requireScaledResponse(t, "balanced Lsim", got.Y, want.Y, 0, 1e-12)
	}
}

func TestTimeResponseScaledFoldedHold(t *testing.T) {
	s := explicitOverflowDescriptor(t, 0)
	ts := []float64{0, .25, .5, .75, 1}
	r, err := Lsim(s, mat.NewDense(len(ts), 1, []float64{1, 1, 1, 1, 1}), ts, nil)
	if err != nil || r == nil {
		t.Fatalf("Lsim: %v, %v", r, err)
	}
	for i, x := range ts {
		want := -.5*math.Expm1(-x) - .25*math.Expm1(-2*x)
		if y := math.Ldexp(r.Y.At(0, i), -996); !(math.Abs(y-want) < 1e-13) {
			t.Errorf("Lsim(%g) / 2^996 = %g, want %g", x, y, want)
		}
	}
}

func TestInitialScaledUnusedDrive(t *testing.T) {
	s := explicitOverflowOracle(t, 0)
	s.D.Set(0, 0, 0x1p1000)
	x := mat.NewVecDense(2, []float64{0x1p-666, -3 * 0x1p-666})
	r, err := Initial(s, x, 2)
	if err != nil || r == nil {
		t.Fatalf("Initial: %v, %v", r, err)
	}
	for i, tau := range r.T {
		want := -.5*math.Exp(-tau) - 1.5*math.Exp(-2*tau)
		if y := math.Ldexp(r.Y.At(0, i), 166); !(math.Abs(y-want) < 1e-12) {
			t.Fatalf("Initial(%g) / 2^-166 = %g, want %g", tau, y, want)
		}
	}
	s.D.Set(0, 0, math.Inf(1))
	if r, err := Initial(s, x, 2); r != nil || !errors.Is(err, ErrInvalidArgument) {
		t.Fatalf("non-finite D: %v, %v", r, err)
	}
}

func TestTimeResponseScaledOverflowInOrdinaryHold(t *testing.T) {
	for _, op := range []string{"Step", "Impulse", "Lsim"} {
		t.Run(op, func(t *testing.T) {
			s := mustNew(t, mat.NewDense(2, 2, []float64{1, 0, .25, -2}), mat.NewDense(2, 1, []float64{0x1p510, 0}), mat.NewDense(1, 2, []float64{0x1p511, 0}), mat.NewDense(1, 1, nil), 0)
			run := func() (*TimeResponse, error) {
				switch op {
				case "Step":
					return Step(s, 3)
				case "Impulse":
					return Impulse(s, 3)
				default:
					return Lsim(s, mat.NewDense(4, 1, []float64{1, 1, 1, 1}), []float64{0, 1, 2, 3}, nil)
				}
			}
			if r, err := run(); r != nil || !errors.Is(err, ErrOverflow) {
				t.Fatalf("2^1021: response %t, error %v", r != nil, err)
			}
			s.C.Scale(.25, s.C)
			r, err := run()
			if r == nil || err != nil || !allFiniteDense(r.Y) {
				t.Fatalf("2^1019: response %t, error %v", r != nil, err)
			}
			want := math.Expm1(3)
			if op == "Impulse" {
				want = math.Exp(3)
			}
			if got := math.Ldexp(r.Y.At(0, len(r.T)-1), -1019); !(math.Abs(got-want) <= 1e-7*want) {
				t.Fatalf("2^1019: scaled final sample %g, want %g", got, want)
			}
		})
	}
}

func TestTimeResponseScaledContractiveCycle(t *testing.T) {
	a := mat.NewDense(5, 5, nil)
	a.Set(0, 1, 0x1p300)
	a.Set(1, 0, 0x1p-302)
	s := mustNew(t, a, mat.NewDense(5, 1, []float64{1, 0, 0, 0, 0}), mat.NewDense(1, 5, []float64{1, 0, 0, 0, 0}), mat.NewDense(1, 1, nil), 1)
	r, err := Step(s, 12)
	if err != nil || r == nil {
		t.Fatalf("Step: %v, %v", r, err)
	}
	for k := range r.T {
		want := (1 - math.Pow(.25, float64((k+1)/2))) / .75
		if v := r.Y.At(0, k); v != want {
			t.Errorf("step %d = %g, want %g", k, v, want)
		}
	}
}

func TestTimeResponseScaledUnstableChain(t *testing.T) {
	for _, tc := range []struct {
		n, last, gap, start, stop int
		growth, decay             float64
	}{
		{14, 12, -40, 100, 32, 14, 900},
		{31, 29, -20, 200, 15, 30, 0},
	} {
		a := mat.NewDense(tc.n, tc.n, nil)
		a.Set(0, 0, tc.growth)
		for i := range tc.last {
			a.Set(i, i+1, math.Ldexp(1, tc.gap))
			a.Set(i+1, i+1, -tc.decay)
		}
		c := mat.NewDense(1, tc.n, nil)
		c.Set(0, 0, 1)
		if tc.n == 14 {
			c.Set(0, tc.n-1, 0x1p-500)
		}
		s := mustNew(t, a, mat.NewDense(tc.n, 1, nil), c, mat.NewDense(1, 1, nil), 0)
		x := mat.NewVecDense(tc.n, nil)
		x.SetVec(tc.last, math.Ldexp(1, tc.start))
		x.SetVec(tc.n-1, 0x1p600)
		times := make([]float64, tc.stop+1)
		for i := range times {
			times[i] = float64(i)
		}
		r, err := Lsim(s, mat.NewDense(len(times), 1, nil), times, x)
		if r == nil || !errors.Is(err, ErrAccuracyUnverified) {
			t.Errorf("n=%d: inconsistent replays, response %t, error %v", tc.n, r != nil, err)
			continue
		}
		// At the last sample the decaying polynomial is below one ulp of the growing residue.
		want := c.At(0, tc.n-1)*0x1p600 + math.Ldexp(math.Exp(tc.growth*float64(tc.stop))/math.Pow(tc.growth+tc.decay, float64(tc.last)), tc.start+tc.last*tc.gap)
		if got := r.Y.At(0, tc.stop); !(math.Abs(got/want-1) < 1e-9) {
			t.Errorf("n=%d: y(%d)=%g, want %g", tc.n, tc.stop, got, want)
		}
	}
}

func TestTimeResponseScaledSlowColumns(t *testing.T) {
	u := mat.NewDense(2, 2, []float64{1, 0, 1, 0})
	check := func(name string, s *System, want float64) {
		t.Helper()
		r, err := Lsim(s, u, []float64{0, 1}, nil)
		if r == nil || err != nil && !errors.Is(err, ErrAccuracyUnverified) {
			t.Errorf("%s: response %v, error %v", name, r, err)
			return
		}
		if got := r.Y.At(0, 1); !(math.Abs(got/want-1) < 1e-7) {
			t.Errorf("%s: y(1)=%g, want %g, error %v", name, got, want, err)
		}
	}
	want := 0x1p-1006 * (1 + .5*math.Pow(math.Expm1(-1), 2))
	c := mat.NewDense(1, 3, []float64{0, 0x1p40, 0})
	d := mat.NewDense(1, 2, []float64{0x1p-1006, 0})
	a := mat.NewDense(3, 3, []float64{-2, 0, 0, 0x1p-96, -1, 0, 0, 0, -0x1p40})
	b := mat.NewDense(3, 2, []float64{0x1p-950, 0x1p-96, 0, 0x1p40, 0, 0})
	check("Schur", mustNew(t, a, b, c, d, 0), want)
	a = mat.NewDense(3, 3, []float64{-0x1p41, 0, 0, 0, -2, 0x1p-95, 0, 0, -4})
	b = mat.NewDense(3, 2, []float64{0, 0, 0, 0x1p41, 0x1p-949, 0})
	s := mustNew(t, a, b, c, d, 0)
	s.E = mat.NewDense(3, 3, []float64{2, 0, 0, 0, 2, 0, 0, 0, 2})
	check("descriptor", s, want)
	b.Set(2, 0, 0x1p-979)
	d.Set(0, 0, 0x1p-1036)
	s.B, s.D = b, d
	r, err := Lsim(s, u, []float64{0, 1}, nil)
	if r == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("subnormal hold: response %v, error %v", r, err)
	}
	a = mat.NewDense(7, 7, nil)
	a.Set(0, 0, -0x1p50)
	for i := 1; i < 7; i++ {
		a.Set(i, i, -700)
		if i < 6 {
			a.Set(i, i+1, 1)
		}
	}
	b = mat.NewDense(7, 2, nil)
	b.Set(1, 1, 0x1p50)
	b.Set(6, 1, 1)
	b.Set(6, 0, 0x1p-981)
	c = mat.NewDense(1, 7, []float64{0, 0x1p50, 0, 0, 0, 0, 0})
	d = mat.NewDense(1, 2, []float64{0x1p-988, 0})
	check("fast decay", mustNew(t, a, b, c, d, 0), 0x1p-988+0x1p-931/math.Pow(700, 6))
	// When both scales occur in one column, even column scaling loses the weak chain.
	a = mat.NewDense(8, 8, nil)
	a.Set(0, 0, -0x1p50)
	for i := 1; i < 8; i++ {
		a.Set(i, i, -700)
		if i >= 2 && i < 7 {
			a.Set(i, i+1, 1)
		}
	}
	b = mat.NewDense(8, 1, []float64{0, 0x1p50, 0, 0, 0, 0, 0, 0x1p-959})
	c = mat.NewDense(1, 8, []float64{0, 0, 1, 0, 0, 0, 0, 0})
	s = mustNew(t, a, b, c, mat.NewDense(1, 1, nil), 0)
	r, err = Lsim(s, mat.NewDense(2, 1, []float64{1, 1}), []float64{0, 1}, nil)
	if r == nil || !errors.Is(err, ErrAccuracyUnverified) {
		t.Errorf("single column: response %v, error %v", r, err)
	}
	b = mat.NewDense(8, 2, nil)
	b.Set(1, 0, 0x1p50)
	b.Set(7, 0, 0x1p-959)
	for i := 2; i < 8; i++ {
		b.Set(i, 1, 1)
	}
	c = mat.NewDense(1, 8, []float64{0, 0, 1, 0, 0, 0, 0, 0})
	s = mustNew(t, a, b, c, mat.NewDense(1, 2, nil), 0)
	r, err = Lsim(s, u, []float64{0, 1}, nil)
	target := 0x1p-959 / math.Pow(700, 6)
	checkScaledFinal(t, "mixed-scale column", r, err, target)
	s.E = mat.NewDense(8, 8, nil)
	for i := range 8 {
		s.E.Set(i, i, 2)
	}
	s.A.Scale(2, s.A)
	s.B.Scale(2, s.B)
	r, err = Lsim(s, u, []float64{0, 1}, nil)
	checkScaledFinal(t, "folded mixed-scale column", r, err, target)
	s.E = nil
	s.A.Scale(.5, mat.DenseCopyOf(s.A.T()))
	s.B.Scale(.5, s.B)
	s.B.Set(2, 0, s.B.At(7, 0))
	s.B.Set(7, 0, 0)
	s.C.Set(0, 2, 0)
	s.C.Set(0, 7, 1)
	r, err = Lsim(s, u, []float64{0, 1}, nil)
	checkScaledFinal(t, "permuted mixed-scale column", r, err, target)
}
