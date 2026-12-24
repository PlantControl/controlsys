package controlsys

import (
	"errors"
	"math"
	"math/cmplx"
	"testing"

	"plantcontrol.org/v1/gonum/mat"
)

// TestZPKModelClusteredHiddenModeUnverified checks ZPKModel of discrete
// matched C2D models with poles clustered near z = 1 and one unobservable
// mode, mixed by an orthogonal similarity (X5OSBB; spot census rows
// matched-hid 75, 183 and 125, arm64 literals). Reduce declines the hidden
// mode cut and the transfer-function polynomial roots lose the cluster, so
// ZPKModel returned a nil error with a response far off the stored model's
// (errors below are max |Z − G|/(√ε·max|G|) on the unit circle, in the
// census on each arch's own draw). It must either match the 320-bit
// response of the stored matrices to √ε beyond the rounding of their data, or
// report ErrAccuracyUnverified
// with its result. On 98dfbc7 these literals return nil and miss the
// oracle at z = 1 by 1.85e4, 8.93e7 and 7.2e3·√ε on arm64, 2.57e3, 5.4e7
// and 1.73e5·√ε on amd64; with the verification they report
// ErrAccuracyUnverified on both.
func TestZPKModelClusteredHiddenModeUnverified(t *testing.T) {
	cases := []struct {
		name    string
		dt      float64
		a, b, c []float64
	}{
		{
			// Census (arm64/amd64): 863acf5 820/4136 via a wrong Reduce
			// cut; 98dfbc7 2.07e4/2.47e4 via the polynomial roots.
			name: "75",
			dt:   0.01,
			a: []float64{
				17.79760161688575, -38.027617132493106, 30.761436475590866, 17.626849277001675, 5.6302677862983375, 74.86958589757775, -26.494636037776,
				21.542569585018, -47.92837137782787, 40.79314395353983, 22.359102175772183, 7.209078692367532, 94.79992742451465, -34.01449459539827,
				-7.059141064783744, 16.330096421195034, -12.236031907298516, -7.3905584759677865, -2.4344920104422965, -31.570940999682268, 11.33664373674985,
				-2.7858110222139034, 3.599994081292259, -3.7580787192865026, -1.873811230677851, -0.37229367326335605, -10.692370065352963, 2.8580995167290624,
				27.707709186414323, -63.669709085770606, 52.74915773147507, 28.789774760357012, 10.414838232711265, 122.47466788555433, -44.16760127667128,
				2.834331368101801, -5.635476510672169, 5.125460880321323, 2.884126585281543, 0.7782018409153078, 12.73985565600689, -4.0205009081411145,
				-16.85253563209347, 38.98855225209112, -31.929439314948063, -17.575864698735536, -5.782863778060355, -74.95350382676949, 28.00532466719999,
			},
			b: []float64{0.20400946507181464, 0.505578557800405, 0.7440807182554805, 0.2891506549533677, -0.2601932734722663, -0.14029825222449036, 0.042910128105080984},
			c: []float64{-7.254226438204162e-10, 2.7904287362356374e-10, -5.5386144970607365e-11, -7.616453640065012e-10, -9.332865801716408e-11, -1.98325520331146e-09, -6.320627190122447e-10},
		},
		{
			// Census: 863acf5 6.0e5/1.8e5; 98dfbc7 8.9e7/3.1e8, with a
			// pole at z = 1.0013.
			name: "183",
			dt:   0.01,
			a: []float64{
				37.63299252626809, 26.75194770935911, -30.126706240332172, 21.2798523767087, 23.61597881517212, -7.951892250635215, -62.23539946464899,
				-72.19521542052811, -50.10948766832654, 59.321533159459165, -41.47610269400837, -47.045060481593794, 16.311381880715885, 121.64860336301942,
				-28.50804971244913, -20.02162146430294, 24.427453149176504, -16.128435123394503, -18.135214254450673, 6.19157828042407, 47.792175864683955,
				-22.44194510726719, -15.014504595916565, 18.447501495398768, -10.737274198893557, -12.7105441110449, 4.023883578380605, 36.585222819516,
				19.645861645261, 13.34596757437458, -16.187439343090002, 10.759622155131167, 13.107579427832661, -4.063052233699993, -32.52442937939461,
				-25.309446061136892, -17.483546864177136, 20.792880947007056, -14.09061279610827, -15.842291345189112, 6.3909520276169065, 42.13458843634936,
				8.585500556061351, 6.514830276017383, -7.087381910122548, 5.087790790907905, 5.546192698222371, -1.7876631948966473, -13.76960969047193,
			},
			b: []float64{0.660599114946147, -1.20998490236844, 0.5356901906965774, -0.40198044028566493, -0.4615456413246208, -0.1648004146119731, -0.6933824208405412},
			c: []float64{-2.4447178174521626e-09, -2.8456183227137318e-09, -8.308268408791199e-10, -3.214375901970139e-10, 1.5958839963532069e-09, -1.3670856196002447e-09, -1.5661177615216406e-09},
		},
	}
	tol := math.Sqrt(eps())
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			n := len(tc.b)
			sys, err := New(mat.NewDense(n, n, tc.a), mat.NewDense(n, 1, tc.b), mat.NewDense(1, n, tc.c), mat.NewDense(1, 1, nil), tc.dt)
			if err != nil {
				t.Fatal(err)
			}
			res, err := sys.ZPKModel(nil)
			if res == nil {
				t.Fatalf("nil result, err %v", err)
			}
			if err != nil {
				if !errors.Is(err, ErrAccuracyUnverified) {
					t.Fatalf("err %v, want nil or ErrAccuracyUnverified", err)
				}
				return
			}
			o := newStepOraclePencil(sys)
			pts := []complex128{1}
			for e := -6.0; e < math.Log10(math.Pi); e += 0.25 {
				pts = append(pts, cmplx.Rect(1, math.Pow(10, e)))
			}
			r := newSampledResponse(identityPencil(sys), pts)
			for k, s := range pts {
				got, err := res.ZPK.Eval(s)
				if err != nil {
					t.Fatal(err)
				}
				want := matchedOracleTransfer(o, s)
				if rel := cmplx.Abs(got[0][0]-want) / cmplx.Abs(want); !(rel <= 100*tol+r.data[k]/cmplx.Abs(want)) {
					t.Fatalf("nil error but H(%.6g) = %v, oracle %v (rel %.3g·√ε)", s, got[0][0], want, rel/tol)
				}
			}
		})
	}
}
