package controlsys

import (
	"errors"
	"testing"
)

// TestPidtuneUnresolvableRejectionUnverified pins (7YCCJ2) that a search whose
// rejections rest on closed-loop poles all inside the absolute stability
// tolerance, or on a plant response beyond float64 range, reports
// ErrAccuracyUnverified, not a nonexistence claim: the unscaled plants design.
func TestPidtuneUnresolvableRejectionUnverified(t *testing.T) {
	for _, c := range []exactMarginCase{
		{
			name: "poles within tolerance",
			a:    []float64{-0x1.4be566c8e99b1p-622, -0x1.e8d9360fe5b0ep-625, -0x1.99ed0380fe209p-621, -0x1.e8d9360fe5b33p-625, -0x1.6802f2de7f4f1p-627, -0x1.2de39b467df99p-623, -0x1.99ed0380fe209p-621, -0x1.2de39b467dfap-623, -0x1.fa4cf3403bdcdp-620},
			b:    []float64{0x1.f318dae0ea172p-429, 0x1.6f8f20496223dp-431, 0x1.3437d772154fap-427},
			c:    []float64{0x1.5661e1c8aca9ap-201, -0x1.375afc0fdbda3p-199, -0x1.8aaa190e2787cp-203},
			d:    -0x1.3d450652b4669p-08,
		},
		{
			name: "response beyond float",
			a:    []float64{0x1.ff4b8d0aed238p-01, 0x1.d88eaf4494b4ep+14, 0x1.ffa1618c495d4p+01, 0x1.a41b5a355552dp+12, 0x1.ffb4d29402d8p+01, 0x0p+00, 0x1.ff42c31892ba9p-01, 0x1.14f79229c05f7p-13, 0x0p+00, 0x0p+00, 0x0p+00, -0x1.14f79229c05f7p-13, 0x1.ff42c31892ba9p-01, 0x1.a41b5a355552dp+12, 0x1.ffb4d29402d8p+01, 0x0p+00, 0x0p+00, 0x0p+00, 0x1.ff69a52805bp-01, 0x1.37a3956ee0b4fp-11, 0x0p+00, 0x0p+00, 0x0p+00, -0x1.37a3956ee0b4fp-11, 0x1.ff69a52805bp-01},
			b:    []float64{0x1.11c7767d50b27p+372, 0x0p+00, 0x1.11c7767d50b27p+372, 0x0p+00, 0x1.11c7767d50b27p+372},
			c:    []float64{0x1p+605, 0x0p+00, 0x0p+00, 0x0p+00, 0x0p+00},
			dt:   0x1.0624dd2f1a9fcp-10,
		},
		{
			name: "continuous response beyond float",
			a:    []float64{-0x1.1047e57f8ee3p-02, -0x1.5dc164add553p-03, -0x1.5beefc8a43f36p-03, -0x1.a39a43689fd62p-04, -0x1.ce9c98bb75874p-04, 0x1.a2356b5a2b969p-02, -0x1.bbb66bab00be4p-01, 0x1.8dfda7105b0d4p-05, 0x1.cd24209b4f0aep-02, -0x1.146c3752d9e2ap-01, -0x1.3dfad6f0871b8p+00, 0x1.8ce9a3cf42fc2p-01, -0x1.7167087e39c57p-01, 0x1.840bf9a4a6bd6p-01, 0x1.733def21ef9dcp-01, -0x1.242fbcc579521p-03, 0x1.8301801e9da2ep-02, 0x1.f9e1057605e53p-01, -0x1.28a86cadc8a88p+01, 0x1.911f3451c963p-03, -0x1.8d0c188d7d86fp-02, 0x1.e76e8635b6713p-03, -0x1.6d58d5691c117p-01, 0x1.b68532f3699e9p-02, 0x1.dc52ffd76d94p-05},
			b:    []float64{-0x1.e175e359c9854p+538, -0x1.db65dbd677e35p+540, 0x1.2608c87169d6p+538, 0x1.f3528cd8d5701p+539, 0x1.92b6efdde0a2ep+539},
			c:    []float64{0x1.a70435acdefa1p+487, 0x1.36570fa7d4cd2p+484, 0x1.43905e6cb948ap+487, -0x1.e9261676945f8p+486, 0x1.c24fdebff5e5bp+484},
		},
	} {
		if _, err := Pidtune(c.system(t), PidtunePI, 0, nil); !errors.Is(err, ErrAccuracyUnverified) || errors.Is(err, ErrPIDTuningTargetUnattainable) {
			t.Errorf("%s: Pidtune err %v, want ErrAccuracyUnverified", c.name, err)
		}
	}
}

// TestPidtuneResolvedRejectionUnattainable pins (7YCCJ2) that resolved
// rejections keep ErrPIDTuningTargetUnattainable.
func TestPidtuneResolvedRejectionUnattainable(t *testing.T) {
	for _, c := range []exactMarginCase{
		{
			name: "continuous",
			a:    []float64{0x1.0c662b9b6fcebp-02, 0x1.485b843543a17p-01, 0x1.7eef1924c6977p-02, -0x1.69d29e4ace45fp+00, 0x0p+00, -0x1.59b3aa91a6145p+00, 0x1.9d6461e3576fbp-01, 0x1.483ae9c6b4abep-02, 0x0p+00, 0x0p+00, -0x1.747581947cf28p-01, 0x1.50d3005f8e12ep+00, 0x0p+00, 0x0p+00, 0x0p+00, -0x1.105f8ab52f6a9p+51},
			b:    []float64{0x1.e1e17e998ffbcp-03, -0x1.36e6a86060bf7p+01, -0x1.2ce611dda7cf4p+01, -0x1.21440e367367cp+49},
			c:    []float64{-0x1.a13445d3625d3p-01, 0x1.3237fefe10284p+00, 0x1.3c4574b2a0cc4p+00, 0x1.0c24c76545e3p+01},
			d:    0x1.cb6c8e8efd0b4p-02,
		},
		{
			name: "discrete",
			a:    []float64{0x1.40515e8ea3b72p+00, -0x1.ac1f1939f93bbp-09, 0x1.9925313704b5ep-10, -0x1.d1b3cff46044ep+01, -0x1.787ae89e56112p-16, -0x1.41a13fb39d7e4p+05, -0x1.41ea6e68bf8fdp+00, 0x1.31dfb9a958e91p+03, -0x1.cdf73201f6dccp+03, -0x1.dfd62707de5bp-09, -0x1.f3247b45461d1p+02, 0x1.5e01c8b4fb466p-06, -0x1.4d8394ae1d1c2p+00, 0x1.ab03cb5f8e885p+01, -0x1.cefe32d1da6a1p-13, -0x1.a7e2f943615f4p-07, 0x1.a035a54a03a76p-08, 0x1.1c6e2f8cbca48p-03, -0x1.e386f28bbf134p-02, 0x1.7cc6ba27a80cap-18, 0x1.9d1ea9abf1ff3p+14, -0x1.560542f6701adp+07, -0x1.555964086762dp+11, 0x1.6d37834988d92p+13, 0x1.f2f4ff0465e72p-02},
			b:    []float64{-0x1.5c0a809145667p-12, -0x1.1d8878ae6cd4bp-08, -0x1.aa4a280235a5dp-11, 0x1.f1d589c265dc2p-12, 0x1.d4deba23e91a3p+03},
			c:    []float64{-0x1.35d6949cf8d45p+09, -0x1.1e6042168cac3p+05, -0x1.829a023e64fep+05, -0x1.ebe397daea3e5p+11, -0x1.addbcb6fadbf2p-04},
			dt:   0x1.999999999999ap-04,
		},
	} {
		if _, err := Pidtune(c.system(t), PidtunePI, 0, nil); !errors.Is(err, ErrPIDTuningTargetUnattainable) {
			t.Errorf("%s: Pidtune err %v, want ErrPIDTuningTargetUnattainable", c.name, err)
		}
	}
}
