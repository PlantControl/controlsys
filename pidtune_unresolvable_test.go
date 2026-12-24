package controlsys

import (
	"errors"
	"testing"
)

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
