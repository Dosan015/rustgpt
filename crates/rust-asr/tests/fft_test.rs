//! The FFT against a direct DFT.

use rust_asr::Error;
use rust_asr::fft::Fft;

fn dft(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = re.len();
    (0..n)
        .map(|k| {
            (0..n).fold((0.0, 0.0), |(a, b), j| {
                let t = -2.0 * std::f64::consts::PI * ((j * k) % n) as f64 / n as f64;
                (a + re[j] * t.cos() - im[j] * t.sin(), b + re[j] * t.sin() + im[j] * t.cos())
            })
        })
        .unzip()
}

#[test]
fn matches_the_direct_transform() {
    for n in [2, 4, 8, 64, 512] {
        let re: Vec<f64> = (0..n).map(|i| ((i * 7919) % 101) as f64 / 50.0 - 1.0).collect();
        let im: Vec<f64> = (0..n).map(|i| ((i * 104_729) % 37) as f64 / 18.0 - 1.0).collect();
        let (er, ei) = dft(&re, &im);
        let fft = Fft::new(n).unwrap();
        assert_eq!(fft.len(), n);
        assert!(!fft.is_empty());
        let (mut r, mut i) = (re.clone(), im.clone());
        fft.forward(&mut r, &mut i);
        let err = r.iter().zip(&er).chain(i.iter().zip(&ei)).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(err < 1e-11 * n as f64, "n {n}: {err}");
        let power = fft.power_spectrum(&re[..n - 1]);
        let mut padded = re.clone();
        padded[n - 1] = 0.0;
        let (pr, pi) = dft(&padded, &vec![0.0; n]);
        assert_eq!(power.len(), n / 2 + 1);
        for k in 0..=n / 2 {
            assert!((power[k] - (pr[k] * pr[k] + pi[k] * pi[k])).abs() < 1e-9 * n as f64);
        }
    }
}

#[test]
fn sizes_must_be_powers_of_two() {
    for n in [0, 1, 3, 400] {
        assert!(matches!(Fft::new(n), Err(Error::Config(_))), "{n}");
    }
}
