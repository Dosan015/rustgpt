//! Ogg/Opus: the samples must equal libopus's. The fixtures are synthetic voices coded by libopus 1.5.2; the hashes are
//! of its own output (`opus_decode` at 16 kHz, mono, 16-bit; built without SIMD or deep PLC).

use std::path::{Path, PathBuf};

use rust_asr::opus::{Decoder, parse};
use rust_asr::wav::{Audio, encode_pcm16};
use rust_asr::{Error, audio, ogg};

/// Name, samples, FNV-1a of the little-endian samples.
const FIXTURES: [(&str, usize, u64); 5] = [
    ("nb10", 32000, 0x5AF0D7D3BC433ACE),
    ("mb60fec", 31680, 0xF29A4D85C6794360),
    ("wb20", 32000, 0x6AC894F9B4ED4C9C),
    ("wb40stereo", 32000, 0x77AB68023B962846),
    ("fb20hybrid", 32000, 0x5FF0134936D9BF4A),
];

fn path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/opus/{name}.opus"))
}

fn bytes(name: &str) -> Vec<u8> {
    std::fs::read(path(name)).unwrap()
}

fn packets(name: &str) -> Vec<Vec<u8>> {
    ogg::packets(&bytes(name)).unwrap().into_iter().skip(2).map(|p| p.data).collect()
}

fn decode<P: AsRef<[u8]>>(packets: &[P]) -> Vec<i16> {
    let (mut decoder, mut out) = (Decoder::new(), Vec::new());
    for p in packets {
        decoder.decode(p.as_ref(), &mut out).unwrap();
    }
    out
}

fn fnv(samples: &[i16]) -> u64 {
    samples.iter().flat_map(|s| s.to_le_bytes()).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

#[test]
fn samples_equal_libopus() {
    for (name, length, hash) in FIXTURES {
        let out = decode(&packets(name));
        assert_eq!((out.len(), fnv(&out)), (length, hash), "{name}");
    }
}

#[test]
fn files_are_trimmed_and_scaled() {
    for (name, length, _) in FIXTURES {
        let pcm = decode(&packets(name));
        let audio = audio::read(path(name)).unwrap();
        // the header says to skip 312 samples of 48 kHz, the last page ends 300 before its frame
        assert_eq!((audio.sample_rate, audio.samples.len()), (16000, length - 104 - 100), "{name}");
        assert!(audio.samples.iter().zip(&pcm[104..]).all(|(&a, &b)| a == f32::from(b) / 32768.0), "{name}");
    }
}

#[test]
fn all_packings_of_frames_give_the_same_samples() {
    let single = packets("wb20");
    let expected = decode(&single);
    let size = |n: usize| if n < 252 { vec![n as u8] } else { vec![(252 + n % 4) as u8, ((n - 252 - n % 4) / 4) as u8] };
    // two frames of any size
    let pairs: Vec<Vec<u8>> = single.chunks(2).map(|c| [vec![c[0][0] | 2], size(c[0].len() - 1), c[0][1..].to_vec(), c[1][1..].to_vec()].concat()).collect();
    assert_eq!(decode(&pairs), expected);
    // five frames of any size with 300 bytes of padding
    let fives: Vec<Vec<u8>> = single
        .chunks(5)
        .map(|c| {
            let sizes = c[..4].iter().flat_map(|p| size(p.len() - 1));
            let head = [c[0][0] | 3, 128 | 64 | 5, 255, 46].into_iter().chain(sizes);
            head.chain(c.iter().flat_map(|p| p[1..].to_vec())).chain(vec![0; 300]).collect()
        })
        .collect();
    assert_eq!(decode(&fives), expected);
    // equal frames: the range decoder reads zeros past the end, so zeros may be added
    let longest = single.iter().map(Vec::len).max().unwrap() - 1;
    let even = |p: &Vec<u8>| [&p[1..], &vec![0; longest + 1 - p.len()]].concat();
    let twos: Vec<Vec<u8>> = single.chunks(2).map(|c| [vec![c[0][0] | 1], even(&c[0]), even(&c[1])].concat()).collect();
    assert_eq!(decode(&twos), expected);
    let fours: Vec<Vec<u8>> = single.chunks(4).map(|c| [vec![c[0][0] | 3, 4], c.iter().flat_map(even).collect()].concat()).collect();
    assert_eq!(decode(&fours), expected);
}

#[test]
fn frames_that_were_not_sent_are_silent() {
    let mut p = packets("wb20");
    let toc = p[0][0];
    for q in &mut p[40..60] {
        *q = vec![toc];
    }
    let (out, whole) = (decode(&p), decode(&packets("wb20")));
    assert_eq!(out.len(), whole.len());
    assert_eq!(out[..40 * 320], whole[..40 * 320]);
    // the output runs 13 samples late
    assert!(out[40 * 320 + 13..60 * 320 + 13].iter().all(|&s| s == 0));
    assert!(out[60 * 320 + 13..61 * 320].iter().any(|&s| s != 0));
}

#[test]
fn malformed_packets_are_errors() {
    let mut out = Vec::new();
    for (packet, what) in [
        (&[][..], "empty"),
        (&[16 << 3, 1, 2], "CELT"),
        (&[9 << 3 | 1, 1, 2, 3], "odd"),
        (&[9 << 3 | 2], "cut short"),
        (&[9 << 3 | 2, 9, 1], "cut short"),
        (&[9 << 3 | 2, 253], "cut short"),
        (&[9 << 3 | 3], "cut short"),
        (&[9 << 3 | 3, 0], "number of frames"),
        (&[9 << 3 | 3, 7], "number of frames"),
        (&[9 << 3 | 3, 2, 1], "wrong length"),
        (&[9 << 3 | 3, 64 | 1, 200, 1], "cut short"),
        (&[9 << 3; 1277], "too long"),
    ] {
        assert!(matches!(Decoder::new().decode(packet, &mut out), Err(Error::Format(m)) if m.contains(what)), "{what}: {packet:?}");
    }
    assert!(out.is_empty());
}

#[test]
fn damaged_frames_do_not_panic() {
    let mut random = 1u64;
    let mut next = || {
        random = random.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (random >> 33) as usize
    };
    for (name, _, _) in FIXTURES {
        let good = packets(name);
        for _ in 0..20 {
            let (mut decoder, mut out) = (Decoder::new(), Vec::new());
            for p in &good {
                let mut p = p.clone();
                for _ in 0..1 + next() % 4 {
                    let i = 1 + next() % (p.len() - 1);
                    p[i] = next() as u8;
                }
                decoder.decode(&p, &mut out).unwrap();
            }
        }
    }
    // noise, every speech configuration, changing at every packet
    let (mut decoder, mut out) = (Decoder::new(), Vec::new());
    for _ in 0..5000 {
        let mut p: Vec<u8> = (0..2 + next() % 120).map(|_| next() as u8).collect();
        p[0] = ((next() % 16) << 3 | (next() & 1) << 2) as u8;
        decoder.decode(&p, &mut out).unwrap();
    }
}

#[test]
fn bad_files_are_errors() {
    let good = bytes("wb20");
    let error = |b: &[u8]| match parse(b) {
        Err(Error::Format(m)) => m,
        other => panic!("{other:?}"),
    };
    assert!(error(&good[..good.len() - 1]).contains("cut short"));
    let mut b = good.clone();
    *b.last_mut().unwrap() ^= 1;
    assert!(error(&b).contains("damaged"));
    assert!(error(&[&good[..], b"junk"].concat()).contains("OggS"));
    assert!(error(&[&good[..], &good[..]].concat()).contains("second stream"));
    assert!(error(&[]).contains("not Opus"));
    // a page left out: the pages start at every signature
    let starts: Vec<usize> = (0..good.len() - 4).filter(|&i| &good[i..i + 4] == b"OggS").collect();
    assert!(starts.len() >= 3);
    assert!(error(&[&good[..starts[1]], &good[starts[2]..]].concat()).contains("missing"));

    let dir = std::env::temp_dir().join(format!("rust_asr_audio_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (mp3, wav) = (dir.join("a.mp3"), dir.join("voice.ogg"));
    std::fs::write(&mp3, b"ID3 something else").unwrap();
    assert!(matches!(audio::read(&mp3), Err(Error::Format(m)) if m.contains("a.mp3") && m.contains("Ogg/Opus")));
    assert!(matches!(audio::read(dir.join("none.ogg")), Err(Error::Io(e)) if e.to_string().contains("none.ogg")));
    // the content decides, not the name
    std::fs::write(&wav, encode_pcm16(&Audio { sample_rate: 8000, samples: vec![0.25; 80] })).unwrap();
    assert_eq!(audio::read(&wav).unwrap(), Audio { sample_rate: 8000, samples: vec![0.25; 80] });
    std::fs::remove_dir_all(&dir).unwrap();
}
