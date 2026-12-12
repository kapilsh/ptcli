//! The unpickler is the one piece where being subtly wrong looks like being
//! right: a misread length still returns a plausible tree. So it is held to
//! Python: each fixture is a pickle and the JSON of the same value, both
//! written by Python (memory viz's scripts/make_fixtures.py), and every sample
//! snapshot is decoded here and by Python's own pickle and compared whole.

use std::path::PathBuf;
use std::process::Command;

use serde_json::Value;
use torchcli::mem::decode::decode;
use torchcli::mem::unpickle::unpickle;
use torchcli::mem::value::{Arena, Val};

fn path(f: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mem").join(f)
}

/// Numbers as JavaScript holds them: one kind. Python writes 0.0 where
/// JavaScript writes 0, and both are the same number.
fn norm(v: Value) -> Value {
    match v {
        Value::Number(n) => serde_json::json!(n.as_f64().unwrap()),
        Value::Array(xs) => Value::Array(xs.into_iter().map(norm).collect()),
        Value::Object(m) => Value::Object(m.into_iter().map(|(k, x)| (k, norm(x))).collect()),
        v => v,
    }
}

fn decoded(bytes: &[u8]) -> Value {
    let mut a = Arena::default();
    let v = unpickle(bytes, &mut a).unwrap();
    serde_json::from_str(&a.to_json(v)).unwrap()
}

#[test]
fn every_value_shape_at_every_protocol() {
    for p in 2..=5 {
        let got = norm(decoded(&std::fs::read(path(&format!("types_p{p}.pickle"))).unwrap()));
        let want = norm(serde_json::from_slice(&std::fs::read(path(&format!("types_p{p}.json"))).unwrap()).unwrap());
        assert_eq!(got, want, "protocol {p}");
    }
}

#[test]
fn a_snapshot_shaped_payload() {
    let got = norm(decoded(&std::fs::read(path("snapshot_shape.pickle")).unwrap()));
    let want = norm(serde_json::from_slice(&std::fs::read(path("snapshot_shape.json")).unwrap()).unwrap());
    assert_eq!(got, want);
}

#[test]
fn large_and_negative_integers_stay_exact() {
    let v = decoded(&std::fs::read(path("types_p4.pickle")).unwrap());
    assert_eq!(v["addr"], 138772641480704i64);
    assert_eq!(v["time_us"], 1789995997101492i64);
    assert_eq!(v["int_2p48"], 1i64 << 48);
    assert_eq!(v["neg_big"], -(1i64 << 40));
    assert_eq!(v["neg_small"], -1);
}

#[test]
fn a_shared_object_is_one_object() {
    let mut a = Arena::default();
    let v = unpickle(&std::fs::read(path("types_p4.pickle")).unwrap(), &mut a).unwrap();
    assert_eq!(a.get(v, "shared_a"), a.get(v, "shared_b"), "the memo hands back the same dict");
    assert!(matches!(a.get(v, "shared_a"), Some(Val::Dict(_))));
}

#[test]
fn long1_of_every_width() {
    // PROTO 4, LONG1 <n> <little-endian bytes>, STOP
    let long1 = |v: i128, n: usize| {
        let mut b = vec![0x80, 4, 0x8a, n as u8];
        let x = v as u128;
        for k in 0..n {
            b.push(((x >> (8 * k)) & 0xff) as u8);
        }
        b.push(0x2e);
        b
    };
    let cases: &[(i128, usize)] = &[
        (0, 0),
        (1, 1),
        (-1, 1),
        (127, 1),
        (-128, 1),
        (255, 2),
        (-32769, 3),
        ((1 << 47) - 1, 6),
        (-(1 << 47), 6),
        (138772641480704, 6),
        (1789995997101492, 7),
        (-(1 << 50), 7),
        ((1 << 53) - 1, 7),
        (i64::MAX as i128, 8),
        (i64::MIN as i128, 8),
    ];
    for &(v, n) in cases {
        let mut a = Arena::default();
        let got = unpickle(&long1(v, n), &mut a).unwrap();
        assert_eq!(got, Val::Int(v as i64), "{v} in {n} bytes");
    }
}

#[test]
fn refuses_a_pickle_that_builds_an_object() {
    let Ok(out) = Command::new("python3")
        .args(["-c", "import pickle,sys,collections; sys.stdout.buffer.write(pickle.dumps(collections.OrderedDict([('a',1)])))"])
        .output()
    else {
        return;
    };
    let mut a = Arena::default();
    let e = unpickle(&out.stdout, &mut a).unwrap_err().to_string();
    assert!(e.contains("builds a Python object"), "{e}");
}

#[test]
fn refuses_a_truncated_file_and_trailing_garbage() {
    let full = std::fs::read(path("snapshot_shape.pickle")).unwrap();
    let mut a = Arena::default();
    assert!(unpickle(&full[..full.len() - 20], &mut a).is_err());
    let mut bad = full[..full.len() - 1].to_vec();
    bad.push(0xff);
    assert!(unpickle(&bad, &mut a).is_err());
}

#[test]
fn json_and_pickle_of_one_snapshot_read_the_same() {
    let p = torchcli::mem::snapshot::parse(&std::fs::read(path("snapshot_shape.pickle")).unwrap()).unwrap();
    let j = torchcli::mem::snapshot::parse(&std::fs::read(path("snapshot_shape.json")).unwrap()).unwrap();
    assert_eq!(torchcli::mem::dump::dump(&p), torchcli::mem::dump::dump(&j));
}

/// Every sample, decoded here and by Python's own pickle module, compared whole.
#[test]
fn every_sample_decodes_as_python_decodes_it() {
    let py = "import pickle,json,sys; json.dump(pickle.load(open(sys.argv[1],'rb')), sys.stdout)";
    let mut n = 0;
    for e in std::fs::read_dir(path("")).unwrap() {
        let f = e.unwrap().path();
        if f.extension().is_none_or(|x| x != "pickle") || f.file_name().unwrap().to_string_lossy().starts_with("types_") {
            continue;
        }
        let Ok(out) = Command::new("python3").arg("-c").arg(py).arg(&f).output() else { return };
        assert!(out.status.success(), "python could not read {}: {}", f.display(), String::from_utf8_lossy(&out.stderr));
        let want = norm(serde_json::from_slice(&out.stdout).unwrap());
        let mut a = Arena::default();
        let (v, _) = decode(&std::fs::read(&f).unwrap(), &mut a).unwrap();
        let got = norm(serde_json::from_str(&a.to_json(v)).unwrap());
        assert!(got == want, "{} decodes differently from Python", f.display());
        n += 1;
    }
    assert!(n >= 16, "only {n} samples");
}
