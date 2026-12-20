//! `note` and `license` are per-inferencer config keys for a device: a short free-text note the
//! web page shows on the card, and the name of the Slurm license that guards the device.
//! Both are optional and are never inherited from a built-in. Own file: process-global env.

#[test]
fn note_and_license_are_read_from_inferencers_toml() {
    let cfg = tempfile::tempdir().unwrap();
    std::fs::write(
        cfg.path().join("inferencers.toml"),
        "[inferencers.dev]\nbase_url = \"http://dev/v1\"\nnote = \"NPU is faulty\"\nlicense = \"tiiny-dev\"\n\
         [inferencers.plain]\nbase_url = \"http://plain/v1\"\n",
    )
    .unwrap();
    std::env::set_var("WOOLLAMA_CONFIG_DIR", cfg.path());
    let reg = woollama_engine::Registry::from_config().expect("config loads");
    let dev = reg.resolve("dev").expect("dev");
    assert_eq!(dev.note.as_deref(), Some("NPU is faulty"));
    assert_eq!(dev.license.as_deref(), Some("tiiny-dev"));
    let plain = reg.resolve("plain").expect("plain");
    assert_eq!(plain.note, None);
    assert_eq!(plain.license, None);
}
