fn main() {
    println!("cargo:rerun-if-changed=assets/easy2sound_studio.rc");
    println!("cargo:rerun-if-changed=assets/easy2sound_studio.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        embed_resource::compile("assets/easy2sound_studio.rc", embed_resource::NONE)
            .manifest_optional()
            .expect("failed to embed Studio icon resource");
    }
}
