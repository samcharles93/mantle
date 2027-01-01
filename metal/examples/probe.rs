//! Quick probe for the Metal backend on macOS / Apple Silicon.

use mantle_metal::MetalContext;

fn main() {
    match MetalContext::new() {
        Ok(ctx) => {
            println!("device: {:?}", ctx.device_info());
            println!("caps:   {:?}", ctx.device_caps());
            let mut out = vec![0.0f32; 4];
            let w = [
                1.0f32, 2.0, 3.0, 4.0, //
                2.0, 0.0, 1.0, -1.0, //
                0.5, 0.5, 0.5, 0.5, //
                -1.0, -2.0, -3.0, -4.0,
            ];
            let x = [1.0f32, 1.0, 1.0, 1.0];
            ctx.f32_matvec(&mut out, &w, 4, 4, &x).expect("f32_matvec");
            println!("f32_matvec: {out:?}");
        }
        Err(err) => {
            eprintln!("metal unavailable: {err}");
            std::process::exit(1);
        }
    }
}
