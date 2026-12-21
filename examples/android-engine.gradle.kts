import java.io.File

val androidNdk: String = run {
    val env = System.getenv("ANDROID_NDK_HOME")
    if (!env.isNullOrBlank() && File(env).isDirectory) return@run env
    val sdk = System.getenv("ANDROID_HOME")
        ?: System.getenv("ANDROID_SDK_ROOT")
        ?: "${System.getProperty("user.home")}/Android/Sdk"
    File(sdk, "ndk").listFiles()
        ?.filter { it.isDirectory }
        ?.maxByOrNull { it.name }
        ?.absolutePath
        ?: error("Android NDK not found; set ANDROID_NDK_HOME")
}

val engineDir = rootProject.file("../android/engine")
val engineTarget = "aarch64-linux-android"
val engineSo = engineDir.resolve("target/$engineTarget/release/libmantle_jni.so")

val buildEngine by tasks.registering(Exec::class) {
    group = "build"
    description = "Builds the shared Mantle JNI engine for arm64 Android"
    workingDir = engineDir
    val toolchain = "$androidNdk/toolchains/llvm/prebuilt/linux-x86_64/bin"
    environment("CC_aarch64_linux_android", "$toolchain/aarch64-linux-android26-clang")
    environment("AR_aarch64_linux_android", "$toolchain/llvm-ar")
    environment("CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER", "$toolchain/aarch64-linux-android26-clang")
    commandLine("cargo", "build", "--release", "--target", engineTarget)
    inputs.dir(engineDir.resolve("src"))
    inputs.file(engineDir.resolve("Cargo.toml"))
    outputs.file(engineSo)
}

val copyJniLibs by tasks.registering(Copy::class) {
    dependsOn(buildEngine)
    from(engineSo)
    into(project.file("src/main/jniLibs/arm64-v8a"))
}

tasks.matching { it.name == "preBuild" }.configureEach {
    dependsOn(copyJniLibs)
}
