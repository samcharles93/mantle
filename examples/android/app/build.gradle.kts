import java.io.File
import org.gradle.jvm.toolchain.JvmVendorSpec
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace = "com.example.mantle"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.example.mantle"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    // Gradle may run on a JRE-only JVM; compile with a current Temurin JDK.
    java {
        toolchain {
            languageVersion.set(JavaLanguageVersion.of(25))
            vendor.set(JvmVendorSpec.ADOPTIUM)
        }
    }

    kotlin {
        compilerOptions {
            jvmTarget.set(JvmTarget.fromTarget("17"))
        }
    }

    buildFeatures {
        compose = true
    }

}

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

val engineDir = rootProject.file("engine")
val engineTarget = "aarch64-linux-android"
val engineSo = engineDir.resolve("target/$engineTarget/release/libmantle_jni.so")

val buildEngine by tasks.registering(Exec::class) {
    group = "build"
    description = "Builds the Mantle JNI engine for arm64 Android"
    workingDir = engineDir
    val toolchain = "$androidNdk/toolchains/llvm/prebuilt/linux-x86_64/bin"
    val clang = "$toolchain/aarch64-linux-android26-clang"
    environment("CC_aarch64_linux_android", clang)
    environment("AR_aarch64_linux_android", "$toolchain/llvm-ar")
    environment("CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER", clang)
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

dependencies {
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.kotlinx.coroutines.android)
    debugImplementation(libs.androidx.compose.ui.tooling)
}
