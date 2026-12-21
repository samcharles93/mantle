# Mantle Chat (Android sample)

A Compose chat app for running an MCF model (LFM3-1.7B by default) on an
arm64 Android device through `mantle-engine`.

The UI is stripped from the Android Compose samples' Jetchat (Apache-2.0):
one conversation screen, message bubbles, streaming replies, stop button.
The theme colours come from Jetchat too.

## Layout

```
examples/android/
  engine/           Rust cdylib (mantle-jni): JNI bridge over mantle-engine
  app/              Compose app, package com.example.mantle
```

`app/build.gradle.kts` builds the engine crate for `aarch64-linux-android`
(using the NDK toolchain) and copies `libmantle_jni.so` into
`app/src/main/jniLibs/arm64-v8a/` before packaging. `engine/` is a separate
Cargo workspace with path dependencies on the root crates.

## Build and install

Requires the Android SDK and an NDK. `ANDROID_HOME` or `ANDROID_NDK_HOME`
may be set; otherwise the newest NDK under `ANDROID_HOME/ndk` is used.

The first build needs network access: Gradle provisions a current Eclipse
Temurin 25 toolchain for javac via the Foojay resolver, so a JRE-only Gradle
JVM still builds. The app's bytecode target is Java 17, which is the Android
class-file target, not the JDK version used to compile.

```sh
cd examples/android
./gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Push a model to the app's external files directory (it picks the first
alphabetically sorted `.mcf` there):

```sh
adb push /work/models/mcf/LFM3-1.7B.k4.mcf \
  /sdcard/Android/data/com.example.mantle/files/models/
```

The APK only contains `arm64-v8a`. There is no x86_64 build for emulators.

## Engine bridge

`MantleNative` is the Kotlin side; the native methods live in
`engine/src/lib.rs`:

- `loadModel(path, maxContext) -> Long` maps the MCF, builds the tokenizer,
  generation defaults, chat template and stop tokens, and loads a
  `Session<Runner, _>` on a dedicated thread (sessions are `!Send`).
- `generate(handle, messagesJson, maxTokens, temperature, listener)` renders
  the conversation through the model's chat template, reuses the session KV
  cache for the unchanged prefix, and streams text chunks through
  `DeltaListener.onDelta`. Returns a small JSON summary with token counts and
  tokens/sec.
- `cancel(handle)` sets the flag the generator checks at each token.
- `freeModel(handle)`, `contextLimit(handle)` for lifecycle and diagnostics.

The app keeps one agent conversation and passes the whole history each turn;
`Session::generate` rewinds the KV cache to the shared prefix and prefills the
new tail.

## Next: multiple agents

The current bridge is one session per model, matching the single-agent v1.
The engine already has what the multi-agent UI needs:

- `mantle_engine::batch_decode::ContinuousBatcher` with `SequenceState` and
  `PrefixCache` packs several sequences onto one model, decoding a token per
  sequence per step. The `serve` slot pool (`app/src/serve/slots.rs`) is the
  working example of driving it.
- For an orchestrator that spawns worker agents, each agent becomes a
  sequence in the batcher, so workers decode in the same continuous batch
  instead of serialising behind one session. The `Handle`/command channel
  here is the natural place to add `CreateAgent`/`Step` commands.

## Licence

Source files lifted from Jetchat keep their Apache-2.0 headers; the rest is
part of Mantle (MIT).
