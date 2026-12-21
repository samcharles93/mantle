package com.example.mantle.engine

interface DeltaListener {
    fun onDelta(text: String)
}

object MantleNative {
    init {
        System.loadLibrary("mantle_jni")
    }

    external fun loadModel(path: String, maxContext: Int): Long

    external fun freeModel(handle: Long)

    external fun contextLimit(handle: Long): Int

    external fun generate(
        handle: Long,
        messagesJson: String,
        maxTokens: Int,
        temperature: Float,
        listener: DeltaListener,
    ): String

    external fun cancel(handle: Long)
}
