package com.example.mantle

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.mantle.engine.DeltaListener
import com.example.mantle.engine.MantleNative
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import org.json.JSONArray
import org.json.JSONObject

data class ChatMessage(val role: String, val content: String)

data class ChatUiState(
    val messages: List<ChatMessage> = emptyList(),
    val input: String = "",
    val modelName: String = "",
    val loading: Boolean = true,
    val generating: Boolean = false,
    val error: String? = null,
)

class ChatViewModel(application: Application) : AndroidViewModel(application) {
    private val _state = MutableStateFlow(ChatUiState())
    val state: StateFlow<ChatUiState> = _state.asStateFlow()

    private var handle: Long = 0L

    init {
        viewModelScope.launch(Dispatchers.IO) { loadModel() }
    }

    private fun loadModel() {
        val dir = getApplication<Application>().getExternalFilesDir(null)?.resolve("models")
        val model = dir?.listFiles()
            ?.filter { it.isFile && it.name.endsWith(".mcf") }
            ?.minByOrNull { it.name }
        if (model == null) {
            val where = dir?.absolutePath ?: "(external files unavailable)"
            _state.update {
                it.copy(
                    loading = false,
                    error = "No .mcf model in $where.\nPush one with:\nadb push LFM3-1.7B.k4.mcf $where/",
                )
            }
            return
        }
        try {
            handle = MantleNative.loadModel(model.absolutePath, MAX_CONTEXT)
            _state.update { it.copy(loading = false, modelName = model.name, error = null) }
        } catch (e: Exception) {
            _state.update { it.copy(loading = false, error = e.message ?: "model load failed") }
        }
    }

    fun onInputChange(value: String) = _state.update { it.copy(input = value) }

    fun send() {
        val text = _state.value.input.trim()
        if (text.isEmpty() || _state.value.generating || handle == 0L) return
        val history = _state.value.messages + ChatMessage("user", text)
        _state.update {
            it.copy(
                messages = history + ChatMessage("assistant", ""),
                input = "",
                generating = true,
                error = null,
            )
        }
        val payload = JSONArray().also { array ->
            for (message in history) {
                array.put(JSONObject().put("role", message.role).put("content", message.content))
            }
        }.toString()
        val listener = object : DeltaListener {
            override fun onDelta(text: String) {
                _state.update { current ->
                    val messages = current.messages.toMutableList()
                    val last = messages.lastIndex
                    if (last >= 0) {
                        messages[last] = messages[last].copy(content = messages[last].content + text)
                    }
                    current.copy(messages = messages)
                }
            }
        }
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val result = JSONObject(
                    MantleNative.generate(handle, payload, MAX_TOKENS, TEMPERATURE, listener),
                )
                val reply = result.optString("text")
                _state.update { current ->
                    val messages = current.messages.toMutableList()
                    val last = messages.lastIndex
                    if (last >= 0) messages[last] = messages[last].copy(content = reply)
                    current.copy(messages = messages, generating = false)
                }
            } catch (e: Exception) {
                _state.update {
                    it.copy(generating = false, error = e.message ?: "generation failed")
                }
            }
        }
    }

    fun stop() {
        if (handle != 0L) MantleNative.cancel(handle)
    }

    override fun onCleared() {
        if (handle != 0L) MantleNative.cancel(handle)
        super.onCleared()
    }

    companion object {
        private const val MAX_CONTEXT = 4096
        private const val MAX_TOKENS = 512
        private const val TEMPERATURE = 0.7f
    }
}
