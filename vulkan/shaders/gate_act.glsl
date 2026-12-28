float gate_act(float g, float u, uint act_type) {
    if (act_type == 0u) return (g / (1.0 + exp(-g))) * u;
    float inner = 0.7978845608028654 * (g + 0.044715 * g * g * g);
    return 0.5 * g * (1.0 + tanh(clamp(inner, -20.0, 20.0))) * u;
}
