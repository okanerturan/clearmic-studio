// Low-latency AudioWorkletProcessor that batches mono Float32 mic frames
// into Int16 PCM buffers (~4096 samples = ~85ms at 48 kHz) for WebSocket streaming.
class MicStreamProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.chunkSize = 4096;
    this.buffer = new Int16Array(this.chunkSize);
    this.offset = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0) return true;
    const ch0 = input[0];
    if (!ch0 || ch0.length === 0) return true;

    for (let i = 0; i < ch0.length; i++) {
      const s = Math.max(-1, Math.min(1, ch0[i]));
      this.buffer[this.offset++] = s < 0 ? s * 32768 : s * 32767;
      if (this.offset >= this.chunkSize) {
        const out = this.buffer.slice(0, this.chunkSize);
        this.port.postMessage(out.buffer, [out.buffer]);
        this.offset = 0;
      }
    }
    return true;
  }
}

registerProcessor("mic-stream-processor", MicStreamProcessor);
